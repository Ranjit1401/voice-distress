"""Task 4 tests: recording validation, blind annotation, privacy, deletion.

Store-level tests use a temp directory (deterministic synthetic WAVs).
HTTP tests use the real app + real store under data/human_recordings and
always clean up by deleting what they create. No model inference is used.
"""
import sys
import tempfile
import wave
import io
import struct
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.recording_store import (
    MAX_BYTES, RecordingError, RecordingStore, TEXTS, validate_wav,
)

TEXT_ID = "matched_fine_01"
COND = "calm_delivery"


def _wav(seconds=1.0, sr=16000, channels=1, width=2, freq=440.0, amp=0.5):
    n = int(seconds * sr)
    t = np.arange(n) / sr
    mono = (amp * np.sin(2 * np.pi * freq * t))
    if width == 2:
        frames = np.clip(mono * 32767, -32768, 32767).astype("<i2").tobytes()
        if channels == 2:
            frames = frames * 2
    else:  # 8-bit unsigned
        frames = ((mono * 0.5 + 0.5) * 255).astype(np.uint8).tobytes()
        if channels == 2:
            frames = frames * 2
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(width)
        wf.setframerate(sr)
        wf.writeframes(frames)
    return buf.getvalue()


def _store(tmp=None, **kw):
    base = Path(tmp) if tmp else Path(tempfile.mkdtemp(prefix="hrec_"))
    return RecordingStore(base, **kw), base


def _save(store, data=None, **kw):
    kw.setdefault("text_id", TEXT_ID)
    kw.setdefault("intended_condition", COND)
    kw.setdefault("consent", True)
    return store.save_recording(_wav() if data is None else data, **kw)


def _code(fn):
    try:
        fn()
    except RecordingError as e:
        return e.code
    return None


def _good_annotation(**over):
    p = {"annotator_pseudonym": "annotator-07", "arousal": 0.2, "valence": -0.3,
         "state": "stressed", "perceived_distress": "yes", "confidence": 0.8,
         "reason": "tense voice"}
    p.update(over)
    return p


# ---------------------------------------------------------------- validation

def test_wav_validation_accepts_valid_16k_mono_pcm16():
    d = validate_wav(_wav(seconds=2.0))
    assert abs(d - 2.0) < 1e-6


def test_empty_and_corrupt_audio_rejected():
    assert _code(lambda: validate_wav(b"")) == "empty_recording"
    assert _code(lambda: validate_wav(b"not a wav file at all")) == "invalid_wav"
    good = _wav()
    assert _code(lambda: validate_wav(good[:20])) == "invalid_wav"
    assert _code(lambda: validate_wav(good[:-100])) == "corrupt_wav"


def test_sample_rate_and_channel_validation():
    assert _code(lambda: validate_wav(_wav(sr=8000))) == "unsupported_sample_rate"
    assert _code(lambda: validate_wav(_wav(sr=44100))) == "unsupported_sample_rate"
    assert _code(lambda: validate_wav(_wav(channels=2))) == "unsupported_channels"
    assert _code(lambda: validate_wav(_wav(width=1))) == "unsupported_sample_width"


def test_duration_size_and_silence_rejection():
    assert _code(lambda: validate_wav(_wav(seconds=0.1))) == "invalid_duration"
    assert _code(lambda: validate_wav(_wav(seconds=31.0))) == "invalid_duration"
    assert _code(lambda: validate_wav(_wav(amp=0.0))) == "silent_recording"
    assert _code(lambda: validate_wav(b"\x00" * (MAX_BYTES + 1))) == "file_too_large"


def test_consent_required_and_unknown_text_or_condition():
    store, _ = _store()
    assert _code(lambda: _save(store, consent=False)) == "consent_required"
    assert _code(lambda: _save(store, consent=None)) == "consent_required"
    assert _code(lambda: _save(store, text_id="nope")) == "unknown_text_id"
    assert _code(lambda: _save(store, intended_condition="angry")) == "invalid_condition"
    assert store.list_recordings() == []  # nothing stored on rejection


def test_unique_ids_and_never_overwrite():
    store, base = _store()
    a = _save(store); b = _save(store)
    assert a["recording_id"] != b["recording_id"]
    assert a["recording_id"].startswith("rec_") and len(a["recording_id"]) == 20
    # forced duplicate ID must refuse, original bytes intact
    fixed = "rec_0123456789abcdef"
    data1, data2 = _wav(freq=440.0), _wav(freq=880.0)
    store.save_recording(data1, text_id=TEXT_ID, intended_condition=COND,
                         consent=True, recording_id=fixed)
    assert _code(lambda: store.save_recording(
        data2, text_id=TEXT_ID, intended_condition=COND, consent=True,
        recording_id=fixed)) == "recording_exists"
    assert (base / "audio" / f"{fixed}.wav").read_bytes() == data1


def test_manifest_public_fields_private_key_separate():
    store, base = _store()
    row = _save(store, intended_condition="stressed_delivery")
    listed = store.list_recordings()
    assert len(listed) == 1
    assert set(listed[0]) == {"recording_id", "audio_path", "sample_rate",
                              "duration_sec", "text_id", "consent_status",
                              "created_at_utc"}
    assert "stressed_delivery" not in str(listed) and "condition" not in listed[0]
    assert listed[0]["sample_rate"] == "16000" and listed[0]["consent_status"] == "granted"
    assert listed[0]["audio_path"].endswith(f"{row['recording_id']}.wav")
    private = (base / "private_condition_key.csv").read_text(encoding="utf-8")
    assert row["recording_id"] in private and "stressed_delivery" in private
    manifest = (base / "recording_manifest.csv").read_text(encoding="utf-8")
    assert "stressed_delivery" not in manifest and "intended_condition" not in manifest


# ---------------------------------------------------------------- annotations

def test_annotation_creation_and_validation():
    store, _ = _store()
    rid = _save(store)["recording_id"]
    ann = store.add_annotation(rid, _good_annotation())
    assert ann["recording_id"] == rid and ann["state"] == "stressed"
    assert ann["arousal"] == 0.2 and ann["valence"] == -0.3 and ann["confidence"] == 0.8
    assert ann["annotation_timestamp_utc"].endswith("+00:00")
    assert ann["annotation_id"].startswith("ann_")
    bad = [
        _good_annotation(arousal=1.5), _good_annotation(valence=float("nan")),
        _good_annotation(state="happy"), _good_annotation(state="angry ", ),
        _good_annotation(perceived_distress="maybe"),
        _good_annotation(confidence=1.2), _good_annotation(confidence=-0.1),
        _good_annotation(annotator_pseudonym=""),
        _good_annotation(annotator_pseudonym="+91-9007199254"),
        _good_annotation(annotator_pseudonym="someone@example.com"),
        _good_annotation(annotator_pseudonym="9007199254"),
        _good_annotation(reason="x" * 281),
        _good_annotation(reason="bad\x01reason"),
    ]
    for p in bad:
        assert _code(lambda p=p: store.add_annotation(rid, p)) is not None, p
    assert _code(lambda: store.add_annotation("rec_0000000000000000",
                                              _good_annotation())) == "not_found"
    assert len(store.list_annotations(rid)) == 1  # only the valid one stored


def test_uncertain_labels_are_allowed():
    store, _ = _store()
    rid = _save(store)["recording_id"]
    ann = store.add_annotation(rid, _good_annotation(
        state="uncertain", perceived_distress="uncertain",
        arousal=None, valence=None, confidence=0.05, reason=""))
    assert ann["state"] == "uncertain" and ann["arousal"] is None and ann["valence"] is None
    ann2 = store.add_annotation(rid, _good_annotation(state="evasive",
                                                      annotator_pseudonym="annotator-08"))
    assert ann2["state"] == "evasive"  # annotator-only state is accepted
    # missing scores are rejected for non-uncertain states
    assert _code(lambda: store.add_annotation(
        rid, _good_annotation(state="calm", arousal=None))) == "invalid_arousal"


def test_public_annotation_responses_have_no_pii_or_model_fields():
    store, _ = _store()
    rid = _save(store)["recording_id"]
    store.add_annotation(rid, _good_annotation())
    rows = store.list_annotations(rid)
    allowed = {"annotation_id", "recording_id", "annotator_pseudonym", "arousal",
               "valence", "state", "perceived_distress", "confidence", "reason",
               "annotation_timestamp_utc"}
    for r in rows:
        assert set(r) <= allowed
        blob = str(r).lower()
        for forbidden in ("model", "p_distress", "predicted", "calm_delivery",
                          "stressed_delivery", "condition", "9007199254"):
            assert forbidden not in blob, forbidden


def test_deletion_removes_audio_manifest_private_and_annotations():
    store, base = _store()
    a = _save(store)["recording_id"]
    b = _save(store)["recording_id"]
    store.add_annotation(a, _good_annotation())
    store.add_annotation(b, _good_annotation())
    assert store.delete_recording(a) is True
    assert not (base / "audio" / f"{a}.wav").exists()
    assert (base / "audio" / f"{b}.wav").exists()
    assert [r["recording_id"] for r in store.list_recordings()] == [b]
    assert _code(lambda: store.list_annotations(a)) == "not_found"
    assert _code(lambda: store.audio_path_for(a)) == "not_found"
    assert a not in (base / "private_condition_key.csv").read_text(encoding="utf-8")
    assert a not in (base / "annotations.csv").read_text(encoding="utf-8")
    assert len(store.list_annotations(b)) == 1  # other recording untouched
    assert _code(lambda: store.delete_recording(a)) == "not_found"


# ---------------------------------------------------------------- HTTP layer

def test_http_recording_flow_and_privacy():
    from fastapi.testclient import TestClient
    import app.server as srv
    store = srv.RECORDINGS
    created = []
    try:
        with TestClient(srv.app) as client:
            # consent gate
            r = client.post("/api/recordings?text_id=matched_fine_01&consent=false",
                            content=_wav(), headers={"Content-Type": "audio/wav", "X-Intended-Condition": "calm_delivery"})
            assert r.status_code == 403 and r.json()["error"] == "consent_required", r.text
            # corrupt audio rejected
            r = client.post("/api/recordings?text_id=matched_fine_01&consent=true",
                            content=b"junk", headers={"Content-Type": "audio/wav", "X-Intended-Condition": "calm_delivery"})
            assert r.status_code == 400 and r.json()["error"] == "invalid_wav", r.text
            # wrong sample rate rejected
            r = client.post("/api/recordings?text_id=matched_fine_01&consent=true",
                            content=_wav(sr=8000), headers={"Content-Type": "audio/wav", "X-Intended-Condition": "calm_delivery"})
            assert r.status_code == 400 and r.json()["error"] == "unsupported_sample_rate", r.text
            # valid save
            r = client.post("/api/recordings?text_id=matched_fine_01&consent=true",
                            content=_wav(seconds=1.5), headers={"Content-Type": "audio/wav", "X-Intended-Condition": "stressed_delivery"})
            assert r.status_code == 200, r.text
            body = r.json(); rid = body["recording_id"]; created.append(rid)
            assert body["sample_rate"] == 16000 and abs(body["duration_sec"] - 1.5) < 0.01
            assert "condition" not in body and "stressed_delivery" not in str(body)
            assert len(body.get("participant_token", "")) == 32  # Task 4.2: minted once
            # Task 4.2: full manifest listing endpoint removed (405/404, no data)
            r = client.get("/api/recordings")
            assert r.status_code in (404, 405), r.status_code
            assert "created_at" not in r.text and "stressed_delivery" not in r.text
            # server-side blind queue returns only the recording ID
            r = client.get("/api/annotation-queue",
                           headers={"X-Annotator-Pseudonym": "probe-queue"})
            assert r.status_code == 200 and r.json() == {"recording_id": rid}, r.text
            # audio playback by ID only
            r = client.get(f"/api/recordings/{rid}/audio")
            assert r.status_code == 200 and r.content[:4] == b"RIFF", r.status_code
            # private key is not publicly accessible via any route
            for path in ("/data/human_recordings/private_condition_key.csv",
                         "/api/recordings/private_condition_key.csv",
                         "/static/private_condition_key.csv"):
                resp = client.get(path)
                assert resp.status_code in (404, 405), (path, resp.status_code)
                assert "intended_condition" not in resp.text
                assert "stressed_delivery" not in resp.text and "calm_delivery" not in resp.text
            # blind annotation via HTTP
            r = client.post(f"/api/recordings/{rid}/annotations", json=_good_annotation())
            assert r.status_code == 200, r.text
            ann = r.json()
            assert set(ann) <= {"annotation_id", "recording_id", "annotator_pseudonym",
                                "arousal", "valence", "state", "perceived_distress",
                                "confidence", "reason", "annotation_timestamp_utc"}
            assert len(store.list_annotations(rid)) == 1
            # annotations are never listed over HTTP (route removed)
            r = client.get(f"/api/recordings/{rid}/annotations")
            assert r.status_code == 405 and "annotator" not in r.text
            # invalid annotation rejected
            r = client.post(f"/api/recordings/{rid}/annotations",
                            json=_good_annotation(arousal=2.0))
            assert r.status_code == 400 and r.json()["error"] == "invalid_arousal"
            # deletion removes everything
            r = client.delete(f"/api/recordings/{rid}")
            assert r.status_code == 200 and r.json()["deleted"] is True
            created.remove(rid)
            assert client.get(f"/api/recordings/{rid}/audio").status_code == 404
            assert _code(lambda: store.list_annotations(rid)) == "not_found"
            assert client.delete(f"/api/recordings/{rid}").status_code == 404
    finally:
        for rid in created:
            try:
                store.delete_recording(rid)
            except Exception:
                pass


def test_frontend_blind_annotation_panel_exposes_nothing_private():
    from fastapi.testclient import TestClient
    import app.server as srv
    with TestClient(srv.app) as client:
        html = client.get("/").text
    # consent + recorder pieces exist
    for needle in ('id="recConsent"', 'id="recStart"', 'id="recStop"', 'id="recSave"',
                   'id="recAudio"', "I am fine. Don't worry about me.",
                   'id="recDeleteId"', 'id="recDelete"'):
        assert needle in html, needle
    # recorder is consent-gated in markup (start disabled until ticked)
    assert 'id="recStart" disabled' in html
    # annotate panel slice: no condition values, no model prediction fields
    start = html.index('data-panel="annotate"')
    end = html.index('data-panel="lab"', start)
    panel = html[start:end]
    for forbidden in ("calm_delivery", "stressed_delivery", "p_distress",
                      "model_predicted", "predicted_state", "predictions",
                      "private_condition"):
        assert forbidden not in panel.lower(), forbidden
    for needed in ('id="annAudio"', 'id="annRecId"', 'id="annState"',
                   'value="evasive"', 'value="uncertain"', 'id="annPseudo"',
                   'id="annSubmit"'):
        assert needed in panel, needed
    # intended condition lives only in the recorder panel, not annotate
    collect = html[html.index('data-panel="collect"'):start]
    assert "calm_delivery" in collect and "stressed_delivery" in collect
    # Task 4.2: server-side queue, no client-side random/list, header upload,
    # no condition in any URL, disclosure present in both panels
    assert "/api/annotation-queue" in html and "X-Annotator-Pseudonym" in html
    assert "X-Intended-Condition" in html and "intended_condition=" not in html
    assert "Math.random" not in html
    assert html.count("local demo without login") >= 2
    assert "cryptographically prove informed consent" in html
    assert 'id="recBulkDelete"' in html and "/api/participant-recordings/delete" in html


def test_matched_text_registry_sentence():
    assert TEXTS["matched_fine_01"] == \
        "I am fine. Don't worry about me. Everything is under control."


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nALL {len(tests)} HUMAN-RECORDING TESTS PASSED")
