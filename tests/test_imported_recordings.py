"""Imported-set annotation adapter tests.

All fixtures live in temp dirs (store-level and HTTP-level via monkeypatching
srv.IMPORTED_RECORDINGS); the real 279 recordings are never touched.
"""
import csv
import io
import shutil
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.imported_store import ImportedStore
from src.recording_store import RecordingError

# (rec_id, speaker_code, style, sentence_id) -- speaker/style only in fixtures
CLIPS = [("r000000aa", "S91", "calm", 1),
         ("r000000bb", "S91", "stressed", 2),
         ("r000000cc", "S92", "calm", 1),
         ("r000000dd", "S93", "angry", 3)]


def _wav(freq=440.0, seconds=1.0):
    n = int(seconds * 16000)
    t = np.arange(n) / 16000
    frames = np.clip(0.5 * np.sin(2 * np.pi * freq * t) * 32767,
                     -32768, 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
        wf.writeframes(frames)
    return buf.getvalue()


def _fixture(with_mapping=True, extra_missing=False):
    base = Path(tempfile.mkdtemp(prefix="imp_"))
    (base / "audio").mkdir(parents=True)
    clips = list(CLIPS) + ([("r000000ee", "S93", "calm", 4)] if extra_missing else [])
    wav_bytes = {}
    man_rows, pk_rows = [], []
    for i, (rid, spk, style, sid) in enumerate(clips):
        data = _wav(440.0 + 110 * i)
        wav_bytes[rid] = data
        if not (extra_missing and rid == "r000000ee"):
            (base / "audio" / f"{rid}.wav").write_bytes(data)
        man_rows.append([rid, "EN", sid, "1.0"])
        pk_rows.append([rid, spk, "EN", sid, style,
                        f"{spk}_EN_{style}_{sid}.mp3", "1.0", ""])
    with open(base / "manifest_public.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["rec_id", "language", "sentence_id", "duration_s"])
        w.writerows(man_rows)
    with open(base / "private_key.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rec_id", "speaker_code", "language", "sentence_id", "style",
                    "source_file", "duration_s", "qc_flags"])
        w.writerows(pk_rows)
    if with_mapping:
        with open(base / "private_annotator_speakers.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["annotator_pseudonym", "speaker_code"])
            w.writerow(["alpha-1", "S91"]); w.writerow(["beta-2", "S92"])
    return ImportedStore(base), base, wav_bytes


def _code(fn):
    try:
        fn()
    except RecordingError as e:
        return e.code
    return None


def _ann(pseudo="alpha-1", **over):
    p = {"annotator_pseudonym": pseudo, "arousal": 0.1, "valence": 0.0,
         "state": "calm", "perceived_distress": "no", "confidence": 0.9,
         "reason": ""}
    p.update(over)
    return p


def test_queue_own_voice_exclusion_and_randomness():
    store, base, _ = _fixture()
    try:
        draws = {store.next_unannotated("alpha-1") for _ in range(60)}
        assert draws == {"r000000cc", "r000000dd"}, draws  # never own (S91) clips
        draws = {store.next_unannotated("beta-2") for _ in range(60)}
        assert draws == {"r000000aa", "r000000bb", "r000000dd"}, draws  # never S92
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_queue_missing_or_unknown_mapping_fails_closed():
    store, base, _ = _fixture(with_mapping=False)
    try:
        assert _code(lambda: store.next_unannotated("alpha-1")) == "annotator_mapping_missing"
    finally:
        shutil.rmtree(base, ignore_errors=True)
    store, base, _ = _fixture()
    try:
        assert _code(lambda: store.next_unannotated("gamma-9")) == "annotator_mapping_missing"
        assert _code(lambda: store.next_unannotated("")) == "invalid_annotator_id"
        assert _code(lambda: store.next_unannotated("bad pseudo!")) == "invalid_annotator_id"
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_queue_excludes_annotated_then_empty():
    store, base, _ = _fixture()
    try:
        store.add_annotation("r000000cc", _ann())
        assert {store.next_unannotated("alpha-1") for _ in range(20)} == {"r000000dd"}
        store.add_annotation("r000000dd", _ann())
        assert store.next_unannotated("alpha-1") is None
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_duplicate_annotation_rejected_and_other_annotator_allowed():
    store, base, _ = _fixture()
    try:
        store.add_annotation("r000000dd", _ann())
        assert _code(lambda: store.add_annotation("r000000dd", _ann())) == "duplicate_annotation"
        assert _code(lambda: store.add_annotation("r000000dd", _ann("ALPHA-1"))) == "duplicate_annotation"
        store.add_annotation("r000000dd", _ann("beta-2"))  # different annotator: ok
        assert _code(lambda: store.add_annotation("r000000dd", _ann("beta-2"))) == "duplicate_annotation"
        assert len(store.list_annotations("r000000dd")) == 2
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_own_voice_submission_rejected_directly():
    store, base, _ = _fixture()
    try:
        assert _code(lambda: store.add_annotation("r000000aa", _ann())) == "own_voice_excluded"
        assert _code(lambda: store.add_annotation("r000000cc", _ann("beta-2"))) == "own_voice_excluded"
        assert _code(lambda: store.add_annotation("r000000cc", _ann("gamma-9"))) == "annotator_mapping_missing"
        assert store.list_annotations("r000000aa") == []
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_annotation_validation_parity():
    store, base, _ = _fixture()
    try:
        bad = [_ann(state="happy"), _ann(state="angry "),
               _ann(arousal=1.5), _ann(valence=float("nan")),
               _ann(perceived_distress="maybe"), _ann(confidence=1.2),
               _ann(confidence=-0.1), _ann(reason="x" * 281),
               _ann(state="calm", arousal=None)]
        for p in bad:
            assert _code(lambda p=p: store.add_annotation("r000000cc", p)) is not None, p
        # uncertain may omit scores; evasive is accepted (annotator-only label)
        ann = store.add_annotation("r000000cc", _ann(
            state="uncertain", perceived_distress="uncertain",
            arousal=None, valence=None, confidence=0.05))
        assert ann["arousal"] is None and ann["valence"] is None
        ann2 = store.add_annotation("r000000dd", _ann(state="evasive"))
        assert ann2["state"] == "evasive"
        assert set(ann2) <= {"annotation_id", "recording_id", "annotator_pseudonym",
                             "arousal", "valence", "state", "perceived_distress",
                             "confidence", "reason", "annotation_timestamp_utc"}
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_audio_serving_traversal_and_missing():
    store, base, wav_bytes = _fixture(extra_missing=True)
    try:
        path = store.audio_path_for("r000000cc")
        assert path.read_bytes() == wav_bytes["r000000cc"]
        for bad_id in ("../r000000aa", "r000000aa/../../private_key", "..\\private_key",
                       "r000000AA", "r000000a", "r000000aaa", "rec_0000000000000000",
                       "r99999999", "private_key.csv", "", None, "r000000ee"):
            assert _code(lambda b=bad_id: store.audio_path_for(b)) == "not_found", bad_id
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_public_manifest_and_queue_surface_privacy():
    store, base, _ = _fixture()
    try:
        man = (base / "manifest_public.csv").read_text()
        for forbidden in ("S91", "S92", "S93", "calm", "stressed", "angry",
                          "speaker", "style", "condition", "source_file"):
            assert forbidden not in man, forbidden
        rid = store.next_unannotated("alpha-1")
        assert isinstance(rid, str) and rid in {"r000000cc", "r000000dd"}
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_http_imported_workflow_and_non_routability():
    from fastapi.testclient import TestClient
    import app.server as srv
    store, base, wav_bytes = _fixture()
    orig = srv.IMPORTED_RECORDINGS
    srv.IMPORTED_RECORDINGS = store
    try:
        with TestClient(srv.app) as client:
            assert client.get("/api/imported/annotation-queue").status_code == 400
            r = client.get("/api/imported/annotation-queue",
                           headers={"X-Annotator-Pseudonym": "alpha-1"})
            assert r.status_code == 200, r.text
            assert set(r.json()) == {"recording_id"}, r.text
            blob = str(r.json())
            for forbidden in ("S91", "S92", "S93", "calm", "stressed", "angry",
                              "speaker", "style", "condition", "source_file",
                              ".mp3", ".csv", "private"):
                assert forbidden not in blob, forbidden
            qid = r.json()["recording_id"]
            assert qid in ("r000000cc", "r000000dd")
            # audio retrieval (queued id and a known non-own id)
            for rid in (qid, "r000000aa"):
                r = client.get(f"/api/imported/recordings/{rid}/audio")
                assert r.status_code == 200 and r.content == wav_bytes[rid], rid
            # annotate queued clip, then duplicate -> 409 exact body
            assert client.post(f"/api/imported/recordings/{qid}/annotations",
                               json=_ann()).status_code == 200
            r = client.post(f"/api/imported/recordings/{qid}/annotations", json=_ann())
            assert r.status_code == 409 and r.json() == {"error": "duplicate_annotation"}, r.text
            assert len(store.list_annotations(qid)) == 1
            # annotations are never listed over HTTP (route removed)
            r = client.get(f"/api/imported/recordings/{qid}/annotations")
            assert r.status_code == 405, r.text
            for forbidden in ("alpha-1", "annotator", "reason", "arousal"):
                assert forbidden not in r.text, forbidden
            # own-voice direct post and unknown pseudonym are refused
            r = client.post("/api/imported/recordings/r000000aa/annotations", json=_ann())
            assert r.status_code == 400 and r.json() == {"error": "own_voice_excluded"}, r.text
            r = client.get("/api/imported/annotation-queue",
                           headers={"X-Annotator-Pseudonym": "gamma-9"})
            assert r.status_code == 400 and r.json() == {"error": "annotator_mapping_missing"}, r.text
            # invalid / traversal ids
            for url in ("/api/imported/recordings/r99999999/audio",
                        "/api/imported/recordings/..%2F..%2Fprivate_key/audio",
                        "/api/imported/recordings/%2e%2e%2fprivate_key.csv/audio",
                        "/api/imported/recordings/r000000AA/audio"):
                r = client.get(url)
                assert r.status_code == 404, (url, r.status_code, r.text)
            # private files / mp3s / collections are not routable at all
            for url in ("/api/imported/private_key.csv", "/api/imported/manifest_public.csv",
                        "/api/imported/private_annotator_speakers.csv",
                        "/api/imported/recordings", "/api/imported/recordings/r000000cc.wav/audio",
                        "/data/human_recordings_imported/private_key.csv",
                        "/data/human_recordings_v2/S91_EN_angry_1.mp3"):
                r = client.get(url)
                assert r.status_code in (404, 405), (url, r.status_code)
                assert "S91" not in r.text and "speaker_code" not in r.text, url
            # no delete route for imported recordings; fixture file survives
            r = client.delete("/api/imported/recordings/r000000cc")
            assert r.status_code in (404, 405)
            assert (base / "audio" / "r000000cc.wav").exists()
            # browser workflow untouched by imported routes
            assert client.get("/api/recordings").status_code in (404, 405)
    finally:
        srv.IMPORTED_RECORDINGS = orig
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nALL {len(tests)} IMPORTED-SET TESTS PASSED")


# ---------- NOT_IN_DATASET sentinel (annotator voice in no clip) ----------
def _write_mapping(base, rows, header=("annotator_pseudonym", "speaker_code")):
    with open(base / "private_annotator_speakers.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(list(header)); w.writerows(rows)


def test_not_in_dataset_sees_all_clips_and_can_submit():
    store, base, _ = _fixture(with_mapping=False)
    try:
        _write_mapping(base, [["annotator_test", "NOT_IN_DATASET"]])
        all_ids = {rid for rid, *_ in CLIPS}
        draws = {store.next_unannotated("annotator_test") for _ in range(80)}
        assert draws == all_ids, draws
        # case-insensitive pseudonym, same as the rest of the store
        assert store.next_unannotated("ANNOTATOR_TEST") in all_ids
        row = store.add_annotation("r000000aa", _ann("annotator_test"))
        assert row["recording_id"] == "r000000aa"
        assert _code(lambda: store.add_annotation("r000000aa", _ann("annotator_test"))) \
            == "duplicate_annotation"
        assert "r000000aa" not in {store.next_unannotated("annotator_test") for _ in range(40)}
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_not_in_dataset_conflict_with_speaker_code_fails_closed():
    store, base, _ = _fixture(with_mapping=False)
    try:
        _write_mapping(base, [["annotator_test", "NOT_IN_DATASET"], ["annotator_test", "S99"]])
        assert _code(lambda: store.next_unannotated("annotator_test")) == "invalid_annotator_mapping"
        assert _code(lambda: store.add_annotation("r000000cc", _ann("annotator_test"))) \
            == "invalid_annotator_mapping"
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_not_in_dataset_does_not_open_other_pseudonyms():
    store, base, _ = _fixture(with_mapping=False)
    try:
        _write_mapping(base, [["annotator_test", "NOT_IN_DATASET"]])
        assert _code(lambda: store.next_unannotated("someone-else")) == "annotator_mapping_missing"
        assert _code(lambda: store.add_annotation("r000000aa", _ann("someone-else"))) \
            == "annotator_mapping_missing"
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_mapping_invalid_values_and_header_still_fail_closed():
    for rows, header in (([["annotator_test", "not_a_code"]], None),
                         ([["annotator_test", ""]], None),
                         ([["", "NOT_IN_DATASET"]], None),
                         ([["annotator_test", "NOT_IN_DATASET"]], ("pseudonym", "speaker_code"))):
        store, base, _ = _fixture(with_mapping=False)
        try:
            if header:
                _write_mapping(base, rows, header)
            else:
                _write_mapping(base, rows)
            assert _code(lambda: store.next_unannotated("annotator_test")) == "invalid_annotator_mapping", rows
        finally:
            shutil.rmtree(base, ignore_errors=True)
