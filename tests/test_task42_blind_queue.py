"""Task 4.2 tests: server-side blind queue, duplicate guard, participant token.

Store-level tests use temp dirs; HTTP tests use the real app/store and delete
everything they create. Pseudonyms are unauthenticated (documented): changing
pseudonym bypasses queue/duplicate exclusion by design in this local demo.
"""
import sys
import tempfile
import hashlib
import io
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.recording_store import RecordingError, RecordingStore

TEXT_ID = "matched_fine_01"


def _wav(seconds=1.0, freq=440.0):
    n = int(seconds * 16000)
    t = np.arange(n) / 16000
    frames = np.clip(0.5 * np.sin(2 * np.pi * freq * t) * 32767,
                     -32768, 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
        wf.writeframes(frames)
    return buf.getvalue()


def _store():
    base = Path(tempfile.mkdtemp(prefix="t42_"))
    return RecordingStore(base), base


def _save(store, token=None, condition="calm_delivery"):
    return store.save_recording(_wav(), text_id=TEXT_ID,
                                intended_condition=condition, consent=True,
                                participant_token=token)


def _code(fn):
    try:
        fn()
    except RecordingError as e:
        return e.code
    return None


def _ann(pseudo="annotator-07", **over):
    p = {"annotator_pseudonym": pseudo, "arousal": 0.1, "valence": 0.0,
         "state": "calm", "perceived_distress": "no", "confidence": 0.9,
         "reason": ""}
    p.update(over)
    return p


# ---------------------------------------------------------------- queue (store)

def test_queue_excludes_annotated_and_returns_empty_at_end():
    store, _ = _store()
    a = _save(store)["recording_id"]; b = _save(store)["recording_id"]
    assert _code(lambda: store.next_unannotated("")) == "invalid_annotator_id"
    first = store.next_unannotated("annotator-07")
    assert first in (a, b)
    store.add_annotation(first, _ann())
    second = store.next_unannotated("annotator-07")
    assert second == (b if first == a else a)
    store.add_annotation(second, _ann())
    assert store.next_unannotated("annotator-07") is None  # empty queue
    # case normalization: Annotator-07 is the same annotator for duplicates
    assert _code(lambda: store.add_annotation(first, _ann("ANNOTATOR-07"))) == "duplicate_annotation"
    # a different pseudonym still sees the queue (unauthenticated, documented)
    assert store.next_unannotated("other-1") in (a, b)


# ---------------------------------------------------------------- duplicates

def test_duplicate_annotation_rejected_store_level():
    store, _ = _store()
    rid = _save(store)["recording_id"]
    store.add_annotation(rid, _ann())
    assert _code(lambda: store.add_annotation(rid, _ann())) == "duplicate_annotation"
    assert _code(lambda: store.add_annotation(rid, _ann(" Annotator-07 "))) in (
        "duplicate_annotation", "invalid_annotator_id")  # spaces fail pattern, still rejected
    assert len(store.list_annotations(rid)) == 1


def test_concurrent_duplicate_submissions_create_one_row():
    store, _ = _store()
    rid = _save(store)["recording_id"]

    def attempt(_):
        try:
            store.add_annotation(rid, _ann())
            return "ok"
        except RecordingError as e:
            return e.code

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(attempt, range(8)))
    assert results.count("ok") == 1, results
    assert results.count("duplicate_annotation") == 7, results
    assert len(store.list_annotations(rid)) == 1


# ---------------------------------------------------------------- participant token

def test_participant_token_lifecycle_hash_only_persisted():
    store, base = _store()
    first = _save(store)
    token = first.get("participant_token")
    assert token and len(token) == 32 and all(c in "0123456789abcdef" for c in token)
    digest = hashlib.sha256(token.encode()).hexdigest()
    private = (base / "private_condition_key.csv").read_text(encoding="utf-8")
    manifest = (base / "recording_manifest.csv").read_text(encoding="utf-8")
    assert digest in private and token not in private          # hash only, never plaintext
    assert token not in manifest and digest not in manifest    # public file clean
    assert "participant_token" not in manifest and "hash" not in manifest
    # reuse links to the same participant and does not re-issue the token
    second = _save(store, token=token, condition="stressed_delivery")
    assert "participant_token" not in second
    rows = (base / "private_condition_key.csv").read_text(encoding="utf-8").strip().splitlines()
    assert sum(digest in r for r in rows) == 2
    # malformed token on save is rejected generically, nothing stored
    before = len(store.list_recordings())
    assert _code(lambda: _save(store, token="not-a-token")) == "invalid_participant_token"
    assert len(store.list_recordings()) == before


def test_bulk_delete_by_token_and_invalid_token_generic():
    store, base = _store()
    a = _save(store); token = a["participant_token"]
    b = _save(store, token=token, condition="stressed_delivery")
    other = _save(store)  # different participant
    store.add_annotation(a["recording_id"], _ann())
    store.add_annotation(b["recording_id"], _ann())
    # invalid tokens (malformed and well-formed-but-unknown) fail identically
    assert _code(lambda: store.delete_by_participant_token("junk")) == "invalid_participant_token"
    assert _code(lambda: store.delete_by_participant_token("0" * 32)) == "invalid_participant_token"
    assert len(store.list_recordings()) == 3
    # valid token deletes all linked recordings + annotations + rows
    assert store.delete_by_participant_token(token) == 2
    assert [r["recording_id"] for r in store.list_recordings()] == [other["recording_id"]]
    assert not (base / "audio" / f"{a['recording_id']}.wav").exists()
    assert not (base / "audio" / f"{b['recording_id']}.wav").exists()
    assert (base / "audio" / f"{other['recording_id']}.wav").exists()
    assert token not in str(store.list_recordings())
    # per-recording fallback still works
    assert store.delete_recording(other["recording_id"]) is True
    assert store.list_recordings() == []


def test_deletion_cannot_escape_recordings_directory():
    store, base = _store()
    rid = _save(store)["recording_id"]
    sentinel = base / "private_condition_key.csv"
    before = sentinel.read_text(encoding="utf-8")
    for bad in ("../private_condition_key", "../../etc/passwd", "rec_..%2fsecret",
                "private_condition_key.csv", "/abs/path", ""):
        assert _code(lambda bad=bad: store.delete_recording(bad)) == "not_found"
        assert _code(lambda bad=bad: store.audio_path_for(bad)) == "not_found"
    assert sentinel.read_text(encoding="utf-8") == before
    assert (base / "audio" / f"{rid}.wav").exists()


# ---------------------------------------------------------------- HTTP layer

def test_http_queue_duplicate_and_token_flow():
    from fastapi.testclient import TestClient
    import app.server as srv
    store = srv.RECORDINGS
    cleanup_ids, issued = [], []
    H = {"Content-Type": "audio/wav", "X-Intended-Condition": "calm_delivery"}
    try:
        with TestClient(srv.app) as client:
            # missing/invalid pseudonym header
            assert client.get("/api/annotation-queue").status_code == 400
            # condition ONLY in query string is no longer accepted
            r = client.post("/api/recordings?text_id=matched_fine_01&consent=true&intended_condition=calm_delivery",
                            content=_wav(), headers={"Content-Type": "audio/wav"})
            assert r.status_code == 400 and r.json()["error"] == "invalid_condition", r.text
            # save in header, participant token issued once
            r = client.post("/api/recordings?text_id=matched_fine_01&consent=true",
                            content=_wav(), headers=H)
            assert r.status_code == 200, r.text
            body = r.json(); rid = body["recording_id"]; cleanup_ids.append(rid)
            token = body["participant_token"]; issued.append(token)
            assert len(token) == 32
            assert "calm_delivery" not in str(body) and "condition" not in body
            # second linked save reuses token, token not re-issued
            r = client.post("/api/recordings?text_id=matched_fine_01&consent=true",
                            content=_wav(freq=660.0),
                            headers={**H, "X-Intended-Condition": "stressed_delivery",
                                     "X-Participant-Token": token})
            assert r.status_code == 200, r.text
            rid2 = r.json()["recording_id"]; cleanup_ids.append(rid2)
            assert "participant_token" not in r.json()
            # queue: exactly one field, excludes annotated per pseudonym
            r = client.get("/api/annotation-queue", headers={"X-Annotator-Pseudonym": "q-1"})
            assert r.status_code == 200 and r.json() == {"recording_id": rid} or \
                r.json() == {"recording_id": rid2}, r.text
            q1 = r.json()["recording_id"]
            assert set(r.json()) == {"recording_id"}
            blob = str(r.json())
            for forbidden in ("created_at", "duration", "audio_path", "condition",
                              "p_distress", "calm_delivery", "stressed_delivery"):
                assert forbidden not in blob, forbidden
            assert client.post(f"/api/recordings/{q1}/annotations", json=_ann("q-1")).status_code == 200
            r = client.get("/api/annotation-queue", headers={"X-Annotator-Pseudonym": "q-1"})
            other = rid2 if q1 == rid else rid
            assert r.json() == {"recording_id": other}
            assert client.post(f"/api/recordings/{other}/annotations", json=_ann("q-1")).status_code == 200
            r = client.get("/api/annotation-queue", headers={"X-Annotator-Pseudonym": "q-1"})
            assert r.json() == {"recording_id": None, "empty": True}
            # duplicate via HTTP -> 409 generic code, no second row
            r = client.post(f"/api/recordings/{q1}/annotations", json=_ann("q-1"))
            assert r.status_code == 409 and r.json() == {"error": "duplicate_annotation"}, r.text
            assert len(store.list_annotations(q1)) == 1
            # annotations are never listed over HTTP (route removed)
            assert client.get(f"/api/recordings/{q1}/annotations").status_code == 405
            # invalid token (unknown + malformed): identical generic 404
            r1 = client.post("/api/participant-recordings/delete", json={"token": "0" * 32})
            r2 = client.post("/api/participant-recordings/delete", json={"token": "junk"})
            assert r1.status_code == r2.status_code == 404
            assert r1.json() == r2.json() == {"error": "invalid_participant_token"}
            assert client.get(f"/api/recordings/{rid}/audio").status_code == 200  # untouched
            # valid bulk delete removes both linked recordings
            r = client.post("/api/participant-recordings/delete", json={"token": token})
            assert r.status_code == 200 and r.json() == {"deleted": True, "recordings_deleted": 2}, r.text
            for x in (rid, rid2):
                assert client.get(f"/api/recordings/{x}/audio").status_code == 404
                cleanup_ids.remove(x)
            # manifest listing endpoint stays removed
            r = client.get("/api/recordings")
            assert r.status_code in (404, 405) and "created_at" not in r.text
    finally:
        for rid in cleanup_ids:
            try:
                store.delete_recording(rid)
            except Exception:
                pass


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nALL {len(tests)} TASK 4.2 TESTS PASSED")
