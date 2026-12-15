import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
BASE = Path(__file__).resolve().parents[1]

import csv
import json

import numpy as np
from fastapi.testclient import TestClient

from app.server import app, eng
from src.audio_utils import SR, load_audio, resample_torch

SR8 = 8000


def _raises_value_error(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def _real_chunk16(state="calm"):
    """First 1-second (16 kHz) non-silent window of a test-split clip.

    Leading silence in some clips would trip the streaming RMS gate
    (0.003), so scan half-second steps for a window with RMS > 0.01.
    """
    with open(BASE / "data/metadata.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["split"] == "test" and r["state"] == state]
    assert rows, f"no test clips for state={state}"
    for r in rows:
        y = load_audio(r["path"])
        for start in range(0, max(0, len(y) - SR + 1), SR // 2):
            seg = y[start:start + SR]
            if float(np.sqrt(np.mean(seg ** 2))) > 0.01:
                return np.ascontiguousarray(seg, dtype="float32")
    raise AssertionError(f"no {state} clip with a non-silent 1s window")


def _to8(y16):
    return np.ascontiguousarray(resample_torch(y16, SR, SR8)[:SR8], dtype="float32")


def _sine8(seconds=3, freq=440.0, amp=0.5):
    t = np.arange(seconds * SR8) / SR8
    return (amp * np.sin(2 * np.pi * freq * t)).astype("float32")


def _assert_valid_prediction(r):
    assert r["speech"] is True, r
    assert -1.0 <= r["arousal"] <= 1.0 and -1.0 <= r["valence"] <= 1.0, r
    assert r["state"] in eng.classes, r
    assert 0.0 <= r["conf"] <= 1.0 and 0.0 <= r["p_distress"] <= 1.0, r
    assert "latency_ms" in r


def test_16khz_session_behaves_as_before():
    s = eng.new_session()  # default rate: backward compatible 16000
    assert s.sample_rate == SR
    r = s.feed(_real_chunk16("calm"))
    _assert_valid_prediction(r)
    assert r["t"] == 1.0 and len(s.buf) == SR
    # explicit matching rate is accepted too
    r2 = s.feed(np.zeros(SR, dtype="float32"), sample_rate=16000)
    assert r2["t"] == 2.0 and r2["speech"] is False  # silence gate unchanged
    assert eng.feed(np.zeros(SR, dtype="float32"))["t"] >= 1.0  # default API intact


def test_8khz_session_produces_valid_16khz_input():
    s = eng.new_session(sample_rate=SR8)
    assert s.sample_rate == SR8
    r = s.feed(_to8(_real_chunk16("calm")))
    _assert_valid_prediction(r)
    assert r["t"] == 1.0
    # buffer handed to the model is 16 kHz: 1 s of 8 kHz input -> 16000 samples
    assert len(s.buf) == SR and len(s._raw_buf) == SR8


def test_consecutive_8khz_chunks_duration_and_continuity():
    x = _sine8(3)
    s = eng.new_session(sample_rate=SR8)
    for k in range(3):
        r = s.feed(x[k * SR8:(k + 1) * SR8])
        assert r["t"] == float(k + 1), r
        assert len(s.buf) == (k + 1) * SR
        # continuity: session buffer equals resampling the concatenated raw
        # input as a whole - no samples lost/duplicated at chunk boundaries
        ref = resample_torch(x[:(k + 1) * SR8], SR8, SR)
        assert np.allclose(s.buf, ref, atol=1e-6), f"chunk {k}: boundary mismatch"


def test_incomplete_final_chunk_is_safe():
    s = eng.new_session(sample_rate=SR8)
    x = _sine8(1)
    r = s.feed(x[:4000])  # half-second partial chunk: no update yet, no crash
    assert r["t"] == 0.5 and r["speech"] is False and len(s.buf) == 8000
    r = s.feed(x[4000:])  # completing the second -> first speech update at t=1
    assert r["t"] == 1.0 and len(s.buf) == SR
    r = s.feed(x[:1234])  # ragged trailing chunk
    assert r["t"] == 1.15 or abs(r["t"] - 1.15425) < 0.01, r


def test_reset_clears_only_own_resampling_state():
    a = eng.new_session(sample_rate=SR8)
    b = eng.new_session(sample_rate=SR8)
    a.feed(np.zeros(SR8, dtype="float32"))
    b.feed(np.zeros(SR8, dtype="float32"))
    assert len(a._raw_buf) == SR8 and len(b._raw_buf) == SR8
    a.reset()
    assert a.t == 0.0 and len(a.buf) == 0 and len(a._raw_buf) == 0
    assert a.sample_rate == SR8  # configuration survives reset
    assert b.t == 1.0 and len(b.buf) == SR and len(b._raw_buf) == SR8  # B untouched
    # set_sample_rate also clears only this session's resampling state
    b.set_sample_rate(SR)
    assert b.sample_rate == SR and b.t == 0.0 and len(b._raw_buf) == 0


def test_mixed_sample_rate_sessions_do_not_interfere():
    a16 = eng.new_session()                    # 16 kHz client
    b8 = eng.new_session(sample_rate=SR8)      # 8 kHz telephony client
    ra = a16.feed(np.zeros(SR, dtype="float32"))
    rb = b8.feed(np.zeros(SR8, dtype="float32"))
    assert ra["t"] == rb["t"] == 1.0
    assert len(a16.buf) == SR and len(b8.buf) == SR and len(a16._raw_buf) == 0
    # real audio through the 8 kHz session works while 16 kHz session idles
    rb2 = b8.feed(_to8(_real_chunk16("distressed")))
    _assert_valid_prediction(rb2)
    assert rb2["t"] == 2.0 and a16.t == 1.0 and len(a16.buf) == SR
    a16.reset()
    assert a16.t == 0.0 and b8.t == 2.0 and len(b8._raw_buf) == 2 * SR8


def test_invalid_sample_rates_rejected_safely():
    for bad in (44100, 22050, 0, -8000, "8000", None):
        assert _raises_value_error(lambda: eng.new_session(sample_rate=bad)), bad
    s = eng.new_session(sample_rate=SR8)
    s.feed(np.zeros(SR8, dtype="float32"))
    t_before, buf_before, raw_before = s.t, s.buf.copy(), s._raw_buf.copy()
    # mismatched/invalid explicit chunk rates: rejected before any mutation
    assert _raises_value_error(lambda: s.feed(np.zeros(SR, dtype="float32"), sample_rate=SR))
    assert _raises_value_error(lambda: s.feed(np.zeros(SR8, dtype="float32"), sample_rate=12000))
    assert _raises_value_error(lambda: s.set_sample_rate(44100))
    assert s.t == t_before and s.sample_rate == SR8
    assert np.array_equal(s.buf, buf_before) and np.array_equal(s._raw_buf, raw_before)


def test_websocket_8khz_and_invalid_rate():
    chunk8 = np.ascontiguousarray(_to8(_real_chunk16("calm"))).tobytes()
    chunk8b = np.ascontiguousarray(_to8(_real_chunk16("distressed"))).tobytes()
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            # explicit 8 kHz declaration in the existing start message
            ws.send_text(json.dumps({"type": "start", "mode": "safety", "sample_rate": 8000}))
            ws.send_bytes(chunk8)
            r = ws.receive_json()
            assert "error" not in r and r["t"] == 1.0, r
            _assert_valid_prediction(r)
            ws.send_bytes(chunk8b)
            r = ws.receive_json()
            assert r["t"] == 2.0, r
            # invalid declared rate: error response, session state untouched
            ws.send_text(json.dumps({"type": "start", "mode": "safety", "sample_rate": 44100}))
            r = ws.receive_json()
            assert "error" in r and "sample_rate" in r["error"], r
            ws.send_bytes(chunk8)
            r = ws.receive_json()
            assert "error" not in r and r["t"] == 3.0, r  # clock continued, not reset
        # a second client with the old protocol (no sample_rate) still gets 16 kHz
        with client.websocket_connect("/ws") as ws2:
            ws2.send_text(json.dumps({"type": "start", "mode": "safety"}))
            ws2.send_bytes(np.ascontiguousarray(_real_chunk16("calm")).tobytes())
            r = ws2.receive_json()
            assert "error" not in r and r["t"] == 1.0, r
            _assert_valid_prediction(r)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nALL {len(tests)} 8KHZ INPUT TESTS PASSED")
