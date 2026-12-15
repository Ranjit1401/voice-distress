"""Task 3 regression tests: fail-closed paths + structured audit logging.

Deterministic: a stub engine (no model inference) drives the real
StreamingSession/CallSession paths for audio/decision failures; WebSocket
tests use the real app with silence/malformed packets only (no model call
on silence). No existing behaviour is weakened: deployed defaults remain
(smooth_w=3, latch_k=3) with unchanged thresholds.
"""
import sys
import time
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np

from src.audit_log import AuditLogger, EVENT_TYPES, audit_logger, new_session_id
from src.decision_layer import Action, CallSession, Config, config_from_results
from src.streaming import StreamingSession, SR

H = Action.HANDOFF_HUMAN
EXPECTED_FIELDS = {"timestamp", "session_id", "event_type", "mode", "action",
                   "reason", "p_distress", "confidence", "fail_safe",
                   "latch_active"}


class _Head:
    def __init__(self, value=0.0):
        self.value = value

    def predict(self, X):
        return np.array([self.value])


class _StateHead:
    def __init__(self, row):
        self.row = row

    def predict_proba(self, X):
        return np.array([self.row], dtype="float64")


CALM_ROW = [0.05, 0.80, 0.05, 0.02, 0.02, 0.06]  # top=calm, p_distress=0.04


class FakeEngine:
    """Minimal StreamingEngine stand-in: only the attributes _feed touches."""

    def __init__(self, row=None, pooled_exc=None):
        self.cfg = Config()
        self.win = SR * 3
        self._infer_lock = threading.Lock()
        self.names = {"arousal": "avg_3_9", "valence": "avg_3_9", "state": "avg_3_9"}
        self.classes = ["angry", "calm", "cooperative", "distressed", "resigned", "stressed"]
        self.d_idx = [3, 4]
        self.m_arousal = _Head(0.0)
        self.m_valence = _Head(0.0)
        self.m_state = _StateHead(CALM_ROW if row is None else row)
        self._pooled_exc = pooled_exc

    def _pooled(self, y):
        if self._pooled_exc is not None:
            raise self._pooled_exc
        return np.zeros((10, 768), dtype="float32")


def _session(engine=None):
    recs = []
    s = StreamingSession(engine or FakeEngine())
    s.audit = AuditLogger(sink=recs.append)
    return s, recs


def _loud():
    t = np.arange(SR) / SR
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype("float32")


def _raises_value_error(fn):
    try:
        fn()
    except ValueError as e:
        return str(e)
    return None


def _wait_for(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.05)
    return pred()


# ---------------------------------------------------------------- startup

def test_invalid_startup_rejected_without_substitution():
    import app.server as srv
    s, _ = _session()
    srv._start(s, "safety", 16000)
    assert s.mode_name == "safety" and s.sample_rate == 16000
    cfg_before, mode_before = s.cfg, s.mode_name
    for bad_mode in (None, "", "balanced", "BALANCED", "SAFETY", "unknown-mode", 123, True):  # Balanced removed
        err = _raises_value_error(lambda: srv._start(s, bad_mode, 16000))
        assert err == "invalid_mode", (bad_mode, err)
        assert s.mode_name == mode_before and s.cfg is cfg_before  # no substitution/mutation
    for bad_rate in (44100, 22050, 0, -8000, "8000", None, 8000.5,
                     float("inf"), float("nan"), True):
        err = _raises_value_error(lambda: srv._start(s, "safety", bad_rate))
        assert err is not None and "sample_rate" in err, (bad_rate, err)
        assert s.mode_name == mode_before and s.cfg is cfg_before
        assert s.sample_rate == 16000 and s.t == 0.0
    # supported modes/rates still accepted
    srv._start(s, "safety", 8000)
    assert s.mode_name == "safety" and s.sample_rate == 8000
    srv._start(s, "safety", 16000)
    assert s.mode_name == "safety" and s.sample_rate == 16000


def test_missing_and_malformed_startup_over_websocket():
    from fastapi.testclient import TestClient
    from app.server import app as ws_app
    recs, orig = [], audit_logger.sink
    audit_logger.sink = recs.append
    try:
        with TestClient(ws_app) as client:
            with client.websocket_connect("/ws") as ws:
                # audio before any valid start: rejected, never classified
                ws.send_bytes(np.zeros(SR, dtype="<f4").tobytes())
                r = ws.receive_json()
                assert r["error"] == "session_not_started" and r["t"] == 0.0, r
                # malformed JSON
                ws.send_text("{not json")
                assert ws.receive_json()["error"] == "invalid_start_message"
                # missing mode must not silently default/substitute
                ws.send_text(json.dumps({"type": "start"}))
                assert ws.receive_json()["error"] == "invalid_mode"
                # unknown message type
                ws.send_text(json.dumps({"nope": 1}))
                assert ws.receive_json()["error"] == "invalid_message"
                # a later valid start still works (handler survived)
                ws.send_text(json.dumps({"type": "start", "mode": "safety",
                                         "sample_rate": 16000}))
                ws.send_bytes(np.zeros(SR, dtype="<f4").tobytes())
                r = ws.receive_json()
                assert "error" not in r and r["t"] == 1.0 and r["state"] == "(silence)", r
    finally:
        audit_logger.sink = orig
    types = [e["event_type"] for e in recs]
    assert "session_started" in types
    first_started = types.index("session_started")
    assert "processing_error" in types[:first_started]  # failures audited, no start faked


# ---------------------------------------------------------------- audio

def test_empty_audio_packet_rejected_without_prediction_or_latch():
    s, recs = _session()
    s.mode_name = "safety"
    r = s.feed(np.zeros(0, dtype="float32"))
    assert r.get("invalid_audio") is True and r["speech"] is False, r
    assert r["t"] == 0.0 and s.t == 0.0 and len(s.buf) == 0
    assert r["protected"] is False and not s.session.protected  # no evidence either way
    ev = [e for e in recs if e["event_type"] == "invalid_audio"]
    assert len(ev) == 1 and ev[0]["reason"] == "empty_audio_packet"
    assert ev[0]["fail_safe"] is False and ev[0]["latch_active"] is False


def test_nan_and_inf_audio_fail_closed_and_latch_permanent():
    for bad_value in (float("nan"), float("inf"), float("-inf")):
        s, recs = _session()
        s.mode_name = "safety"
        x = _loud()
        x[100] = bad_value
        r = s.feed(x)
        assert r.get("invalid_audio") is True and r["speech"] is False, r
        assert r["action"] == "handoff_to_human" and r["protected"] is True, r
        assert r.get("fail_safe") is True and s.session.protected
        assert len(s.buf) == 0  # poisoned audio never entered the buffer
        # permanent: later valid calm predictions cannot reverse it
        assert s.session.step(0.0, "calm", 0.99, -0.5, 0.3).action is H
        assert s.feed(_loud())["protected"] is True
        reasons = [(e["event_type"], e["reason"]) for e in recs]
        assert ("invalid_audio", "non_finite_audio") in reasons
        assert ("fail_safe_triggered", "invalid audio -> human (fail-safe)") in reasons
        assert any(t == "handoff_triggered" for t, _ in reasons)


def test_malformed_audio_packet_fails_closed():
    for bad in (np.zeros((2, 100), dtype="float32"), ["not-a-number"], object()):
        s, recs = _session()
        r = s.feed(bad)
        assert r.get("invalid_audio") is True and r["protected"] is True, r
        assert r["action"] == "handoff_to_human" and s.session.protected
        assert any(e["reason"] == "malformed_audio_packet" for e in recs)


def test_silence_is_distinguished_from_invalid_audio():
    s, recs = _session()
    r = s.feed(np.zeros(SR, dtype="float32"))  # ordinary finite silence
    assert r["state"] == "(silence)" and r["speech"] is False, r
    assert "invalid_audio" not in r and r["protected"] is False
    assert s.t == 1.0  # silence still advances the monitored clock
    assert not any(e["event_type"] == "invalid_audio" for e in recs)
    assert not s.session.protected  # silence alone never classifies as distress


def test_websocket_malformed_packet_explicit_response_no_clock_advance():
    from fastapi.testclient import TestClient
    from app.server import app as ws_app
    chunk = np.zeros(SR, dtype="<f4").tobytes()
    with TestClient(ws_app) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"type": "start", "mode": "safety"}))
            ws.send_bytes(chunk)
            assert ws.receive_json()["t"] == 1.0
            ws.send_bytes(b"abc")  # 3 bytes: not float32-aligned
            r = ws.receive_json()
            assert r.get("invalid_audio") is True and r["t"] == 1.0, r
            assert r["protected"] is False and r["speech"] is False
            ws.send_bytes(chunk)
            assert ws.receive_json()["t"] == 2.0  # stream continues cleanly


# ---------------------------------------------------------------- model failures

def test_internal_processing_exception_latches_without_leaking():
    s, recs = _session(FakeEngine(pooled_exc=RuntimeError("secret-token-123")))
    s.mode_name = "safety"
    r = s.feed(_loud())
    assert r["action"] == "handoff_to_human" and r["protected"] is True, r
    assert r.get("fail_safe") is True and "error" not in r, r
    blob = json.dumps({"result": r, "audit": recs})
    assert "secret-token-123" not in blob and "RuntimeError" not in blob
    assert s.session.step(0.0, "calm", 0.99, -0.5, 0.3).action is H  # permanent
    types = [e["event_type"] for e in recs]
    assert "processing_error" in types and "fail_safe_triggered" in types
    assert "handoff_triggered" in types


def test_invalid_model_output_latches_fail_safe():
    for row in ([float("nan")] * 6, [0.0, 1.5, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.9, 0.0, float("inf"), 0.0, 0.0]):
        s, recs = _session(FakeEngine(row=row))
        r = s.feed(_loud())
        assert r["speech"] is True and r["action"] == "handoff_to_human", r
        assert r["protected"] is True and r.get("fail_safe") is True, r
        assert any(e["event_type"] == "fail_safe_triggered"
                   and "invalid model output" in e["reason"] for e in recs), recs
        assert s.session.step(0.0, "calm", 0.99, -0.5, 0.3).action is H


def test_latch_after_fail_safe_cannot_be_reversed_by_smoothing():
    s, _ = _session()  # calm stub model
    x = _loud(); x[0] = float("nan")
    assert s.feed(x)["action"] == "handoff_to_human"
    for _ in range(5):  # sustained valid calm speech predictions
        r = s.feed(_loud())
        assert r["protected"] is True and r["action"] == "handoff_to_human", r


# ---------------------------------------------------------------- audit log

def test_audit_transitions_only_not_every_tick():
    s, recs = _session()
    s.mode_name = "safety"
    # A steady synthetic tone is (correctly) rated a poor line by the Task 4
    # quality gate; this test is about audit transitions, so the gate is off
    # here. The gate itself is covered in tests/test_audio_quality.py.
    s.quality_gate = False
    s.emit_audit("session_started", reason="validated_start")
    for _ in range(4):
        r = s.feed(_loud())
        assert r["action"] == "continue" and r["speech"] is True, r
    gen = [e for e in recs if e["event_type"] == "decision_generated"]
    assert len(gen) == 1, recs  # unchanged decisions are not re-logged
    assert gen[0]["action"] == "continue" and gen[0]["latch_active"] is False


def test_audit_event_structure_and_sanitisation():
    s, recs = _session()
    s.mode_name = "safety"
    s.emit_audit("session_started", reason="validated_start")
    x = _loud(); x[5] = float("inf")
    s.feed(x)
    assert recs, "expected audit records"
    for e in recs:
        assert set(e) == EXPECTED_FIELDS, e
        assert e["event_type"] in EVENT_TYPES
        assert e["session_id"] == s.audit_id and e["session_id"].startswith("sess-")
        assert e["timestamp"].endswith("+00:00")
        from datetime import datetime
        assert datetime.fromisoformat(e["timestamp"]).utcoffset() is not None
        for k in ("p_distress", "confidence"):
            assert e[k] is None or (0.0 <= e[k] <= 1.0)
    # direct sanitiser checks: unknown event/mode/probs are coerced safely
    log = AuditLogger(sink=lambda r: recs.append(r))
    e = log.emit(session_id="sess-x", event_type="bogus_event", mode="root-user",
                 action=None, reason="x" * 500, p_distress=float("nan"),
                 confidence=1.7, fail_safe=True, latch_active=True)
    assert e["event_type"] == "processing_error" and e["mode"] is None
    assert e["p_distress"] is None and e["confidence"] is None and len(e["reason"]) == 120


def test_audit_records_contain_no_personal_or_audio_data():
    s, recs = _session(FakeEngine(pooled_exc=RuntimeError("tok=+91-9007199254")))
    s.mode_name = "safety"
    chunk = _loud()
    s.feed(chunk)
    blob = json.dumps(recs)
    for forbidden in ("9007199254", "+91", "tok=", "RuntimeError",
                      str(chunk[:8]), "transcript", "phone", "90071"):
        assert forbidden not in blob, forbidden
    for e in recs:  # allowlist only: no audio/identity keys can exist
        assert set(e) <= EXPECTED_FIELDS
        assert not any(k in e for k in ("audio", "bytes", "transcript", "ip",
                                        "name", "phone", "email"))


def test_audit_logging_failure_cannot_disable_fail_safe():
    def boom(record):
        raise RuntimeError("sink down")
    s = StreamingSession(FakeEngine())
    s.audit = AuditLogger(sink=boom)
    s.mode_name = "safety"
    x = _loud(); x[0] = float("nan")
    r = s.feed(x)
    assert r["action"] == "handoff_to_human" and r["protected"] is True, r
    assert s.audit.dropped >= 1
    assert s.session.step(0.0, "calm", 0.99, -0.5, 0.3).action is H


def test_independent_session_ids():
    a, ra = _session(); b, rb = _session()
    assert a.audit_id != b.audit_id
    a.emit_audit("session_started"); b.emit_audit("session_started")
    assert ra[0]["session_id"] == a.audit_id != rb[0]["session_id"]
    ids = {new_session_id() for _ in range(50)}
    assert len(ids) == 50  # random, non-identifying


# ---------------------------------------------------------------- cleanup / disconnect

def test_session_cleanup_after_close_and_isolation():
    a, _ = _session(); b, _ = _session()
    a.feed(_loud()); b.feed(_loud())
    assert len(a.buf) == SR and len(b.buf) == SR
    a.close()
    assert len(a.buf) == 0 and len(a._raw_buf) == 0 and a.t == 0.0 and a.session is None
    assert len(b.buf) == SR and b.t == 1.0 and b.session is not None  # B untouched


def test_cleanup_after_processing_exception():
    s, _ = _session(FakeEngine(pooled_exc=RuntimeError("boom")))
    s.feed(_loud())
    assert s.session.protected  # latched before cleanup decision made
    s.close()
    assert len(s.buf) == 0 and s.session is None and s.t == 0.0


def test_websocket_unexpected_disconnect_records_stream_interrupted():
    from fastapi.testclient import TestClient
    from app.server import app as ws_app
    recs, orig = [], audit_logger.sink
    audit_logger.sink = recs.append
    try:
        with TestClient(ws_app) as client:
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"type": "start", "mode": "safety"}))
                ws.send_bytes(np.zeros(SR, dtype="<f4").tobytes())
                assert ws.receive_json()["t"] == 1.0
            # abrupt close (no stop message): interrupted, no fake delivery claim
            ok = _wait_for(lambda: any(e["event_type"] == "stream_interrupted" for e in recs))
            assert ok, recs
        started = [e for e in recs if e["event_type"] == "session_started"]
        interrupted = [e for e in recs if e["event_type"] == "stream_interrupted"]
        assert started and interrupted
        assert interrupted[0]["session_id"] == started[0]["session_id"]
        assert interrupted[0]["mode"] == "safety"
        assert "delivered" not in json.dumps(interrupted).lower()
    finally:
        audit_logger.sink = orig


def test_websocket_clean_stop_records_session_ended_not_interrupted():
    from fastapi.testclient import TestClient
    from app.server import app as ws_app
    recs, orig = [], audit_logger.sink
    audit_logger.sink = recs.append
    try:
        with TestClient(ws_app) as client:
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"type": "start", "mode": "safety",
                                         "sample_rate": 16000}))
                ws.send_bytes(np.zeros(SR, dtype="<f4").tobytes())
                assert ws.receive_json()["t"] == 1.0
                ws.send_text(json.dumps({"type": "stop"}))
                # after stop the session is no longer started: audio rejected
                ws.send_bytes(np.zeros(SR, dtype="<f4").tobytes())
                assert ws.receive_json()["error"] == "session_not_started"
            ok = _wait_for(lambda: any(e["event_type"] == "session_ended"
                                       and e["reason"] == "client_stop" for e in recs))
            assert ok, recs
        assert not any(e["event_type"] == "stream_interrupted"
                       and e["mode"] == "safety" for e in recs)
    finally:
        audit_logger.sink = orig


def test_websocket_independent_session_ids():
    from fastapi.testclient import TestClient
    from app.server import app as ws_app
    recs, orig = [], audit_logger.sink
    audit_logger.sink = recs.append
    try:
        with TestClient(ws_app) as client:
            with client.websocket_connect("/ws") as a:
                a.send_text(json.dumps({"type": "start", "mode": "safety"}))
                with client.websocket_connect("/ws") as b:
                    b.send_text(json.dumps({"type": "start", "mode": "safety"}))
                    a.send_bytes(np.zeros(SR, dtype="<f4").tobytes())
                    assert a.receive_json()["t"] == 1.0
                    b.send_bytes(np.zeros(SR, dtype="<f4").tobytes())
                    assert b.receive_json()["t"] == 1.0  # own clock, untouched by A
            ok = _wait_for(lambda: len([e for e in recs
                                        if e["event_type"] == "session_started"]) == 2)
            assert ok, recs
        ids = [e["session_id"] for e in recs if e["event_type"] == "session_started"]
        assert len(ids) == 2 and ids[0] != ids[1]
    finally:
        audit_logger.sink = orig


def test_deployed_defaults_and_thresholds_unchanged():
    c = Config()
    assert c.smooth_w == 3 and c.latch_k == 3
    prod = config_from_results(str(Path(__file__).resolve().parents[1]
                                   / "results" / "wavlm_results.json"))
    assert prod.smooth_w == 3 and prod.latch_k == 3
    assert prod.thr_high == 0.5908 and prod.thr_low == 0.2954
    assert prod.thr_extreme == 0.85 and prod.conf_min == 0.35 and prod.unsure_k == 3


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nALL {len(tests)} FAIL-CLOSED/AUDIT TESTS PASSED")
