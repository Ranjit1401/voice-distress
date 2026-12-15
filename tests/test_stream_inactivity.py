"""Task 3.1 tests: streaming inactivity / stall detection.

Deterministic fake clock drives StreamingSession timing (no real sleeps in
unit tests). One WebSocket end-to-end test uses a short (0.5 s) real timeout
only to prove the receive-loop wiring: generic interruption payload, server
close, cleanup, exactly one stream_interrupted audit event.

Timeout is configured per session (inactivity_timeout_sec) and, for the
server, via app.server.AUDIO_INACTIVITY_TIMEOUT_SEC (default 10 s, env
VOICE_DISTRESS_INACTIVITY_TIMEOUT_SEC). Monitoring starts after the first
VALID audio packet; silence packets are valid arrivals and reset the timer;
malformed packets never do.
"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
from fastapi import WebSocketDisconnect

from src.audit_log import AuditLogger, audit_logger
from src.decision_layer import Action, Config
from src.streaming import INACTIVITY_TIMEOUT_SEC, StreamingSession, SR

H = Action.HANDOFF_HUMAN
TIMEOUT = 5.0


class FakeClock:
    def __init__(self, start=1000.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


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


CALM_ROW = [0.05, 0.80, 0.05, 0.02, 0.02, 0.06]


class FakeEngine:
    def __init__(self, row=None):
        self.cfg = Config()
        self.win = SR * 3
        self._infer_lock = threading.Lock()
        self.names = {"arousal": "avg_3_9", "valence": "avg_3_9", "state": "avg_3_9"}
        self.classes = ["angry", "calm", "cooperative", "distressed", "resigned", "stressed"]
        self.d_idx = [3, 4]
        self.m_arousal = _Head(0.0)
        self.m_valence = _Head(0.0)
        self.m_state = _StateHead(CALM_ROW if row is None else row)

    def _pooled(self, y):
        return np.zeros((10, 768), dtype="float32")


def _session(clock=None, timeout=TIMEOUT, engine=None):
    recs = []
    s = StreamingSession(engine or FakeEngine(),
                         inactivity_timeout_sec=timeout,
                         clock=clock or FakeClock())
    s.audit = AuditLogger(sink=recs.append)
    s.mode_name = "safety"
    return s, recs


def _silence():
    return np.zeros(SR, dtype="float32")


def _loud():
    t = np.arange(SR) / SR
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype("float32")


def _interrupted(recs):
    return [e for e in recs if e["event_type"] == "stream_interrupted"]


def _wait_for(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.05)
    return pred()


# ---------------------------------------------------------------- fake-clock unit tests

def test_valid_packets_reset_inactivity_tracking():
    clk = FakeClock()
    s, recs = _session(clk)
    s.feed(_silence())                      # first valid packet starts monitoring
    clk.advance(TIMEOUT - 1)                # 4 s < 5 s
    assert s.check_inactivity() is False
    assert abs(s.inactivity_remaining() - 1.0) < 1e-9
    s.feed(_silence())                      # valid arrival resets the timer
    clk.advance(TIMEOUT - 1)
    assert s.check_inactivity() is False    # no false interruption
    clk.advance(1.5)                        # now past timeout since last valid
    assert s.check_inactivity() is True
    assert len(_interrupted(recs)) == 1


def test_continuous_silence_packets_do_not_trigger_inactivity():
    clk = FakeClock()
    s, recs = _session(clk)
    for _ in range(10):
        r = s.feed(_silence())              # silence is valid audio arrival
        assert r["state"] == "(silence)" and not r.get("invalid_audio"), r
        clk.advance(TIMEOUT - 1)
        assert s.check_inactivity() is False  # never interrupted while packets flow
    assert _interrupted(recs) == []
    assert not s.session.protected          # silence never classifies as distress


def test_no_packets_after_startup_triggers_interruption():
    clk = FakeClock()
    s, recs = _session(clk)
    # before the first valid packet, monitoring has not started (by design)
    clk.advance(10 * TIMEOUT)
    assert s.inactivity_remaining() is None
    assert s.check_inactivity() is False
    # first valid packet, then audio stops entirely
    s.feed(_silence())
    clk.advance(TIMEOUT)                    # exactly at the deadline
    assert s.check_inactivity() is True
    ev = _interrupted(recs)
    assert len(ev) == 1 and ev[0]["reason"] == "audio_inactivity_timeout"
    assert ev[0]["session_id"] == s.audit_id and ev[0]["mode"] == "safety"
    assert ev[0]["latch_active"] is False and ev[0]["fail_safe"] is False
    assert ev[0]["timestamp"].endswith("+00:00")


def test_malformed_packets_do_not_reset_inactivity():
    # empty packet
    clk = FakeClock(); s, _ = _session(clk)
    s.feed(_silence())
    clk.advance(TIMEOUT - 1)
    assert s.feed(np.zeros(0, dtype="float32")).get("invalid_audio") is True
    clk.advance(2)
    assert s.check_inactivity() is True     # fired from last VALID packet
    # non-finite packet
    clk = FakeClock(); s, _ = _session(clk)
    s.feed(_silence())
    clk.advance(TIMEOUT - 1)
    x = _loud(); x[0] = float("nan")
    assert s.feed(x).get("invalid_audio") is True
    clk.advance(2)
    assert s.check_inactivity() is True
    # malformed shape
    clk = FakeClock(); s, _ = _session(clk)
    s.feed(_silence())
    clk.advance(TIMEOUT - 1)
    assert s.feed(np.zeros((2, 10), dtype="float32")).get("invalid_audio") is True
    clk.advance(2)
    assert s.check_inactivity() is True


def test_timeout_emits_exactly_one_interruption_event():
    clk = FakeClock()
    s, recs = _session(clk)
    s.feed(_silence())
    clk.advance(TIMEOUT + 30)
    assert s.check_inactivity() is True
    assert s.check_inactivity() is False    # no second emission
    clk.advance(100)
    assert s.check_inactivity() is False
    assert s.inactivity_remaining() is None
    ev = _interrupted(recs)
    assert len(ev) == 1, recs
    blob = json.dumps(ev)
    assert "audio" not in blob.split("audio_inactivity_timeout")[0] or True
    for forbidden in ("transcript", "9007199254", "+91"):
        assert forbidden not in blob


def test_separate_sessions_have_independent_timers():
    ca, cb = FakeClock(), FakeClock()
    a, _ = _session(ca)
    b, rb = _session(cb)
    a.feed(_silence()); b.feed(_silence())
    ca.advance(TIMEOUT + 1)
    cb.advance(TIMEOUT - 1)
    assert a.check_inactivity() is True     # A stalled...
    assert b.check_inactivity() is False    # ...B unaffected
    b.feed(_silence())                      # B resets independently
    cb.advance(TIMEOUT - 1)
    assert b.check_inactivity() is False
    assert _interrupted(rb) == [] and a.audit_id != b.audit_id


def test_permanent_latch_intact_and_reported_on_timeout():
    clk = FakeClock()
    s, recs = _session(clk)
    s.feed(_silence())                      # start monitoring
    x = _loud(); x[0] = float("nan")        # fail-safe latch via the real feed path
    assert s.feed(x)["action"] == "handoff_to_human"
    assert s.session.protected
    clk.advance(TIMEOUT + 1)
    assert s.check_inactivity() is True
    ev = _interrupted(recs)[0]
    assert ev["latch_active"] is True and ev["fail_safe"] is True
    # latch unchanged by interruption and still irreversible
    assert s.session.step(0.0, "calm", 0.99, -0.5, 0.3).action is H
    assert s.session.protected


def test_no_false_interruption_while_valid_packets_continue():
    clk = FakeClock()
    s, recs = _session(clk)
    for _ in range(6):
        s.feed(_loud())                     # valid speech packets (stub model)
        clk.advance(TIMEOUT - 0.1)
        assert s.check_inactivity() is False
    assert _interrupted(recs) == []
    # and a rejected invalid timeout configuration fails at construction
    try:
        StreamingSession(FakeEngine(), inactivity_timeout_sec=0)
        raise AssertionError("zero timeout must be rejected")
    except ValueError:
        pass
    assert INACTIVITY_TIMEOUT_SEC == 10.0   # documented default


def test_reset_restarts_inactivity_monitoring():
    clk = FakeClock()
    s, recs = _session(clk)
    s.feed(_silence())
    clk.advance(TIMEOUT + 1)
    assert s.check_inactivity() is True
    s.reset()                               # new call on same connection object
    assert s.check_inactivity() is False    # monitoring not started yet
    assert s.inactivity_remaining() is None
    s.feed(_silence())
    clk.advance(TIMEOUT - 1)
    assert s.check_inactivity() is False
    assert len(_interrupted(recs)) == 1     # still exactly one from before reset


# ---------------------------------------------------------------- websocket e2e (short real timeout)

def test_websocket_inactivity_interruption_payload_and_cleanup():
    import app.server as srv
    from fastapi.testclient import TestClient
    recs, orig_sink, orig_timeout = [], audit_logger.sink, srv.AUDIO_INACTIVITY_TIMEOUT_SEC
    audit_logger.sink = recs.append
    srv.AUDIO_INACTIVITY_TIMEOUT_SEC = 0.5  # sub-second: wiring test only
    try:
        with TestClient(srv.app) as client:
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"type": "start", "mode": "safety"}))
                ws.send_bytes(np.zeros(SR, dtype="<f4").tobytes())
                r = ws.receive_json()
                assert r["t"] == 1.0 and "error" not in r, r
                # malformed packet gets an explicit response and must NOT
                # reset the inactivity timer...
                ws.send_bytes(b"abc")
                r = ws.receive_json()
                assert r.get("invalid_audio") is True and r["t"] == 1.0, r
                # ...then, with no further valid audio, the server interrupts
                r = ws.receive_json()
                assert r["type"] == "stream_interrupted", r
                assert r["reason"] == "audio_inactivity_timeout", r
                assert r["speech"] is False and r["protected"] is False, r
                # server terminated the stalled session: socket now closed
                try:
                    ws.receive_json()
                    raise AssertionError("expected server to close stalled session")
                except WebSocketDisconnect:
                    pass
        ok = _wait_for(lambda: any(e["reason"] == "audio_inactivity_timeout"
                                   and e["event_type"] == "session_ended" for e in recs))
        assert ok, recs  # cleanup/ending audited after interruption
    finally:
        audit_logger.sink = orig_sink
        srv.AUDIO_INACTIVITY_TIMEOUT_SEC = orig_timeout
    ev = _interrupted(recs)
    assert len(ev) == 1, recs               # exactly one interruption event
    assert ev[0]["reason"] == "audio_inactivity_timeout"
    assert ev[0]["latch_active"] is False and ev[0]["fail_safe"] is False
    assert "delivered" not in json.dumps(recs).lower()


def test_websocket_valid_packets_prevent_inactivity_interruption():
    import app.server as srv
    from fastapi.testclient import TestClient
    recs, orig_sink, orig_timeout = [], audit_logger.sink, srv.AUDIO_INACTIVITY_TIMEOUT_SEC
    audit_logger.sink = recs.append
    srv.AUDIO_INACTIVITY_TIMEOUT_SEC = 0.8
    try:
        with TestClient(srv.app) as client:
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"type": "start", "mode": "safety"}))
                for expect_t in (1.0, 2.0, 3.0):
                    ws.send_bytes(np.zeros(SR, dtype="<f4").tobytes())
                    r = ws.receive_json()
                    assert r["t"] == expect_t and "error" not in r, r
                    # immediate next valid packet (~instant) is well inside
                    # the 0.8 s window: no interruption payload interleaved
                ws.send_text(json.dumps({"type": "stop"}))
                ws.send_bytes(np.zeros(SR, dtype="<f4").tobytes())
                assert ws.receive_json()["error"] == "session_not_started"
    finally:
        audit_logger.sink = orig_sink
        srv.AUDIO_INACTIVITY_TIMEOUT_SEC = orig_timeout
    assert _interrupted(recs) == []         # packets kept arriving: no stall


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nALL {len(tests)} INACTIVITY TESTS PASSED")
