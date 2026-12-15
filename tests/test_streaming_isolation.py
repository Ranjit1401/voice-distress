import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
BASE = Path(__file__).resolve().parents[1]

import csv
import json

import numpy as np
from fastapi.testclient import TestClient

from app.server import app, eng
from src.audio_utils import SR, load_audio

START = json.dumps({"type": "start", "mode": "safety"})


def _chunks_for(state, n=4):
    with open(BASE / "data/metadata.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["split"] == "test" and r["state"] == state]
    assert rows, f"no test clips for state={state}"
    for r in rows:
        y = load_audio(r["path"])
        if len(y) >= n * SR:
            return [np.ascontiguousarray(y[i * SR:(i + 1) * SR].astype("<f4")).tobytes()
                    for i in range(n)]
    raise AssertionError(f"no {state} clip with {n}s of audio")


def _send(ws, payload):
    ws.send_bytes(payload)
    r = ws.receive_json()
    assert "error" not in r, r
    assert "t" in r and "latency_ms" in r, r
    return r


def test_streaming_sessions_are_isolated():
    a = eng.new_session()
    b = eng.new_session()
    # buffers, clocks, decision sessions and locks are distinct objects
    assert a is not b and a.buf is not b.buf
    assert a.session is not b.session and a._lock is not b._lock

    ra = a.feed(np.zeros(SR, dtype="float32"))  # silence: clock/buffer only, no model call
    assert ra["t"] == 1.0 and b.t == 0.0 and len(b.buf) == 0

    rb = b.feed(np.zeros(SR, dtype="float32"))
    assert rb["t"] == 1.0 and len(a.buf) == SR and len(b.buf) == SR

    a.reset()  # resetting A must not touch B
    assert a.t == 0.0 and len(a.buf) == 0
    assert b.t == 1.0 and len(b.buf) == SR

    # call history isolation: the latch on A does not protect B,
    # and A stays latched even on a later valid calm prediction.
    # (Deployed smooth_w=3: three sustained 0.99 ticks latch via smoothed extreme.)
    d = None
    for _ in range(3):
        d = a.session.step(0.99, "distressed", 0.9)
    assert d.action.value == "handoff_to_human" and a.session.protected
    assert not b.session.protected
    d2 = a.session.step(0.0, "calm", 0.9, 0.0, 0.2)
    assert d2.action.value == "handoff_to_human"
    rb2 = b.feed(np.zeros(SR, dtype="float32"))
    assert rb2["t"] == 2.0 and rb2["protected"] is False

    # backward-compatible default-session API still works, separate from a/b
    eng.reset()
    assert eng.t == 0.0 and a.t == 0.0 and b.t == 2.0
    r0 = eng.feed(np.zeros(SR, dtype="float32"))
    assert r0["t"] == 1.0 and b.t == 2.0


def test_two_websocket_clients_are_isolated():
    calm = _chunks_for("calm")
    dis = _chunks_for("distressed")
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as b:
            b.send_text(START)
            assert _send(b, dis[0])["t"] == 1.0
            assert _send(b, dis[1])["t"] == 2.0
            with client.websocket_connect("/ws") as a:
                a.send_text(START)
                # A has its own clock/buffer even though B is already at t=2
                assert _send(a, calm[0])["t"] == 1.0
                assert _send(a, calm[1])["t"] == 2.0
                # resetting A only resets A
                a.send_text(START)
                assert _send(a, calm[0])["t"] == 1.0
                # B continues from its own history: 2 -> 3
                assert _send(b, dis[2])["t"] == 3.0
            # A disconnected; B's session must keep working untouched: 3 -> 4
            assert _send(b, dis[3])["t"] == 4.0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nALL {len(tests)} SESSION ISOLATION TESTS PASSED")
