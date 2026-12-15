"""Finals Task 4: audio quality gate (src/audio_quality.py + src/streaming.py).

Uses a stub engine (no WavLM load), so these tests are fast and touch no
files. Speech-like test audio = tone bursts separated by near-silent gaps
(wide frame-energy spread, like real speech with pauses).
"""
import os
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import audio_quality as AQ  # noqa: E402
from src.audit_log import AuditLogger  # noqa: E402
from src.decision_layer import Action, Config  # noqa: E402
from src.streaming import QUALITY_GATE_ENV, StreamingSession  # noqa: E402

SR = 16000
H = Action.HANDOFF_HUMAN
OLD_SPEECH_KEYS = {"t", "speech", "arousal", "valence", "state", "conf", "p_distress",
                   "action", "reason", "protected", "fail_safe", "latency_ms"}


class _Head:
    def predict(self, X):
        return np.zeros(len(X))


class _CalmState:
    def predict_proba(self, X):
        # classes: angry, calm, cooperative, distressed, resigned, stressed
        return np.array([[0.01, 0.95, 0.01, 0.01, 0.01, 0.01]] * len(X))


class StubEngine:
    def __init__(self):
        self.cfg = Config()
        self.win = SR * 3
        self._infer_lock = threading.Lock()
        self.names = {"arousal": "avg_3_9", "valence": "avg_3_9", "state": "avg_3_9"}
        self.classes = ["angry", "calm", "cooperative", "distressed", "resigned", "stressed"]
        self.d_idx = [3, 4]
        self.m_arousal = self.m_valence = _Head()
        self.m_state = _CalmState()

    def _pooled(self, y):
        return np.zeros((10, 768), dtype="float32")


def speech_like(sec=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(sec * SR)
    y = rng.standard_normal(n).astype("float32") * 1e-4  # near-silent floor
    t = np.arange(n) / SR
    on, off = int(0.15 * SR), int(0.10 * SR)
    i = 0
    while i < n:
        amp = rng.uniform(0.15, 0.4)
        seg = slice(i, min(n, i + on))
        y[seg] += amp * np.sin(2 * np.pi * rng.uniform(150, 300) * t[seg])
        i += on + off
    return y.astype("float32")


def white_noise(sec=1.0, std=0.1, seed=1):
    return (np.random.default_rng(seed).standard_normal(int(sec * SR)) * std).astype("float32")


def noisy(y, snr_db=0.0, seed=2):
    p = float(np.mean(y.astype("float64") ** 2))
    n = np.random.default_rng(seed).standard_normal(len(y)) * np.sqrt(p / 10 ** (snr_db / 10))
    return (y + n).astype("float32")


def session(gate=True):
    recs = []
    s = StreamingSession(StubEngine())
    s.audit = AuditLogger(sink=recs.append)
    s.mode_name = "safety"
    s.quality_gate = gate
    return s, recs


# ------------------------------------------------------------ assess()

def test_clean_speech_like_is_ok():
    q = AQ.assess(speech_like(3.0))
    assert q.ok and q.snr_db >= AQ.SNR_MIN_DB and q.clip_ratio == 0.0, q


def test_heavy_noise_is_not_ok():
    for y in (noisy(speech_like(3.0), 0.0), white_noise(3.0)):
        q = AQ.assess(y)
        assert not q.ok and q.snr_db < AQ.SNR_MIN_DB, q


def test_clipped_audio_is_not_ok():
    y = np.clip(speech_like(3.0) * 20.0, -1.0, 1.0)
    q = AQ.assess(y)
    assert not q.ok and q.clip_ratio > AQ.CLIP_MAX_RATIO, q


def test_thresholds_are_the_val_chosen_values():
    assert (AQ.SNR_MIN_DB, AQ.CLIP_MAX_RATIO, AQ.CLIP_LEVEL, AQ.QUALITY_BAD_K) == (12.0, 0.018, 0.99, 3)


# ------------------------------------------------------------ streaming gate

def test_three_bad_updates_latch_handoff_permanently():
    s, recs = session(gate=True)
    r1, r2 = s.feed(white_noise()), s.feed(white_noise(seed=3))
    for r in (r1, r2):  # first two poor updates: model still runs, no latch
        assert r["speech"] is True and r["protected"] is False and r["quality"]["ok"] is False, r
    r3 = s.feed(white_noise(seed=4))
    assert r3["action"] == "handoff_to_human" and r3["reason"] == "audio_quality_low", r3
    assert r3["protected"] is True and r3["fail_safe"] is True and r3["quality_gate_triggered"] is True
    # cannot be undone: clean audio afterwards and a direct calm step stay handoff
    for i in range(4):
        r = s.feed(speech_like(seed=10 + i))
        assert r["action"] == "handoff_to_human" and r["protected"] is True, r
    assert s.session.step(0.0, "calm", 0.99, 0.0, 0.0).action is H
    reasons = [(e["event_type"], e["reason"]) for e in recs]
    assert ("fail_safe_triggered", "audio_quality_low") in reasons, reasons
    assert ("handoff_triggered", "audio_quality_low") in reasons, reasons
    assert all(e["mode"] == "safety" for e in recs)


def test_good_update_resets_streak_and_silence_does_not_count():
    # The gate assesses the 3 s model window, so the streak is checked
    # directly (a window that still holds clean/silent audio can rate ok).
    s, _ = session(gate=True)
    s.feed(white_noise(seed=1)); s.feed(white_noise(seed=2))
    assert s._bad_quality_streak == 2 and not s.session.protected
    r = s.feed(np.zeros(SR, dtype="float32"))      # silence update: no count, no reset
    assert r["state"] == "(silence)" and s._bad_quality_streak == 2 and not s.session.protected
    s.feed(speech_like(3.0)[-SR:])                  # good update resets
    assert s._bad_quality_streak == 0 and not s.session.protected
    # a sustained bad line afterwards still latches once 3 consecutive updates are poor
    for i in range(6):
        r = s.feed(white_noise(seed=40 + i))
        if r["protected"]:
            break
    assert r["reason"] == "audio_quality_low" and s._bad_quality_streak >= 3, r


def test_gate_off_keeps_old_behaviour():
    s, recs = session(gate=False)
    for i in range(6):
        r = s.feed(white_noise(seed=20 + i))
        assert set(r) == OLD_SPEECH_KEYS, r          # no quality fields at all
        assert r["action"] == "continue" and r["protected"] is False, r
    assert not any(e["reason"] == "audio_quality_low" for e in recs)


def test_good_audio_outputs_unchanged_by_gate():
    on, _ = session(gate=True)
    off, _ = session(gate=False)
    for i in range(5):
        y = speech_like(seed=30 + i)
        a, b = on.feed(y), off.feed(y)
        assert a["quality"]["ok"] is True, a
        strip = lambda d: {k: v for k, v in d.items() if k not in ("quality", "latency_ms")}
        assert strip(a) == strip(b), (a, b)


def test_env_switch_default_on():
    old = os.environ.pop(QUALITY_GATE_ENV, None)
    try:
        assert StreamingSession(StubEngine()).quality_gate is True
        for v in ("0", "off", "FALSE", " no "):
            os.environ[QUALITY_GATE_ENV] = v
            assert StreamingSession(StubEngine()).quality_gate is False, v
        for v in ("1", "on", "true", "yes"):
            os.environ[QUALITY_GATE_ENV] = v
            assert StreamingSession(StubEngine()).quality_gate is True, v
    finally:
        os.environ.pop(QUALITY_GATE_ENV, None)
        if old is not None:
            os.environ[QUALITY_GATE_ENV] = old


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} passed")
