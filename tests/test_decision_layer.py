import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import random
from src.decision_layer import Action, CallSession, Config, Decision

CFG = Config()
H = Action.HANDOFF_HUMAN


def test_calm_continues():
    s = CallSession(CFG)
    for _ in range(10):
        assert s.step(0.05, "calm", 0.9, 0.0, 0.2).action is Action.CONTINUE


def test_extreme_hands_off_immediately():
    # Deployed defaults (smooth_w=3): a single tick is diluted by the trailing
    # mean, so "extreme" now latches when the smoothed value reaches thr_extreme
    # (3rd of 3 sustained 0.9 ticks: smoothed 0.3 / 0.6 / 0.9).
    s = CallSession(CFG)
    assert s.step(0.9, "distressed", 0.9).action is not H
    assert s.step(0.9, "distressed", 0.9).action is not H
    d = s.step(0.9, "distressed", 0.9)
    assert d.action is H and d.protected


def test_sustained_hands_off():
    # Explicit legacy config (pre-deployment defaults) — mechanism check that
    # 2 consecutive qualifying ticks latch when latch_k=2 is configured.
    s = CallSession(Config(smooth_w=1, latch_k=2))
    assert s.step(0.51, "calm", 0.9).action is Action.SLOW_EMPATHISE
    assert s.step(0.51, "calm", 0.9).action is H


def test_unsure_hands_off():
    s = CallSession(CFG)
    assert s.step(0.0, "calm", 0.1).action is Action.CONTINUE
    assert s.step(0.0, "calm", 0.1).action is Action.CONTINUE
    assert s.step(0.0, "calm", 0.1).action is H


def test_latch_never_releases():
    s = CallSession(CFG)
    for _ in range(5):  # sustained extreme latches under deployed smoothing
        s.step(0.95, "distressed", 0.9)
    assert s.protected
    for _ in range(1000):
        assert s.step(0.0, "cooperative", 1.0, -1.0, 1.0).action is H


def test_invalid_inputs_fail_safe():
    bad = [float("nan"), float("inf"), -0.1, 1.5, None, "abc", [], {}]
    for b in bad:
        assert CallSession(CFG).step(b, "calm", 0.9).action is H
        assert CallSession(CFG).step(0.0, "calm", b).action is H
    s = CallSession(CFG)  # ek kharab tick ke baad bhi session protected rehta hai (latch)
    d = s.step(float("nan"), "calm", 0.9)
    assert d.action is H and d.protected
    d = s.step(0.0, "calm", 0.9)
    assert d.action is H and d.protected


def test_guard_overrides_buggy_policy():
    s = CallSession(CFG)
    s._protected = True
    s._policy = lambda *a, **k: Decision(Action.CONTINUE, "bug", False)
    assert s.step(0.0, "calm", 1.0).action is H


def test_internal_error_fail_safe():
    s = CallSession(CFG)

    def boom(*a, **k):
        raise RuntimeError("boom")
    s._policy = boom
    assert s.step(0.0, "calm", 1.0).action is H


def test_invalid_input_stays_handed_off_on_valid_calm():
    s = CallSession(CFG)
    assert s.step(float("nan"), "calm", 0.9).action is H
    assert s.protected
    d = s.step(0.0, "calm", 0.9, 0.0, 0.2)
    assert d.action is H and d.protected


def test_internal_error_stays_handed_off_on_valid_calm():
    s = CallSession(CFG)

    def boom(*a, **k):
        raise RuntimeError("boom")

    s._policy = boom
    assert s.step(0.0, "calm", 1.0).action is H
    assert s.protected
    del s._policy  # restore class _policy; the latch must still hold
    d = s.step(0.0, "calm", 0.9, 0.0, 0.2)
    assert d.action is H and d.protected


def test_fuzz_no_escape_after_distress():
    rng = random.Random(0)
    weird = [float("nan"), float("inf"), -1.0, 2.0, None, "x", [], 0.0, 1.0,
             CFG.thr_high, CFG.thr_low, CFG.thr_extreme]
    states = ["calm", "angry", "stressed", "distressed", "resigned",
              "cooperative", None, "???"]

    def val():
        return rng.random() if rng.random() < 0.7 else rng.choice(weird)

    steps = latched_sessions = 0
    for _ in range(20000):
        s, latched = CallSession(CFG), False
        for _ in range(40):
            d = s.step(val(), rng.choice(states), val(), val(), val())
            steps += 1
            assert isinstance(d.action, Action)
            if latched:
                assert d.action is H
            if d.protected:
                latched = True
        latched_sessions += latched
    print(f"   fuzz: {steps} updates, {latched_sessions} sessions latched, 0 escapes")

def test_smoothing_ignores_single_spike():
    s = CallSession(Config(smooth_w=3))
    assert s.step(0.95, "calm", 0.9).action is not H


def test_smoothing_still_catches_sustained_distress():
    s = CallSession(Config(smooth_w=3))
    acts = [s.step(0.95, "distressed", 0.9).action for _ in range(3)]
    assert acts[-1] is H


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nALL {len(tests)} SAFETY TESTS PASSED")