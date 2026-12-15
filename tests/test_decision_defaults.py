"""Regression tests for the deployed decision defaults (smooth_w=3, latch_k=3).

Task 1 deployment of the validation-audited candidate from
results/call_timing_audit_report.md. Deterministic synthetic inputs only;
no model inference involved except the server-mode import check.
Thresholds are NOT changed here: production thr_high=0.5908 via
config_from_results(results/wavlm_results.json).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decision_layer import Action, CallSession, Config, config_from_results

H = Action.HANDOFF_HUMAN
PROD = config_from_results(str(Path(__file__).resolve().parents[1] / "results" / "wavlm_results.json"))
CALM = (0.01, "calm", 0.99, -0.5, 0.3)


def test_default_config_values():
    c = Config()
    assert c.smooth_w == 3, c.smooth_w
    assert c.latch_k == 3, c.latch_k
    # config_from_results (engine/server path) inherits the deployed defaults
    assert PROD.smooth_w == 3 and PROD.latch_k == 3
    assert PROD.thr_high == 0.5908 and PROD.thr_low == 0.2954  # thresholds unchanged
    assert PROD.thr_extreme == 0.85 and PROD.unsure_k == 3 and PROD.conf_min == 0.35


def test_smoothing_window_contents():
    s = CallSession(PROD)
    seq = [0.3, 0.6, 0.9, 0.1]
    expected_hist = [[0.3], [0.3, 0.6], [0.3, 0.6, 0.9], [0.6, 0.9, 0.1]]
    for p, exp in zip(seq, expected_hist):
        s.step(p, "calm", 0.9, 0.0, 0.0)
        assert list(s._hist) == exp, (p, s._hist, exp)
    assert not s.protected


def test_smoothing_is_causal_prefix_invariant():
    prefix = [(0.2, "stressed", 0.6, 0.4, -0.2), (0.3, "calm", 0.8, 0.0, 0.1),
              (0.65, "distressed", 0.7, 0.6, -0.5), (0.1, "calm", 0.9, 0.0, 0.0)]
    hi = [(0.99, "distressed", 0.9, 0.8, -0.7)] * 6
    lo = [CALM] * 6
    s1, acts1 = CallSession(PROD), []
    for x in prefix + hi:
        acts1.append(s1.step(*x).action)
    s2, acts2 = CallSession(PROD), []
    for x in prefix + lo:
        acts2.append(s2.step(*x).action)
    assert acts1[:4] == acts2[:4], "future ticks must not change past decisions"


def test_latch_requires_three_consecutive_qualifying_smoothed_ticks():
    s = CallSession(PROD)
    # constant raw 0.65 -> smoothed 0.217, 0.433, 0.65, 0.65, 0.65 (streak 1,2,3)
    acts = [s.step(0.65, "distressed", 0.9, 0.5, -0.5).action for _ in range(5)]
    assert all(a is not H for a in acts[:4])
    assert acts[4] is H and s.protected


def test_streak_resets_on_non_qualifying_smoothed_tick():
    s = CallSession(PROD)
    seq = [0.65] * 4 + [0.0] + [0.65] * 5
    acts = [s.step(p, "distressed", 0.9, 0.5, -0.5).action for p in seq]
    # smoothed qualifying streaks: ticks3-4 (2), reset at tick5 (0.433),
    # smoothed stays 0.433 at ticks6-7, rebuild ticks8-10 -> latch only at final tick
    assert all(a is not H for a in acts[:-1]), acts
    assert acts[-1] is H


def test_latch_permanent_and_smoothing_cannot_reverse():
    s = CallSession(PROD)
    for _ in range(5):
        s.step(0.65, "distressed", 0.9, 0.5, -0.5)
    assert s.protected
    for i in range(50):
        p = 0.0 if i % 2 == 0 else 0.99  # even extreme highs must not "unring" it
        assert s.step(p, "calm", 0.99, -0.5, 0.3).action is H


def test_invalid_probabilities_fail_safe():
    bad = [float("nan"), float("inf"), -0.1, 1.5, None, "abc", [], {}]
    for b in bad:
        s = CallSession(PROD)
        d = s.step(b, "calm", 0.9)
        assert d.action is H and s.protected
        assert s.step(*CALM).action is H  # stays latched on subsequent valid calm


def test_invalid_confidence_fail_safe():
    bad = [float("nan"), float("inf"), -0.1, 1.5, None, "abc", [], {}]
    for b in bad:
        s = CallSession(PROD)
        d = s.step(0.0, "calm", b)
        assert d.action is H and s.protected


def test_internal_exception_fail_safe():
    s = CallSession(PROD)

    def boom(*a, **k):
        raise RuntimeError("probe")
    s._policy = boom
    assert s.step(*CALM).action is H and s.protected
    del s._policy
    assert s.step(*CALM).action is H


def test_session_isolation_decision_level():
    s1, s2 = CallSession(PROD), CallSession(PROD)
    for _ in range(5):
        s1.step(0.65, "distressed", 0.9, 0.5, -0.5)
    assert s1.protected
    for _ in range(3):
        assert s2.step(*CALM).action is Action.CONTINUE
    assert not s2.protected


def test_explicit_config_overrides_still_work():
    # legacy behaviour remains available via explicit construction
    s = CallSession(Config(smooth_w=1, latch_k=2))
    assert s.step(0.9, "distressed", 0.9).action is H  # immediate extreme, no smoothing
    s = CallSession(Config(smooth_w=1, latch_k=2, thr_high=0.5908, thr_low=0.2954))
    assert s.step(0.51, "calm", 0.9).action is not H  # below thr_high now
    s = CallSession(Config(smooth_w=1, latch_k=2))
    assert s.step(0.51, "calm", 0.9).action is not H
    assert s.step(0.51, "calm", 0.9).action is H
    # wider smoothing window honoured
    from dataclasses import replace
    s = CallSession(replace(Config(), smooth_w=5))
    for p in (0.2, 0.2, 0.2, 0.2, 0.2, 0.2):
        s.step(p, "calm", 0.9, 0.0, 0.0)
    assert len(s._hist) == 5


def test_startup_and_missing_input_behaviour():
    s = CallSession(PROD)
    assert not s.protected
    assert s.step(*CALM).action is Action.CONTINUE  # first valid tick: no accidental latch
    s = CallSession(PROD)
    assert s.step(None, "calm", 0.9).action is H  # missing input at startup fails safe
    assert s.protected


def test_server_modes_use_deployed_defaults():
    import app.server as srv  # loads engine; MODES built at import
    for name, cfg in srv.MODES.items():
        assert cfg.smooth_w == 3, (name, cfg)
        assert cfg.latch_k == 3, (name, cfg)
    # Safety-first is the only mode (Balanced removed for the finals)
    assert set(srv.MODES) == {"safety"}
    assert srv.MODES["safety"].thr_high == 0.5908
    assert srv.MODES["safety"].thr_extreme == 0.85
    assert srv.eng.cfg.smooth_w == 3 and srv.eng.cfg.latch_k == 3


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nALL {len(tests)} DECISION-DEFAULT TESTS PASSED")
