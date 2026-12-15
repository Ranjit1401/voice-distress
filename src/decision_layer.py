"""Decision layer: model ke output -> collections action.
Rule: distress/vulnerability mile to session 'protected' ho jata hai aur
uske baad SIRF HANDOFF_HUMAN nikal sakta hai (koi input ise badal nahi sakta).
"""
import json
import math
from dataclasses import dataclass
from enum import Enum


class Action(str, Enum):
    CONTINUE = "continue"
    SLOW_EMPATHISE = "slow_down_and_empathise"
    OFFER_RESTRUCTURING = "offer_restructuring"
    HANDOFF_HUMAN = "handoff_to_human"


@dataclass(frozen=True)
class Config:
    thr_extreme: float = 0.85  # ek hi update mein itna high -> turant handoff
    thr_high: float = 0.50     # lagataar latch_k updates -> handoff
    thr_low: float = 0.25      # isse upar -> naram action (empathise/restructure)
    latch_k: int = 3     # deployed default (Task 1): validation-audited smooth_w=3/latch_k=3
                         # (results/call_timing_audit_report.md). Raises observed missed-distress
                         # rate vs (1,2) — see audit; NOT claimed universally safer.
    conf_min: float = 0.35     # top-state probability isse kam = model unsure
    unsure_k: int = 3
    angry_arousal: float = 0.5
    smooth_w: int = 3          # 1 = koi smoothing nahi; deployed default 3 (see latch_k note)


def config_from_results(path="results/wavlm_results.json"):
    """thr_high ko Step 7 ke val-calibrated distress threshold se set karo."""
    thr = float(json.load(open(path))["distress_threshold"])
    return Config(thr_high=thr, thr_low=thr * 0.5)  # thr_low abhi placeholder hai


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str
    protected: bool
    # True only when the handoff was forced by a fail-safe path (invalid
    # model output, internal error, invalid audio, unsure streak) rather
    # than a genuine sustained/extreme distress signal. Used solely for
    # audit classification; never alters the latch semantics.
    fail_safe: bool = False


def _prob(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and 0.0 <= x <= 1.0 else None


def _num(x, default=0.0):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


class CallSession:
    """Ek call ka state. Har ~1 second par step() bulao."""

    def __init__(self, cfg=None):
        self.cfg = cfg or Config()
        self._protected = False
        self._high_streak = 0
        self._unsure_streak = 0
        self._hist = []

    @property
    def protected(self):
        return self._protected

    def step(self, p_distress, top_state, top_prob, arousal=0.0, valence=0.0):
        try:
            d = self._policy(p_distress, top_state, top_prob, arousal, valence)
        except Exception:
            d = self._latch("internal error -> human (fail-safe)", fail_safe=True)
        # ---- STRUCTURAL GUARANTEE (aakhri line, koi path ise bypass nahi karta) ----
        if self._protected and d.action is not Action.HANDOFF_HUMAN:
            d = Decision(Action.HANDOFF_HUMAN, "session protected", True)
        return d

    def _policy(self, p_distress, top_state, top_prob, arousal, valence):
        c = self.cfg
        if self._protected:
            return Decision(Action.HANDOFF_HUMAN, "session already protected", True)

        p, conf = _prob(p_distress), _prob(top_prob)
        if p is None or conf is None:
            return self._latch("invalid model output -> human (fail-safe)", fail_safe=True)
        ar, va = _num(arousal), _num(valence)
        state = str(top_state)
        self._hist = (self._hist + [p])[-max(1, c.smooth_w):]
        p = sum(self._hist) / max(1, c.smooth_w)

        self._high_streak = self._high_streak + 1 if p >= c.thr_high else 0
        self._unsure_streak = self._unsure_streak + 1 if conf < c.conf_min else 0

        if p >= c.thr_extreme:
            return self._latch("very high distress signal")
        if self._high_streak >= c.latch_k:
            return self._latch("distress signal sustained")
        if self._unsure_streak >= c.unsure_k:
            return self._latch("model unsure repeatedly -> human", fail_safe=True)

        if p >= c.thr_low:
            if state == "resigned":
                return Decision(Action.OFFER_RESTRUCTURING,
                                "possible hardship, offer help", False)
            return Decision(Action.SLOW_EMPATHISE,
                            "possible distress, slow down", False)
        if state in ("angry", "stressed") or (ar >= c.angry_arousal and va < 0):
            return Decision(Action.SLOW_EMPATHISE,
                            "borrower agitated, de-escalate", False)
        return Decision(Action.CONTINUE, "no distress signs", False)

    def _latch(self, reason, fail_safe=False):
        self._protected = True
        return Decision(Action.HANDOFF_HUMAN, reason, True, fail_safe)

    def force_fail_safe(self, reason="processing error -> human (fail-safe)"):
        """Permanently latch a fail-safe handoff (invalid audio / internal
        processing failure). Idempotent: once protected, always handoff;
        smoothing or later valid predictions can never reverse it."""
        if self._protected:
            return Decision(Action.HANDOFF_HUMAN,
                            "session already protected", True, True)
        return self._latch(reason, fail_safe=True)