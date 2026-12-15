"""Privacy-conscious structured decision audit logging (Task 3).

Emits one JSON object per *important decision transition* (never per audio
sample, never raw audio/transcripts/identifiers). Records carry an allowlist
of fields only; probabilities/confidences are included solely when finite and
in [0, 1]. Logging must never break the decision path: sink failures are
swallowed and counted, and callers wrap emission defensively as well.

This log records that the system *triggered/recommended* a human handoff.
There is no CRM/telephony/human-handoff delivery integration, and no record
here claims a handoff was completed or delivered.
"""
import json
import logging
import math
import sys
import uuid
from datetime import datetime, timezone

EVENT_TYPES = frozenset({
    "session_started",
    "decision_generated",
    "handoff_triggered",
    "fail_safe_triggered",
    "invalid_audio",
    "stream_interrupted",
    "session_ended",
    "processing_error",
})

_FIELDS = ("timestamp", "session_id", "event_type", "mode", "action",
           "reason", "p_distress", "confidence", "fail_safe", "latch_active")


def new_session_id():
    """Random non-identifying session ID (no names/IPs/accounts)."""
    return "sess-" + uuid.uuid4().hex[:16]


def _valid_prob(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and 0.0 <= x <= 1.0 else None


class AuditLogger:
    """Allowlist-structured audit emitter.

    `sink` is a callable taking one record dict; the default sink writes one
    JSON line per record to the `voice_distress.decision_audit` logger.
    Tests may replace `sink` to capture records. A raising sink increments
    `dropped` and never propagates.
    """

    def __init__(self, sink=None):
        self.sink = sink if sink is not None else self._default_sink
        self.dropped = 0

    @staticmethod
    def _default_sink(record):
        # Dedicated handler (added once): without it, INFO records would be
        # dropped by logging's default WARNING last-resort handler, e.g.
        # under `uvicorn --log-level warning`. One JSON line per record.
        logger = logging.getLogger("voice_distress.decision_audit")
        if not logger.handlers:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            logger.propagate = False
        logger.info(json.dumps(record, separators=(",", ":")))

    def emit(self, *, session_id, event_type, mode=None, action=None,
             reason=None, p_distress=None, confidence=None,
             fail_safe=False, latch_active=False):
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": str(session_id) if session_id else None,
            "event_type": event_type if event_type in EVENT_TYPES else "processing_error",
            "mode": mode if mode == "safety" else None,
            "action": str(action) if action else None,
            "reason": str(reason)[:120] if reason else None,
            "p_distress": _valid_prob(p_distress),
            "confidence": _valid_prob(confidence),
            "fail_safe": bool(fail_safe),
            "latch_active": bool(latch_active),
        }
        assert set(record) == set(_FIELDS)  # allowlist: nothing else can leak in
        try:
            self.sink(record)
        except Exception:
            self.dropped += 1  # logging failure must not affect fail-safe latch
        return record


# Shared process-wide logger (sessions reference this instance; its sink is
# replaceable for tests/diagnostics).
audit_logger = AuditLogger()
