"""Audio quality gate (finals Task 4): a noisy or clipped line goes to a human.

The telephony evaluation shows six-state UAR falling from 0.728 (clean) to
0.283 with band-limited audio at 10 dB white noise
(results/telephony_report.md). When the line is that bad the model's output
cannot be trusted, so the system must not guess: after QUALITY_BAD_K
consecutive poor-quality *speech* updates, src/streaming.py latches the
existing fail-safe handoff with reason "audio_quality_low".

numpy only (scipy / librosa are blocked on this machine).

Estimates for one audio chunk (in streaming: the 3 s window the model sees):
  snr_db      frame-energy SNR estimate: 20 ms frames, energy in dB;
              P90 (loud / speech frames) minus P10 (quiet / noise-floor
              frames). Clean speech with pauses gives a wide spread; a noise
              floor fills the pauses and the spread collapses.
  clip_ratio  fraction of samples with |x| >= CLIP_LEVEL (near full scale).
  ok          snr_db >= SNR_MIN_DB and clip_ratio <= CLIP_MAX_RATIO.

Thresholds were chosen on the VAL split only (never on test), by
scripts/evaluation/quality_gate_eval.py --phase val, comparing clean val
calls with the same calls plus white noise at 20 / 10 / 5 dB (noise code from
scripts/evaluation/telephony_eval.py). Rule: the highest SNR threshold (in
0.5 dB steps) that flags under 2% of clean val speech updates, with the
clipping limit set above every clean val update. See
results/quality_gate_report.md for the numbers behind these values.
Limitation: a steady tone or steady music also has a narrow frame-energy
spread and is rated poor; that is acceptable for a voice-only safety gate.
"""
from dataclasses import dataclass

import numpy as np

# ---- chosen on VAL only (see module docstring and quality_gate_report.md) ----
# results/quality_gate_val.json (141 val calls, 17 speakers):
#   SNR_MIN_DB 12.0 -> clean val 1.9% of speech updates flagged (target < 2%),
#   white noise 20 / 10 / 5 dB -> 18.1% / 56.3% / 79.2% flagged.
#   CLIP_MAX_RATIO 0.018 = rounded-up maximum over clean val updates (some
#   acted clips are already clipped), so clipping alone never flags clean val.
SNR_MIN_DB = 12.0        # P90-P10 frame-energy spread below this = poor line
CLIP_LEVEL = 0.99        # |sample| at/above this counts as clipped
CLIP_MAX_RATIO = 0.018   # more than 1.8% clipped samples = poor line
QUALITY_BAD_K = 3      # consecutive poor speech updates before fail-safe

FRAME_SEC = 0.02
_EPS = 1e-12


@dataclass(frozen=True)
class Quality:
    snr_db: float
    clip_ratio: float
    ok: bool

    def as_dict(self):
        return {"ok": self.ok, "snr_db": round(self.snr_db, 1),
                "clip_ratio": round(self.clip_ratio, 4)}


def estimate_snr_db(y, sr=16000):
    """P90 - P10 of 20 ms frame energies (dB). Needs >= 2 frames."""
    n = max(1, int(FRAME_SEC * sr))
    m = len(y) // n
    if m < 2:
        return 0.0
    fr = np.asarray(y[: m * n], dtype="float64").reshape(m, n)
    e_db = 10.0 * np.log10(np.mean(fr * fr, axis=1) + _EPS)
    return float(np.percentile(e_db, 90) - np.percentile(e_db, 10))


def clip_ratio(y, level=CLIP_LEVEL):
    y = np.asarray(y)
    return float(np.mean(np.abs(y) >= level)) if len(y) else 0.0


def assess(y, sr=16000, snr_min_db=SNR_MIN_DB, clip_max_ratio=CLIP_MAX_RATIO):
    """Quality of one finite 1-D audio chunk. Never inspects content/words."""
    y = np.asarray(y, dtype="float32")
    snr = estimate_snr_db(y, sr)
    cr = clip_ratio(y)
    return Quality(snr_db=snr, clip_ratio=cr,
                   ok=bool(snr >= snr_min_db and cr <= clip_max_ratio))
