# Step 6.1 — Full-Training Candidate Threshold Validation & Bootstrap Correction

Validation only. Held-out test split never used or inspected. **Neither candidate
is deployed; production inference, model, thresholds, smoothing, decision layer,
streaming and frontend are untouched** (hash-verified, §5).

Artifacts: `step6_1_candidate_validation.py`, `results/step6_1_candidate_results.json`,
`models/step6_candidate_wavlm_state_C0.01.joblib` (new, separate).

This report keeps four things strictly separate:
**(A)** Regime-A content-generalisation results (Step 6, unseen sentences excluded from training),
**(B)** full-training candidate deployment validation (this step, all train sentences in training),
**(C)** corrected bootstrap uncertainty, and **(D)** distress-detection trade-offs.

---

## B1. Full-training candidates on combined validation (1,306 clips / 17 speakers)

Models, all trained on the complete combined train split (6,112 clips / 79 speakers)
with the identical production pipeline (StandardScaler → LogisticRegression,
balanced, `avg_3_9` frozen features), differing only in C:

- production reference: existing `models/wavlm_state.joblib` (C=0.1)
- candidate C=0.003: existing Step 6 artifact, loaded unchanged
- candidate C=0.01: trained in Step 6.1, saved separately (sha256 `ad7960b3…15db3dc9`)

Train/val speaker overlap verified = 0. Classes and 768-d input match production
for both candidates (§5).

| model | combined UAR | CREMA seen | CREMA unseen* | RAVDESS | per-class recall (combined): angry / calm / coop / distressed / resigned / stressed |
|---|---|---|---|---|---|
| production C=0.1 | 0.6875 | 0.6872 | 0.6891 | 0.6753 | .734 / .858 / .706 / .636 / .575 / .618 |
| candidate C=0.003 | 0.6942 | 0.6978 | 0.6763 | 0.7005 | .734 / .853 / .715 / .612 / .621 / .630 |
| candidate C=0.01 | 0.6963 | 0.6897 | 0.7019 | 0.7005 | .729 / .843 / .734 / .631 / .603 / .638 |

\* For full-training models "CREMA unseen" means unseen *speakers* on those
sentences — the sentences themselves were in training (other speakers). It is
**not** a content-generalisation estimate (that is Regime A, §A).

Descriptively both candidates edge production on combined-val UAR (+0.007/+0.009),
driven mainly by resigned recall (.575 → .621/.603). Caution: C=0.003/C=0.01 were
compared/selected using this same validation set in Step 6, so these are
descriptive deployment-validation numbers, not independent confirmation.

## D. Distress trade-offs at fixed and FAR-matched thresholds (combined val)

Production reference at 0.5908 on these examples: recall **0.689**, FAR **0.1002**,
precision 0.770, TP/FP/TN/FN = 295/88/790/133. This FAR is the constraint below.

**At the fixed existing threshold 0.5908** (operating-point shift only — lower FAR
here is *not* claimed as improved safety, recall falls with it):

| model | recall | FAR | precision | TP/FP/TN/FN |
|---|---|---|---|---|
| production C=0.1 | 0.689 | 0.100 | 0.770 | 295/88/790/133 |
| candidate C=0.003 | 0.600 | 0.068 | 0.811 | 257/60/818/171 |
| candidate C=0.01 | 0.661 | 0.071 | 0.820 | 283/62/816/145 |

**Validation sweep optimum at FAR ≤ production val FAR (0.1002)** — threshold chosen
on validation only; exact FAR achieved is 0.1002 for every model:

| model | selected threshold | recall | exact FAR | precision | TP/FP/TN/FN |
|---|---|---|---|---|---|
| production C=0.1 | 0.5917 | 0.689 | 0.1002 | 0.770 | 295/88/790/133 |
| candidate C=0.003 | 0.4780 | 0.708 | 0.1002 | 0.775 | 303/88/790/125 |
| candidate C=0.01 | 0.4997 | 0.717 | 0.1002 | 0.777 | 307/88/790/121 |

At the *same* false-alarm budget, both full candidates recover slightly more
distress on validation than production (+0.019 / +0.028 recall) — again descriptive
(same-val selection caveat above). Full sweeps at FAR caps
{0.02, 0.05, 0.1002, 0.10, 0.15, 0.20} are in the JSON. If either candidate were
ever adopted, its threshold must be recalibrated on validation to the intended FAR
(the values above), never reused as 0.5908. No safety claim is made from FAR alone.

## A. Regime-A content-generalisation results (Step 6, unchanged)

Regime A excludes CREMA unseen sentences from training — the only
content-generalisation evidence. Step 6 selected C=0.003 there
(CREMA-unseen UAR 0.6186 vs baseline C=0.1 0.5545). Step 6.1 refit the Regime-A
models with the identical protocol solely to recompute bootstrap predictions;
refit point UARs reproduce Step 6 exactly (max abs diff 0.0 on all subsets).

## C. Corrected speaker-cluster bootstrap

**Audit of Step 6 `speaker_bootstrap()`:** macro recall was computed as
`diag/max(rowsum,1)` averaged over all six classes — a class absent from a
resample receives recall 0 and drags the mean down. Correction (implemented in
`step6_1_candidate_validation.py`): each replicate averages recall over the
classes *represented* in that replicate, the same represented set for both
paired models. Old and corrected variants were computed on identical resamples.

**Impact on these data: none — the flaw was latent, not active.** Every
validation speaker covers all 6 states in both subsets (min 6 classes/speaker,
0 speakers missing a class), so no resample can miss a class:

| comparison (Regime A) | speakers | reps | all-6-class reps | reps with absent class | point diff | corrected mean diff | 95% CI | % > 0 |
|---|---|---|---|---|---|---|---|---|
| CREMA unseen: C=0.003 − C=0.1 | 13 | 2000 | 2000 | 0 | +0.0641 | +0.0642 | [+0.0160, +0.1122] | 99.6% |
| combined val: C=0.003 − C=0.1 | 17 | 2000 | 2000 | 0 | +0.0199 | +0.0199 | [+0.0025, +0.0391] | 99.15% |

Corrected intervals are numerically identical to the Step 6 reported intervals
(and to the old-method recomputation on the same resamples), confirming the
published Step 6 numbers were not distorted by this bug *on these subsets* —
though the code was genuinely wrong for sparser subsets and is corrected here
in the new script (Step 6 script itself preserved unmodified per instructions).

**Explicit warnings:**
- Only **13** CREMA-unseen and **17** combined validation speakers exist —
  cluster-bootstrap intervals at this size are rough and likely over-precise.
- **Not independent confirmatory evidence:** C=0.003 was selected in Step 6 using
  this same validation data, so this interval describes resampling uncertainty
  of an already-selected comparison, nothing more.

**Exploratory paired comparison (full-training C=0.003 vs C=0.01, CREMA-unseen
subset, 13 speakers):** point UARs 0.6763 vs 0.7019 (diff −0.0256 for C=0.003),
corrected bootstrap mean diff −0.0256, 95% CI [−0.0513, 0.0000], % reps with
C=0.003 > C=0.01 = 2.25% (2000/2000 reps all-six-classes). **Labelled exploratory
only:** both candidates were compared using validation data, the subset is small,
and full-training models saw these sentences in training — this is not
content-generalisation evidence and must not be used as a confirmatory test.

## 5. Safeguards & reproducibility

- Hashes (SHA256): production `models/wavlm_state.joblib`
  `1823e53b…154e5f482` — **identical before and after** Step 6.1;
  existing C=0.003 artifact `19c3d700…179c3b` — identical before/after.
  New C=0.01 artifact `ad7960b3…15db3dc9` created separately; nothing overwritten.
- Compatibility (fresh process): both candidates are
  Pipeline(StandardScaler → LogisticRegression) with production classes
  `[angry, calm, cooperative, distressed, resigned, stressed]`, 768-d input,
  `predict_proba` rows sum to 1 — the exact interface `src/streaming.py` uses.
  Neither candidate is wired into production inference.
- Separation: train/val speaker overlap = 0 (asserted); no test-split index is
  selected anywhere (asserted); validation speakers: 17 (13 CREMA + 4 RAVDESS).
- Tests: `py_compile` clean; `test_decision_layer.py` → ALL 13 SAFETY TESTS
  PASSED; `test_streaming_isolation.py` → ALL 2 SESSION ISOLATION TESTS PASSED.
- Transparency note: the first Step 6.1 run crashed on a results-key bug *after*
  training/saving the C=0.01 artifact but before writing JSON; the fixed rerun
  loaded that existing artifact (recorded as `already_existed`) and did not
  retrain or overwrite it. All Step 6 files preserved untouched.

## Conclusion

Full-training deployment validation (descriptive, same-val caveat) shows both
candidates performing comparably to/slightly above production on validation UAR
and recovering slightly higher distress recall at the production FAR budget with
a recalibrated threshold (C=0.003: 0.4780; C=0.01: 0.4997). The corrected
bootstrap leaves Step 6's Regime-A intervals unchanged (flaw latent here:
0/2000 replicates missing any class), while remaining non-confirmatory because
selection used the same validation data and only 13–17 speakers exist. This step
does not justify deployment by itself; it removes the threshold-regime mismatch
and the bootstrap-correctness doubt before any production decision.

## Files created / modified in Step 6.1

Created: `step6_1_candidate_validation.py`, `results/step6_1_candidate_results.json`,
`results/step6_1_candidate_report.md`, `models/step6_candidate_wavlm_state_C0.01.joblib`.
Modified: **none** of the existing production, Step 5, or Step 6 files.
**Existing production model (`models/wavlm_state.joblib`) and inference pipeline
remain untouched and unswitched; neither candidate is deployed.**
