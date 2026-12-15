# Step 6 — Combined CREMA-D + RAVDESS Validation of Step 5 Regularisation

**Question:** does the Step 5 finding (much stronger state-head L2 regularisation
improves unseen-sentence generalisation) transfer from the CREMA-D-only study to
the actual combined CREMA-D + RAVDESS production training setup?

**Answer: yes, in direction, with a selection nuance.** Under a combined
seen-restricted training regime, every C < 0.1 beats the production C=0.1 baseline
on CREMA unseen-sentence validation UAR (0.603–0.619 vs 0.555). The predeclared
validation rule selects **C=0.003**; C=0.01 is a close, arguably more balanced
alternative (differences between them are within speaker-bootstrap noise).
At the production model's validation false-alarm rate, the selected candidate's
best recall is slightly below the production model's (which had the advantage of
training on those sentences) and above the regime-A baseline's. A separate
candidate artifact (C=0.003, full combined train) was created and verified
compatible; **production model and inference pipeline are untouched**.

Artifacts: `step6_combined_validation.py`, `results/step6_combined_results.json`,
`models/step6_candidate_wavlm_state_C0.003.joblib` (candidate only).

---

## 1. Inspection findings (before any change)

- Step 5 (`step5_content_experiment.py` / `results/step5_content_results.json`):
  CREMA-only, `avg_3_9`, scaler fit on train-seen, state-head C sweep
  {0.001, 0.01, 0.1, 1.0}; C=0.001 selected on val, test unseen UAR +0.145.
- Production state head (`train_wavlm.py:39`): exactly
  `Pipeline(StandardScaler, LogisticRegression(C=0.1, max_iter=1000,
  class_weight="balanced"))` on `avg_3_9` (`W[:, 3:10].mean`), trained on the
  full combined train split; serialised with joblib to `models/wavlm_state.joblib`
  (Pipeline; classes `angry, calm, cooperative, distressed, resigned, stressed`).
- Inference (`src/streaming.py:143`): loads that pipeline directly and uses
  `classes_`, `predict`, `predict_proba`; distress score =
  P(distressed)+P(resigned) via class indices. Any compatible candidate must be
  the same Pipeline type with the same classes/input dim (768) — verified in §5.
- Production threshold 0.5908 (`train_wavlm.py:91`): 90th percentile of the
  production model's distress scores on validation non-distress clips.
  CCC heads: arousal = Pipeline(Scaler, Ridge α=100) on `layer_07`,
  valence = same on `avg_3_9` — frozen in Step 6, not retrained.
- Splits (`build_metadata.py`): speaker-disjoint train/val/test (CREMA 63/13/15
  speakers, RAVDESS 16/4/4). Step 6 uses **validation only**; no test-split index
  is ever selected (asserted in code).

## 2. Combined-dataset candidate experiment

**Regime A (content-generalisation evaluation):** train on combined train
speakers restricted to the Step 5 sentence protocol — CREMA train clips with the
8 seen sentences (3,647) + all RAVDESS train clips (960; RAVDESS has only
`rav_01`/`rav_02`) = **4,607 clips / 79 speakers**. Unseen CREMA validation
sentences (`crema_DFA, crema_ITH, crema_IWW, crema_TIE`) are **not** in training.
Validation subsets: CREMA seen 754 clips/13 speakers, CREMA unseen 312/13,
RAVDESS val 240/4, combined val 1,306/17.

Frozen `avg_3_9` features; only the state-head C varies:

| C | CREMA unseen UAR | CREMA seen UAR | combined val UAR | RAVDESS val UAR |
|---|---|---|---|---|
| 0.001 | 0.6154 | 0.6753 | 0.6590 | 0.6493 |
| **0.003 (selected)** | **0.6186** | 0.6933 | 0.6756 | 0.6901 |
| 0.01 | 0.6026 | 0.7054 | 0.6824 | 0.7144 |
| 0.03 | 0.6058 | 0.6955 | 0.6778 | 0.7144 |
| 0.1 (production baseline) | 0.5545 | 0.6817 | 0.6557 | 0.6927 |

Selection (predeclared, validation only): eligible if CREMA-seen ≥ baseline−0.03
and combined ≥ baseline−0.03 (all five eligible); among eligible maximise
CREMA-unseen UAR → **C=0.003** (+0.064 over baseline). Note C=0.01 has the best
seen/combined/RAVDESS numbers and only −0.016 unseen vs C=0.003.

CCC context (frozen production heads, descriptive only — they were trained on all
train sentences, so CREMA-unseen CCC is *not* content-generalisation evidence):
arousal CCC val CREMA-seen 0.609 / CREMA-unseen 0.609 / RAVDESS 0.730 /
combined 0.638; valence 0.616 / 0.623 / 0.681 / 0.636. Unchanged by C candidates.

## 3. Speaker-cluster bootstrap (paired, selected vs baseline)

Speakers resampled with replacement (all their clips together), B=2,000, seed 42:

| subset | speakers | mean UAR diff (C=0.003 − C=0.1) | 95% CI | % reps > 0 |
|---|---|---|---|---|
| CREMA unseen val | 13 | +0.064 | [+0.016, +0.112] | 99.6% |
| combined val | 17 | +0.020 | [+0.002, +0.039] | 99.2% |

**Reliability warning:** 13–17 clusters is very small for cluster bootstrap; the
intervals are rough and likely optimistic about precision. They support "positive
direction" but cannot pin the size. This is speaker-level evidence (not clip-level).

## 4. Distress threshold calibration (validation only, same examples)

Production reference on the same 1,306 combined-val clips at threshold 0.5908:
recall **0.689**, FAR **0.100**, precision 0.770, confusion
TP=295 FP=88 TN=790 FN=133. (Production UARs on this set — combined 0.688,
CREMA-unseen 0.689 — are *not* comparable to Regime-A candidates: the production
model trained on those sentences via other speakers.)

Validation sweep optimum per candidate — maximum recall subject to
FAR ≤ production val FAR (0.1002), i.e. **no loosening of the false-alarm budget**:

| C | threshold | recall | FAR | precision | TP/FP/TN/FN |
|---|---|---|---|---|---|
| 0.001 | 0.4687 | 0.626 | 0.100 | 0.753 | 268/88/790/160 |
| **0.003** | 0.4360 | 0.668 | 0.100 | 0.765 | 286/88/790/142 |
| 0.01 | 0.4383 | 0.689 | 0.100 | 0.770 | 295/88/790/133 |
| 0.03 | 0.4633 | 0.685 | 0.100 | 0.769 | 293/88/790/135 |
| 0.1 (Regime-A baseline) | 0.4804 | 0.636 | 0.100 | 0.756 | 272/88/790/156 |
| production model @0.5908 | 0.5908 | 0.689 | 0.100 | 0.770 | 295/88/790/133 |

At the fixed production threshold 0.5908 the candidates simply operate at a
different point (e.g. C=0.003: recall 0.544, FAR 0.057, precision 0.823) — the
regularised head's scores shrink toward the prior. **A lower FAR at the old
threshold is an operating-point shift, not evidence of greater safety**, and is
not claimed as such; recall falls correspondingly. Full sweep at FAR caps
{0.02, 0.05, 0.1002, 0.10, 0.15, 0.20} per candidate is in the JSON.

Reading: versus the Regime-A baseline at matched FAR, C=0.003 gains +0.032 recall
(0.636→0.668); versus the production model (which had seen the sentences in
training) it is −0.021. C=0.01 matches production recall exactly at the same FAR.
If a candidate were ever adopted, its threshold must be recalibrated on val to the
intended FAR (as production itself was), never carried over as 0.5908.

## 5. Production compatibility (candidate artifact only)

Selected C=0.003 was retrained on the **complete combined train split**
(6,112 clips / 79 speakers, all CREMA sentences) with the identical pipeline and
saved separately as **`models/step6_candidate_wavlm_state_C0.003.joblib`**
(sha256 `19c3d700…179c3b`). `models/wavlm_state.joblib` was **not** overwritten
(sha256 identical before/after this step's run: `1823e53b…154e5f`).

Verified on the artifact: Pipeline(StandardScaler → LogisticRegression), C=0.003,
classes identical to production, input dim 768, `predict_proba` on 260 val rows
returns (260, 6) probabilities in [0,1] summing to 1 — i.e. the exact interface
`src/streaming.py` uses (`classes_`, `predict_proba`, distress/resigned indices).
Production inference was not switched to the candidate at any point; no threshold,
smoothing, decision-layer, streaming, or frontend file was modified.

## 6. Conclusion — does the combined result support Step 5?

**Yes, directionally, with honest caveats:**

- Supports: in the combined setup, stronger regularisation consistently improves
  unseen-sentence UAR over C=0.1 (+0.048…+0.064 across C ∈ {0.001…0.03}), seen UAR
  is not sacrificed (C=0.003/0.01 exceed baseline seen), and the paired
  speaker-bootstrap interval for the selected candidate excludes 0.
- Nuance: C=0.003 vs C=0.01 cannot be reliably separated with 13 validation
  speakers (unseen diff 0.016 ≪ CI width ~0.10). C=0.01 is the more balanced
  candidate (best seen/combined UAR, recall at matched FAR equal to production).
  A production decision should choose within {0.003, 0.01} on combined criteria,
  not on the third decimal of unseen UAR.
- Inconclusive parts: exact effect size (tiny speaker counts); whether gains
  persist on spontaneous (non-acted) speech; CCC behaviour was out of scope
  (heads frozen). Nothing here claims content independence of the representation.
- Negative/neutral results are reported, not hidden: Regime-A candidates remain
  below the production model on CREMA-unseen UAR (expected — production trained
  on those sentences), and at fixed threshold 0.5908 candidate distress recall is
  materially lower, requiring recalibration before any adoption.

**Recommended next step:** a production-retrain decision between C=0.003 and
C=0.01 using the full protocol (combined train, val threshold recalibration to
the intended FAR, call-level simulation, safety suites), evaluated once on the
held-out test set only after the choice is frozen.

## 7. Reproduction & tests

- `venv\Scripts\python.exe -m py_compile step6_combined_validation.py` — clean
- `venv\Scripts\python.exe step6_combined_validation.py` — completed; printed all
  candidate/Bootstrap/threshold/artifact lines summarised above; saved JSON.
- Existing regression suites re-run after artifact creation, all passing:
  `test_decision_layer.py` → `ALL 13 SAFETY TESTS PASSED`
  (fuzz: 800000 updates, 20000 sessions latched, 0 escapes);
  `test_streaming_isolation.py` → `ALL 2 SESSION ISOLATION TESTS PASSED`.
- Fresh-process compatibility check of the candidate artifact (joblib load,
  Pipeline steps/classes vs production, `predict_proba` shape/row-sums,
  distress-score computation) → `COMPAT OK`.

## Files created / modified in Step 6

Created: `step6_combined_validation.py`, `results/step6_combined_results.json`,
`results/step6_combined_report.md`, `models/step6_candidate_wavlm_state_C0.003.joblib`.
Modified: **none** of the existing production/model/results files.
**Existing production model (`models/wavlm_state.joblib`) and inference pipeline
remain untouched** (hash-verified).
