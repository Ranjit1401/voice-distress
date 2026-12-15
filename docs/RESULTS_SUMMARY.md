# Results Summary — All Reported Metrics

**Source of truth:** `results/*.json` and `results/*.md` files.  
**Conventions:**
- ✅ = evaluated on that split
- ❌ = not evaluated / not applicable
- 🔍 = exploratory / small-sample caveat
- ⚠️ = synthetic concatenated-call replay / superseded definition — not operational (see §2; original Step 7 `1.000 / 1.000` invalid)

All thresholds, selections, and hyperparameters were chosen on **validation only**.  
**Step 7 was the single headline evaluation of the held-out test split: no model, threshold or setting was ever tuned on it. Other analyses of the frozen production model that used test-split audio: the Step 3 telephony evaluation (180-clip subset, run before Step 7) and, after Step 7, the finals matched-text pair test and the quality-gate evaluation (thresholds fixed on val). None of them changed the model, thresholds or decision layer.** The later 50-recording out-of-domain evaluation (§1.5) uses different data and is not a rerun of Step 7.

---

## 1. Clip-Level Metrics (Primary Evaluation)

### 1.1 Frozen Test Split (Step 7 — 1,464 clips / 19 speakers)

| metric | production C=0.1 | candidate C=0.01 | split | status |
|---|---:|---:|---|---|
| **CCC Arousal** | 0.6873 | 0.6873 (frozen) | test | ✅ |
| **CCC Valence** | 0.6631 | 0.6631 (frozen) | test | ✅ |
| **UAR (6-state)** | 0.7394 | **0.7554** | test | ✅ |
| **Distress recall @ own threshold** | 0.768 @ 0.5908 | **0.797** @ 0.4997 | test | ✅ |
| **Distress FAR @ own threshold** | 0.094 @ 0.5908 | **0.106** @ 0.4997 | test | ✅ |
| **Distress precision @ own threshold** | 0.801 | 0.787 | test | ✅ |
| Distress recall @ 0.5908 (same thr) | 0.768 | 0.753 | test | ✅ |
| Distress FAR @ 0.5908 (same thr) | 0.094 | 0.092 | test | ✅ |
| **Speaker-cluster bootstrap UAR diff** | — | +0.0163, CI [−0.0016, +0.0333], 96.2% >0 | test | 🔍 19 spk |
| UAR CREMA-D | 0.7403 | **0.7544** | test | ✅ |
| UAR RAVDESS | 0.6840 | **0.7144** | test | ✅ |

### 1.2 Per-Class Recall (Test)

| class | support | prod recall | cand recall | Δ |
|---|---:|---:|---:|---:|
| angry | 241 | 0.809 | 0.830 | +0.021 |
| calm | 227 | 0.846 | 0.885 | +0.039 |
| cooperative | 241 | 0.705 | 0.722 | +0.017 |
| distressed | 241 | 0.722 | 0.763 | +0.041 |
| resigned | 241 | 0.614 | 0.643 | +0.029 |
| stressed | 273 | 0.740 | 0.689 | -0.051 |

### 1.3 Distress Confusion Matrices (Test)

| model | threshold | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|
| production C=0.1 | 0.5908 | 370 | 92 | 890 | 112 |
| candidate C=0.01 | 0.4997 | 384 | 104 | 878 | 98 |
| candidate C=0.01 | 0.5908 | 363 | 90 | 892 | 119 |

### 1.4 Validation Split (Step 6.1 — 1,306 clips / 17 speakers)

| metric | production C=0.1 | candidate C=0.01 | candidate C=0.003 | split |
|---|---:|---:|---:|---|
| UAR (combined) | 0.6875 | 0.6963 | 0.6942 | val ✅ |
| CREMA unseen UAR | 0.6891 | 0.7019 | 0.6763 | val ✅ |
| Distress recall @ own thr | 0.689 @ 0.5908 | 0.717 @ 0.4997 | 0.708 @ 0.4780 | val ✅ |
| Distress FAR @ own thr | 0.100 @ 0.5908 | 0.100 @ 0.4997 | 0.100 @ 0.4780 | val ✅ |

### 1.5 Out-of-domain human-label evaluation (50 own recordings — **not** the Step 7 test) 🔍

Source: `results/human_label_eval.json` / `.md` (metrics), `results/human_label_diagnostics.json` / `.md` (diagnostics). Frozen production model (C=0.1, threshold 0.5908), inference only: no training, refitting, recalibration or tuning on these clips. 50 recordings, 6 speakers, English 23 / Hindi 27, self-recorded (MP3 source files), labelled blind by **one** annotator (no inter-annotator agreement possible). Six-state metrics use 48 clips (English 22 / Hindi 26) after excluding the 2 `evasive` labels (one per language); all other rows use all 50. The earlier expected count of 51 was incorrect; the verified count is 50. 95% CIs: clip-level bootstrap (B = 2000), likely too narrow because clips cluster by speaker.

| metric | n | production C=0.1 | 95% CI | Step 7 acted test (§1.1) |
|---|---:|---:|---|---:|
| CCC Arousal | 50 | 0.257 | [0.083, 0.409] | 0.6873 |
| Pearson r Arousal | 50 | 0.426 | [0.165, 0.644] | — |
| CCC Valence | 50 | −0.084 | [−0.280, 0.130] | 0.6631 |
| UAR (6-state; 2 `evasive` excluded) | 48 | 0.126 (chance 0.167) | [0.049, 0.215] | 0.7394 |
| 6-state accuracy / Cohen's kappa | 48 | 0.146 / −0.034 | — | — |
| Distress recall vs annotator "perceived distress" | 33 yes | 0.273 | [0.121, 0.432] | 0.768* |
| Distress FAR vs annotator "perceived distress" | 17 no | 0.412 | [0.182, 0.667] | 0.094* |
| Distress recall vs annotator state ∈ {distressed, resigned} | 11 | 0.091 | [0.000, 0.300] | 0.768* |
| Distress FAR vs annotator state ∉ {distressed, resigned} | 39 | 0.385 | [0.239, 0.537] | 0.094* |
| Median top-class probability (model confidence) | 50 | 0.93 | — | 0.90 |

\* Step 7 uses the dataset distress flag; the human-label rows use one annotator's labels. The two references differ (the annotator answered "perceived distress = yes" for every negative state), so the columns are not directly comparable.

**Per-class recall (6-state, annotator labels, 48 clips):** angry 0/7, calm 4/9, cooperative 2/14, distressed 0/5, resigned 1/6, stressed 0/7. On these 48 clips the model predicted calm 24, distressed 16, cooperative 7, resigned 1, and never angry or stressed. (The 2 excluded `evasive` clips were predicted calm 1 and resigned 1, giving calm 25, distressed 16, cooperative 7, resigned 2 over all 50.)

**Confidence ≠ accuracy:** the median top-class probability was 0.93 despite near-chance six-state agreement. This is model confidence, not calibrated prediction correctness.

**Diagnostics (aggregate; `results/human_label_diagnostics.md`):**
- **Domain shift: strongly supported, not proven sole cause.** Median cosine similarity to the nearest training clip: 0.43 (own recordings) vs 0.77 (Step 7 test); 100% of own clips fall below the test set's 5th percentile.
- Recording level about 19 dB higher with about 6 dB lower crest factor (consistent with device AGC/compression). Level-normalising in memory did **not** recover performance (six-state UAR 0.1775), so level alone does not explain the gap.
- Against the speakers' intended (acted) style, the model's UAR is 0.216 (chance 0.20) and the annotator's agreement is 0.38, so annotation subjectivity contributes but is not the only factor.
- Speaker explains more of the distress-score variance than the label does (η² 0.23 vs 0.08; Step 7 test: 0.06 vs 0.54). Only 6 speakers.
- English vs Hindi six-state UAR: 0.089 (English, n = 22) vs 0.120 (Hindi, n = 26). The full set contains 23 English and 27 Hindi recordings; one `evasive` label per language is excluded from six-state metrics. The English recordings are labelled only "EN"; their accent is not documented. **Too small and too confounded with speaker for any language conclusion.**

**Not validated:** real-world distress detection, including borrower calls.

---

## 2. Call-Level Metrics (Simulated)

> **Definitions (source of truth: `results/call_timing_audit.json`, `results/call_timing_audit_report.md`):**
> - **Any-handoff recall** = any handoff in a distress call, even before onset.
> - **Timely recall** = handoff at/after onset.
> - **Early handoff** = handoff before onset (not timely detection; must not be counted as timely).
> - **Miss** = distress call with no handoff at all.
> - **False handoff** = normal call triggering handoff.
>
> Simulated calls are concatenated acted clips (12 non-distress + 4 distress) with a permanent latch; long calls saturate any-handoff metrics. None of these numbers are operational performance. **Historical production-policy audit config was `(smooth_w=1, latch_k=2)`. Currently deployed defaults are `(smooth_w=3, latch_k=3)`** — do not describe `(3,3)` as universally safer or production-validated; its missed-distress rate is higher (see §2.3).

### 2.1 Test Split (Step 7 — 114 calls / 19 speakers)

**Original Step 7 values — INVALID, do not use:**

| model | threshold | any-handoff recall (old def.) | false handoff rate | missed | correct handoff | split | status |
|---|---:|---:|---:|---:|---:|---|---|
| production C=0.1 | 0.5908 | 1.000 | 1.000 | 0 | 1.000 | test | ❌ invalid — see below |
| candidate C=0.01 | 0.4997 | 1.000 | 0.982 | 0 | 1.000 | test | ❌ invalid — see below |

> **Why invalid:** `scripts/evaluation/step7_final_test.py:323` created `eng.new_session(cfg=cfg)` inside the per-second loop, resetting decision state/latch each tick so only the single-tick `thr_extreme` path could latch (and Step 7's own 1 s-window `p_distress` differs from the audit's correct 3 s-window ticks). The original metric also counted pre-onset handoffs as successes. Frozen `results/step7_final_test_results.json` is unchanged.

**Corrected timing replay — historical production `(smooth_w=1, latch_k=2)`, test:**

| config | any-handoff | timely | early | miss | false handoff | median timely delay |
|---|---:|---:|---:|---:|---:|---:|
| production `(1,2)` | 0.982 | 0.561 | 0.421 | 0.018 | 0.702 | 2.49 s |

### 2.2 Validation Split (Step 6.2 — 102 calls / 17 speakers)

Historical Step 6.2 rows below use the **old any-handoff definition** (includes pre-onset); candidate timely splits were not established in the audit and are not claimed here.

| model | threshold | any-handoff recall (old def.) | false handoff rate | missed | split | status |
|---|---:|---:|---:|---:|---|---|
| production C=0.1 | 0.5917 (cal) | 0.941 | 0.667 | 3 | val | ⚠️ old definition |
| candidate C=0.003 | 0.4780 (cal) | 0.961 | 0.569 | 2 | val | ⚠️ old definition |
| candidate C=0.01 | 0.4997 (cal) | 0.941 | 0.569 | 3 | val | ⚠️ old definition |

**Corrected timing replay — historical production `(smooth_w=1, latch_k=2)`, validation:**

| config | any-handoff | timely | early | miss | false handoff | median timely delay |
|---|---:|---:|---:|---:|---:|---:|
| production `(1,2)` | 0.941 | 0.412 | 0.529 | 0.059 | 0.667 | 2.99 s |

### 2.3 Deployed-Now `(smooth_w=3, latch_k=3)` — exploratory replay only

Validation-selected in the call-timing audit; now the deployed defaults. Test replay is **exploratory, not clean independent confirmation**, and must not support production-safety claims. `(5,4)` was also evaluated on test ticks in a superseded first run before the validation selection rule was amended; it was not used for selection.

| split | config | any-handoff | timely | early | miss | false handoff | median timely delay |
|---|---|---:|---:|---:|---:|---:|---:|
| val | `(3,3)` | 0.824 | 0.627 | 0.196 | 0.176 | 0.255 | 5.19 s |
| test (replay, exploratory) | `(3,3)` | 0.895 | 0.807 | 0.088 | 0.105 | 0.175 | 4.70 s |

Note the higher miss rate vs historical `(1,2)` (val `0.176` vs `0.059`; test replay `0.105` vs `0.018`) and longer median timely delay — `(3,3)` trades misses/delay for fewer early/false handoffs on these synthetic replays.

---

## 3. Content-Invariance Metrics (Step 5 — Validation Only)

| approach | val seen UAR | val unseen UAR | val sentence probe | val distress recall | val distress FAR | selection |
|---|---:|---:|---:|---:|---:|---|
| raw `avg_3_9` C=0.1 | 0.6821 | 0.5385 | 0.9973 | 0.602 | 0.067 | baseline |
| centroid erasure (7 dirs) | 0.6750 | 0.5481 | 0.2029 | 0.607 | 0.068 | no gain |
| INLP 6 iter | 0.6715 | 0.5417 | 0.5690 | 0.604 | 0.068 | no gain |
| feature select 256 | 0.6647 | 0.5897 | 0.9973 | 0.618 | 0.077 | — |
| PCA 64 | 0.6756 | 0.5801 | 0.9973 | 0.566 | 0.063 | — |
| **C=0.001 (strong reg)** | 0.6715 | **0.6218** | 0.9973 | 0.470 | 0.038 | **best val** |
| C=0.01 | 0.6897 | 0.5962 | 0.9973 | 0.574 | 0.054 | close 2nd |

**Bootstrap (val, 13 CREMA-unseen speakers):** C=0.001 vs C=0.1 diff +0.083, CI [+0.029, +0.133], 99.9% > 0.  
**Step 6 transfer (combined, seen-restricted):** C=0.003 selected, val unseen UAR +0.064 over baseline.

---

## 4. Telephony Degradation (Step 3 — 180 Test-Split Clips / 19 Speakers)

| condition | CCC_A | CCC_V | UAR | distress_recall | distress_FAR |
|---|---:|---:|---:|---:|---:|
| clean (16 kHz) | 0.698 | 0.654 | 0.728 | 0.750 | 0.117 |
| 8 kHz resample | 0.645 | 0.591 | 0.656 | 0.717 | 0.108 |
| 300–3400 Hz bandpass | 0.574 | 0.558 | 0.578 | 0.700 | 0.233 |
| + G.711 μ-law | 0.573 | 0.546 | 0.583 | 0.717 | 0.233 |
| + noise 20 dB | 0.452 | 0.547 | 0.506 | 0.783 | 0.292 |
| + noise 10 dB | 0.268 | 0.189 | 0.283 | 0.950 | 0.708 |
| + noise 5 dB | 0.258 | 0.052 | 0.261 | 0.933 | 0.617 |
| bandpass + noise 20 + G.711 | 0.453 | 0.534 | 0.522 | 0.817 | 0.308 |
| bandpass + noise 10 + G.711 | 0.274 | 0.186 | 0.283 | 0.967 | 0.692 |
| bandpass + noise 5 + G.711 | 0.258 | 0.053 | 0.261 | 0.933 | 0.608 |

**Streaming check (Step 3):** combined bandpass + noise 10 dB + G.711, upsampled to 16 kHz → 15 speech updates, 0 errors, p95 latency 253 ms. **Native 8 kHz input not yet supported** at Step 3 (added in Step 4).

---

## 5. Streaming & Latency (Step 4 + 6.2)

| model | sample rate | updates | speech updates | engine p95 (ms) | wall p95 (ms) | errors |
|---|---|---:|---:|---:|---:|---:|
| production C=0.1 | 16 kHz | 115 | 115 | 300 | 300 | 0 |
| production C=0.1 | 8 kHz | 115 | 115 | 319 | 319 | 0 |
| candidate C=0.003 | 16 kHz | 115 | 115 | 336 | 336 | 0 |
| candidate C=0.003 | 8 kHz | 115 | 115 | 305 | 305 | 0 |
| candidate C=0.01 | 16 kHz | 115 | 115 | 308 | 308 | 0 |
| candidate C=0.01 | 8 kHz | 115 | 115 | 323 | 323 | 0 |

> Latency measured inside `StreamingSession.feed` (buffer → resample/trim → WavLM → heads → decision). **Not end-to-end application latency** (no network, websocket, audio I/O, frontend).

---

## 6. Fairness (Test Split)

| group | n clips | n speakers | prod UAR | cand UAR | prod distress rec@thr | cand distress rec@thr | status |
|---|---:|---:|---:|---:|---:|---:|---|
| CREMA-D | 1,224 | 15 | 0.740 | 0.754 | 0.804 @ 0.5908 | 0.830 @ 0.4997 | ✅ |
| RAVDESS | 240 | 4 | 0.684 | 0.714 | 0.531 @ 0.5908 | 0.578 @ 0.4997 | ✅ |
| male (RAVDESS) | 120 | 2 | 0.615 | 0.651 | 0.375 @ 0.5908 | 0.406 @ 0.4997 | 🔍 2 spk |
| female (RAVDESS) | 120 | 2 | 0.753 | 0.778 | 0.688 @ 0.5908 | 0.750 @ 0.4997 | 🔍 2 spk |
| unknown (CREMA) | 1,224 | 15 | 0.740 | 0.754 | 0.804 @ 0.5908 | 0.830 @ 0.4997 | ✅ |

Source: `results/step7_final_test_results.json` → `fairness_test` (both models, frozen test split). In this Step 7 grouping, gender is known only for RAVDESS; CREMA-D speakers are `gender_unknown`.

**Separate production-only breakdown** (`results/fairness_breakdown.csv`, from `scripts/evaluation/fairness.py`; same frozen test split and production threshold 0.5908, but CREMA-D demographics joined, so gender covers all 19 test speakers and age covers the 15 CREMA-D speakers):

| group | n clips | n speakers | UAR | distress recall | false-alarm |
|---|---:|---:|---:|---:|---:|
| female (all datasets) | 606 | 8 | 0.8316 | 0.8788 | 0.0662 |
| male (all datasets) | 858 | 11 | 0.6745 | 0.6901 | 0.1132 |
| age <30 (CREMA-D) | 486 | 6 | 0.7750 | 0.8072 | 0.0781 |
| age 30–44 (CREMA-D) | 410 | 5 | 0.7282 | 0.7714 | 0.1111 |
| age 45+ (CREMA-D) | 328 | 4 | 0.7039 | 0.8393 | 0.1528 |

Definitions: UAR = macro recall over the 6 states within the group; distress recall = fraction of `distress_flag=1` clips with p(distressed+resigned) ≥ threshold; false-alarm = same fraction among `distress_flag=0` clips. Speaker counts are unique speakers; clip counts are reported separately. The CREMA-D/RAVDESS rows of the CSV match the Step 7 production rows above exactly (cross-validating both artifacts). **Limitations:** group speaker counts are very small (2–11), so estimates are uncertain; no statistical-significance test was performed and no gap is claimed as significant; **no Indian-language or regional fairness evidence** — coverage is acted English speech only (RAVDESS + CREMA-D), with no race/ethnicity, accent, recording-condition, or language breakdowns.

---

## 7. Safety Regression (All Passing)

| test suite | command | result |
|---|---|---|
| Decision layer safety | `python tests/test_decision_layer.py` | 13/13 PASS (fuzz 800k updates, 20k latched, 0 escapes) |
| Streaming isolation | `python tests/test_streaming_isolation.py` | 2/2 PASS |
| 8 kHz input | `python tests/test_8k_input.py` | 8/8 PASS |

**Latch guarantees verified:** extreme, sustained, NaN, invalid conf, unsure streak, internal error → all permanently latch handoff; calm cannot resume automated actions.

---

## 8. Summary: Evaluated vs Not Attempted

| evaluation | production | candidate C=0.01 | candidate C=0.003 | status |
|---|---|---|---|---|
| Clip-level test (Step 7) | ✅ | ✅ | ❌ | frozen |
| Clip-level val (Step 6.1) | ✅ | ✅ | ✅ | — |
| Call-level test (Step 7) | ❌ invalid | ❌ invalid | ❌ | original 1.000/1.000 invalid (session-reset bug); corrected timing replay in §2.1 |
| Call-level val (Step 6.2) | ⚠️ | ⚠️ | ⚠️ | old any-handoff definition; corrected production timing in §2.2/§2.3 |
| Content invariance (Step 5) | ✅ | ✅ | ✅ | val only |
| Telephony degradation (Step 3) | ✅ | ❌ | ❌ | 180-clip test subset (before Step 7) |
| Streaming latency (Step 4/6.2) | ✅ | ✅ | ✅ | subset |
| Fairness breakdowns (test) | ✅ | ✅ | ❌ | — |
| Safety regression | ✅ | ✅ | ✅ | — |
| Telephony re-run inside Step 7 | ❌ | ❌ | ❌ | not attempted (Step 3 result is the reference) |
| Matched-text pairs (finals) | ✅ | ❌ | ❌ | CREMA-D test, frozen model; `matched_text_report.md` |
| Audio quality gate (finals) | ✅ | ❌ | ✅ thresholds on val | test evaluation; `quality_gate_report.md` |
| Calibration / ECE (finals) | ❌ | ✅ | ❌ | val only (test probabilities not saved); `calibration_report.md` |
| Human-label eval, 50 own English/Hindi recordings (§1.5) | ✅ inference only | ❌ | ❌ | 🔍 single annotator, n=50; near chance |
| Inter-annotator agreement | ❌ | ❌ | ❌ | not possible (one annotator) |
| Real-world / borrower-call evaluation | ❌ | ❌ | ❌ | not attempted |
| Native 8 kHz on test calls | ❌ | ❌ | ❌ | not attempted |

---

## 9. Frozen Artifact Hashes

| artifact | SHA256 |
|---|---|
| `models/wavlm_state.joblib` (prod) | `1823e53b6ae137788a7f6e984910e9586d9b44fd1bf120055eaa0c8fda154e5f` |
| `models/step6_candidate_wavlm_state_C0.01.joblib` | `ad7960b3317b79c977b9d867857295b004ec6a7ba9d69a6c3f43380c15db3dc9` |
| `models/step6_candidate_wavlm_state_C0.003.joblib` | `19c3d70025e14a0a5deee95cf9b68b8173b403f9ac84e4bd725a67d520179c3b` |

---

**All metrics from `results/*.json`. No invented or recalculated values. Step 7 was the single headline held-out test, never tuned on; later frozen-model analyses on test audio are listed in the coverage table. The 50-recording out-of-domain evaluation (§1.5) is separate.**