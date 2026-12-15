# Technical Report — SvaraGuard

**Perfios × IIT Bombay Techfest 2026, Problem 1: Agentic AI in BFSI**  
**Maximum 6-page format** (this document ≈ 5.5 pages at 11pt)

---

## 1. Motivation & Problem Formulation

Debt-collection calls can escalate psychological stress for borrowers. Regulatory guidance (RBI, DPDP Act 2023) requires lenders to detect vulnerability and route distressed borrowers to human agents. Current systems rely on transcripts (ASR + NLP), which introduce latency, privacy risk, and language-dependence.

**Objective:** A real-time, voice-only distress monitor that:
- Operates on streaming audio (no transcripts).
- Outputs arousal, valence, discrete state, and a distress score.
- Triggers an **irreversible human handoff** when sustained distress is detected.
- Aims to generalise to unseen speakers, sentences, and telephony degradations. *Outcome:* shown for unseen speakers **within the two acted corpora** (§5), with partial robustness to new sentences (§6) and degradations (§7); performance did **not** transfer to 50 own recordings (§5.3).

**Constraints:** No real customer data; only public / consented datasets; frozen test-set evaluation once.

---

## 2. Data & Preprocessing

### 2.1 Datasets (public, acted English speech)
| dataset | clips | speakers | sentences | emotions |
|---|---:|---:|---:|---:|
| RAVDESS | 1,440 | 24 (12 M / 12 F) | 2 | 8 |
| CREMA-D | 7,442 | 91 | 12 | 6 |
| **Total** | **8,882** | **115** | — | — |

**Licences:** RAVDESS CC BY-NC-SA 4.0; CREMA-D ODbL 1.0 + DbCL 1.0. No real customer data.

### 2.2 Speaker-Independent Splits
- RAVDESS: actors 1–16 train / 17–20 val / 21–24 test.
- CREMA-D: shuffled seed 42 → 70 / 15 / 15.
- **Zero speaker overlap** enforced by `assert` in `scripts/data_prep/build_metadata.py`.

| split | clips | speakers |
|---|---:|---:|
| train | 6,112 | 79 |
| val | 1,306 | 17 |
| test | 1,464 | 19 |

### 2.3 Proxy Labels (our design choice)
Arousal/valence derived from emotion names (not human-rated):

| emotion | arousal | valence | state | distress |
|---|---:|---:|---|---:|
| neutral | 0.0 | 0.0 | calm | 0 |
| calm | -0.5 | 0.3 | calm | 0 |
| happy | 0.5 | 0.8 | cooperative | 0 |
| sad | -0.5 | -0.6 | resigned | 1 |
| angry | 0.8 | -0.7 | angry | 0 |
| fearful | 0.7 | -0.7 | distressed | 1 |
| disgust | 0.3 | -0.6 | stressed | 0 |

`evasive` state dropped (no public data). Distress flag = 1 for {sad, fearful}.

### 2.4 Preprocessing
- Audio → 16 kHz mono → 30 dB silence trim → max 6 s.
- WavLM Base+ (`microsoft/wavlm-base-plus`), frozen.
- Mean-pooled hidden states: 13 layers × 768-d per clip.

---

## 3. Model Architecture & Training

### 3.1 Feature Representation
Layer sweep on val → **`avg_3_9`** (mean of layers 3–9) for state/valence; **`layer_07`** for arousal.

### 3.2 Heads (trained on train split, selected on val)
| head | algorithm | input | key hyperparam |
|---|---|---|---|
| Arousal | Ridge | layer_07 | α=100 |
| Valence | Ridge | avg_3_9 | α=100 |
| State | LogisticRegression | avg_3_9 | C=0.1 (prod) / 0.01 (cand) |

All heads use `StandardScaler` fitted on **train only**. Class weights = `balanced`.

### 3.3 Distress Score & Threshold
`score = P(distressed) + P(resigned)`.  
Threshold = 90th percentile of non-distress scores on **val** → **0.5908** (production).  
Candidate C=0.01 uses its own val-calibrated threshold **0.4997**.

### 3.4 Decision Layer (safety-critical)
`CallSession` with thresholds: `thr_extreme=0.85`, `thr_high`, `thr_low=0.5·thr_high`, `latch_k=3`, `smooth_w=3` (deployed defaults per validation audit `results/call_timing_audit_report.md` — higher missed-distress rate than the former (1,2); see audit), `conf_min=0.35`, `unsure_k=3`.  
Actions: `continue`, `slow_down_and_empathise`, `offer_restructuring`, `handoff_to_human`.  
**Structural latch:** once `protected=True`, only `handoff_to_human` can be emitted (final line in `step()`). Verified by fuzz (800k updates, 0 escapes).

---

## 4. Evaluation Protocol & Metrics

- **Val only** for all selection, thresholds, hyperparameters.
- **Test (1,464 clips / 19 speakers) used exactly once** — Step 7.
- **Clip-level:** CCC (arousal/valence), UAR (6-state), per-class recall, distress recall/FAR/precision @ calibrated thresholds.
- **Call-level:** simulated from concatenated clips (12 non-distress + 4 distress), same decision layer, same thresholds. Report with timing definitions — any-handoff (incl. pre-onset) vs timely (at/after onset) vs early (before onset) vs miss vs false handoff (`results/call_timing_audit.json`). Historical production-policy config `(smooth_w=1, latch_k=2)`; deployed defaults now `(smooth_w=3, latch_k=3)`. Original Step 7 call-level `1.000 / 1.000` is invalid (fresh session per tick at `scripts/evaluation/step7_final_test.py:323`); see `RESULTS_SUMMARY.md` §2.
- **Content invariance:** sentence-probe accuracy, linear/INLP erasure, feature selection, PCA, adversarial GRL — val-only selection, bootstrap.
- **Telephony degradation:** 8 kHz, 300–3400 Hz FIR, G.711, additive noise (20/10/5 dB SNR) — offline on a 180-clip subset of the held-out test split (19 speakers; before Step 7; no retraining or threshold change).
- **Fairness:** gender (RAVDESS only), dataset (CREMA-D vs RAVDESS).
- **Safety regression:** fuzz, isolation, 8 kHz input, latch guarantees.
- **Out-of-domain human-label evaluation (after Step 7, separate from it):** frozen production model, inference only, on 50 own English/Hindi recordings labelled blind by one annotator; clip-level bootstrap CIs; aggregate diagnostics (`results/human_label_eval.md`, `results/human_label_diagnostics.md`).

---

## 5. Baseline vs Candidate Results

### 5.1 Production Baseline (C=0.1, threshold 0.5908)

| metric | test |
|---|---:|
| CCC Arousal | 0.6873 |
| CCC Valence | 0.6631 |
| UAR (6-state) | 0.7394 |
| Distress recall | 0.768 |
| Distress FAR | 0.094 |
| Distress precision | 0.801 |
| UAR CREMA-D | 0.7403 |
| UAR RAVDESS | 0.6840 |

### 5.2 Candidate C=0.01 (threshold 0.4997) — Held-out Test (Step 7, frozen)

| metric | test |
|---|---:|
| CCC Arousal | 0.6873 (frozen) |
| CCC Valence | 0.6631 (frozen) |
| **UAR (6-state)** | **0.7554** |
| **Distress recall @ 0.4997** | **0.797** |
| **Distress FAR @ 0.4997** | **0.106** |
| Distress recall @ 0.5908 | 0.753 |
| Distress FAR @ 0.5908 | 0.092 |
| UAR CREMA-D | 0.7544 |
| UAR RAVDESS | 0.7144 |

**Speaker-cluster bootstrap (19 test speakers, 2000 reps):** UAR diff +0.0163, 95% CI [−0.0016, +0.0333], 96.2% positive. **CI includes 0; not statistically conclusive.**

### 5.3 Out-of-domain human-label evaluation (50 own recordings, production model)

Frozen production model, inference only; 50 recordings, 6 speakers (English 23 / Hindi 27), self-recorded (MP3 source files), one blind annotator. Six-state metrics use 48 clips (English 22 / Hindi 26; the 2 `evasive` labels are excluded). This is separate from, and not comparable one-to-one with, the Step 7 acted test.

| metric | own recordings (95% CI) | Step 7 acted test |
|---|---:|---:|
| CCC Arousal | 0.257 [0.083, 0.409] | 0.6873 |
| CCC Valence | −0.084 [−0.280, 0.130] | 0.6631 |
| UAR (6-state, n=48: EN 22 / HI 26; chance 0.167) | 0.126 [0.049, 0.215] | 0.7394 |
| Distress recall / FAR vs annotator's perceived distress | 0.273 / 0.412 | 0.768 / 0.094 (dataset flag) |

The model's median top-class probability was **0.93** (0.90 on the acted test) despite near-chance six-state agreement: this is model confidence, **not** calibrated prediction correctness. Diagnostics **strongly support domain shift** as a major factor (all 50 clips lie outside the test set's 5th percentile of nearest-training similarity: median cosine 0.43 vs 0.77; level normalisation alone did not help). Annotation subjectivity (single annotator; agreement with intended acted style 0.38), speaker/device effects and acting style also plausibly contribute; with n = 50 they cannot be separated, and domain shift is not claimed to be the sole cause.

---

## 6. Content-Invariance Experiment (Step 5)

- **Sentence probe on frozen `avg_3_9`:** 0.997–0.999 across all layers (raw WavLM value 0.99884, `results/content_invariance.json`) → lexical content fully decodable.
- **Linear erasure (centroid SVD, 7 dirs):** probe 0.997 → 0.20, but unseen UAR unchanged (+0.01 val, +0.003 test).
- **INLP (iterative):** probe remains 0.57–0.83; no gain.
- **Adversarial GRL (λ≤2.0):** probe ≥0.99; fails to remove content.
- **What works:** Stronger head regularisation (C=0.001 → 0.01). Val unseen UAR +0.083, test +0.145. **Not lexical independence** — representation still encodes content; head learns not to exploit it.

---

## 7. Telephony Degradation (Step 3)

| condition | CCC_A | CCC_V | UAR | distress_recall | distress_FAR |
|---|---:|---:|---:|---:|---:|
| clean (16 kHz) | 0.698 | 0.654 | 0.728 | 0.750 | 0.117 |
| 8 kHz resample | 0.645 | 0.591 | 0.656 | 0.717 | 0.108 |
| 300–3400 Hz bandpass | 0.574 | 0.558 | 0.578 | 0.700 | 0.233 |
| + G.711 μ-law | 0.573 | 0.546 | 0.583 | 0.717 | 0.233 |
| + noise 20 dB | 0.452 | 0.547 | 0.506 | 0.783 | 0.292 |
| + noise 10 dB | 0.268 | 0.189 | 0.283 | 0.950 | 0.708 |
| + noise 5 dB | 0.258 | 0.052 | 0.261 | 0.933 | 0.617 |

**No claim of full telephony compatibility.** Real telephony adds codec, packet loss, overlap — not simulated.

---

## 8. Streaming & Safety Architecture

- **StreamingEngine** shares frozen WavLM/heads; **StreamingSession** per WebSocket (buffer, time, decision state, resampling state for 8 kHz).
- **Thread pool** (4 workers, 4 torch threads each) for inference isolation.
- **Latency (engine-reported, 16 kHz):** p50 255 ms, p95 300 ms, max 385 ms on 115 updates.
- **Native 8 kHz input:** per-session raw buffer → whole-window resample → 16 kHz for model. Verified continuity, no sample loss.
- **Safety latch** verified: extreme, sustained, NaN, low-conf, internal-error all permanently latch handoff; calm cannot resume.
- **Regression:** 13 safety tests, 2 isolation tests, 8 8kHz tests — all pass.

---

## 9. Fairness Analysis (Test Split)

| group | n | speakers | prod UAR | cand UAR | prod distress rec@thr | cand distress rec@thr |
|---|---:|---:|---:|---:|---:|---:|
| CREMA-D | 1,224 | 15 | 0.740 | **0.754** | 0.804 | 0.830 |
| RAVDESS | 240 | 4 | 0.684 | **0.714** | 0.531 | 0.578 |
| male (RAVDESS) | 120 | 2 | 0.615 | **0.651** | 0.375 | 0.406 |
| female (RAVDESS) | 120 | 2 | 0.753 | **0.778** | 0.688 | 0.750 |

Source: `results/step7_final_test_results.json` → `fairness_test`. In this grouping CREMA-D gender is unknown (not joined); thresholds are production 0.5908 / candidate 0.4997.

**Separate production-only breakdown** (`results/fairness_breakdown.csv`, `scripts/evaluation/fairness.py`, same test split + production threshold, CREMA-D demographics joined): female 8 speakers/606 clips — UAR 0.8316, distress recall 0.8788, false-alarm 0.0662; male 11/858 — UAR 0.6745, recall 0.6901, false-alarm 0.1132; age <30: 6 speakers/486 clips, false-alarm 0.0781; 30–44: 5/410, 0.1111; 45+: 4/328, 0.1528. Its dataset rows match the production rows above. Definitions: UAR = macro recall (6 states) within group; distress recall/false-alarm = fraction of distress-flagged / non-distress clips with p(distressed+resigned) ≥ 0.5908.

**Limitations:** RAVDESS only 2M/2F test speakers; CSV gender/age groups have only 4–11 speakers, so estimates are uncertain and **no gap is claimed as statistically significant** (no test performed); **no Indian-language or regional fairness evidence.**

---

## 10. Limitations, Ethics, Privacy & Future Work

### Limitations
1. **Acted speech, not real calls** — subtle, noisy, spontaneous borrower speech not represented.
2. **Proxy labels** — arousal/valence from emotion mapping, not human-rated.
3. **Content not removed** — sentence probe approximately 0.999 (0.99884) on frozen features; candidate reduces head reliance only.
4. **No validated Indian English/Hindi** — 50 own English/Hindi recordings were evaluated (§5.3) and performance was near chance; the slices (23 EN / 27 HI clips; 22 / 26 in six-state metrics; accent of the English recordings not documented) are too small and too confounded with speaker for language conclusions. IITKGP-SEHSC not obtained.
5. **Small demographic samples** — no subgroup claims.
6. **Telephony degradation** — real codecs, packet loss, overlap not simulated.
7. **Simulated calls** — concatenated acted clips + permanent latch saturate any-handoff metrics (pre-onset handoffs counted under the old definition). Corrected timing replay, historical production `(1,2)`: test timely `0.561` / early `0.421` / false `0.702` (val timely `0.412` / early `0.529` / false `0.667`). Original Step 7 `1.000 / 1.000` invalid (fresh-session-per-tick bug, `step7_final_test.py:323`). Not operational; see `results/call_timing_audit_report.md`.
8. **No real telephony / CRM / human-review integration** — demo only.
9. **Out-of-domain generalisation not achieved** — near chance on own recordings (§5.3); real-world distress detection, including borrower calls, is not validated.
10. **Confidence is not accuracy** — median top-class probability 0.93 on own recordings despite near-chance six-state agreement; this is model confidence, not calibrated prediction correctness.
11. **Single annotator** — the 50 human labels come from one person; no inter-annotator agreement.

### Ethics & Privacy
- Emotion inference from voice = sensitive processing (DPDP Act 2023).
- Only public / consented / synthetic data used.
- Distress → mandatory human handoff; decision layer never escalates pressure.
- No personal identifiers in metadata.

### Future Work
- Collect real conversational Indian English/Hindi with consent.
- Domain-robust training or adaptation (multi-corpus, device/level variation, in-domain data), evaluated on **new** held-out data — not on the 50 annotated clips.
- Multiple annotators per clip to measure agreement.
- Human-rated dimensional labels (IEMOCAP, MSP-Podcast).
- Stronger content-invariance (adversarial on representation, not just head).
- Real telephony integration (SIP, WebRTC) with jitter buffer, VAD.
- Operational false-alarm calibration on field data.
- Privacy-preserving on-device inference (quantised WavLM).

---

## 11. Reproducibility

All scripts, configs, and frozen artifacts in repo. Key commands:

```bash
# Final test evaluation (Step 7)
python scripts/evaluation/step7_final_test.py

# Content invariance (Step 5)
python scripts/evaluation/step5_content_experiment.py --phase all

# Telephony degradation (Step 3)
python scripts/evaluation/telephony_eval.py --per-state 30 --seed 42

# Out-of-domain human-label evaluation (needs the git-ignored local recordings)
python scripts/evaluation/human_label_eval.py

# Safety regression
python tests/test_decision_layer.py
python tests/test_streaming_isolation.py
python tests/test_8k_input.py
```

Frozen artifacts: `models/wavlm_state.joblib` (prod), `models/step6_candidate_wavlm_state_C0.01.joblib` (cand). Hashes recorded in Step 7 JSON.

---

**End of Technical Report** (≈5.5 pages at 11pt)