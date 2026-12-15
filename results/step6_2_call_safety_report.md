# Step 6.2 — Isolated Call-Level Safety & Streaming Comparison

**Evaluation only.** No model deployed, no held-out test split used, no production files modified. Three models compared in isolated in-memory instances:

| model | artifact | thr_high (calibrated Step 6.1) | thr_low | thr_high (fixed 0.5908) |
|---|---|---|---|---|
| production C=0.1 | `models/wavlm_state.joblib` | 0.5917 | 0.2959 | 0.5908 |
| candidate C=0.003 | `models/step6_candidate_wavlm_state_C0.003.joblib` | 0.4780 | 0.2390 | 0.5908 |
| candidate C=0.01 | `models/step6_candidate_wavlm_state_C0.01.joblib` | 0.4997 | 0.2498 | 0.5908 |

All other decision-layer parameters identical (thr_extreme=0.85, latch_k=2, conf_min=0.35, unsure_k=3, smooth_w=1, angry_arousal=0.5). SHA256 hashes of all three artifacts verified unchanged before and after.

## 1. Call-level distress detection (validation calls, existing simulate_calls.py protocol)

Validation split only (seed 7, 3 normal + 3 distress calls per speaker where possible).
102 calls total (51 normal / 51 distress) from **17 speakers** (13 CREMA, 4 RAVDESS).
Features cached from a single feature pass through the real `StreamingEngine._feed` path (buffer/resample/trim/WavLM/heads) — verified tick-by-tick against live `eng.feed()` on two calls (max p_distress diff 0.0, all state/action/speech/t matched).

| model | threshold mode | call distress recall | false handoff rate (normal) | missed distress calls (of 51) | overall call accuracy (TP+TN)/all |
|---|---|---|---|---|---|
| production C=0.1 | calibrated | **0.941** | 0.667 | 3 | 0.637 |
| production C=0.1 | fixed 0.5908 | **0.941** | 0.667 | 3 | 0.637 |
| candidate C=0.003 | calibrated | **0.961** | **0.569** | 2 | 0.696 |
| candidate C=0.003 | fixed 0.5908 | 0.941 | **0.529** | 3 | **0.706** |
| candidate C=0.01 | calibrated | 0.941 | **0.569** | 3 | 0.686 |
| candidate C=0.01 | fixed 0.5908 | 0.922 | **0.510** | 4 | **0.706** |

Calibrated thresholds (Step 6.1 FAR-matched) differ substantially across models; the fixed production threshold 0.5908 is **not** calibrated for the candidates and is shown separately. False handoff rate is high in all rows because the call construction uses a single 4-clip distress tail after 12 normal clips, and the decision layer's hysteresis (latch_k=2, smooth_w=1) causes handoff to persist — a normal call that briefly crosses thr_high triggers a handoff that cannot be reversed. This is a protocol/simulation artifact, not a model property; the absolute numbers are therefore **not** operational false-alarm estimates. Relative comparisons across models on the *same* calls are informative.

**Side-by-side at calibrated thresholds:**
- C=0.003 gains +2.0 pp recall (0.941→0.961) and reduces false handoff rate −9.8 pp (0.667→0.569) vs production.
- C=0.01 matches production recall (0.941) and matches C=0.003 on false handoff rate (0.569).
- Missed distress calls: C=0.003 misses 2 (both crema_1074_d1, crema_1082_d1); production and C=0.01 miss 3 each (including crema_1082_d2).
- Overall call accuracy improves from 0.637 → 0.696 (C=0.003 cal) and 0.706 (C=0.003 fixed / C=0.01 fixed).

**Important:** Per-call metrics aggregate speech-update actions (continue, slow_down_and_empathise, offer_restructuring, handoff_to_human). The simulated calls are concatenated acted clips — **not natural conversational audio** — and the fixed handoff latch causes all post-handoff updates to count as handoff, inflating the handoff action share.

## 2. Streaming latency (isolated 16 kHz / native 8 kHz sessions)

Subset: first two speakers' normal+distress calls (4 calls × 2 speakers = 115 1-second updates each). Engine head swapped in-memory between models; real `eng.feed()` invoked. Latency measured inside `StreamingSession.feed` (buffer → resample/trim → WavLM inference → heads → decision); wall time includes in-process call overhead. **Neither is application end-to-end latency** (no network, websocket, audio loading, frontend).

| model | sample rate | updates | speech updates | engine latency p50 / p95 / p99 / max (ms) | wall latency p50 / p95 / p99 / max (ms) |
|---|---|---|---|---|---|
| production C=0.1 | 16 kHz | 115 | 115 | 255 / **300** / 334 / 385 | 255 / **300** / 334 / 385 |
| production C=0.1 | 8 kHz | 115 | 115 | 271 / **319** / 354 / 403 | 271 / **319** / 354 / 403 |
| candidate C=0.003 | 16 kHz | 115 | 115 | 277 / **336** / 371 / 420 | 277 / **336** / 371 / 420 |
| candidate C=0.003 | 8 kHz | 115 | 115 | 262 / **305** / 344 / 393 | 262 / **305** / 344 / 393 |
| candidate C=0.01 | 16 kHz | 115 | 115 | 258 / **308** / 342 / 390 | 258 / **308** / 342 / 390 |
| candidate C=0.01 | 8 kHz | 115 | 115 | 274 / **323** / 357 / 405 | 274 / **323** / 357 / 405 |

**Observations:**
- All latencies are inline (p95 300–336 ms at 16 kHz; 8 kHz adds ~20–25 ms p95).
- C=0.003 at 16 kHz is ~36 ms slower p95 than production; at 8 kHz it is ~14 ms *faster*.
- No errors in any run.
- Concurrent test (3 sessions, production head, 16 kHz): all 3 isolated sessions ran correctly with latencies matching single-session runs.

## 3. Safety latch verification (each candidate config, unmoved decision logic)

The exact same structural latch (`_protected` flag forces all subsequent non-handoff actions to `HANDOFF_HUMAN`) was exercised under each model's calibrated cfg.

| check | production C=0.1 | candidate C=0.003 | candidate C=0.01 |
|---|---|---|---|
| extreme p_distress → calm cannot resume | PASS | PASS | PASS |
| sustained ≥thr_high × latch_k → calm cannot resume | PASS | PASS | PASS |
| invalid NaN p_distress → latches & stays | PASS | PASS | PASS |
| invalid confidence type → latches & stays | PASS | PASS | PASS |
| unsure streak (low conf) × unsure_k → latches & stays | PASS | PASS | PASS |
| thr_extreme unchanged (0.85) | PASS | PASS | PASS |
| latch_k unchanged (2) | PASS | PASS | PASS |

No candidate bypasses or weakens the irreversible handoff latch. All 13 existing decision-layer safety tests pass (`test_decision_layer.py` — fuzz 800k updates, 0 escapes).

## 4. Regression suites

- `test_decision_layer.py`: **ALL 13 SAFETY TESTS PASSED** (fuzz 800,000 updates, 20,000 sessions latched, 0 escapes).
- `test_streaming_isolation.py`: **ALL 2 SESSION ISOLATION TESTS PASSED**.
- `test_8k_input.py`: **ALL 8 8KHZ INPUT TESTS PASSED** (16 kHz back-compat, 8 kHz valid 16 kHz input, chunk continuity, incomplete chunks, reset isolation, mixed rates, invalid rate rejection, WebSocket 8 kHz + legacy).

## 5. Limitations & caveats

- **Validation-only**: held-out test split never used; thresholds calibrated on Step 6.1 validation FAR cap (production model's val FAR = 0.1002).
- **Call protocol artifact**: false handoff rates are dominated by the simulated call construction (concatenated acted clips with persistent latch). Do not interpret as operational FAR.
- **Concatenated acted clips**: not natural conversational calls — no turn-taking, disfluencies, background noise, or speaker overlap.
- **Threshold mode**: candidates' primary thresholds are the validation-calibrated Step 6.1 values; the fixed 0.5908 is shown for comparability but is not calibrated for them.
- **Latency scope**: measured inside `StreamingSession.feed`; does not include audio capture, network, websocket, or frontend rendering.
- **Speaker counts**: only 17 val speakers (13 CREMA + 4 RAVDESS); intervals would be rough.
- **Hashes**: all three artifacts unchanged before/after; production `wavlm_state.joblib` SHA256 `1823e53b…154e5f`, candidate C=0.003 `19c3d700…179c3b`, candidate C=0.01 `ad7960b3…15db3dc9`.

## Conclusion

On the identical validation calls and feature path, both full-training candidates **do not degrade** the production model's call-level safety behaviour:
- Calibrated recall is matched (C=0.01) or improved (C=0.003 +2 pp).
- False handoff rate is reduced by 9–10 pp (C=0.003/C=0.01) at calibrated thresholds.
- All decision-layer latch protections hold identically for all three configs.
- Streaming latency is comparable (p95 300–336 ms at 16 kHz; native 8 kHz path adds ~20 ms).
- Existing regression suites (13 safety + 2 isolation + 8 kHz input) pass unchanged.

This is an evaluation, not a deployment recommendation. Any adoption would require threshold recalibration to an operational FAR on a frozen validation set, a single test-set evaluation, and production retraining of the state head at the chosen C.

## Files created / modified

Created: `step6_2_call_safety_eval.py`, `results/step6_2_call_safety_results.json`, `results/step6_2_call_safety_report.md`. Modified: **none** of the existing production, Step 5, Step 6, or Step 6.1 files.

**Confirmed**: Production model and inference pipeline untouched; candidates evaluated in isolated in-memory instances only.
