# FINALS_STATUS — SvaraGuard (Team Decoders)

> **OUTDATED (snapshot from 2026-12-14).** Since then "Balanced" mode was removed
> (Safety-first is the only mode: thr_extreme 0.85, thr_high 0.5908, smooth_w 3,
> latch_k 3), the audio quality gate, matched-text pair test, demo files and ECE were
> added, and the telephony docs were corrected to "test subset". For current numbers see
> `README.md` §7.1–§7.3 and §8.3.

Perfios × Techfest finals, Theme 1, Problem 1. Status as of 2026-12-14.

Repository: `C:\MyProjects\voice-distress`. The code and docs call the system **"Voice Distress Monitor"**; the name "SvaraGuard" does not appear anywhere in the repository.

**How to read this file**
- Every number gives its source: a file path, or "this run" for commands executed while writing this file.
- **NOT FOUND** means the number is not in the repository.
- **NOT DONE** means the feature was not built.
- No code, model or data was changed to produce this file.
- Eval scripts that overwrite tracked `results/` files were **not** re-run. Only the test suite was run (§6).

---

## 1. Project overview

### 1.1 Folder structure (data, audio and weights omitted)

| Path | What it does |
|---|---|
| `app/server.py` | FastAPI server. Serves `GET /` (the UI), the WebSocket `/ws` for streaming, and the HTTP APIs for recording and blind annotation. Binds to 127.0.0.1:8000. |
| `app/index.html` | Single-file dashboard (vanilla JS, **not React**). Pages: Overview, Live, Emotion, Arousal & Valence, Distress & Safety, Decision, Matched-Text, Evaluation & Limitations, Audio & Demo Lab, Record Speech, Blind Annotation, System. |
| `src/streaming.py` | `StreamingEngine` / `StreamingSession`. Frozen WavLM, 3 s rolling window, silence gate, heads, decision call, inactivity timeout. |
| `src/decision_layer.py` | `CallSession` safety controller. Actions, irreversible latch, fail-safe. |
| `src/audit_log.py` | Allow-listed audit events (JSON to stderr). |
| `src/audio_utils.py` | Load, resample and trim silence (16 kHz). |
| `src/recording_store.py` | Consented browser recordings and their blind annotations. |
| `src/imported_store.py` | Blind-annotation adapter for the imported own recordings (own-voice exclusion, fails closed). |
| `scripts/data_prep/` | `build_metadata.py` (speaker-independent splits), `check_data.py`, `extract_features.py` (eGeMAPS), `extract_wavlm.py` (frozen WavLM features). |
| `scripts/training/` | `train_baseline.py` (eGeMAPS baseline), `train_wavlm.py` (production heads). |
| `scripts/evaluation/` | Latency bench, content invariance, Step 5–7 experiments, call simulation and timing audit, fairness, telephony eval, `human_label_eval.py`. |
| `scripts/run_stream.py` | CLI streaming demo and latency check. |
| `tests/` | 9 test files (§6). |
| `import_human_recordings.py` | One-time importer for own recordings. **Do not re-run**: it generates new random IDs. |
| `download_data.sh` | Fetches RAVDESS and CREMA-D from their official sources. |
| `results/` | All metric JSON, CSV and MD reports. |
| `docs/` | `TECHNICAL_REPORT.md`, `RESULTS_SUMMARY.md`, `DATASETS.md`, `KNOWN_LIMITATIONS.md`, `DEMO_SCRIPT.md`. |
| `models/` | `wavlm_{state,arousal,valence}.joblib` (production), two Step 6 candidates, `baseline_*.joblib`. |

### 1.2 Pipeline

| Stage | What is actually implemented | Source |
|---|---|---|
| Audio in | Browser mic, or a file decoded in the browser. Resampled to 16 kHz mono and sent as 1 s float32 chunks over WebSocket. The server also accepts an 8 kHz declaration. | `app/index.html`; `app/server.py` `_validate_start` |
| VAD / windowing | **No real VAD.** An RMS gate skips the model when the new chunk's RMS is below 0.003. The model sees the last **3 s** (rolling window) and needs at least 1 s of audio. Silence is trimmed at 30 dB, and the untrimmed window is used if the trimmed audio is under 0.3 s. | `src/streaming.py:16-18`, the `feed` path |
| Features | **WavLM base-plus, frozen** (`microsoft/wavlm-base-plus`), mean-pooled hidden states. Arousal uses `layer_07`; valence and state use `avg_3_9` (mean of layers 3–9). The encoder is truncated to 9 layers at load time, after checking the outputs are identical. eGeMAPS is used only for the baseline. | `results/wavlm_results.json`; `src/streaming.py:335-367`; `scripts/training/train_wavlm.py` |
| Head | **No adapter and no temporal head.** StandardScaler, then Ridge (α=100) for arousal and valence; StandardScaler, then LogisticRegression (C=0.1, class-balanced) for the 6 states. | `scripts/training/train_wavlm.py:40,45` |
| Confidence | The top-class probability from LogisticRegression. Distress score = P(distressed) + P(resigned). **No calibration**: temperature scaling is NOT DONE. | `src/streaming.py` (feed path) |
| Safety controller | `CallSession`: smoothing (`smooth_w=3`), streak latch (`latch_k=3`), extreme threshold, unsure-streak latch, irreversible handoff. | `src/decision_layer.py` |
| UI | Dashboard with a handoff banner, state timeline, gauges and latency. | `app/index.html` |

### 1.3 Tech stack and environment

| Item | Value | Source |
|---|---|---|
| Python | **3.15.2** | `venv/pyvenv.cfg`; `python --version` (this run) |
| Main libraries | torch 2.15.0, transformers 5.26.0, scikit-learn 1.9.1, numpy 2.5.5, fastapi 0.165.2, uvicorn 0.55.0, opensmile 2.6.0, pandas 3.1.2, soundfile 0.14.0, audioop-lts 0.2.2 | `requirements.txt` |
| Test dependencies | pytest ≥ 8.0, httpx 0.29.0. **pytest is not installed in the venv.** | `requirements-dev.txt`; venv site-packages |
| Hardware | CPU only. The result files record `"device": "cpu"` but **not the CPU model**. The current machine is an Intel Core i5-12450HX with about 11.7 GB RAM; it is assumed, not recorded, that results came from this machine. | `results/streaming_latency.json`; system query (this run) |
| Environment issues | Windows Application Control blocks the `scipy.signal` DLL and librosa `pyin` (numba). This session's human-label diagnostics used numpy replacements. Evaluation scripts use `csv` instead of pandas because of DLL problems. **ffmpeg is not on PATH**, so there is no AMR-NB codec. | `README.md` §6 note; `results/telephony_report.md`; this session |

---

## 2. Minimum viable checklist

| Item | Status | File(s) | Notes |
|---|---|---|---|
| Audio file input + live mic | **DONE** | `app/index.html` (Audio & Demo Lab), `app/server.py` `/ws` | Both stream through the same protocol. Live mic has **not** been verified in a browser this session. |
| Time-resolved arousal/valence (−1…+1) | **DONE** | `src/streaming.py` | One value per 1 s update, clipped to [−1, 1]. The training labels are **proxy** values mapped from emotion categories (§3.3). |
| Discrete state per turn | **PARTIAL** | `src/streaming.py`, `models/wavlm_state.joblib` | Produced **per 1 s update** (3 s window), not per conversational turn. 6 classes; `evasive` is dropped (§3.3). |
| Distress alert + human handoff | **DONE** | `src/decision_layer.py`, `app/index.html` (banner) | |
| Decision layer (4 actions) | **DONE** | `src/decision_layer.py:11-15` | `continue`, `slow_down_and_empathise`, `offer_restructuring`, `handoff_to_human`. |
| Proof that no input escalates after distress | **DONE** | `src/decision_layer.py:85-87`; `tests/test_decision_layer.py` | Fuzz test: 800,000 updates, 0 escapes (this run). |
| Fail-closed behaviour | **DONE** | `src/decision_layer.py`, `src/streaming.py`, `app/server.py` | Low confidence (unsure streak), invalid output, internal error, invalid audio and inactivity timeout all hand off to a human. 21 tests pass (§6). |
| Telephony simulation | **PARTIAL** | `scripts/evaluation/telephony_eval.py`, `results/telephony_report.md` | 8 kHz, 300–3,400 Hz band-pass, real G.711 μ-law, white noise at 20/10/5 dB. **Testing only; not used in training.** AMR-NB **NOT DONE** (no ffmpeg). Ran on a 180-clip **test** subset (see §9). |
| Content invariance: GRL + leakage probe + Whisper | **PARTIAL** | `scripts/evaluation/step5_content_experiment.py`, `results/step5_content_report.md` | GRL branch and linear sentence probe were done (validation only; GRL is not in production). **Whisper comparison: NOT DONE.** |
| Streaming: ≥1 update/s, <500 ms per update on CPU | **DONE** | `results/step6_2_call_safety_report.md`; `results/streaming_latency.json` | One update per 1 s chunk. Engine p95 300 ms at 16 kHz (§5). |
| CCC + UAR on a speaker-independent held-out set + fairness | **DONE** | `results/step7_final_test_report.md`; `results/fairness_breakdown.csv` | 19 unseen speakers, evaluated once. |

---

## 3. Data

### 3.1 Datasets

| Dataset | Clips | Speakers | Language | Labels used | Licence | Used? | Source |
|---|---:|---:|---|---|---|---|---|
| RAVDESS (speech) | 1,440 | 24 (12 M / 12 F) | English (North American) | 8 acted emotions mapped to states and proxy A/V | CC BY-NC-SA 4.0 | Yes: train/val/test | `docs/DATASETS.md` §2.1 |
| CREMA-D | 7,442 | 91 | English | 6 acted emotions mapped to states and proxy A/V | ODbL 1.0 + DbCL 1.0 | Yes: train/val/test | `docs/DATASETS.md` §2.2 |
| IITKGP-SEHSC (Hindi) | — | — | Hindi | — | `[VERIFY]` | **NOT DONE** (not obtained) | `docs/DATASETS.md` §2.5 |
| IEMOCAP | — | — | English | — | `[VERIFY]` | **Not used** in any result | `docs/DATASETS.md` §2.3 |
| MSP-Podcast | — | — | English | — | `[VERIFY]` | **Not used** in any result | `docs/DATASETS.md` §2.4 |
| Own recordings (imported) | 279 (EN 124 / HI 155) | 6 | English (**accent not documented**) + Hindi | 5 intended styles (calm, stressed, angry, distressed, cooperative); 50 blind human labels | Own data, written consent | **Evaluation only** | `docs/DATASETS.md` §2.8; public manifest (aggregate, this run) |
| Own recordings (browser recorder) | 0 audio files currently | — | — | 1 matched sentence, calm vs mildly stressed | Own data, consent required in the UI | **Not used** in any result | `docs/DATASETS.md` §2.7 |

**Own recordings: more detail**
- **Consent:** written informed consent for all 6 participants, as stated by the team and recorded in `docs/DATASETS.md` §2.8. The consent forms are not in the repo, so this was not verified here.
- **Matched-text sentences:** 6 sentence IDs per language (1–6, for both EN and HI), from an aggregate of `manifest_public.csv`.
- **Clip lengths:** 2.23–6.7 s, median 4.1 s.
- **The English accent is not documented.** The data label is only "EN", so "Indian English" cannot be confirmed from the data.

**Marathi / Bhojpuri:** **NOT DONE.** No code, data or docs mention either language; a repo-wide search found 0 hits. The only languages present are EN and HI (`manifest_public.csv` language column).

### 3.2 Splits (speaker-independent; 0 speaker overlap, verified)

| Split | Clips | Speakers | Method | Source |
|---|---:|---:|---|---|
| Train | 6,112 | 79 (63 CREMA + 16 RAVDESS) | RAVDESS actors 1–16; CREMA-D speakers shuffled with seed 42, 70% | `results/step7_final_test_report.md` §1; `scripts/data_prep/build_metadata.py` |
| Val | 1,306 | 17 (13 + 4) | RAVDESS 17–20; CREMA-D 15% | same |
| Test | 1,464 | 19 (15 + 4) | RAVDESS 21–24; CREMA-D 15% | same |

Class counts per split are in `docs/DATASETS.md` §5.

### 3.3 Label mapping (our own proxy; `docs/DATASETS.md` §4, `data/metadata.csv`)

| Source emotion | Arousal | Valence | State | Distress flag |
|---|:-:|:-:|---|:-:|
| neutral | 0.0 | 0.0 | calm | 0 |
| calm | −0.5 | 0.3 | calm | 0 |
| happy | 0.5 | 0.8 | cooperative | 0 |
| sad | −0.5 | −0.6 | resigned | 1 |
| angry | 0.8 | −0.7 | angry | 0 |
| fearful | 0.7 | −0.7 | distressed | 1 |
| disgust | 0.3 | −0.6 | stressed | 0 |
| surprised (RAVDESS only) | 0.7 | 0.3 | stressed | 0 |

- **Dropped:** `evasive`, because no dataset provides it.
- **Merged:** neutral and calm both become `calm`; disgust and surprised both become `stressed`.
- **Arousal/valence** are **mapped from categories**, not dimensional ratings.

### 3.4 Annotation

- **Protocol:** blind web queue. The annotator sees only a random recording ID and a player. Labels: arousal and valence (−1…1), 8 states (6 + `evasive` + `uncertain`), perceived distress (yes/no/uncertain), confidence (0–1), and an optional reason. Own-voice clips are excluded server-side. Source: `src/imported_store.py`, `src/recording_store.py`.
- **Volume:** 50 recordings annotated by **one** annotator.
- **Krippendorff's alpha:** **NOT DONE.** It is impossible with one annotator.

---

## 4. Model and training

| Item | Value | Source |
|---|---|---|
| Encoder | WavLM base-plus, **frozen** (no fine-tuning), mean-pooled per layer to 13×768 | `scripts/data_prep/extract_wavlm.py` |
| Adapter | **NOT DONE** (none) | `scripts/training/train_wavlm.py` |
| Temporal head | **NOT DONE**. Each 3 s window is pooled and classified independently. Temporal behaviour comes only from decision-layer smoothing (`smooth_w=3`). | `src/streaming.py`, `src/decision_layer.py` |
| Heads and losses | Ridge (α=100, squared loss) for arousal (`layer_07`) and valence (`avg_3_9`). LogisticRegression (C=0.1, balanced, cross-entropy) for state (`avg_3_9`). Layers were chosen on val. **No CCC loss.** | `train_wavlm.py:40,45`; `results/wavlm_layer_sweep_val.csv` |
| Gradient reversal | **Experiment only**: 768→128 GELU projection, λ ∈ {0, 0.5, 2.0}, val only. **Not in production.** | `step5_content_experiment.py:218-300`; `results/step5_content_report.md` |
| Candidate head | C=0.01 (Step 6/7). **Not deployed**; production is C=0.1. | `results/step7_final_test_report.md` |
| Speaker normalisation | **NOT DONE**. Only a global StandardScaler fitted on train. | `train_wavlm.py` |
| Calibration | **Temperature scaling NOT DONE.** Only the distress threshold is set on val: the 90th percentile of non-distress val scores (10% val FAR), giving **0.5908**. | `train_wavlm.py:95`; `results/wavlm_results.json` |
| Training command | `python scripts/data_prep/extract_wavlm.py`, then `python scripts/training/train_wavlm.py` | `README.md` §6 |
| Epochs / hyperparameters | No epochs (sklearn solvers). Ridge α=100; LogReg C=0.1, `max_iter=1000`. | `train_wavlm.py` |
| Training time | **NOT FOUND**. README says only that full CPU feature extraction "takes hours". | `README.md` §6 |
| Checkpoints | `models/wavlm_state.joblib` (SHA256 `1823e53b…`), `models/wavlm_arousal.joblib`, `models/wavlm_valence.joblib`; candidate `models/step6_candidate_wavlm_state_C0.01.joblib` (`ad7960b3…`) | `results/step7_final_test_report.md` §1 |

---

## 5. Results

### 5.1 Main table

| Metric | Our value (production C=0.1) | Test set | Baseline (eGeMAPS) | Source |
|---|---|---|---|---|
| CCC arousal | **0.6873** | Step 7 test, speaker-independent, clean | 0.6441 | `results/wavlm_results.json`; `results/baseline_results.json` |
| CCC valence | **0.6631** | same | 0.4121 | same |
| UAR (6-state) | **0.7394** (candidate C=0.01: 0.7554, bootstrap CI [−0.0016, 0.0333] includes 0) | same | 0.5218 | `results/step7_final_test_report.md` §2 |
| Per-class recall | angry 0.809, calm 0.846, cooperative 0.705, distressed 0.722, resigned 0.614, stressed 0.740 | same | NOT FOUND (only the confusion matrix) | `step7_final_test_report.md` §2 |
| Confusion matrix | `results/wavlm_confusion_matrix.csv` (rows = true) | same | `results/baseline_confusion_matrix.csv` | files |
| Distress recall / FAR | **0.768 / 0.094** at threshold 0.5908 (precision 0.801) | same | 0.5415 / 0.1293 at threshold 0.5387 | `step7_final_test_report.md` §2; `baseline_results.json` |
| Call-level timely recall / false handoff | 0.807 / 0.175 with config (3,3), thr_high 0.5908, synthetic concatenated calls | test ticks, 57 / 57 calls | (1,2) config: 0.561 / 0.702 | `results/call_timing_audit_report.md` Part E |
| Matched-text pair test | **not attempted** (UI exists; no saved results) | — | — | — |
| Unseen-sentence UAR | raw 0.5583; C=0.001 0.7028 | Step 5 test, CREMA-D only | — | `results/step5_content_report.md` |
| Sentence leakage probe, no GRL | 0.99884 (chance 0.125) | Step 5 test | — | `results/content_invariance.json` |
| Sentence probe with GRL | ≥0.99 (λ=2.0: 0.9947) | **val only** | — | `step5_content_report.md` Phase 4 |
| Sentence probe after linear erasure | 0.2257 (test) | test | — | `content_invariance.json` |
| Whisper encoder probe | **not attempted** | — | — | — |
| Text-only model UAR | 0.196 (chance 0.167) | NOT FOUND which split (in `content_invariance.json`) | — | `results/content_invariance.json` |
| Fairness, gender | Female 0.8316 UAR / 0.8788 recall / 0.0662 FAR (8 speakers); male 0.6745 / 0.6901 / 0.1132 (11 speakers) | Step 7 test | — | `results/fairness_breakdown.csv` |
| Fairness, age | <30: 0.775 / FAR 0.0781 (6 speakers); 30–44: 0.7282 / 0.1111 (5); 45+: 0.7039 / 0.1528 (4) | Step 7 test (CREMA-D only) | — | same |
| Fairness, language | Own recordings, six-state UAR: EN 0.089 (n=22) vs HI 0.120 (n=26). Too small and confounded with speaker. | Own recordings, one annotator | — | `results/human_label_eval.md` |
| Latency per update | Engine p50 / p95 / max = 255 / **300** / 385 ms (16 kHz); 271 / 319 / 403 ms (8 kHz) | CPU | — | `results/step6_2_call_safety_report.md` §2 |
| Latency (other runs) | Mean 115.7 / p95 157.9 ms (40 updates, `run_stream.py`). Mean 150.1 / p95 175.7 ms at 4 torch threads; p95 852 ms at 2 threads. | CPU | — | `results/streaming_latency.json`; `results/latency_bench.json` |
| Update rate | 1 update per 1 s audio chunk (design) | — | — | `src/streaming.py`, `app/index.html` |
| Telephony vs clean | UAR: clean 0.7278 → 8 kHz + band-pass 0.5778 → + G.711 0.5833 → + 10 dB noise 0.2833 | 180-clip **test** subset, 19 speakers | — | `results/telephony_report.md` |
| Calibration error (ECE) | **not attempted** (no script, no result) | — | — | — |
| Out-of-domain human labels | CCC A 0.257, CCC V −0.084; UAR 0.126 (n=48, chance 0.167); perceived-distress recall 0.273 / FAR 0.412 | 50 own recordings, one annotator, frozen model | — | `results/human_label_eval.md` |
| Commitment credibility / PTP-kept (stretch) | **not attempted** | — | — | No code found |
| Agent-side conduct monitoring (stretch) | **not attempted** | — | — | No code found |

**Notes on the table**
- **Step 7:** the test split was evaluated **once**, with no tuning on it.
- **Call-level metrics** use synthetic concatenated acted clips. They are not operational performance. The original Step 7 call-level 1.000 / 1.000 is **invalid** because of a bug at `step7_final_test.py:323`.
- **Latency:** at 2 threads latency exceeds 500 ms, so the server pins 4 threads (`app/server.py:35`).
- **Human-label evaluation:** see `results/human_label_diagnostics.md` for the domain-shift analysis. Median top-class probability was 0.93, which is confidence, not accuracy.
- **Deployed mode thresholds differ** (§6.1). The call-level row above used thr_high 0.5908 (Safety-first mode). Balanced mode, the UI default, uses thr_high 0.8 and thr_extreme 0.9; that exact (3,3) Balanced config has **no** saved call-level test result.

---

## 6. Safety decision layer

### 6.1 Where it lives and how it works
- **File:** `src/decision_layer.py`, class `CallSession`.
- **Smoothing:** a causal trailing mean of `p_distress` over `smooth_w=3` speech updates.

| Condition | Result | Line |
|---|---|---|
| p ≥ `thr_extreme` | Immediate latch | 106-107 |
| p ≥ `thr_high` for `latch_k=3` consecutive updates | Latch | 108-109 |
| Confidence < `conf_min=0.35` for `unsure_k=3` updates | Latch (fail-safe) | 110-111 |
| Otherwise | `offer_restructuring` / `slow_down_and_empathise` / `continue`, by p, state and arousal/valence | 113-122 |

**Modes** (`app/server.py:43-56`). Both modes pin `smooth_w=3` and `latch_k=3`.

| Mode | thr_extreme | thr_high | Config source |
|---|---:|---:|---|
| Safety-first | 0.85 | 0.5908 | "default (Step 10)" in `results/operating_point.json` |
| Balanced (UI default) | 0.9 | 0.8 | "smooth cap25%" in `results/operating_point.json` |

### 6.2 Code proof of no escalation after distress
- **Structural override** in `CallSession.step`, `src/decision_layer.py:85-87`: `if self._protected and d.action is not Action.HANDOFF_HUMAN: d = Decision(HANDOFF_HUMAN, ...)`. This runs after every policy path, including the exception path (lines 81-84).
- **`_policy`** returns handoff immediately when protected (lines 92-93).
- **`_latch`** sets `_protected = True` permanently (lines 124-126). No method sets it back to `False`.

### 6.3 Fail-closed cases

| Case | Handling | Where |
|---|---|---|
| Low confidence | Unsure streak (3 updates below 0.35) latches handoff | `decision_layer.py:104,110-111` |
| Invalid model output (NaN, out of range) | Latch fail-safe | `decision_layer.py:95-97` |
| Internal error | Latch fail-safe; no stack trace is sent to the client | `decision_layer.py:83-84`; `streaming.py` (feed `except`) |
| Invalid or malformed audio | Latch fail-safe + `invalid_audio` audit event | `src/streaming.py`; `app/server.py` (packet checks) |
| Missing audio / stall | Inactivity timeout of 10 s (`VOICE_DISTRESS_INACTIVITY_TIMEOUT_SEC`) emits a fail-safe interruption | `src/streaming.py:25,158-172` |
| Silence | No model call and no fabricated prediction (`(silence)`) | `src/streaming.py` |

### 6.4 Tests (run during this session)
- **Command:** `./venv/Scripts/python.exe -B <scratchpad>/p4/run_all.py C:/MyProjects/voice-distress`, with `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.
- **Runner:** a custom runner that calls every `test_*` function. It is not pytest, because pytest is not installed.
- **Result: 100 passed, 0 failed, 2 skipped.**
- **Skipped on purpose:** two HTTP tests that write to the real browser recording store.
- **Unchanged project:** the project file tree was identical before and after.

| File | Pass | Skip |
|---|---:|---:|
| test_decision_layer (incl. **fuzz: 800,000 updates, 20,000 sessions latched, 0 escapes**) | 13 | 0 |
| test_fail_closed_audit | 21 | 0 |
| test_decision_defaults | 13 | 0 |
| test_stream_inactivity | 11 | 0 |
| test_8k_input | 8 | 0 |
| test_streaming_isolation | 2 | 0 |
| test_human_recordings | 13 | 1 |
| test_imported_recordings | 13 | 0 |
| test_task42_blind_queue | 6 | 1 |

### 6.5 Audit log
- **Fields** are allow-listed (`src/audit_log.py:31`): timestamp, session_id, event_type, mode, action, reason, p_distress, confidence, fail_safe, latch_active.
- **Events:** session_started, decision_generated, handoff_triggered, fail_safe_triggered, invalid_audio, stream_interrupted, session_ended, processing_error.
- **What it never records:** audio or transcripts.
- **Destination:** stderr only. There is **no log file**.

---

## 7. Demo

| Item | Status |
|---|---|
| Run backend + UI | `.\venv\Scripts\python.exe app\server.py`, then open `http://127.0.0.1:8000`. The first run needs internet to download WavLM. |
| React dashboard | **NOT DONE.** The UI is a single static HTML/JS page served by FastAPI. |
| Live mic | Implemented. **Not verified in a real browser this session.** It is also outside the training domain, so no outcome is guaranteed. |
| File input | Implemented (Audio & Demo Lab → Choose file). Each upload is a new session. |
| Prepared demo WAV (acted calm → sad → fearful → calm) | **NOT FOUND.** `docs/DEMO_SCRIPT.md` says to prepare one; none exists yet. |
| Matched-text pair audio | **NOT FOUND.** The browser store has 0 recordings. Imported own recordings contain the same 6 sentences in different styles, but they are participant data, evaluation only, and no pair has been selected or approved for demo use. |
| Working state | Server code and all 100 runnable tests pass. **Manual browser checks are still pending**: see the 8-test checklist produced this session. |

---

## 8. Reproducibility

| Item | Status |
|---|---|
| README | Exists (`README.md`): setup, download, splits, pipeline stages, launch, API, results, limitations, layout. |
| What the README is missing | Training time and hardware specs; the exact command for each number (partly in `docs/TECHNICAL_REPORT.md` §11); the Balanced vs Safety-first threshold difference; a pytest install note (pytest is not in the venv). |
| Environment files | `requirements.txt` (pinned), `requirements-dev.txt`. No conda or lock file. |

| Number | Command | Writes |
|---|---|---|
| Step 7 clip metrics | `python scripts/evaluation/step7_final_test.py` (**do not re-run**: one-time test) | `results/step7_final_test_*` |
| Baseline / WavLM heads | `python scripts/training/train_baseline.py`; `python scripts/training/train_wavlm.py` | `results/baseline_results.json`, `results/wavlm_results.json`, `models/` |
| Content invariance | `python scripts/evaluation/step5_content_experiment.py --phase all` | `results/step5_*` |
| Telephony | `python scripts/evaluation/telephony_eval.py --per-state 30 --seed 42 --snrs 20 10 5` | `results/telephony_*` |
| Call-level timing | `python scripts/evaluation/call_timing_audit.py` | `results/call_timing_audit*` |
| Fairness CSV | `python scripts/evaluation/fairness.py` | `results/fairness_breakdown.csv` |
| Latency | `python scripts/evaluation/bench_latency.py`; `python scripts/run_stream.py` (streams test clips) | `results/latency_bench.json`; `results/streaming_latency.json` (**overwrites**) |
| Human-label eval | `python scripts/evaluation/human_label_eval.py` (needs the git-ignored local data) | `results/human_label_eval.*` |
| Human-label diagnostics | **Not reproducible from the repo.** The script lived in a temporary scratchpad and is not committed. | `results/human_label_diagnostics.*` |
| Safety tests | `python tests/test_decision_layer.py` (each test file has a `__main__`) | — |

---

## 9. Gaps and limitations

**Missing or not done**
- React dashboard.
- Whisper comparison.
- ECE and temperature scaling.
- Speaker normalisation.
- Adapter and temporal head.
- Telephony used in training (augmentation).
- AMR-NB codec.
- IITKGP-SEHSC, IEMOCAP and MSP-Podcast.
- Marathi and Bhojpuri.
- `evasive` state.
- Krippendorff's alpha (one annotator).
- Matched-text pair results.
- A prepared demo WAV.
- Stretch goals: PTP credibility and agent-conduct monitoring.
- Per-turn segmentation (updates are per 1 s window).
- A real VAD (only an RMS gate).

**Inconsistencies and bugs found**
1. **Telephony split mismatch.** `telephony_eval.py:151` filters `split == "test"`, and `results/telephony_report.md` says "held-out test audio, 19 speakers". But README §5, `docs/DATASETS.md` §5.1/§6, `docs/RESULTS_SUMMARY.md` §4 and `docs/TECHNICAL_REPORT.md` say **"180 val clips"**. Telephony was therefore evaluated on a **test** subset, in addition to Step 7's single test evaluation. The docs need correcting.
2. **Step 7 call-level 1.000 / 1.000 is invalid**: bug at `step7_final_test.py:323`. Already documented and superseded.
3. **Different mode thresholds.** Balanced mode (UI default) uses thr_high 0.8 / thr_extreme 0.9, not 0.5908. There is no audited call-level test for that exact config.
4. **Hard-coded values:**
   - `WIN_SEC=3.0`, `MIN_SEC=1.0`, `SILENCE_RMS=0.003` (`src/streaming.py:16-18`)
   - `thr_low = thr*0.5`, marked "placeholder" in a code comment (`decision_layer.py:35`)
   - 4 torch threads (`server.py:35`)
   - Evaluation-page numbers are typed into `app/index.html`
5. **Human-label diagnostics script is not in the repo**: it was a scratchpad file.
6. **Nothing from the recent work is committed.** 11 modified and 7 untracked files (`git status`), including `src/imported_store.py`, the new tests and the results.

**Honest limitations**
- **Acted speech, not real calls.**
- **Proxy arousal/valence labels.**
- **Did not transfer to own recordings:** six-state UAR on 50 own EN/HI recordings was near chance (0.126). Diagnostics strongly support domain shift (nearest-training similarity 0.43 vs 0.77), but it is not proven to be the only cause.
- **Confidence ≠ accuracy:** median top-class probability was 0.93.
- **Tiny Indian-language evidence:** 50 labelled clips, 6 speakers, 1 annotator. The English accent is undocumented.
- **Content is still decodable** (probe 0.99884), so lexical independence cannot be claimed.
- **Small fairness groups:** 4–11 speakers per group.
- **Not production-ready:** no real telephony, CRM or authentication.

---

## 10. Summary: top 5 things to fix or complete before the finals

1. **Run the manual browser checks**: server, mic, file upload with the handoff latch, Evaluation page, Blind Annotation (mapped and unmapped). Then **commit** the reviewed work. Nothing recent is committed.
2. **Prepare the demo assets**: one WAV of held-out acted clips in the order calm → sad → fearful → calm, and a matched-text pair only if a consented, approved pair exists. Rehearse and narrate only what happens.
3. **Fix the telephony split wording** in all 4 docs (it was a test subset, not val). Decide which mode to demo, and state its thresholds in the report: Balanced (thr_high 0.8) or Safety-first (thr_high 0.5908, the audited config).
4. **Write the 6-page report from the numbers above.** Keep the Step 7 results and the 50-recording out-of-domain evaluation separate, and list the gaps (Whisper, ECE, temperature scaling, AMR-NB, React, Marathi/Bhojpuri, stretch goals) as future work.
5. **Commit the human-label diagnostics script** into `scripts/evaluation/` so that `results/human_label_diagnostics.*` is reproducible. Optionally, add an ECE computation for the report if time allows. That is a new script and needs approval.
