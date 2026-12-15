# SvaraGuard — Perfios × IIT Bombay Techfest 2026 (P1)

**Problem Statement:** Real-time detection of vocal distress from borrower speech during collection calls, without transcripts or ASR.

---

## 1. Problem & Objective

Debt-collection calls can escalate stress for borrowers. This project builds a **voice-only distress monitor** that:

- Runs in real time on streaming audio (WebSocket → FastAPI → WavLM → heads → decision layer).
- Outputs **arousal**, **valence**, **discrete state** (calm / stressed / angry / distressed / resigned / cooperative).
- Computes a **distress score** = P(distressed) + P(resigned); triggers **human handoff** when sustained.
- **No transcripts or ASR** — the model processes audio only. Lexical information may still be encoded in the frozen WavLM features (Step 5 sentence probe 0.9988), so no claim of content independence is made.

> **Hackathon context:** Perfios × IIT Bombay Techfest 2026, Problem 1 "Agentic AI in BFSI".

---

## 2. System Architecture

```
┌─────────────┐     WebSocket      ┌──────────────┐     ┌────────────────┐
│  Browser UI │ ──── audio (f32) ──▶ │  FastAPI     │ ──▶ │ StreamingEngine│
│ (localhost) │ ◀── JSON (state,   │  (app/server)│     │  (WavLM + heads)│
└─────────────┘     distress,      └──────────────┘     └───────┬────────┘
                                                                  │
                                              ┌───────────────────┘
                                              ▼
                                      ┌─────────────────┐
                                      │ Decision Layer  │
                                      │ (safety latch,  │
                                      │  handoff rules) │
                                      └────────┬────────┘
                                               │
                                               ▼
                                      ┌─────────────────┐
                                      │  Frontend / CRM │
                                      │  (handoff alert)│
                                      └─────────────────┘
```

> There is **no SIP, telephony or CRM integration**. Audio comes from the browser UI (microphone or uploaded file) on localhost; the "handoff alert" is the browser UI's handoff banner.

**Key components:**

| component | location | purpose |
|---|---|---|
| `StreamingEngine` | `src/streaming.py` | Owns frozen WavLM (`microsoft/wavlm-base-plus`), arousal/valence regression heads, state classification head. Per-session buffer & resampling (16 kHz / 8 kHz). |
| `StreamingSession` | `src/streaming.py` | Per-connection mutable state (buffer, time, `CallSession`). Isolated from other sessions. |
| `CallSession` | `src/decision_layer.py` | Safety-critical logic: thresholds → actions (continue, slow_down_and_empathise, offer_restructuring, handoff_to_human). **Irreversible latch**: once `protected=True`, only `handoff_to_human` can be emitted. |
| FastAPI server | `app/server.py` | WebSocket `/ws`, thread-pool inference (4 workers), session lifecycle. |
| Frontend | `app/index.html` | Live waveform, state timeline, distress gauge and a red **handoff banner** when the latch is active (no UI control can bypass or reverse it). Also: Record Speech (consented recording), Blind Annotation, and Evaluation & Limitations (static aggregate results and caveats) pages. |

---

## 3. Datasets & Splits

| dataset | clips | speakers | sentences | emotions | role |
|---|---:|---:|---:|---:|---|
| RAVDESS | 1,440 | 24 (12 M / 12 F) | 2 | 8 | train/val/test |
| CREMA-D | 7,442 | 91 | 12 | 6 | train/val/test |
| **Total** | **8,882** | **115** | — | — | **speaker-independent** |

**Speaker-independent splits (enforced by `scripts/data_prep/build_metadata.py`):**
- RAVDESS: actors 1–16 train, 17–20 val, 21–24 test.
- CREMA-D: speakers shuffled (seed 42), 70 / 15 / 15.
- **Zero speaker overlap** across train / val / test.

**Label mapping (our proxy — not human-rated):**

| source emotion | arousal | valence | project state | distress flag |
|---|---|---|---|---|
| neutral | 0.0 | 0.0 | calm | 0 |
| calm | -0.5 | 0.3 | calm | 0 |
| happy | 0.5 | 0.8 | cooperative | 0 |
| sad | -0.5 | -0.6 | resigned | 1 |
| angry | 0.8 | -0.7 | angry | 0 |
| fearful | 0.7 | -0.7 | distressed | 1 |
| disgust | 0.3 | -0.6 | stressed | 0 |
| surprised (RAVDESS) | 0.7 | 0.3 | stressed | 0 |

> The `evasive` state from the problem statement is **not implemented** (no public dataset provides it).

---

## 4. Model Approach

| stage | method |
|---|---|
| Feature extractor | `microsoft/wavlm-base-plus` (frozen), mean-pooled hidden states from 13 layers × 768. |
| State representation | `avg_3_9` = mean of layers 3–9 (selected on val). |
| Arousal head | Ridge(α=100) on `layer_07` (selected on val). |
| Valence head | Ridge(α=100) on `avg_3_9` (selected on val). |
| State head | LogisticRegression(C, balanced) on `avg_3_9`. **C=0.1 production; C=0.01 candidate.** |
| Distress score | P(distressed) + P(resigned). Threshold calibrated on **val only** (90th percentile of non-distress scores). |
| Decision layer | Thresholds `thr_extreme=0.85`, `thr_high`, `thr_low`, `latch_k=3`, `smooth_w=3` (deployed defaults, validation-audited in `results/call_timing_audit_report.md`; raises missed-distress rate vs the old (1,2) — not claimed universally safer), `conf_min=0.35`, `unsure_k=3`. **Structural latch** — once `protected`, only `handoff_to_human` can fire. |

---

## 5. Evaluation Methodology

- **All thresholds, hyperparameters, model selection done on VAL split only.**
- **Test split (1,464 clips / 19 speakers): Step 7 is the single headline evaluation, never tuned on.** Later frozen-model analyses on test audio are listed in §8.3.
- **Clip-level metrics:** CCC (arousal/valence), UAR (6-state), per-class recall, distress recall/FAR/precision @ calibrated thresholds.
- **Call-level simulation:** concatenated acted clips, same decision layer, same thresholds.
- **Content invariance:** sentence-probe accuracy, linear erasure, validation-only selection, bootstrap.
- **Telephony degradation:** 8 kHz resample, 300–3400 Hz band-pass, G.711, additive noise (20/10/5 dB SNR) — offline evaluation on a 180-clip subset of the held-out **test** split (19 speakers; Step 3, before Step 7; no retraining or threshold change).
- **Fairness:** Step 7 grouping — dataset (CREMA-D vs RAVDESS) and RAVDESS-only gender, both models, test split; plus a separate production-only demographics-joined breakdown (`results/fairness_breakdown.csv`: gender for all 19 test speakers, CREMA-D age bands). Small speaker counts (2–11 per group) — descriptive only, no significance claims. See `docs/RESULTS_SUMMARY.md` §6.
- **Safety regression:** fuzz (800k updates, 0 escapes), isolation, 8 kHz input, latch guarantees.
- **Out-of-domain human-label evaluation (after Step 7, separate from it):** frozen production model, inference only, on 50 own recordings (6 speakers, English + Hindi) labelled blind by a single annotator, plus aggregate diagnostics of the gap. See §8.2, `results/human_label_eval.md`, `results/human_label_diagnostics.md`.

---

## 6. Setup (Windows)

```powershell
# 1. Clone / open project
cd C:\MyProjects\voice-distress

# 2. Python virtual environment: tested with Python 3.15.2 (the version of this project's venv;
#    requirements.txt pins were built on 3.15). Older Python versions are untested.
python -m venv venv
.\venv\Scripts\activate

# 3. Install dependencies (pinned versions from the working venv)
pip install -r requirements.txt
pip install -r requirements-dev.txt   # optional: pytest + httpx for tests/
# pandas is used by train/build scripts; if it fails in a restricted sandbox,
# use the csv-based evaluation scripts instead

# 4. Download the public datasets (official sources only; raw audio is NOT in git)
#    RAVDESS: Zenodo 1188976, CC BY-NC-SA 4.0 (only Audio_Speech_Actors_01-24.zip is fetched, MD5-verified).
#    CREMA-D: github.com/CheyneyComputerScience/CREMA-D (Git LFS, sparse checkout of AudioWAV/ + VideoDemographics.csv; ODbL 1.0).
#    Requires curl, unzip, git + git-lfs. No credentials. See download_data.sh header for details.
bash download_data.sh            # or: bash download_data.sh ravdess | cremad | --check

# 5. Build the dataset index (speaker-independent splits; writes data/metadata.csv, 8,882 rows)
python scripts/data_prep/build_metadata.py
python scripts/data_prep/check_data.py   # sanity-checks metadata vs files on disk
```

> **Note:** In this repo, evaluation scripts (`scripts/evaluation/step5_content_experiment.py`, `scripts/evaluation/step6_1_candidate_validation.py`, `scripts/evaluation/step6_2_call_safety_eval.py`, `scripts/evaluation/step7_final_test.py`, `scripts/evaluation/telephony_eval.py`, `tests/test_*.py`) use Python's standard `csv` module instead of pandas to avoid DLL issues in restricted environments. Training scripts (`scripts/training/train_wavlm.py`, `scripts/data_prep/build_metadata.py`) use pandas and work in standard environments.

**Reproducibility pipeline (distinct stages — do not conflate):**

| stage | command | input → output |
|---|---|---|
| 1. Dataset download | `bash download_data.sh` | Zenodo/GitHub → `data/ravdess/`, `data/cremad/` |
| 2. Metadata preparation | `python scripts/data_prep/build_metadata.py` | wav files → `data/metadata.csv` (tracked in git; contains only paths, speaker codes, gender for RAVDESS, split assignments) |
| 3. Feature extraction | `python scripts/data_prep/extract_wavlm.py` | `data/metadata.csv` + wav → `data/feat_wavlm.npy` (8,882 × 13 × 768 float32) |
| 4. Model inference (demo) | `.\venv\Scripts\python.exe app\server.py` | live/uploaded audio → predictions (no dataset needed) |
| 5. Evaluation | `scripts/evaluation/*.py`, `tests/test_*.py` | frozen features/models → `results/*` (Step 7 test already run once; do not re-run) |

**Feature extraction details:** `scripts/data_prep/extract_wavlm.py` loads frozen `microsoft/wavlm-base-plus`, resamples each clip to 16 kHz mono, trims silence (top-30 dB), caps at 6 s, and mean-pools all 13 hidden-layer outputs (768-d each). It checkpoints every 500 clips to `data/feat_wavlm_partial.npy` + `data/feat_wavlm_progress.txt` and **resumes** from them, then overwrites `data/feat_wavlm.npy` at the end — back up existing features/checkpoint before a fresh run. Dependencies: `requirements.txt` (torch CPU/GPU, transformers, soundfile, pandas, tqdm). Smoke test without touching frozen features: `python -m py_compile scripts/data_prep/extract_wavlm.py` plus `bash download_data.sh --check` (verifies expected counts: 1,440 RAVDESS + 7,442 CREMA-D wav). A full CPU re-extraction of 8,882 clips takes hours; use a GPU if available.

---

## 7. Launch the Demo

```powershell
# Terminal 1 — FastAPI server
.\venv\Scripts\python.exe app\server.py
# → "Demo ready: http://127.0.0.1:8000"
# First run needs an internet connection: microsoft/wavlm-base-plus is downloaded
# from Hugging Face and cached locally; later runs use the cache.

# Terminal 2 — (optional) simulate a call via script
.\venv\Scripts\python.exe scripts/run_stream.py  # or use the browser UI
```

> `scripts/run_stream.py` without `--wav` streams 20 random **Step 7 test-set clips** (`--n`, fixed seed) through the engine for demo inference only: it prints each clip's dataset label next to the streamed predictions, computes no accuracy metrics and re-tunes nothing. It **overwrites `results/streaming_latency.json`** with fresh latency statistics. Pass `--wav file1.wav ...` to use your own files.

**WebSocket protocol:**
- Client → server: `{"type":"start","mode":"safety","sample_rate":16000}` (`mode` must be `"safety"`, the only mode; any other value is rejected. sample_rate optional, default 16000; 8000 also accepted).
- Client → server: binary float32 chunks (1 second = 16000 samples at 16 kHz).
- Server → client: JSON per chunk: `{t, speech, arousal, valence, state, conf, p_distress, action, reason, protected, latency_ms}`; silent chunks return `{t, speech:false, state:"(silence)", action:"(no update)", protected, latency_ms}`. With the quality gate on, speech updates also carry `quality: {ok, snr_db, clip_ratio}`; the update that trips the gate returns `{state:"(poor line quality)", action:"handoff_to_human", reason:"audio_quality_low", protected:true, fail_safe:true, quality_gate_triggered:true}` without running the model.

**HTTP API (recording & blind annotation; localhost demo, no authentication):**

| method & path | purpose |
|---|---|
| `POST /api/recordings` | Save a consented browser recording (Record Speech page). |
| `DELETE /api/recordings/{recording_id}` | Delete one browser recording and its linked rows. |
| `POST /api/participant-recordings/delete` | Delete all browser recordings linked to a participant token. |
| `GET /api/annotation-queue` | Next random unannotated browser recording for the pseudonym in the `x-annotator-pseudonym` header; returns only `{recording_id}` or an empty queue. |
| `GET /api/recordings/{recording_id}/audio` | Audio for one browser recording. |
| `POST /api/recordings/{recording_id}/annotations` | Save one blind annotation for a browser recording. No route lists annotations. |
| `GET /api/imported/annotation-queue` | Same as above for the imported own recordings; the annotator's own voice is excluded server-side, failing closed. |
| `GET /api/imported/recordings/{recording_id}/audio` | Audio for one imported recording. |
| `POST /api/imported/recordings/{recording_id}/annotations` | Save one blind annotation for an imported recording. No route lists annotations. |

There is no route for private keys, annotator mappings, manifests, backups or source MP3s, and no delete route for imported recordings. Pseudonyms are not authenticated; anyone with access to the local server can use these routes.

### 7.1 Safety-first mode (the only mode)

| Setting | Value | Source |
|---|---|---|
| `thr_extreme` | 0.85: smoothed distress score at or above this latches handoff at once | `results/operating_point.json` "default (Step 10)" |
| `thr_high` | 0.5908: smoothed score at or above this for `latch_k` consecutive updates latches handoff | same; = Step 2 val-calibrated threshold |
| `smooth_w` / `latch_k` | 3 / 3 | pinned in `app/server.py` `_load_modes` |
| `thr_low` | 0.2954: at or above this the bot slows down / offers restructuring | same |
| `conf_min` / `unsure_k` | 0.35 / 3: three low-confidence updates in a row latch a fail-safe handoff | same |

The smoother divides by `smooth_w` from the first update, so handoff cannot lock before the third speech update (about 3 s). "Balanced" mode was removed for the finals; a start message with any mode other than `"safety"` is rejected.

### 7.2 Audio quality gate (noisy or clipped line → human)

- **Why:** UAR falls to 0.283 at 10 dB noise (`results/telephony_report.md`), so a bad line must not be scored.
- **What it measures:** `src/audio_quality.py` (numpy only) estimates, for the 3 s window the model sees, an SNR (P90 − P10 of 20 ms frame energies) and the fraction of clipped samples (|x| ≥ 0.99).
- **Thresholds (chosen on val only):** SNR below 12.0 dB, or more than 1.8% clipped samples, is a poor update.
- **What it does:** three consecutive poor speech updates latch the existing fail-safe handoff with reason `audio_quality_low`. Silence updates neither count nor reset the streak.
- **UI:** shows "Line quality: OK / Poor", and on a trigger: "Line too noisy to assess safely – handed to a human".
- **Switch:** environment variable `VOICE_DISTRESS_QUALITY_GATE`. Default ON; `0`, `off`, `false` or `no` disables it, for example in a noisy venue:

```powershell
$env:VOICE_DISTRESS_QUALITY_GATE = "0"; .\venv\Scripts\python.exe app\server.py
```

- **Results:** `results/quality_gate_report.md`. On TEST: clean 1.8% of updates flagged and 0% of calls handed off; 5 dB noise 79.3% / 99.4%; p95 latency 204 ms gate off vs 202 ms gate on.

### 7.3 Demo files

- **Where they are:** `demo/`. Details and every model output are in `demo/README_demo.md`.
- **Not in Git:** the WAVs are excluded (`*.wav`); rebuild them with `scripts/demo/build_demo.py`.
- **Files:**
  - `own_pair_EN_A/B.wav`, `own_pair_HI_A/B.wav`: own consented recordings, evaluation only, never commit.
  - `crema_pair_neutral/fearful.wav`: CREMA-D test speaker 1037.
  - `call_demo.wav`: handoff locks at 6.0 s.
  - `call_demo_8k.wav`: G.711 telephone version; handoff locks at 7.0 s.
- **To play one:** start the server, open `http://127.0.0.1:8000`, go to Audio & Demo Lab → Upload audio, and pick a file. For A vs B, use the Matched-Text page.

---

## 8. Key Results Summary

### 8.1 Acted held-out test (Step 7 — RAVDESS + CREMA-D, 1,464 clips / 19 unseen speakers)

| metric | production C=0.1 | candidate C=0.01 |
|---|---|---|
| CCC Arousal | 0.6873 | 0.6873 (frozen) |
| CCC Valence | 0.6631 | 0.6631 (frozen) |
| UAR (6-state) | 0.7394 | **0.7554** |
| Distress recall @ own thr | 0.768 | 0.797 |
| Distress FAR @ own thr | 0.094 | 0.106 |
| Distress recall @ 0.5908 | 0.768 | 0.753 |
| Distress FAR @ 0.5908 | 0.094 | 0.092 |

> **Step 7 was the single headline evaluation of the held-out test split: no model, threshold or setting was ever tuned on it. Other analyses of the frozen production model that used test-split audio: the Step 3 telephony evaluation (180-clip subset, run before Step 7) and, after Step 7, the finals matched-text pair test and the quality-gate evaluation (thresholds fixed on val). None of them changed the model, thresholds or decision layer.**

See `docs/RESULTS_SUMMARY.md` for full tables, and `docs/TECHNICAL_REPORT.md` for methodology.

### 8.2 Out-of-domain human-label evaluation (50 own recordings — separate from Step 7)

Frozen production model (C=0.1, threshold 0.5908), inference only: no training, refitting, recalibration or tuning. 50 recordings from 6 speakers (English 23, Hindi 27), self-recorded (MP3 source files) and labelled blind by **one** annotator. Six-state metrics use 48 of these (English 22, Hindi 26): the 2 `evasive` labels (one per language) have no model class and are excluded there only. (An earlier expected count of 51 was incorrect; the verified count is 50.)

| metric | n | value | 95% CI (clip bootstrap) | Step 7 acted test |
|---|---:|---:|---|---:|
| CCC arousal | 50 | 0.257 | [0.083, 0.409] | 0.6873 |
| CCC valence | 50 | −0.084 | [−0.280, 0.130] | 0.6631 |
| UAR (6-state; 2 `evasive` labels excluded) | 48 | 0.126 (chance 0.167) | [0.049, 0.215] | 0.7394 |
| Distress recall vs annotator's "perceived distress" | 33 yes | 0.273 | [0.121, 0.432] | 0.768* |
| Distress FAR vs annotator's "perceived distress" | 17 no | 0.412 | [0.182, 0.667] | 0.094* |

\* Step 7 distress metrics use the dataset distress flag; here the reference is one annotator's answer, so the two columns are not directly comparable.

**Reading these results:**
- The acted-test performance in §8.1 **did not transfer** to these recordings: six-state agreement is at or below chance.
- The diagnostics (`results/human_label_diagnostics.md`) **strongly support domain shift** as a major factor: all 50 clips lie further from the training data in WavLM feature space than 95% of Step 7 test clips (median nearest-training cosine 0.43 vs 0.77). It is **not proven to be the sole cause**: annotation subjectivity, speaker/device effects and acting style also plausibly contribute and cannot be separated at n = 50.
- **Model confidence is not accuracy.** The median top-class probability was 0.93 on these clips (0.90 on the acted test) despite near-chance six-state agreement. This is model confidence, not calibrated prediction correctness.
- One annotator, so no inter-annotator agreement can be computed. The English and Hindi slices (23 / 27 clips; 22 / 26 in six-state metrics) are too small and too confounded with speaker to support any language conclusion.
- **Real-world distress detection, including on borrower calls, has not been validated.**

### 8.3 Finals additions (frozen production model; no tuning on test)

| Result | Value | Split | File | Reproduce |
|---|---|---|---|---|
| Matched-text pairs: p_distress(FEA) > p_distress(NEU) | 96.6% of 179 pairs | CREMA-D test | `results/matched_text_report.md` | `python scripts/evaluation/matched_text_test.py` |
| Matched-text pairs: p_distress(SAD) > p_distress(NEU) | 92.2% of 179 pairs | CREMA-D test | same | same |
| Matched-text pairs: NEU→calm and emotion→distressed/resigned | FEA 67.0%, SAD 64.8% | CREMA-D test | same | same |
| Quality gate: clean / 5 dB updates flagged | 1.8% / 79.3% | test (thresholds from val) | `results/quality_gate_report.md` | `python scripts/evaluation/quality_gate_eval.py --phase val` then `--phase test` |
| Calibration: top-class ECE, 15 bins | 0.131 [0.098, 0.169]; overconfident | **val** (test probabilities were not saved) | `results/calibration_report.md` | `python scripts/evaluation/calibration_ece.py` |
| Text-only model UAR | 0.196 (chance 0.167) | sentence-ID one-hot; trained on CREMA-D train with 8 seen sentences (3,647 clips), scored on CREMA-D test, seen sentences (864 clips, 15 speakers) | `results/content_invariance.json` | `scripts/evaluation/content_invariance.py` (lines 77-79) |
| Demo: own pair EN / own pair HI | partially separated (2/3) / separated (3/3) | own recordings | `demo/README_demo.md` | `python scripts/demo/build_demo.py own-pair ...` |
| Demo: call_demo handoff | 6.0 s (16 kHz), 7.0 s (8 kHz G.711) | CREMA-D test speaker 1037 | `demo/README_demo.md` | `python scripts/demo/build_demo.py call` |

Every command runs from the repo root with `.\venv\Scripts\python.exe` and `$env:HF_HUB_OFFLINE=1`. Each script refuses to overwrite its own outputs. The tests run without pytest: `python tests\test_audio_quality.py`, and likewise for each test file.

---

## 9. Known Limitations & Safeguards

| area | limitation | mitigation |
|---|---|---|
| Labels | Acted emotion, proxy arousal/valence | Documented in `docs/DATASETS.md` §4; no claim of ground-truth dimensional labels |
| Content | Sentence probe approximately 0.999 (raw value 0.99884) on frozen features | Candidate C=0.01 reduces head reliance; no claim of lexical independence |
| Telephony | Degradation at 8 kHz + noise (Step 3) | Not a production telephony system; results documented |
| Generalisation | Near chance on 50 own recordings (six-state UAR 0.126 on 48 clips vs 0.7394 on the acted test); diagnostics strongly support domain shift | Reported as a finding (§8.2); no re-tuning on these clips; not validated on real-world or borrower calls |
| Confidence | Median top-class probability 0.93 on own recordings despite near-chance six-state agreement | Model confidence, not calibrated prediction correctness; every handoff goes to a human |
| Human labels | One annotator, 50 clips, 6 speakers | No inter-annotator agreement; results are descriptive only |
| Languages | Training data English only; own recordings English 23 / Hindi 27 (22 / 26 in six-state metrics); accent of the English recordings not documented | No reliable Hindi or Indian-English generalisation is claimed |
| Fairness | Step 7 grouping: CREMA-D gender unknown, RAVDESS 2M/2F test only. Separate CSV breakdown joins CREMA-D demographics (female 8 spk UAR 0.8316/recall 0.8788; male 11 spk 0.6745/0.6901; age 45+ FAR 0.1528 vs <30 0.0781) | Reported transparently with clip **and** speaker counts; very small groups, no significance claim, no regional/language evidence |
| Calls | Simulated from concatenated acted clips | Original Step 7 call-level `1.000 / 1.000` invalid (fresh-session-per-tick bug `step7_final_test.py:323` + any-handoff definition); corrected timing replay in `docs/RESULTS_SUMMARY.md` §2 / `results/call_timing_audit_report.md` — not operational performance |
| Safety | Irreversible handoff latch | Fuzz-tested (800k updates, 0 escapes); regression tests in `tests/` (not re-run as part of this documentation update) |
| Privacy | No real customer data | Public/consented data only; DPDP-aware design |

> **Full list:** `docs/KNOWN_LIMITATIONS.md`

---

## 10. Repository Layout

```
voice-distress/
├── app/                     # Demo web app
│   ├── __init__.py
│   ├── server.py            # FastAPI + WebSocket
│   └── index.html           # Demo UI
├── src/                     # Core library (imported as `src.*`)
│   ├── __init__.py
│   ├── audio_utils.py       # load, resample, trim_silence
│   ├── streaming.py         # StreamingEngine, StreamingSession
│   ├── decision_layer.py    # CallSession, Config, Action, safety latch
│   ├── audit_log.py         # transition-only audit events (no audio/PII)
│   ├── recording_store.py   # browser recording + blind-annotation store
│   └── imported_store.py    # blind-annotation adapter for imported recordings
├── scripts/                 # Runnable entrypoints (run from repo root)
│   ├── run_stream.py        # CLI: stream WAV files through StreamingEngine
│   ├── data_prep/           # build_metadata.py, check_data.py, extract_features.py, extract_wavlm.py
│   ├── training/            # train_baseline.py (eGeMAPS), train_wavlm.py (production heads)
│   ├── evaluation/          # bench_latency, content_invariance, eval_calls*, fairness,
│   │                        # simulate_calls, telephony_eval, call_timing_audit,
│   │                        # step5–step7 experiments (incl. step6_combined_validation),
│   │                        # human_label_eval (50-recording evaluation)
│   └── diagnostics/         # diag_idle.py, diag_idle2.py, diag_latency.py
├── tests/                   # test_decision_layer.py, test_decision_defaults.py, test_fail_closed_audit.py,
│                            # test_stream_inactivity.py, test_streaming_isolation.py, test_8k_input.py,
│                            # test_human_recordings.py, test_task42_blind_queue.py, test_imported_recordings.py
├── data/
│   ├── metadata.csv         # 8,882 rows, speaker-independent splits (repo-relative paths)
│   ├── feat_wavlm.npy       # (8882, 13, 768) frozen WavLM features
│   ├── feat_egemaps.npy     # eGeMAPS baseline features
│   ├── ravdess/             # RAVDESS audio (Actor_01 … Actor_24)
│   ├── cremad/              # CREMA-D audio (AudioWAV/)
│   └── human_recordings*/   # own recordings + annotations (git-ignored, never committed)
├── models/
│   ├── baseline_arousal.joblib    # eGeMAPS baseline heads
│   ├── baseline_state.joblib
│   ├── baseline_valence.joblib
│   ├── wavlm_state.joblib         # production C=0.1
│   ├── wavlm_arousal.joblib
│   ├── wavlm_valence.joblib
│   ├── step6_candidate_wavlm_state_C0.003.joblib
│   └── step6_candidate_wavlm_state_C0.01.joblib
├── results/                 # All JSON/CSV reports (Steps 1–7; human_label_eval.*, human_label_diagnostics.*)
├── docs/                    # TECHNICAL_REPORT.md, RESULTS_SUMMARY.md, DEMO_SCRIPT.md,
│                            # KNOWN_LIMITATIONS.md, DATASETS.md
├── download_data.sh         # fetches RAVDESS + CREMA-D from official sources (see §6)
├── import_human_recordings.py # one-time importer for own recordings (do not re-run: new random IDs)
├── requirements.txt         # Pinned runtime dependencies
├── requirements-dev.txt     # Test dependencies (pytest, httpx)
└── README.md                # This file
```

---

## 11. License & Ethics

- **Datasets (not redistributed in this repo; fetch via `download_data.sh`):** RAVDESS — Zenodo record 1188976, CC BY-NC-SA 4.0 (audio-speech archive MD5 `bc696df654c87fed845eb13823edef8a`); CREMA-D — official repo `github.com/CheyneyComputerScience/CREMA-D`, ODbL 1.0 + DbCL 1.0 (Git LFS; authors ask users to fill a short form). `data/metadata.csv` (paths/codes/splits only) is the one tracked data file.
- **No real customer data** used anywhere.
- **Emotion inference from voice** is sensitive processing under India's DPDP Act (2023). This project uses only public/consented/synthetic data.
- **Detected distress always routes to human.** The decision layer never escalates pressure once distress or vulnerability is detected.

---

## 12. Contributors & Acknowledgements

- Perfios × IIT Bombay Techfest 2026, Problem 1.
- `microsoft/wavlm-base-plus` (Chen et al., 2022).
- RAVDESS (Livingstone & Russo, 2018), CREMA-D (Cao et al., 2014).
- openSMILE / eGeMAPS (Eyben et al.).
- scikit-learn, PyTorch, Transformers, librosa, FastAPI, Uvicorn.

---

**For detailed technical report:** `docs/TECHNICAL_REPORT.md`  
**For all metrics tables:** `docs/RESULTS_SUMMARY.md`  
**For demo video script:** `docs/DEMO_SCRIPT.md`  
**For the 50-recording human-label evaluation:** `results/human_label_eval.md` · diagnostics: `results/human_label_diagnostics.md`\
**For full limitations:** `docs/KNOWN_LIMITATIONS.md`