# DATASETS.md

Data documentation for **Paralinguistic State Detection from Voice, Not Transcript**
(Perfios x Techfest IIT Bombay, Agentic AI in BFSI Hackathon 2026, Problem 1)

> **Rule check (Rule 9):** Only public datasets, synthetic data, or data collected with
> informed written consent are used. **No real customer data is used. The only personal
> data in this project is the consented own-recording audio described in §2.8.** Every
> dataset is cited below and its licence is respected.
>
> **Before submitting:** open each dataset's official page and re-verify the licence text.
> Items marked `[VERIFY]` must be checked by the team.

---

## 1. Datasets summary

| # | Dataset | Language | Used for | Status | Licence (verify) |
|---|---------|----------|----------|--------|------------------|
| 1 | RAVDESS (speech only) | English (North American) | Training / val / test | Downloaded, used | CC BY-NC-SA 4.0 (Zenodo 1188976, verified) |
| 2 | CREMA-D | English | Training / val / test | Downloaded, used | ODbL 1.0 + DbCL 1.0 (official GitHub repo, verified) |
| 3 | IEMOCAP | English | Real arousal/valence labels (planned) | Not used in any reported result | USC research licence, non-commercial `[VERIFY]` |
| 4 | MSP-Podcast | English | Real arousal/valence labels (planned) | Not used in any reported result | UTD licence, academic / non-commercial `[VERIFY]` |
| 5 | IITKGP-SEHSC | Hindi | Indian-language evaluation (planned) | Not obtained; not used | `[VERIFY]` |
| 6 | Own recordings (imported, §2.8) | English (accent not documented) + Hindi | Out-of-domain evaluation only (frozen model, inference only) | Collected: 279 recordings (English 124 / Hindi 155), 6 participants; 50 annotated by one annotator. Never used for training or tuning | Own data, written informed consent |

Datasets 3 to 5 were not used in any reported result and must not be listed as used.
The browser recorder (§2.7) is a separate collection workflow; no browser recordings are
used in any reported result.

---

## 2. Dataset details and citations

### 2.1 RAVDESS (used)
- **Full name:** Ryerson Audio-Visual Database of Emotional Speech and Song
- **Subset used:** Audio-only speech (`Audio_Speech_Actors_01-24`), **1,440 files**, 24 actors (12 male, 12 female)
- **Sentences:** 2 fixed statements, spoken in 8 emotions (neutral, calm, happy, sad, angry, fearful, disgust, surprised)
- **Filename code:** `modality-vocal channel-emotion-intensity-statement-repetition-actor.wav`
- **Source:** Zenodo record 1188976 — fetch via `bash download_data.sh ravdess` (`Audio_Speech_Actors_01-24.zip`, MD5 `bc696df654c87fed845eb13823edef8a`)
- **Citation:**
  Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional
  Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in
  North American English. *PLoS ONE, 13*(5), e0196391.
- **Licence:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (verified on the Zenodo record)

### 2.2 CREMA-D (used)
- **Full name:** Crowd-sourced Emotional Multimodal Actors Dataset
- **Subset used:** Audio (`AudioWAV`), **7,442 clips**, 91 actors
- **Sentences:** 12 fixed sentences, 6 emotions (neutral, happy, sad, angry, fearful, disgust)
- **Filename code:** `ActorID_Sentence_Emotion_Intensity.wav`
- **Source:** GitHub (CheyneyComputerScience/CREMA-D) — fetch via `bash download_data.sh cremad` (Git LFS sparse checkout: `AudioWAV/` + `VideoDemographics.csv` only)
- **Citation:**
  Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014).
  CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset. *IEEE Transactions on
  Affective Computing, 5*(4), 377-390.
- **Licence:** Open Database License (ODbL) v1.0 and Database Contents License (DbCL) v1.0 (verified on the official repo; authors ask users to fill a short usage form linked from the project page)

### 2.3 IEMOCAP (planned)
- **Why we want it:** It has real dimensional (arousal / valence) annotations, unlike
  RAVDESS and CREMA-D where we derive them from emotion names.
- **Access:** Request form at USC SAIL Lab (research use only).
- **Citation:**
  Busso, C., Bulut, M., Lee, C.-C., Kazemzadeh, A., Mower, E., Kim, S., Chang, J. N.,
  Lee, S., & Narayanan, S. S. (2008). IEMOCAP: Interactive emotional dyadic motion capture
  database. *Language Resources and Evaluation, 42*(4), 335-359.
- **Licence:** USC licence, non-commercial research use `[VERIFY]`
- **Status:** not used in any reported result.

### 2.4 MSP-Podcast (planned)
- **Why we want it:** Large, naturalistic speech with arousal / valence / dominance labels.
- **Access:** Request form at UT Dallas (MSP Lab), academic use.
- **Citation:**
  Lotfian, R., & Busso, C. (2019). Building naturalistic emotionally balanced speech corpus
  by retrieving emotional speech from existing podcast recordings. *IEEE Transactions on
  Affective Computing, 10*(4), 471-483.
- **Licence:** UTD licence, academic / non-commercial `[VERIFY]`
- **Status:** not used in any reported result.

### 2.5 IITKGP-SEHSC (planned, Hindi)
- **Why we want it:** The problem statement asks for evaluation on at least one Indian
  language or Indian English.
- **Citation:** Koolagudi, S. G., Reddy, R., Yadav, J., & Rao, K. S. (2011). IITKGP-SEHSC:
  Hindi speech corpus for emotion analysis. *International Conference on Devices and
  Communications (ICDeCom)*. `[VERIFY exact citation and licence from the source]`
- **Status:** not obtained; not used.

### 2.6 Self-recorded role-play calls (original plan, superseded)
- The original plan was role-play calls recorded by team members and friends with written
  consent, using fictional scripts only. **No role-play call recordings are used in any
  reported result.** The self-recorded data actually collected and evaluated is the imported
  set in §2.8.
- No real customer data, no real debt or account details.
- Inter-annotator agreement (e.g. Krippendorff's alpha) is **not reported**: only one
  annotator was available, so agreement cannot be computed.

### 2.7 Consented human recordings (Task 4, implemented — collection only)
- **What:** Browser recorder ("Record Speech" view) capturing the matched sentence
  *"I am fine. Don't worry about me. Everything is under control."* under two
  self-directed delivery prompts (calm / mildly stressed). Intended conditions are
  elicited prompts stored in a private key — **not objective ground truth**. Human
  labels are annotators' perceptions, not ground truth.
- **Format:** 16 kHz mono PCM16 WAV (matches `src/audio_utils.SR`), random IDs
  (`rec_…`), originals immutable (exclusive-create writes).
- **Layout** (all git-ignored via `.gitignore` `data/*`): `data/human_recordings/audio/`,
  `recording_manifest.csv` (public fields only), `annotations.csv` (blind labels by
  recording ID), `private_condition_key.csv` (intended condition + participant
  token hash; no server route serves it).
- **Blind annotation:** separate view fed by a server-side queue
  (`GET /api/annotation-queue`, pseudonym in a header) that returns only one
  random `recording_id` not yet annotated by that pseudonym — no manifest
  listing, timestamps, durations, paths, model predictions, intended
  condition, or revealing filenames are exposed to annotators. Duplicate
  annotations (same normalized pseudonym + recording) are rejected with 409.
  Pseudonyms are **not authenticated**: changing pseudonym can bypass the
  queue/duplicate restrictions (documented demo limitation). Arousal/valence
  in [−1, 1], discrete state (incl. `evasive` and `uncertain`), perceived
  distress, confidence, optional short reason, non-identifying pseudonym,
  server timestamp.
- **Consent & deletion:** explicit in-UI consent required before recording or
  saving. `consent=true` is client self-attestation, not cryptographic proof
  of informed consent. Participants can delete one recording by ID (audio +
  manifest/private rows + annotations), or **all** their linked recordings
  with the participant token shown once at first save (only its SHA-256 hash
  is stored, in the private key file; the token is a bearer capability —
  anyone holding it can delete the linked recordings). No real
  names/phone numbers/addresses are collected; audio never leaves the local
  server; intended condition travels in a request header, never the URL.
- **Access disclosure:** This is a local demo without login or production
  access control. Anyone who can access the server may access available
  recordings and may annotate or delete data. Keep recording IDs and
  participant deletion tokens private.
- **Status:** workflow implemented and regression-tested; no recordings are included in
  this repository and none were used to tune the model.

### 2.8 Imported own recordings (evaluation only)
- **What:** 279 short recordings from **6 participants** (English 124 / Hindi 155), sentence
  IDs 1–6 per language, each spoken in one of **five intended styles**: calm, stressed,
  angry, distressed, cooperative. There is **no `resigned`** intended style. The accent of
  the English recordings is **not documented**; they are not described as Indian English.
- **Consent:** all 6 participants gave **written informed consent**; the consent forms are
  retained by the team and are not shared publicly. No participant names or other
  identifying details are stored in this repository.
- **Conversion:** source MP3 files were converted once to **16 kHz mono PCM16 WAV** by
  `import_human_recordings.py` and given **random recording IDs** (no speaker, language or
  style in the file name). The importer is one-time: re-running it would generate new
  random IDs and must not be done.
- **Files** (all git-ignored under `data/*`; never committed): the WAV audio; a **public
  manifest** with non-identifying metadata only (recording ID, language, sentence ID,
  duration); a **private key** (speaker code, intended style, source file) and a **private
  annotator mapping** used server-side to exclude an annotator's own voice. The private key,
  the annotator mapping and any backups are **not served** by any route and **not
  committed**.
- **Blind annotation:** served by the same blind-annotation view through a separate
  `/api/imported/...` queue (one random recording ID at a time; no intended style, speaker,
  prediction or file name shown). **50 recordings were annotated by one annotator**,
  including **2 `evasive`** labels, which have no model class and are excluded from
  six-state metrics only (48 clips).
- **Use:** **evaluation only**, with the frozen production model and inference only. These
  recordings were **never used for training, tuning, threshold selection or calibration**.
  Only aggregate results are reported (`results/human_label_eval.md`,
  `results/human_label_diagnostics.md`). Labels are one annotator's perception, not ground
  truth; no inter-annotator agreement is possible.

---

## 3. Pretrained models and tools (not datasets, but cited)

| Tool / model | Used for | Citation | Licence (verify) |
|--------------|----------|----------|------------------|
| openSMILE (`opensmile` Python package), eGeMAPS v02 | 88 handcrafted acoustic features (baseline) | Eyben et al. (2016), *IEEE Trans. Affective Computing, 7*(2), 190-202; Eyben, Wollmer & Schuller (2010), openSMILE, *ACM Multimedia* | `[VERIFY]` (core is research / non-commercial) |
| WavLM Base+ (`microsoft/wavlm-base-plus`) | Pretrained speech encoder embeddings | Chen et al. (2022). WavLM: Large-scale self-supervised pre-training for full stack speech processing. *IEEE JSTSP, 16*(6), 1505-1518 | `[VERIFY on Hugging Face model card]` |
| scikit-learn, PyTorch, Transformers, librosa | Modelling and audio loading | Standard open-source libraries | Open source |

No paid or closed API is used. `[Update here if that changes: Rule 11]`

---

## 4. Label mapping (our own, must be stated in the report)

RAVDESS and CREMA-D give **emotion names only**. The continuous arousal / valence values
and the project's discrete states below are **our own mapping** (a proxy, not human-rated
dimensional labels). Reported CCC scores on these datasets are therefore scores against this
mapping.

| Source emotion | Arousal | Valence | Project state | Distress flag |
|----------------|:-------:|:-------:|---------------|:-------------:|
| neutral | 0.0 | 0.0 | calm | 0 |
| calm | -0.5 | 0.3 | calm | 0 |
| happy | 0.5 | 0.8 | cooperative | 0 |
| sad | -0.5 | -0.6 | resigned | 1 |
| angry | 0.8 | -0.7 | angry | 0 |
| fearful | 0.7 | -0.7 | distressed | 1 |
| disgust | 0.3 | -0.6 | stressed | 0 |
| surprised (RAVDESS only) | 0.7 | 0.3 | stressed | 0 |

**Notes**
- The `evasive` state from the problem statement is **dropped**: no public dataset
  provides it. The problem statement allows this if documented.
- Distress flag = 1 for `sad` and `fearful`, i.e. project states `resigned` and `distressed`.
- Arousal / valence values come from commonly used circumplex-style placements and are
  approximate. They are a design choice, not ground truth.

---

## 5. Data split (speaker-independent)

No speaker appears in more than one split. This is enforced with an `assert` in
`scripts/data_prep/build_metadata.py`.

| Dataset | Train | Val | Test | Method |
|---------|------:|----:|-----:|--------|
| RAVDESS | 960 | 240 | 240 | Actors 1-16 train, 17-20 val, 21-24 test |
| CREMA-D | 5,152 | 1,066 | 1,224 | Speakers shuffled with fixed seed 42, split 70 / 15 / 15 |
| **Total** | **6,112** | **1,306** | **1,464** | 8,882 files in all |

Thresholds (for example the distress threshold) and model choices are made on the **val**
split only. The **test** split is never used for training or tuning (Rule 10).

### 5.1 Data roles (do not conflate)

| # | Data | Role |
|---|------|------|
| 1 | RAVDESS + CREMA-D **train / val** (6,112 / 1,306 clips) | Training (train) and model, threshold and hyperparameter selection (val). Quality-gate thresholds (finals) were also chosen on val. |
| 2 | **Step 7 held-out test** (1,464 clips / 19 speakers) | Step 7 is the single headline evaluation; never used for training, tuning or threshold selection. Frozen-model analyses that also used test audio: Step 3 telephony (180-clip subset, before Step 7), and after Step 7 the finals matched-text pair test and quality-gate evaluation (thresholds fixed on val). None changed the model, thresholds or decision layer. |
| 3 | **Own recordings** (§2.8: 279 imported, 50 annotated) | Separate **out-of-domain** evaluation of the frozen production model, inference only, after Step 7. Not comparable one-to-one with Step 7 (different speakers, recording conditions and label source). |

### Class counts per split (project states)

| Split | angry | calm | cooperative | distressed | resigned | stressed |
|-------|------:|-----:|------------:|-----------:|---------:|---------:|
| train | 1008 | 944 | 1008 | 1008 | 1008 | 1136 |
| val | 214 | 204 | 214 | 214 | 214 | 246 |
| test | 241 | 227 | 241 | 241 | 241 | 273 |

---

## 6. Preprocessing

- **Baseline:** openSMILE eGeMAPS v02 functionals (88 features per clip), median imputation
  and standardisation fitted on the training split only.
- **WavLM features:** audio resampled to 16 kHz mono, leading and trailing silence trimmed
  (30 dB), cut to a maximum of 6 seconds, mean-pooled hidden states from all 13 layers
  (13 x 768 per clip).
- **Telephony simulation (done offline, Step 3):** resample to 8 kHz, band-limit to
  300-3,400 Hz, G.711 codec, additive noise (20 / 10 / 5 dB SNR), evaluated on a 180-clip
  subset of the held-out **test** split (19 speakers; before Step 7; no retraining or threshold change). AMR-NB was not tested; no real telephony integration.

---

## 7. Known limitations (copy into the report)

1. **Acted emotion, not real calls.** RAVDESS and CREMA-D are acted speech by actors. Real
   borrower calls are more subtle, noisy and spontaneous.
2. **Proxy labels.** Arousal / valence are derived from emotion names (Section 4).
3. **Limited language coverage.** All training data is English. IITKGP-SEHSC was not
   obtained. The only non-English evaluation is the small own-recording set (§2.8: Hindi 155
   imported, 26 used in six-state metrics), where the model was near chance; it is too small
   and too confounded with speaker for any language conclusion. The accent of the English
   own recordings is not documented.
4. **Demographics.** CREMA-D filenames do not encode gender, so `data/metadata.csv` and the
   Step 7 fairness grouping treat CREMA-D speakers as gender-unknown. A separate breakdown
   (`scripts/evaluation/fairness.py` → `results/fairness_breakdown.csv`) joins CREMA-D's
   `VideoDemographics.csv` to cover gender for all 19 test speakers and age bands for the 15
   CREMA-D test speakers. Speaker counts per group are small (descriptive only).
5. **Fixed sentences.** Both datasets use a small set of fixed sentences, which helps the
   content-invariance test but limits lexical variety.

---

## 8. Ethics and privacy

- Emotion inference from voice is sensitive processing (India's DPDP Act, 2023). This
  project uses only public / consented / synthetic data.
- Detected distress always routes to a human agent. The decision layer never escalates
  pressure once distress or vulnerability is detected.
- All 6 participants in the own-recording set (§2.8) gave written informed consent. Consent
  forms are retained by the team and not shared publicly.
- No personal identifiers are stored in `metadata.csv` beyond the dataset's own anonymous
  speaker IDs.
