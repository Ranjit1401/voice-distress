# Known Limitations — SvaraGuard

**Purpose:** Single reference for all documented limitations, caveats, and missing capabilities.  
**Audience:** Hackathon reviewers, future developers, compliance/ethics reviewers.  
**Rule:** Do not claim capabilities not demonstrated by the frozen evaluation artifacts.

---

## 1. Data & Label Limitations

| limitation | detail | evidence |
|---|---|---|
| **Acted emotion only** | RAVDESS & CREMA-D are acted speech by professional actors. Real borrower calls are more subtle, noisy, spontaneous, with hesitations, overlaps, and code-switching. | `DATASETS.md` §7.1; `TECHNICAL_REPORT.md` §10 |
| **Proxy arousal/valence labels** | Continuous values derived from emotion-name mapping (our design choice), not human-rated dimensional annotations. CCC scores are against this proxy. | `DATASETS.md` §4; `TECHNICAL_REPORT.md` §2.3 |
| **No `evasive` state** | Problem statement mentions `evasive`; no public dataset provides it. Dropped and documented. | `DATASETS.md` §4 Notes |
| **Fixed sentences** | RAVDESS: 2 sentences; CREMA-D: 12 sentences. Limits lexical variety and content-invariance testing. | `DATASETS.md` §7.5 |
| **CREMA-D gender unknown** | Filenames lack gender; gender fairness only on RAVDESS (2M/2F test). | `DATASETS.md` §7.4; `RESULTS_SUMMARY.md` §6 |
| **Single human annotator** | The 50 human labels on own recordings come from one annotator. No inter-annotator agreement can be computed; label reliability is unknown. The annotator answered "perceived distress = yes" for every negative state, so that answer and the discrete state measure different things. | `results/human_label_eval.md`; `results/human_label_diagnostics.md` §5 |
| **Proxy labels ≠ human perception** | On own recordings the annotator's arousal/valence per state differed from the training proxy values (e.g. stressed rated low-arousal); part of the low CCC there is a label-definition mismatch. | `results/human_label_diagnostics.md` §5 |

---

## 2. Content-Invariance Limitations

| limitation | detail | evidence |
|---|---|---|
| **Sentence probe approximately 0.999 (raw value 0.99884)** | Linear probe on frozen `avg_3_9` recovers sentence ID at 0.997–0.999 across all layers. Lexical/phonetic content fully decodable. | `step5_content_report.md` Phase 2; `TECHNICAL_REPORT.md` §6 |
| **Erasure does not improve unseen UAR** | Centroid SVD erasure (7 dirs) drops probe to 0.20 but unseen UAR unchanged (+0.01 val, +0.003 test). INLP probe remains 0.57–0.83. | `step5_content_report.md` §3 |
| **Adversarial GRL fails** | λ up to 2.0; retrained probe still ≥0.99. Only reduces *speaker* probe (0.68→0.26). | `step5_content_report.md` §3 |
| **What works is head regularisation** | Stronger L2 (C=0.001) improves unseen UAR +0.083 val, +0.145 test. **Not lexical independence** — representation still encodes content; head learns not to exploit it. | `step5_content_report.md` §4; `TECHNICAL_REPORT.md` §6 |
| **No claim of content independence** | All reports explicitly state: candidate reduces *head reliance* on content-correlated directions. | `step5_content_report.md`; `step6_1_candidate_report.md` |

---

## 3. Telephony & Audio Limitations

| limitation | detail | evidence |
|---|---|---|
| **Offline simulation only** | Step 3 applies degradations to clean 16 kHz clips, then evaluates frozen heads. No real-time codec, jitter, packet loss, echo, or overlap. | `telephony_report.md`; `TECHNICAL_REPORT.md` §7 |
| **Degradation is severe** | Band-limited (300–3400 Hz) UAR 0.578; +noise 10 dB SNR UAR 0.283; +noise 5 dB UAR 0.261. | `telephony_results.json`; `RESULTS_SUMMARY.md` §4 |
| **No AMR-NB** | ffmpeg/AMR encoder unavailable; G.711 μ-law used as narrowband proxy. | `scripts/evaluation/telephony_eval.py` |
| **Streaming 8 kHz path added in Step 4** | Per-session raw buffer → whole-window resample to 16 kHz. Verified continuity, no sample loss. Not tested on real telephony audio. | `step6_2_call_safety_report.md` §2 |
| **No real SIP / WebRTC / PSTN integration** | Demo uses browser WebSocket + mic or file playback. | `DEMO_SCRIPT.md` |

---

## 4. Fairness & Demographic Limitations

| limitation | detail | evidence |
|---|---|---|
| **English/Hindi own recordings: small-scale only, did not transfer** | 50 own recordings (English 23 / Hindi 27, 6 speakers; six-state metrics on 22 / 26 after excluding one `evasive` label per language) were evaluated; six-state UAR near chance in both (EN 0.089, HI 0.120). The English recordings are labelled only "EN"; their accent is not documented, so they are not described as Indian English. Too small and too confounded with speaker for any language conclusion. IITKGP-SEHSC not obtained. **No reliable Hindi or Indian-English generalisation is claimed.** | `results/human_label_eval.md`; `results/human_label_diagnostics.md` §6 |
| **RAVDESS gender only** | 2 male + 2 female test speakers (120 clips each). Too small for subgroup claims. | `RESULTS_SUMMARY.md` §6; `TECHNICAL_REPORT.md` §9 |
| **CREMA-D gender unknown** | Filenames don't encode gender; gender fairness not evaluated on 15 CREMA test speakers. | `DATASETS.md` §7.4 |
| **No regional / accent / dialect evidence** | Training corpora only: RAVDESS is North American English; CREMA-D accent/region is unspecified. The 50 own English/Hindi recordings (row above) were used for evaluation only: the accent of the English recordings is undocumented, and the Hindi results do not establish reliable generalisation. | `TECHNICAL_REPORT.md` §9 |
| **No claim of Indian-language performance** | Explicitly stated in all reports and demo script. | `DEMO_SCRIPT.md`; `TECHNICAL_REPORT.md` §10 |

---

## 5. Simulated Call Limitations

| limitation | detail | evidence |
|---|---|---|
| **Concatenated acted clips** | `scripts/evaluation/simulate_calls.py` joins 12 non-distress + 4 distress clips. No turn-taking, disfluencies, background, or speaker overlap. | `scripts/evaluation/simulate_calls.py`; `step6_2_call_safety_report.md` §1 |
| **Persistent latch inflates any-handoff metrics** | The irreversible handoff latch on long concatenated calls makes **any-handoff** recall saturate (pre-onset handoffs counted as successes under the old definition). Corrected timing replay, historical production `(smooth_w=1, latch_k=2)`: val any `0.941` / timely `0.412` / early `0.529` / false `0.667`; test replay any `0.982` / timely `0.561` / early `0.421` / false `0.702`. Early handoffs are not timely detection. | `results/call_timing_audit.json`; `results/call_timing_audit_report.md`; `RESULTS_SUMMARY.md` §2 |
| **Original Step 7 call-level invalid** | Step 7's `1.000 / 1.000` does not reproduce: `scripts/evaluation/step7_final_test.py:323` created a fresh session inside the per-second loop, resetting latch/smoothing each tick, combined with the any-handoff definition. Superseded by the corrected timing replay above; frozen Step 7 JSON unchanged. | `step7_final_test_report.md` §4; `call_timing_audit_report.md` |
| **Not operational performance** | Simulated concatenated-clip call metrics are not operational performance regardless of definition. Clip-level metrics are primary. Deployed-now `(3,3)` test replay is exploratory, not independent confirmation. | `step7_final_test_report.md` §4; `RESULTS_SUMMARY.md` §2 |
| **No real conversation dynamics** | No interruption, backchannel, hold, transfer, or multi-party. | `TECHNICAL_REPORT.md` §10 |
| **No handoff delivery after socket close** | There is no CRM/telephony/human-handoff integration. If the WebSocket closes mid-session the server records `stream_interrupted` in its audit log but cannot deliver a final decision to the departed caller and never claims a handoff was completed. A UI stop that only closes the socket is indistinguishable from a network drop unless the client first sends `{"type":"stop"}`. If the socket stays open but valid audio stops arriving, the server instead flags `audio_inactivity_timeout` (default 10 s after the last valid packet; silence packets reset the timer, malformed packets do not), sends a generic interruption status, then closes. | `app/server.py` ws handler; `src/audit_log.py`; `src/streaming.py` |

---

## 6. Safety & Operational Limitations

| limitation | detail | evidence |
|---|---|---|
| **Thresholds calibrated on val only** | Production threshold 0.5908 = 90th percentile of non-distress scores on val. Candidate threshold 0.4997 = its own val FAR-matched. **Not calibrated on field data.** | `scripts/training/train_wavlm.py` §80–95; `step6_1_candidate_report.md` |
| **FAR/recall at fixed threshold are operating-point shifts** | Candidate at 0.5908: recall 0.753 vs 0.768, FAR 0.092 vs 0.094. Lower FAR ≠ improved safety; recall drops correspondingly. | `step6_1_candidate_report.md` §4; `TECHNICAL_REPORT.md` §5 |
| **Latch is irreversible by design** | Once `protected=True`, only `handoff_to_human` can fire. Verified by fuzz (800k updates, 0 escapes). Cannot be "unlatched" by calm speech. | `decision_layer.py` lines 79–80; `tests/test_decision_layer.py` |
| **No human-in-the-loop integration** | Demo shows handoff banner only. No CRM, ticketing, agent dashboard, or escalation workflow. | `app/index.html`; `DEMO_SCRIPT.md` |
| **Privacy: emotion inference = sensitive processing** | DPDP Act 2023 applies. Only public/consented/synthetic data used. No real customer data. | `DATASETS.md` §8; `TECHNICAL_REPORT.md` §10 |

---

## 7. Model & Technical Limitations

| limitation | detail | evidence |
|---|---|---|
| **Frozen WavLM Base+** | No fine-tuning; representation fixed. All adaptation via lightweight heads. | `scripts/data_prep/extract_wavlm.py`; `scripts/training/train_wavlm.py` |
| **CCC heads frozen** | Arousal (layer_07) and valence (avg_3_9) Ridge heads trained once on train, never retrained. | `scripts/training/train_wavlm.py`; `TECHNICAL_REPORT.md` §3 |
| **Candidate C=0.01 not deployed** | `models/step6_candidate_wavlm_state_C0.01.joblib` exists but **production inference uses C=0.1**. | `README.md`; `step7_final_test_report.md` |
| **No end-to-end latency measurement** | Engine-reported latency (p95 300 ms at 16 kHz) excludes network, websocket, audio I/O, frontend. | `step6_2_call_safety_report.md` §2 |
| **No quantisation / on-device inference** | Full FP32 PyTorch model; not optimised for edge or mobile. | — |
| **Single test evaluation only** | Step 7 was the final held-out test: no model, threshold or setting was tuned on the test set. **Other frozen-model analyses that used test audio:** Step 3 telephony (180-clip subset, before Step 7) and, after Step 7, the finals matched-text pair test and quality-gate evaluation (thresholds fixed on val); none changed the model, thresholds or decision layer. The later 50-recording out-of-domain human-label evaluation is separate: different recordings, speakers and labels, run with the frozen model and inference only (see the row below). It is not a rerun of the Step 7 test. | `step7_final_test_report.md`; `README.md` |
| **Out-of-domain generalisation not achieved** | On 50 own recordings (new speakers, self-recorded, EN/HI) the frozen model was near chance: six-state UAR 0.126 on 48 clips vs 0.7394 on the acted test; CCC arousal 0.257, valence −0.084. Diagnostics **strongly support domain shift** (100% of clips outside the test set's 5th percentile of nearest-training similarity) but do not prove it is the sole cause; annotation, speaker/device and acting-style effects also plausibly contribute. Level normalisation alone did not help. | `results/human_label_eval.md`; `results/human_label_diagnostics.md` |
| **Confidence ≠ accuracy** | Median top-class probability 0.93 on own recordings (0.90 on the acted test) despite near-chance six-state agreement. This is model confidence, not calibrated prediction correctness. | `results/human_label_diagnostics.md` §3 |

---

## 8. Missing Capabilities (Not Attempted / Not Achieved)

| capability | status | reason |
|---|---|---|
| Real telephony (SIP/PSTN/WebRTC) | ❌ not attempted | Hackathon scope; no telephony infra |
| Indian English/Hindi evaluation | ⚠️ small-scale only | 50 own English/Hindi recordings (accent of the English not documented), one annotator; near chance; no generalisation claim |
| Inter-annotator agreement | ❌ not possible | Only one annotator |
| Real conversational call evaluation | ❌ not attempted | No consented real call data |
| ASR + multimodal fusion | ❌ not attempted | Problem P1: voice-only, no transcripts |
| `evasive` state detection | ❌ dropped | No public dataset provides it |
| Production telephony FAR/recall | ❌ not measured | Requires field deployment |
| On-device / quantised inference | ❌ not attempted | Out of scope |
| Human-review dashboard / CRM integration | ❌ not attempted | Demo only |
| Longitudinal borrower tracking | ❌ not attempted | Privacy / scope |
| Multi-party / conference call support | ❌ not attempted | Architecture is single-stream |

---

## 9. Responsible-Use Summary

> **This system is a hackathon prototype demonstrating a safety-latched, voice-only distress trigger.  
> It is NOT production-ready, NOT validated on real borrower calls, NOT content-independent,  
> NOT shown to generalise beyond the two acted training corpora (near chance on 50 own English/Hindi recordings),\
> its confidence score is NOT a measure of accuracy,\
> and NOT a substitute for human judgment.  
> All distress detections must route to a trained human agent.  
> No real customer data was used in development.  
> Emotion inference from voice is sensitive processing under DPDP Act 2023 — deploy only with legal review, informed consent, and human oversight.**

---

## 10. Change Log

| date | version | change |
|---|---|---|
| 2026-12-11 | 1.0 | Initial compilation from Steps 1–7 artifacts and reports |
| 2026-12-14 | 1.1 | Added 50-recording human-label evaluation, domain-shift diagnostics, confidence ≠ accuracy, single annotator and EN/HI caveats; corrected "Indian English/Hindi not obtained" |

---

**All limitations are documented in the corresponding experiment reports (`results/*.md`) and source code.  
This file consolidates them for reviewers. Do not remove or soften any entry.**