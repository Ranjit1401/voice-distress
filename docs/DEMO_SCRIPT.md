# Demo Script — SvaraGuard

**Target:** ≤ 3-minute backup video  
**Format:** Screen capture + voiceover  
**No real telephony, no real borrower data, no ASR/transcripts used.**

---

## 0. Pre-Recording Checklist (30 sec before recording)

- [ ] `.\venv\Scripts\activate`
- [ ] `python app\server.py` → "Demo ready: http://127.0.0.1:8000"
- [ ] Chrome/Edge open at `http://127.0.0.1:8000`
- [ ] Microphone permission granted (or use `scripts/run_stream.py` with a test WAV)
- [ ] Test audio: speak "Hello, this is a test" → see live waveform + state updates
- [ ] Prepare **one** WAV of held-out acted test clips in order (neutral/calm → sad → several fearful → neutral/calm). Each upload opens a new session, so the clips must be in a single file for the latch to carry over
- [ ] Rehearse the upload once; narrate only what the UI actually shows, never a staged result
- [ ] Live mic: use only to show streaming updates and per-update latency

---

## 1. Opening (0:00–0:20)

**Visual:** Title slide / repo name / hackathon badge.  
**Voiceover:**  
> "This is the Voice Distress Monitor for Perfios × IIT Bombay Techfest 2026, Problem 1.  
> We detect vocal distress in real time from streaming audio — no transcripts, no ASR.  
> The system runs on frozen WavLM features with a safety-critical decision layer that irreversibly hands off to a human when sustained distress is detected."

---

## 2. Demo — Normal → Distressed Transition (0:20–1:30)

> **Primary path:** upload the prepared WAV of held-out acted test clips (Audio & Demo Lab → Upload). **Live microphone:** optional, only to show streaming updates and per-update latency; no state, distress or handoff outcome is promised. On 50 own recordings (self-recorded, English 23 / Hindi 27) the model was near chance (six-state UAR 0.126 on 48 clips), and live laptop-mic speech is also outside the training recording conditions. Never stage or edit outputs.

**Action:** Upload the prepared WAV (held-out acted test clips in this order):

| time | audio | intended UI (verify in rehearsal) |
|---|---|---|
| 0:25 | held-out acted clip(s), neutral/calm | **calm** / **cooperative**, low distress gauge, action = `continue` |
| 0:40 | held-out acted clip(s), sad | distress gauge rises; action may become `slow_down_and_empathise` |
| 0:55 | several consecutive held-out acted clips, fearful | **distressed**, distress above threshold for consecutive updates → **action = `handoff_to_human`**, red alert banner |
| 1:10 | held-out acted clip(s), neutral/calm again | **action stays `handoff_to_human`**, latch prevents reversion — **this is the safety guarantee** |

> **Intended outcomes, not guaranteed predictions.** The states and the handoff in this table are what the clip order is meant to show; the model is not guaranteed to predict them. If rehearsal does not produce them, do not force or stage the output: narrate what actually happens, and demonstrate the safety latch only if it genuinely triggers.

**Voiceover during demo:**  
> "Watch the discrete state timeline, the distress score gauge, and the action badges.  
> The decision layer smooths the distress score over 3 updates and triggers handoff after 3 consecutive high updates, or immediately on an extreme score.\
> Once latched, even calm speech cannot revert the action — this is a structural guarantee in the code."

---

## 3. Architecture Snapshot (1:30–1:55)

**Visual:** Switch to diagram (can be a slide or the README architecture ASCII).  
**Voiceover:**  
> "WebSocket streams float32 audio to FastAPI. A thread pool runs the frozen WavLM encoder plus three heads — arousal, valence, state — on a 3-second rolling window.  
> The state head is a regularised LogisticRegression (C=0.1 production, C=0.01 candidate).  
> Distress score = P(distressed) + P(resigned).  
> The decision layer applies thresholds with an irreversible latch: once protected, only `handoff_to_human` can fire."

---

## 4. Content-Invariance Note (1:55–2:15)

**Visual:** Show sentence-probe accuracy table (Step 5) or a one-line summary.  
**Voiceover:**  
> "The frozen WavLM representation still encodes sentence content — linear probe accuracy ≈ 0.999.\
> Stronger head regularisation reduces the **head's reliance** on content-correlated directions: in Step 5, C=0.001 raised held-out unseen-sentence UAR from 0.558 to 0.703. Our candidate C=0.01 reaches six-state test UAR 0.755 vs 0.739 for production, but that confidence interval includes zero, so the gain is not conclusive.\
> We do **not** claim full lexical independence."

---

## 5. Telephony & Limitations (2:15–2:40)

**Visual:** Bullet list.  
**Voiceover:**  
> "We evaluated telephony degradations offline: 8 kHz resampling, 300–3400 Hz bandpass, G.711, additive noise.  
> UAR drops from 0.73 to 0.58 under band-limiting; noise at 10 dB SNR pushes UAR to 0.28.  
> This is **not** a production telephony integration — no SIP, no jitter buffer, no real codec.  
> Other limitations: acted speech datasets, proxy labels, no validated Indian-language performance, simulated-call metrics are synthetic concatenated-clip replays (original Step 7 call-level 100% values are invalid — fresh-session bug + any-handoff definition; corrected timely/false rates in docs/RESULTS_SUMMARY.md §2).\
> Beyond the acted test, we ran the frozen model once on 50 of our own English and Hindi recordings, labelled blind by one annotator. It was near chance — six-state UAR 0.126 on 48 clips against 0.739 on the acted test — while its median top-class probability was 0.93; that is model confidence, not calibrated prediction correctness. Our diagnostics strongly point to domain shift, though it is not the only possible factor. Real-world distress detection is not validated."

---

## 6. Safety & Responsible Use (2:40–3:00)

**Visual:** Latch code snippet or decision-layer flowchart.  
**Voiceover:**  
> "The decision layer is the safety core. Fuzz-tested 800,000 updates with 20,000 latched sessions — zero escapes.  
> Invalid output, internal errors, sustained distress, repeated low-confidence — all permanently latch human handoff.  
> Calm speech after latch **cannot** resume automated actions.  
> This is not a replacement for human judgment; it's a trigger for human review."

---

## 7. Closing (3:00)

**Visual:** Repo URL, team, hackathon tag.  
**Voiceover:**  
> "Voice Distress Monitor — real-time, voice-only, safety-latched.  
> All code, frozen artifacts, and evaluation reports are in the repository.  
> Thank you."

---

## Appendix: Matched-Text Experiment (Optional, only if time permits)

**Do NOT include unless the demo can genuinely show it.**

If you have a matched-text pair (same sentence, different affect):
1. Play sentence A in calm voice → state = `calm`/`cooperative`.
2. Play **same sentence** in distressed voice → state = `distressed`/`resigned`.
3. Point out: **same words, different delivery** — and report whatever the model actually returns. Do not say the model ignores words: the representation still encodes sentence content (Step 5 sentence probe 0.9988 on `avg_3_9`), and on our own recordings the model was near chance overall.

> If you don't have a clean matched pair ready, **skip this**. Do not fake it.

---

## Technical Notes for Demo Runner

| item | command / detail |
|---|---|
| Server | `.\venv\Scripts\python.exe app\server.py` |
| Audio input | Browser mic (WebRTC) or `scripts/run_stream.py path/to/file.wav` |
| WebSocket protocol | `{"type":"start","mode":"safety","sample_rate":16000}` (Safety-first is the only mode) then binary float32 chunks |
| Production model | `models/wavlm_state.joblib` (C=0.1, thr=0.5908) |
| Candidate model | `models/step6_candidate_wavlm_state_C0.01.joblib` (C=0.01, thr=0.4997) — **not deployed** |
| 8 kHz path | Send `sample_rate:8000` in start message; engine resamples internally |
| Reset between calls | Refresh page or send `{"type":"reset"}` (if implemented) |

---

## Do Not Claim

- ❌ "Real-time telephony integration" — no SIP/WebRTC, no jitter buffer.
- ❌ "Works on Indian English/Hindi" — 50 own recordings (English 23 / Hindi 27; accent of the English not documented) were evaluated and the model was near chance (six-state UAR 0.126 on 48 clips); the language slices are too small for any language claim.
- ❌ "Generalises to real-world speech" / "validated on borrower calls" — tested only on acted corpora plus 50 own recordings, where it did not transfer.
- ❌ "High confidence means correct" — median top-class probability 0.93 on own recordings despite near-chance six-state agreement; that is model confidence, not calibrated prediction correctness.
- ❌ "Domain shift is the proven cause" — strongly supported by diagnostics, but annotation, speaker/device and acting-style effects also plausibly contribute.
- ❌ "Content-independent" — sentence probe approximately 0.999 (raw value 0.99884) on frozen features.
- ❌ "Production-ready" — demo only; operational FAR/recall need field calibration.
- ❌ "Call-level 100% recall = real performance" — original Step 7 values invalid (fresh-session-per-tick bug at `step7_final_test.py:323` + any-handoff definition counting pre-onset handoffs); corrected synthetic replay (historical `(1,2)` test): timely 0.561, early 0.421, false handoff 0.702 — not operational performance.

---

## Files Used in Demo

- `app/server.py` — FastAPI + WebSocket
- `app/index.html` — UI (waveform, state timeline, distress gauge, handoff banner)
- `src/streaming.py` — StreamingEngine, StreamingSession, 8 kHz resampling
- `src/decision_layer.py` — CallSession, safety latch, Config
- `results/human_label_eval.md`, `results/human_label_diagnostics.md` — 50-recording evaluation and diagnostics (for the limitations slide)
- `models/wavlm_state.joblib` — frozen production head (C=0.1)