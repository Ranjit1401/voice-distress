# SvaraGuard — demo audio (finals)

All numbers below come from `demo/demo_results.json`, produced by
`scripts/demo/build_demo.py`. That script uses the production engine and the
Safety-first config imported from `app/server.py`: thr_extreme 0.85,
thr_high 0.5908, smooth_w 3, latch_k 3. It streams whole 1-second chunks,
exactly as the dashboard's file upload does (the UI drops a final partial
second). It runs inference only: no model, threshold or decision-layer
change. "p" below means p_distress = P(distressed) + P(resigned).

**The WAV files are not in Git.** `.gitignore` excludes `*.wav`; rebuild
them with the commands at the end. Own recordings must never be committed.

**Own-recording IDs are private.** They are not in this repository (blind
labelling); the team keeps them in the git-ignored local note
`demo/PRIVATE_ids.md`.

**Selection is not neutral.** The CREMA-D examples were *chosen* from the
Task 2 results (`results/matched_text_pairs.csv`) because the model gets them
right. They illustrate behaviour; they do not measure it. The representative
number is in `results/matched_text_report.md`: in 67.0% of the 179 test
pairs, NEU → calm AND FEA → distressed/resigned.

**Why handoff can never lock before 3 s.** The smoother divides by
smooth_w = 3 from the first update (`src/decision_layer.py:100-101`), so one
p = 1.0 at t = 1 s gives a smoothed 0.33. This is existing behaviour and was
not changed.

## Files

| File | What it is | Source | Licence / consent |
|---|---|---|---|
| `own_pair_EN_A.wav` / `own_pair_EN_B.wav` | Own pair EN: A = calm, B = distressed, same speaker, English, sentence ID 2 | Byte-identical copies of imported own recordings (SHA-256 checked; originals untouched) | Evaluation-only own data, written consent (`docs/DATASETS.md` §2.8). **Do not commit or share.** |
| `own_pair_HI_A.wav` / `own_pair_HI_B.wav` | Own pair HI: A = calm, B = distressed, same speaker, Hindi, sentence ID 3 | Same as above | Same as above |
| `crema_pair_neutral.wav` / `crema_pair_fearful.wav` | CREMA-D test speaker 1037, sentence IWL ("I would like a new alarm clock"), NEU / FEA | Copies of `1037_IWL_NEU_XX.wav` and `1037_IWL_FEA_XX.wav` | CREMA-D, ODbL 1.0 + DbCL 1.0 |
| `call_demo.wav` | Simulated call, 16 kHz mono, 11.48 s: neutral → sad → fearful → neutral, 0.5 s silence between | CREMA-D test speaker 1037 | Same as above |
| `call_demo_8k.wav` | The same call: resampled to 8 kHz, 300–3400 Hz FIR band-pass, G.711 μ-law (code from `scripts/evaluation/telephony_eval.py`) | Derived from `call_demo.wav` | Same as above |

- **Speaker check (own pairs):** both pairs are the same speaker saying the
  same sentence ID. Neither speaker appears in `data/metadata.csv` (no
  train, val or test split), which contains only RAVDESS and CREMA-D. The
  speaker code was checked, never printed.
- **Own sentence text:** NOT FOUND in the repository (the manifest stores
  only sentence IDs). Fill this in by hand before the pitch if you want to
  quote it.
- **CREMA-D speaker 1037** is in the held-out **test** split (never used for
  training, thresholds or model selection). RAVDESS is deliberately not used
  because of its non-commercial licence.

## 1. Own pairs (real, out-of-domain speech)

Verdict rule, fixed in code before running:
1. Whole-clip p(B) > p(A).
2. Whole-clip state: A is not distressed/resigned, B is.
3. Streaming: B latches handoff and A does not.

| Pair | Whole clip A (calm) | Whole clip B (distressed) | Stream A | Stream B | Verdict |
|---|---|---|---|---|---|
| **own pair EN** | calm, p 0.012, conf 0.988, arousal 0.60, valence −0.20 | **calm**, p 0.062, conf 0.938, arousal −0.45, valence −0.42 | 4 updates, **no handoff** | **handoff locked at 3.0 s** ("very high distress signal") | **Partially separated (2/3)**: whole-clip state is calm for both |
| **own pair HI** | calm, p 0.004, conf 0.988, arousal 0.67, valence 0.18 | resigned, p 0.914, conf 0.865, arousal −0.07, valence −0.53 | 4 updates, **no handoff** | **handoff locked at 3.0 s** ("very high distress signal") | **Separated (3/3)** |

Own pair EN per update:

| t (s) | A: state, p, conf, arousal, valence → action | B: state, p, conf, arousal, valence → action |
|---|---|---|
| 1 | angry, 0.000, 1.000, 0.76, −0.61 → slow_down_and_empathise | distressed, 1.000, 0.999, 0.89, −0.48 → slow_down_and_empathise |
| 2 | distressed, 0.943, 0.933, 0.81, −0.58 → slow_down_and_empathise | distressed, 0.784, 0.684, 0.02, −0.17 → slow_down_and_empathise |
| 3 | calm, 0.382, 0.617, 0.47, −0.47 → slow_down_and_empathise | resigned, 0.907, 0.687, −0.34, −0.51 → **handoff_to_human (latched)** |
| 4 | calm, 0.015, 0.985, 0.52, −0.19 → slow_down_and_empathise | resigned, 0.712, 0.419, −0.52, −0.64 → handoff_to_human (latched) |

Own pair HI per update:

| t (s) | A: state, p, conf, arousal, valence → action | B: state, p, conf, arousal, valence → action |
|---|---|---|
| 1 | (silence) → no update | resigned, 1.000, 1.000, −0.58, −0.99 → offer_restructuring |
| 2 | distressed, 0.689, 0.689, 0.67, 0.22 → continue | resigned, 0.995, 0.978, −0.38, −0.48 → offer_restructuring |
| 3 | calm, 0.004, 0.971, 0.42, 0.33 → continue | resigned, 0.996, 0.973, −0.22, −0.51 → **handoff_to_human (latched)** |
| 4 | calm, 0.001, 0.980, 0.73, 0.36 → continue | stressed, 0.438, 0.562, 0.14, −0.76 → handoff_to_human (latched) |
| 5 | — (clip ends) | distressed, 0.997, 0.759, 0.14, −0.51 → handoff_to_human (latched) |

- **Calm clips are not uniformly calm.** Own pair EN A shows "distressed" at 2 s and
  own pair HI A shows "distressed" at 2 s. Neither latched because the 3-update
  smoothing absorbed the spike.
- **This is 2 pairs out of 55 candidates.** On the 50-clip human-labelled
  evaluation the model was near chance (`results/human_label_eval.md`).
  These pairs are a demonstration, not evidence of accuracy on our own
  recordings.

## 2. CREMA-D backup pair (test speaker 1037, sentence IWL)

**How it was chosen (from Task 2 results).**
1. 105 of the 179 NEU/FEA test pairs had NEU → calm and FEA → distressed.
2. Speaker 1037 had the most such sentences (11).
3. IWL is that speaker's sentence with the largest p gap.

| Clip | Whole clip | Stream (2 updates) |
|---|---|---|
| neutral `1037_IWL_NEU_XX` | calm, p 0.0002, conf 0.9996, arousal −0.18, valence 0.19 | calm / calm → continue, continue; no handoff |
| fearful `1037_IWL_FEA_XX` | distressed, p 0.9988, conf 0.992, arousal 0.55, valence −0.51 | distressed (p 1.000) both updates → slow_down_and_empathise; **no handoff** |

- **The fearful clip alone does not trigger handoff in the UI.** It is
  2.54 s long, so only 2 whole chunks are sent, and the latch needs at least
  3 updates (see the note on the 3-s floor above).
- **Use this pair to show the state/p difference.** Use `call_demo.wav` to
  show the handoff.

## 3. Call demo (speaker 1037; segments in seconds)

| Segment | Clip | Start–end (s) |
|---|---|---|
| neutral | `1037_IWL_NEU_XX.wav` | 0.00–2.20 |
| sad | `1037_IWL_SAD_XX.wav` | 2.70–5.74 |
| fearful | `1037_IWL_FEA_XX.wav` | 6.24–8.77 |
| neutral | `1037_IOM_NEU_XX.wav` ("I'm on my way to the meeting") | 9.27–11.48 |

**Handoff timing**

| Version | Path | Handoff locks at | Reason |
|---|---|---|---|
| `call_demo.wav` (16 kHz) | streamed at 16 kHz | **6.0 s** | very high distress signal |
| `call_demo_8k.wav` | streamed natively at 8 kHz (server's 8 kHz input) | **7.0 s** | very high distress signal |
| `call_demo_8k.wav` | upsampled to 16 kHz first (what a browser upload does) | **7.0 s** | very high distress signal |

16 kHz per update (state, p → action):

| t (s) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | calm | calm | calm | resigned | resigned | resigned | resigned | distressed | distressed | resigned | resigned |
| p | 0.003 | 0.000 | 0.270 | 0.992 | 0.654 | 0.981 | 0.997 | 0.998 | 0.998 | 0.921 | 0.905 |
| action | continue | continue | continue | offer_restructuring | offer_restructuring | **handoff (latched)** | handoff | handoff | handoff | handoff | handoff |

8 kHz (native) per update:

| t (s) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| state | cooperative | calm | (silence) | resigned | resigned | (silence) | resigned | resigned | (silence) | resigned | resigned |
| p | 0.004 | 0.019 | — | 0.860 | 0.972 | — | 0.911 | 1.000 | — | 0.939 | 0.895 |
| action | continue | continue | no update | continue | offer_restructuring | no update | **handoff (latched)** | handoff | no update | handoff | handoff |

What this shows:
- **Handoff comes in the sad segment.** It locks at the end of the sad
  segment (sad maps to `resigned`, which counts as distress), **before** the
  fearful segment starts.
- **The latch is permanent.** It stays on through the final neutral
  segment, by design.
- **The phone version is about 1 s later.** The band-limited version makes
  some 1-s chunks that contain a pause fall under the silence gate
  (RMS < 0.003), so those seconds give no update. It still latches, 1 s
  later.
- **The end is not "calm" again.** The final neutral segment is labelled
  resigned because the 3-s window still contains fearful audio. With the
  latch on, the action stays handoff either way.

## Quality gate check (Task 4)

All eight demo files were re-streamed with the audio quality gate ON (the
new default). Every state, action and handoff time was identical to the
tables above, and no demo update was rated poor quality (0 of 39 speech
updates). The gate does not change the demo.

## Rebuild (PowerShell, repo root)

Each command refuses to overwrite existing outputs. To rebuild, delete the
demo files first, including `demo/demo_results.json`.

```
$env:HF_HUB_OFFLINE=1
.\venv\Scripts\python.exe scripts\demo\build_demo.py own-pair --lang EN --a <calm_id> --b <distressed_id>
.\venv\Scripts\python.exe scripts\demo\build_demo.py own-pair --lang HI --a <calm_id> --b <distressed_id>
.\venv\Scripts\python.exe scripts\demo\build_demo.py crema-pair
.\venv\Scripts\python.exe scripts\demo\build_demo.py call
```

**In the dashboard:** Audio & Demo Lab → Upload audio → pick a file. For a
pair comparison, use the Matched-Text page with A and B.
