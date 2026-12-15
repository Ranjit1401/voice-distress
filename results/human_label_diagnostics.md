# Human-label evaluation: read-only diagnostics of the generalisation gap

Companion to `results/human_label_eval.md`. Aggregate statistics only: no recording IDs, filenames, speaker codes, private mappings or individual annotations. Machine-readable numbers: `results/human_label_diagnostics.json`.

**Nothing was changed:** no model, checkpoint, configuration, threshold, annotation, audio, manifest or earlier result was modified, and nothing was trained, tuned, refit or recalibrated. Two checks below (level normalisation and low-pass) ran **in memory only** to test hypotheses. They are not adopted and they don't change the model.

## Data compared

| Group | n | Notes |
|---|---:|---|
| Human-labelled own recordings | 50 | 6 speakers (12, 12, 8, 7, 6 and 5 clips), EN 23 and HI 27, one annotator |
| Training sample, CREMA-D | 400 | random, seed 42 |
| Training sample, RAVDESS | 200 | random, seed 42 |
| Step 7 test, CREMA-D | 1,224 | all |
| Step 7 test, RAVDESS | 240 | all |

Pitch was measured with a numpy YIN tracker on the 50 human clips and on 200 train and 200 test clips; only clips with at least 5 voiced frames are counted. `scipy.signal` and librosa `pyin` are blocked by this machine's DLL policy, so numpy versions were used.

## 1–2. Acoustic and recording-quality comparison (medians, p10–p90 in brackets)

| Measure | Human 50 | Train CREMA-D | Train RAVDESS | Test CREMA-D | Test RAVDESS |
|---|---|---|---|---|---|
| Duration, raw (s) | 4.20 [3.34–5.32] | 2.50 | 3.64 | 2.44 | 3.75 |
| Duration after silence trim (s) | 2.98 [2.11–3.99] | 2.37 | 1.74 | 2.26 | 1.78 |
| Speech fraction | 0.71 [0.55–0.89] | 1.00 | 0.47 | 1.00 | 0.48 |
| RMS level (dBFS) | **−14.2** [−25.3 to −12.1] | −33.2 | −38.3 | −32.0 | −35.1 |
| Peak (dBFS) | −2.5 | −14.6 | −21.7 | −13.4 | −18.0 |
| Crest factor (dB) | **11.8** [9.7–16.3] | 17.8 | 16.4 | 17.7 | 16.8 |
| Clipping (% samples) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Noise floor (dBFS, 10th percentile of frames) | −64 | −47 | −100 | −47 | −106 |
| Estimated dynamic range / SNR (dB) | 54 | 20 | 65 | 21 | 77 |
| Spectral centroid (Hz) | 563 | 562 | 753 | 558 | 846 |
| Energy above 4 kHz (%) | 0.55 | 0.48 | 1.44 | 0.37 | 1.88 |
| Bandwidth (−60 dB point, Hz) | 8,000 | 8,000 | 8,000 | 8,000 | 8,000 |
| Median F0 (Hz) | 173 | 193 | 216 | 201 | 198 |
| F0 variability (semitones SD) | 3.0 | 1.7 | 2.9 | 2.3 | 2.3 |

What stands out:
- **Level:** the human clips are about **19 dB louder** than training audio. Their peaks sit near −2.5 dBFS and their crest factor is about 6 dB lower. That pattern fits recording on a phone or app with automatic gain control or loudness normalisation, or the processing that comes with MP3 export. The WavLM front end used here does **not** normalise level (`do_normalize: false`), so the model sees this difference.
- **Bandwidth:** no MP3 low-pass cut-off was detected. Bandwidth reaches 8 kHz in all groups, so the planned low-pass check was skipped as not applicable.
- **Noise:** the human clips have a lower noise floor than CREMA-D and a higher one than RAVDESS. This is not obviously worse quality.
- **No clipping** in any group.
- **Speech:** human clips are longer, contain more pauses than CREMA-D, and show more varied pitch.

## 3. Prediction collapse

| | Human 50 | Step 7 test |
|---|---|---|
| Predicted calm / cooperative / distressed / resigned / angry / stressed (%) | **50 / 14 / 32 / 4 / 0 / 0** | 16 / 15 / 19 / 14 / 16 / 19 |
| Mean P(angry) | **0.002** | 0.155 |
| Mean P(stressed) | **0.022** | 0.183 |
| Median top-class probability | 0.93 | 0.90 |
| Median normalised entropy | 0.16 | 0.21 |
| Clips above distress threshold (%) | 32.0 | 31.6 |
| Predicted valence, median | +0.08 | −0.34 |

- The model is **just as confident** on the human clips as on its own test set, yet it is wrong most of the time: confident but miscalibrated, which is typical of out-of-distribution input. The class the annotator chose has a mean rank of 3.1 of 6 in the model's probabilities (chance 3.5), and is the model's top class only 14.6% of the time.
- Angry and stressed are effectively never considered: P(angry) is above 0.3 on 0% of clips and P(stressed) on 2%. Clips the annotator labelled *distressed* get P(calm) = 0.85 on average.
- Probabilities are only weakly tied to simple acoustic cues. The largest correlations: P(angry) with median F0 r = 0.29, P(distressed) with level r = 0.28.

### Embedding-space shift (frozen scaler, transform only)

| | Step 7 test | Human 50 |
|---|---|---|
| Median cosine similarity to nearest training clip | 0.77 | **0.43** |
| Human clips below the test set's 5th percentile | – | **100%** |
| Median standardised feature magnitude (RMS z) | 0.92 | 1.32; 74% of human clips above the test set's 95th percentile |

Every one of the 50 human clips sits further from the training data than 95% of Step 7 test clips. This is the clearest evidence in this investigation.

### In-memory level check (diagnostic only)

All 50 clips were rescaled to the median CREMA-D training level (−33.2 dBFS) and run through the same frozen model:

| | As recorded | Level-normalised |
|---|---:|---:|
| Six-state UAR | 0.126 | 0.178 |
| CCC arousal | 0.257 | 0.270 |
| CCC valence | −0.084 | −0.063 |
| Distress recall / FAR vs perceived distress | 0.273 / 0.412 | 0.303 / 0.353 |
| Predicted classes | calm 25, distressed 16, cooperative 7, resigned 2 | calm 25, distressed 17, cooperative 6, resigned 2 |

The predictions barely move, and every metric stays near chance. **The level difference alone does not explain the gap.** With n = 50 these small changes are within noise, and nothing here should be adopted as a fix.

## 4. Model predictions vs the annotator's labels

| Class | The annotator (n=50) | Model (n=50) |
|---|---:|---:|
| cooperative | 14 | 7 |
| calm | 9 | 25 |
| stressed | 7 | 0 |
| angry | 7 | 0 |
| resigned | 6 | 2 |
| distressed | 5 | 16 |
| evasive | 2 | – (no model class) |

## 5. Perceived distress vs discrete state

| The annotator's state | Perceived distress yes | Perceived distress no |
|---|---:|---:|
| angry | 7 | 0 |
| stressed | 7 | 0 |
| resigned | 6 | 0 |
| distressed | 5 | 0 |
| evasive | 2 | 0 |
| calm | 3 | 6 |
| cooperative | 3 | 11 |

- They answered "yes" for **every** clip in a negative state, and for 6 of 23 calm or cooperative clips. "Perceived distress" appears to have been read as "any negative or tense state". The model's distress score is narrower by design: P(distressed) + P(resigned).
- The two references agree on only 56% of clips. Neither is ground truth. They measure different things, so both are reported and neither should be read as the single correct one.
- Their arousal and valence ratings follow a different scale from the training proxy labels:

| State | The annotator's arousal / valence | Training proxy arousal / valence |
|---|---|---|
| stressed | −0.22 / −0.25 | +0.35 / −0.50 |
| resigned | +0.37 / −0.47 | −0.50 / −0.60 |
| distressed | +0.23 / −0.53 | +0.70 / −0.70 |
| cooperative | +0.01 / −0.09 | +0.50 / +0.80 |

  Part of the low CCC is therefore a **label-definition mismatch**, not only model error.
- Their median confidence was 0.575 (p10–p90 0.41–0.81), so they rated these clips as only moderately certain.

### Acted (intended) style, aggregate only

The intended recording style comes from the private key. It is used here only in aggregate and is the speaker's acted intention, not ground truth.

- **The annotator vs intended style:** their state matches the intended style on **38%** of clips (5 styles, chance about 20%). For example, of 10 intended-calm clips they labelled 6 cooperative; of 10 intended-distressed clips they labelled only 2 distressed.
- **Model vs intended style:** UAR **0.216** (chance 0.20). The model fails against the actors' intention as well, so annotation subjectivity is not the only cause.
- **What partly transfers:** the model's predicted arousal does track intended style (η² = 0.36). Predicted arousal is highest for intended-angry clips (0.75); their arousal ratings are highest there too (0.49).

## 6. English vs Hindi (too small for reliable comparison)

| | EN | HI |
|---|---:|---:|
| Clips / speakers | 23 / 5 | 27 / 5 |
| Six-state UAR vs the annotator | 0.089 | 0.120 |
| Model UAR vs intended style | 0.190 | 0.233 |
| The annotator agreement with intended style | 0.39 | 0.37 |
| Perceived distress yes (%) | 78 | 56 |
| Model "distressed" predictions | 4 | 12 |
| Median nearest-train cosine | 0.44 | 0.43 |

Both languages fail to the same degree and are equally far from the training data. Language is also confounded with speaker and style mix. **No language effect can be claimed from n = 23 vs 27.**

## Speaker-level effects (anonymised)

| η² (share of variance explained) | Human 50 | Step 7 test |
|---|---:|---:|
| Model distress score, by speaker | **0.23** | 0.06 |
| Model distress score, by label | 0.08 (the annotator's state); 0.04 (intended style) | **0.54** |
| Model arousal, by speaker | 0.06 | 0.08 |
| Model arousal, by label | 0.26 (the annotator's state); 0.36 (intended style) | 0.53 |
| Mean share of a speaker's clips in their most common predicted class | **0.60** | 0.28 |

On the human clips, the distress score depends more on **who is speaking** (or their phone and room) than on the emotion. On the test set it is the reverse. Caveats: there are only 6 speakers, styles are not balanced per speaker, and η² is inflated for small groups.

## 7. What the evidence supports

| Explanation | Status | Evidence |
|---|---|---|
| Domain shift (out-of-distribution input) | **Supported, strongly** | 100% of clips fall below the test set's 5th percentile for similarity to training data; confident but near-chance predictions; collapse onto 2–3 classes. |
| Recording-quality / channel differences | **Partly supported** | Clips are about 19 dB louder with about 6 dB lower crest factor, consistent with AGC/compression. No clipping, no band limit, noise not worse. Normalising level alone did not recover performance, so level is not the main cause. Compression, AGC, microphone and room effects beyond level remain **hypotheses**. |
| Acted-by-professionals vs amateur acting | **Partly supported** | The annotator recognised the intended style on only 38% of clips, so the portrayals may be weaker or more ambiguous than RAVDESS/CREMA-D. But both datasets are acted, so this is not acted-vs-natural speech. Natural speech was not tested. |
| Annotation subjectivity / label definition | **Supported as a contributor, not the sole cause** | Broad use of "perceived distress"; arousal/valence scale differs from the proxy labels; moderate confidence; only one annotator. The model is also at chance against intended style. |
| Speaker-level effects | **Supported, with caveats** | Speaker explains more of the distress score than the label does, the reverse of the test set. Only 6 speakers, confounded with device and style mix. |
| Language (EN vs HI) | **Hypothesis only** | No difference detectable; n too small; confounded with speaker. The training data is English only, so a language effect is plausible but untested. |

**Overall:** the Step 7 result (UAR 0.739) measures generalisation to **new speakers inside the same two studio corpora**. It does not show generalisation to new recording setups, new acting styles, or another language. The evidence points to a combined shift (recording channel, speaker and performance style) that places these clips far outside the training data. The near-chance metrics are better explained by that shift than by any single factor. These conclusions come from n = 50 and are descriptive.

## Limitations of this investigation

- n = 50 clips, 6 speakers, one annotator. Every comparison is descriptive, and no significance tests were run.
- The training groups are random samples (400 CREMA-D, 200 RAVDESS) for the acoustic statistics. The embedding comparison uses all training clips.
- Acoustic measures are simple aggregate proxies. "SNR" is a frame-energy percentile spread, not a measured SNR. F0 comes from a basic YIN tracker, and the gender mix differs between groups, which affects F0.
- The intended style is the actors' intention, not verified emotion. It is used only in aggregate.
- The in-memory level check tests one hypothesis. It is not a fix, and its effect is within noise at n = 50.
- Speaker, language, device and style are confounded in the human set, so their effects cannot be separated.
