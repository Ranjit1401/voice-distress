# Frozen-model evaluation on human-annotated own recordings

Run (UTC): 2026-12-14T16:03:13+00:00. Inference only: frozen production heads, no training, refitting, recalibration or tuning.

## Data

- Annotation rows: **50**; valid, unique, in manifest: **50**; rejected: none.
- An earlier expected count of 51 was incorrect; the verified count is 50. No annotation was recovered, added or edited.
- Annotators: **1** (one). Inter-annotator agreement **cannot be calculated**.
- Languages: {'HI': 27, 'EN': 23}. The remaining imported recordings are unlabelled and are **not** used.
- Human state labels: {'distressed': 5, 'cooperative': 14, 'stressed': 7, 'angry': 7, 'calm': 9, 'resigned': 6, 'evasive': 2}; perceived distress: {'yes': 33, 'no': 17}.

## Frozen model

- WavLM `microsoft/wavlm-base-plus`; layers {'arousal': 'layer_07', 'valence': 'avg_3_9', 'state': 'avg_3_9'}; state head C=0.1; distress threshold 0.5908 (validation-calibrated, unchanged).
- Feature parity vs stored training features: 6 clips {'ravdess': 1, 'cremad': 5}, max |diff| = 0.00e+00 -> PASS.
- Annotations SHA-256 unchanged: True.

## Results (95% CI: clip-level bootstrap)

| metric | n | value | 95% CI | Step 7 test (acted, reference) |
|---|---:|---:|---|---:|
| CCC arousal | 50 | 0.257 | [0.083, 0.409] | 0.687 |
| Pearson r arousal | 50 | 0.426 | [0.165, 0.644] | - |
| CCC valence | 50 | -0.084 | [-0.280, 0.130] | 0.663 |
| Pearson r valence | 50 | -0.108 | [-0.364, 0.157] | - |
| Six-state UAR | 48 | 0.126 | [0.049, 0.215] | 0.739 |
| Six-state accuracy / Cohen's kappa | 48 | 0.146 / -0.034 | - | - |
| Distress recall vs perceived distress | 33 pos | 0.273 | [0.121, 0.432] | 0.768 |
| Distress FAR vs perceived distress | 17 neg | 0.412 | [0.182, 0.667] | 0.094 |
| Distress recall vs human state distressed/resigned | 11 pos | 0.091 | [0.000, 0.300] | 0.768 |
| Distress FAR vs human state distressed/resigned | 39 neg | 0.385 | [0.239, 0.537] | 0.094 |

Six-state metrics exclude {'evasive': 2} (no matching model class); those clips are kept for arousal/valence and distress. Chance UAR over the 6 classes used: 0.167.

### Per-class recall (six-state)

| human class | support | recall | model predicted this class |
|---|---:|---:|---:|
| angry | 7 | 0.000 | 0 |
| calm | 9 | 0.444 | 24 |
| cooperative | 14 | 0.143 | 7 |
| distressed | 5 | 0.000 | 16 |
| resigned | 6 | 0.167 | 1 |
| stressed | 7 | 0.000 | 0 |

### Confusion matrix (rows = human, columns = model)

| | angry | calm | cooperative | distressed | resigned | stressed |
|---|---:|---:|---:|---:|---:|---:|
| angry | 0 | 2 | 2 | 3 | 0 | 0 |
| calm | 0 | 4 | 1 | 4 | 0 | 0 |
| cooperative | 0 | 6 | 2 | 6 | 0 | 0 |
| distressed | 0 | 5 | 0 | 0 | 0 | 0 |
| resigned | 0 | 3 | 2 | 0 | 1 | 0 |
| stressed | 0 | 4 | 0 | 3 | 0 | 0 |

### Distress confusion counts

- vs perceived distress: {'TP': 9, 'FP': 7, 'TN': 10, 'FN': 24}; mean distress score yes=0.302, no=0.424.
- vs human state: {'TP': 1, 'FP': 15, 'TN': 24, 'FN': 10}.
- Clips the annotator marked perceived-distress=yes while choosing a non-distress state: 22 (the two references differ a lot; both are reported).

### By language (descriptive only)

| language | n | n six-state | UAR | CCC arousal |
|---|---:|---:|---:|---:|
| EN | 23 | 22 | 0.089 | 0.290 |
| HI | 27 | 26 | 0.120 | 0.250 |

## Limitations

- One annotator: labels are one person's perception; no inter-annotator agreement, no adjudication, unknown label reliability.
- Small sample (n=50): wide confidence intervals; per-class supports of 5-14 clips; per-language slices are indicative only.
- Class imbalance in human labels (cooperative most frequent; distressed/resigned few); UAR is macro over classes the annotator used.
- Clip-level bootstrap ignores clustering by speaker (several clips per speaker), so CIs are likely too narrow.
- The 50 clips are the first ones the random queue served, not a designed stratified sample; the other imported clips are unlabelled.
- Acted/read speech by family members; source audio was lossy MP3 converted to WAV, while the model was trained on WAV (RAVDESS/CREMA-D).
- Human labels are perceived states, not the intended recording condition; arousal/valence scales differ from the training proxy labels.
- 'evasive' has no model class; those clips are excluded from six-state metrics only.
- Not comparable one-to-one with Step 7 (different labels, speakers, languages, recording conditions). Not a production-readiness claim.
