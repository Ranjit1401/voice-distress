# Matched-text pair test (CREMA-D, Step 7 TEST split)

Same speaker, same sentence, different acted emotion. Frozen **production**
model (C=0.1, distress threshold 0.5908), inference only: no training,
refitting, recalibration or threshold change. Feature path = one streaming
update (`load_audio` -> `trim_silence` -> `engine._pooled` -> heads), each clip
processed whole. Script: `scripts/evaluation/matched_text_test.py`.
Per-pair rows: `results/matched_text_pairs.csv`.

| Metric | NEU vs FEA | NEU vs SAD |
|---|---|---|
| Pairs (speaker x sentence) | 179 | 179 |
| Speakers / sentences | 15 / 12 | 15 / 12 |
| p_distress(emotion) > p_distress(NEU) | 96.6% [92.7%, 99.4%] | 92.2% [87.2%, 96.1%] |
| NEU -> calm AND emotion -> distressed/resigned | 67.0% [57.5%, 76.1%] | 64.8% [53.6%, 75.4%] |
| Mean arousal difference (emotion - NEU) | +0.307 [+0.245, +0.371] | -0.113 [-0.168, -0.055] |
| Median arousal difference | +0.319 | -0.102 |
| Emotion clip p_distress >= 0.5908 | 82.1% | 77.1% |
| NEU clip p_distress >= 0.5908 | 8.9% | 8.9% |

95% CIs in brackets: speaker-clustered bootstrap (2000 resamples of the
15 speakers, seed 0).

## Notes

- **Data:** CREMA-D clips with `split == "test"` in `data/metadata.csv`
  (15 held-out speakers; never used for training, thresholds or model
  selection). 15 speakers x 12 sentences = 180 possible
  pairs; 1 (speaker, sentence) combination(s) have no clips in the
  dataset, giving 179 pairs.
- **IEO intensity rule (fixed before results):** neutral exists only at XX;
  fearful/sad use the MD clip. LO/HI clips are not used.
- **What this shows:** whether the model's output changes with emotional
  delivery when the words and the speaker are held constant. It is a
  within-pair comparison on **acted** speech; it does not show performance
  on real calls, and it does not show that lexical content is absent from the
  features (sentence probe 0.99884, `results/content_invariance.json`).
- Same test clips were already scored in Step 7; this is a different
  *analysis* of the frozen model on them, not a re-tuning. No result here was
  used to change the model, thresholds or decision layer.
- Clip durations: median 2.44 s, max 4.14 s;
  51 of 537 clips exceed the 3 s streaming
  window (processed whole here).
- Runtime: 94 s on CPU.

## Reproduce

```
$env:HF_HUB_OFFLINE=1
.\venv\Scripts\python.exe scripts\evaluation\matched_text_test.py
```
