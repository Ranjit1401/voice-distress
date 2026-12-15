# Calibration — production state model (VAL split)

**Split used: VAL** (1306 clips, 17 speakers). The Step 7
TEST per-clip probabilities were not saved (`results/step7_final_test_results.json`
has confusion matrices and aggregates only) and Step 7 is not re-run. VAL was
not used to fit the model (train only, `scripts/training/train_wavlm.py:79`),
but it was used for layer/C selection and the 0.5908 distress threshold, so
these numbers may be mildly optimistic.

Model `models/wavlm_state.joblib` (SHA-256 matches the production hash in
`results/step7_final_test_results.json`), frozen features
`data/feat_wavlm.npy` avg_3_9, `predict_proba` only. No refitting,
recalibration or threshold change. Sanity check: VAL UAR 0.6875
(saved value for avg_3_9 in `results/wavlm_layer_sweep_val.csv`: 0.6875).

| Metric | Value |
|---|---|
| **ECE (top-class, 15 equal-width bins)** | **0.1309** (95% CI 0.0984–0.1693, speaker bootstrap) |
| MCE (largest bin gap) | 0.2441 |
| Accuracy / mean top-class probability | 0.6845 / 0.8132 (model is overconfident on average) |
| Median top-class probability | 0.8925 |
| Distress-score ECE (p_distress vs binary distress flag, 15 bins) | 0.0824 |

Reliability table (top-class):

| Confidence bin | Clips | Accuracy | Mean confidence | Gap |
|---|---|---|---|---|
| 0.000-0.067 | 0 | — | — | — |
| 0.067-0.133 | 0 | — | — | — |
| 0.133-0.200 | 0 | — | — | — |
| 0.200-0.267 | 0 | — | — | — |
| 0.267-0.333 | 8 | 0.5 | 0.3185 | 0.1815 |
| 0.333-0.400 | 21 | 0.1905 | 0.3715 | 0.181 |
| 0.400-0.467 | 45 | 0.4 | 0.4373 | 0.0373 |
| 0.467-0.533 | 85 | 0.3176 | 0.5042 | 0.1865 |
| 0.533-0.600 | 86 | 0.4419 | 0.5649 | 0.123 |
| 0.600-0.667 | 94 | 0.5106 | 0.6348 | 0.1242 |
| 0.667-0.733 | 93 | 0.6237 | 0.7022 | 0.0785 |
| 0.733-0.800 | 74 | 0.5541 | 0.7689 | 0.2148 |
| 0.800-0.867 | 110 | 0.5909 | 0.835 | 0.2441 |
| 0.867-0.933 | 148 | 0.7365 | 0.9057 | 0.1692 |
| 0.933-1.000 | 542 | 0.8893 | 0.9831 | 0.0938 |

Notes:
- **This is acted, in-domain audio.** On our own recordings the median
  top-class probability was 0.93 with near-chance agreement
  (`results/human_label_eval.md`), so out-of-domain calibration is far worse
  than this.
- **No temperature scaling was applied.** That remains NOT DONE.

Reproduce: `.\venv\Scripts\python.exe scripts\evaluation\calibration_ece.py`
(refuses to overwrite its outputs). Full bins: `results/calibration_val.json`.
