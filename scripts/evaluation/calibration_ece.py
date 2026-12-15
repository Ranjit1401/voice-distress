"""Calibration (ECE, 15 bins) of the frozen production state model (finals Task 5).

Split: VAL. The Step 7 per-clip TEST probabilities were never saved
(results/step7_final_test_results.json holds confusion matrices and
aggregates only), and Step 7 is not re-run. VAL clips were not used to fit
the model (scripts/training/train_wavlm.py fits on train only), but VAL was
used for layer/C selection and the 0.5908 distress threshold, so VAL numbers
may be mildly optimistic.

Features: data/feat_wavlm.npy (frozen WavLM, offline extraction; the same
features the model was trained/selected on), avg_3_9 = mean of layers 3-9.
Model: models/wavlm_state.joblib (production, C=0.1), predict_proba only.
No refitting, recalibration or threshold change.

ECE = sum_b (n_b / N) * |acc_b - conf_b|, 15 equal-width bins over [0, 1],
on the top-class probability. Also: MCE, distress-score ECE (p_distress vs
the binary distress flag, 15 bins), and a speaker-clustered bootstrap CI.

Outputs (NEW files): results/calibration_val.json, results/calibration_report.md
Reproduce: .\\venv\\Scripts\\python.exe scripts\\evaluation\\calibration_ece.py
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "results" / "calibration_val.json"
OUT_MD = ROOT / "results" / "calibration_report.md"
PROD_SHA = "1823e53b6ae137788a7f6e984910e9586d9b44fd1bf120055eaa0c8fda154e5f"  # step7 hashes
N_BINS, N_BOOT, SEED = 15, 2000, 0


def ece_bins(conf, correct, n_bins=N_BINS):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows, ece, mce = [], 0.0, 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            rows.append({"bin": f"{edges[b]:.3f}-{edges[b+1]:.3f}", "n": 0})
            continue
        acc, cf = float(correct[m].mean()), float(conf[m].mean())
        gap = abs(acc - cf)
        ece += m.mean() * gap
        mce = max(mce, gap)
        rows.append({"bin": f"{edges[b]:.3f}-{edges[b+1]:.3f}", "n": int(m.sum()),
                     "accuracy": round(acc, 4), "mean_conf": round(cf, 4), "gap": round(gap, 4)})
    return float(ece), float(mce), rows


def main():
    for p in (OUT_JSON, OUT_MD):
        if p.exists():
            sys.exit(f"refusing to overwrite {p.relative_to(ROOT)}")
    mpath = ROOT / "models" / "wavlm_state.joblib"
    sha = hashlib.sha256(mpath.read_bytes()).hexdigest()
    assert sha == PROD_SHA, "models/wavlm_state.joblib is not the production model"
    meta = list(csv.DictReader(open(ROOT / "data" / "metadata.csv", newline="")))
    W = np.load(ROOT / "data" / "feat_wavlm.npy", mmap_mode="r")
    assert W.shape[0] == len(meta)
    va = np.array([r["split"] == "val" for r in meta])
    X = np.asarray(W[va][:, 3:10, :]).mean(axis=1)
    y = np.array([r["state"] for r in meta])[va]
    yd = np.array([int(r["distress_flag"]) for r in meta])[va]
    spk = np.array([r["speaker"] for r in meta])[va]

    clf = joblib.load(mpath)
    classes = list(clf.classes_)
    P = clf.predict_proba(X)
    pred = np.array(classes)[P.argmax(1)]
    conf = P.max(1)
    correct = (pred == y).astype(float)
    pdist = P[:, [classes.index("distressed"), classes.index("resigned")]].sum(1)
    uar = float(np.mean([(pred[y == c] == c).mean() for c in classes]))

    ece, mce, rows = ece_bins(conf, correct)
    d_ece, d_mce, d_rows = ece_bins(pdist, yd.astype(float))
    # speaker-clustered bootstrap
    rng = np.random.default_rng(SEED)
    speakers = np.unique(spk)
    groups = {s: np.where(spk == s)[0] for s in speakers}
    boots = []
    for _ in range(N_BOOT):
        ii = np.concatenate([groups[s] for s in rng.choice(speakers, len(speakers), replace=True)])
        boots.append(ece_bins(conf[ii], correct[ii])[0])
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

    res = {"split": "val", "clips": int(va.sum()), "speakers": int(len(speakers)),
           "model": "models/wavlm_state.joblib", "model_sha256": sha, "bins": N_BINS,
           "UAR_check": round(uar, 4), "accuracy": round(float(correct.mean()), 4),
           "mean_top_conf": round(float(conf.mean()), 4),
           "median_top_conf": round(float(np.median(conf)), 4),
           "ECE_top_class": round(ece, 4), "ECE_ci95_speaker_bootstrap": [round(c, 4) for c in ci],
           "MCE_top_class": round(mce, 4), "ECE_distress_score_vs_flag": round(d_ece, 4),
           "MCE_distress_score_vs_flag": round(d_mce, 4),
           "reliability_top_class": rows, "reliability_distress_score": d_rows}
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    tab = "\n".join(f"| {r['bin']} | {r['n']} | {r.get('accuracy', '—')} | {r.get('mean_conf', '—')} | {r.get('gap', '—')} |"
                    for r in rows)
    over = "overconfident" if res["mean_top_conf"] > res["accuracy"] else "underconfident"
    OUT_MD.write_text(f"""# Calibration — production state model (VAL split)

**Split used: VAL** ({res['clips']} clips, {res['speakers']} speakers). The Step 7
TEST per-clip probabilities were not saved (`results/step7_final_test_results.json`
has confusion matrices and aggregates only) and Step 7 is not re-run. VAL was
not used to fit the model (train only, `scripts/training/train_wavlm.py:79`),
but it was used for layer/C selection and the 0.5908 distress threshold, so
these numbers may be mildly optimistic.

Model `models/wavlm_state.joblib` (SHA-256 matches the production hash in
`results/step7_final_test_results.json`), frozen features
`data/feat_wavlm.npy` avg_3_9, `predict_proba` only. No refitting,
recalibration or threshold change. Sanity check: VAL UAR {res['UAR_check']}
(saved value for avg_3_9 in `results/wavlm_layer_sweep_val.csv`: 0.6875).

| Metric | Value |
|---|---|
| **ECE (top-class, 15 equal-width bins)** | **{res['ECE_top_class']}** (95% CI {res['ECE_ci95_speaker_bootstrap'][0]}–{res['ECE_ci95_speaker_bootstrap'][1]}, speaker bootstrap) |
| MCE (largest bin gap) | {res['MCE_top_class']} |
| Accuracy / mean top-class probability | {res['accuracy']} / {res['mean_top_conf']} (model is {over} on average) |
| Median top-class probability | {res['median_top_conf']} |
| Distress-score ECE (p_distress vs binary distress flag, 15 bins) | {res['ECE_distress_score_vs_flag']} |

Reliability table (top-class):

| Confidence bin | Clips | Accuracy | Mean confidence | Gap |
|---|---|---|---|---|
{tab}

Notes:
- **This is acted, in-domain audio.** On our own recordings the median
  top-class probability was 0.93 with near-chance agreement
  (`results/human_label_eval.md`), so out-of-domain calibration is far worse
  than this.
- **No temperature scaling was applied.** That remains NOT DONE.

Reproduce: `.\\venv\\Scripts\\python.exe scripts\\evaluation\\calibration_ece.py`
(refuses to overwrite its outputs). Full bins: `results/calibration_val.json`.
""", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("reliability")}, indent=2))


if __name__ == "__main__":
    main()
