import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import recall_score, confusion_matrix

BASE = Path(__file__).resolve().parents[2]
DATA, MODELS, RESULTS = BASE / "data", BASE / "models", BASE / "results"

df = pd.read_csv(DATA / "metadata.csv")
W = np.load(DATA / "feat_wavlm.npy")  # (N, 13, 768)
assert len(df) == len(W)
tr, va, te = (df.split == s for s in ["train", "val", "test"])


def ccc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    return 2 * cov / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)


def uar(y, p):
    return recall_score(y, p, average="macro")


# ---- Candidate features: har layer + beech ki layers ka average ----
cands = {f"layer_{i:02d}": W[:, i, :] for i in range(13)}
cands["avg_3_9"] = W[:, 3:10, :].mean(axis=1)


def reg_model():
    return make_pipeline(StandardScaler(), Ridge(alpha=100.0))


def clf_model():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced"))


# ---- 1) Layer sweep (sirf VAL set par) ----
print("Layer sweep chal raha hai (3 se 6 minute lagenge)...\n")
rows = []
for name, X in cands.items():
    r = {"feature": name}
    for t in ["arousal", "valence"]:
        m = reg_model().fit(X[tr], df.loc[tr, t])
        r[f"val_CCC_{t}"] = ccc(df.loc[va, t], np.clip(m.predict(X[va]), -1, 1))
    c = clf_model().fit(X[tr], df.loc[tr, "state"])
    r["val_UAR_state"] = uar(df.loc[va, "state"], c.predict(X[va]))
    rows.append(r)
    print(f"{name:10s} arousal={r['val_CCC_arousal']:.3f}  "
          f"valence={r['val_CCC_valence']:.3f}  UAR={r['val_UAR_state']:.3f}")

sweep = pd.DataFrame(rows).set_index("feature")
sweep.round(4).to_csv(RESULTS / "wavlm_layer_sweep_val.csv")

best_a = sweep["val_CCC_arousal"].idxmax()
best_v = sweep["val_CCC_valence"].idxmax()
best_s = sweep["val_UAR_state"].idxmax()
print(f"\nBest (val par): arousal={best_a}, valence={best_v}, state={best_s}")

# ---- 2) Final training + TEST evaluation ----
res = {"best_layer_arousal": best_a, "best_layer_valence": best_v, "best_layer_state": best_s}

for t, b in [("arousal", best_a), ("valence", best_v)]:
    m = reg_model().fit(cands[b][tr], df.loc[tr, t])
    res[f"CCC_{t}"] = round(float(ccc(df.loc[te, t], np.clip(m.predict(cands[b][te]), -1, 1))), 4)
    joblib.dump(m, MODELS / f"wavlm_{t}.joblib")

Xs = cands[best_s]
clf = clf_model().fit(Xs[tr], df.loc[tr, "state"])
pred = clf.predict(Xs[te])
res["UAR_state"] = round(float(uar(df.loc[te, "state"], pred)), 4)
joblib.dump(clf, MODELS / "wavlm_state.joblib")

# ---- Distress recall @ 10% false alarm (threshold VAL se, score TEST par) ----
classes = list(clf.classes_)
idx = [classes.index(c) for c in ["distressed", "resigned"]]


def dscore(X):
    return clf.predict_proba(X)[:, idx].sum(axis=1)


s_val, y_val = dscore(Xs[va]), df.loc[va, "distress_flag"].values
s_te, y_te = dscore(Xs[te]), df.loc[te, "distress_flag"].values
thr = float(np.quantile(s_val[y_val == 0], 1 - 0.10))
pd_ = s_te >= thr
res["distress_threshold"] = round(thr, 4)
res["distress_recall"] = round(float(pd_[y_te == 1].mean()), 4)
res["distress_false_alarm_test"] = round(float(pd_[y_te == 0].mean()), 4)

for ds in ["ravdess", "cremad"]:
    m = te & (df.dataset == ds)
    res[f"UAR_state_{ds}"] = round(float(uar(df.loc[m, "state"], clf.predict(Xs[m]))), 4)

cm = pd.DataFrame(confusion_matrix(df.loc[te, "state"], pred, labels=classes),
                  index=classes, columns=classes)
cm.to_csv(RESULTS / "wavlm_confusion_matrix.csv")
json.dump(res, open(RESULTS / "wavlm_results.json", "w"), indent=2)

# ---- 3) Baseline vs WavLM ----
base = json.load(open(RESULTS / "baseline_results.json"))
print("\n===== BASELINE vs WAVLM (test set) =====")
print(f"{'metric':28s} {'baseline':>10s} {'wavlm':>10s}")
for k in ["CCC_arousal", "CCC_valence", "UAR_state", "UAR_state_ravdess",
          "UAR_state_cremad", "distress_recall", "distress_false_alarm_test"]:
    print(f"{k:28s} {base[k]:>10} {res[k]:>10}")
print("\nConfusion matrix (rows = asli, columns = predicted):")
print(cm)
print("\nSaved: results/wavlm_results.json, results/wavlm_layer_sweep_val.csv")