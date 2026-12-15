import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, confusion_matrix

BASE = Path(__file__).resolve().parents[2]
DATA, MODELS, RESULTS = BASE / "data", BASE / "models", BASE / "results"
MODELS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

df = pd.read_csv(DATA / "metadata.csv")
X = np.load(DATA / "feat_egemaps.npy")
assert len(df) == len(X)

tr, va, te = (df.split == s for s in ["train", "val", "test"])


def ccc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    return 2 * cov / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)


def prep():
    return [SimpleImputer(strategy="median"), StandardScaler()]


results = {}

# ---- Arousal aur Valence (regression) ----
for target in ["arousal", "valence"]:
    model = make_pipeline(*prep(), SVR(C=1.0, epsilon=0.05))
    model.fit(X[tr], df.loc[tr, target])
    pred = np.clip(model.predict(X[te]), -1, 1)
    results[f"CCC_{target}"] = round(float(ccc(df.loc[te, target], pred)), 4)
    joblib.dump(model, MODELS / f"baseline_{target}.joblib")

# ---- Discrete state (classification) ----
clf = make_pipeline(*prep(), LogisticRegression(max_iter=2000, class_weight="balanced"))
clf.fit(X[tr], df.loc[tr, "state"])
pred_state = clf.predict(X[te])
results["UAR_state"] = round(float(recall_score(df.loc[te, "state"], pred_state, average="macro")), 4)
joblib.dump(clf, MODELS / "baseline_state.joblib")

# ---- Distress detection (recall at 10% false-alarm rate) ----
classes = list(clf.classes_)
idx = [classes.index(c) for c in ["distressed", "resigned"]]


def distress_score(Xs):
    return clf.predict_proba(Xs)[:, idx].sum(axis=1)


s_val, y_val = distress_score(X[va]), df.loc[va, "distress_flag"].values
s_te, y_te = distress_score(X[te]), df.loc[te, "distress_flag"].values

TARGET_FAR = 0.10
neg_scores = s_val[y_val == 0]
thr = float(np.quantile(neg_scores, 1 - TARGET_FAR))  # val par 10% false alarm
pred_d = s_te >= thr
recall_d = pred_d[y_te == 1].mean()
far_d = pred_d[y_te == 0].mean()
results["distress_threshold"] = round(thr, 4)
results["distress_recall"] = round(float(recall_d), 4)
results["distress_false_alarm_test"] = round(float(far_d), 4)

# ---- Dataset-wise breakdown ----
for ds in ["ravdess", "cremad"]:
    m = te & (df.dataset == ds)
    results[f"UAR_state_{ds}"] = round(float(recall_score(
        df.loc[m, "state"], clf.predict(X[m]), average="macro")), 4)

# ---- Confusion matrix ----
cm = pd.DataFrame(confusion_matrix(df.loc[te, "state"], pred_state, labels=classes),
                  index=classes, columns=classes)
cm.to_csv(RESULTS / "baseline_confusion_matrix.csv")

json.dump(results, open(RESULTS / "baseline_results.json", "w"), indent=2)

print("\n===== BASELINE RESULTS (test set) =====")
for k, v in results.items():
    print(f"{k:28s} {v}")
print("\nConfusion matrix (rows = asli, columns = predicted):")
print(cm)
print("\nSaved: results/baseline_results.json")