import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import recall_score

BASE = Path(__file__).resolve().parents[2]
DATA, MODELS, RESULTS = BASE / "data", BASE / "models", BASE / "results"

df = pd.read_csv(DATA / "metadata.csv")
W = np.load(DATA / "feat_wavlm.npy")
res = json.load(open(RESULTS / "wavlm_results.json"))


def get_feat(name):
    if name == "avg_3_9":
        return W[:, 3:10, :].mean(axis=1)
    return W[:, int(name.split("_")[1]), :]


def ccc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    return 2 * cov / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)


# ---- Demographics jodna ----
df["age"] = np.nan
files = list((DATA / "cremad").rglob("*emographics*.csv"))
if files:
    d = pd.read_csv(files[0])
    d.columns = [c.strip().lower() for c in d.columns]
    print("Demographics columns:", list(d.columns))
    c_id = next(c for c in d.columns if "actor" in c or c == "id")
    c_age = next((c for c in d.columns if "age" in c), None)
    c_sex = next((c for c in d.columns if "sex" in c or "gender" in c), None)
    for _, r in d.iterrows():
        spk = f"crema_{int(r[c_id])}"
        m = df.speaker == spk
        if c_sex:
            df.loc[m, "gender"] = str(r[c_sex]).strip().lower()
        if c_age:
            df.loc[m, "age"] = float(r[c_age])
else:
    print("!! Demographics file nahi mili - CREMA-D ka gender/age use nahi hoga.")

df["gender"] = df["gender"].replace({"m": "male", "f": "female"})
df.loc[~df.gender.isin(["male", "female"]), "gender"] = np.nan
df["age_band"] = pd.cut(df["age"], [0, 29, 44, 200], labels=["<30", "30-44", "45+"])

# ---- Test set par predictions ----
te = (df.split == "test").values
Xa, Xv, Xs = (get_feat(res[k]) for k in
              ["best_layer_arousal", "best_layer_valence", "best_layer_state"])
ma = joblib.load(MODELS / "wavlm_arousal.joblib")
mv = joblib.load(MODELS / "wavlm_valence.joblib")
clf = joblib.load(MODELS / "wavlm_state.joblib")

t = df[te].copy()
t["pa"] = np.clip(ma.predict(Xa[te]), -1, 1)
t["pv"] = np.clip(mv.predict(Xv[te]), -1, 1)
t["pred_state"] = clf.predict(Xs[te])
classes = list(clf.classes_)
idx = [classes.index(c) for c in ["distressed", "resigned"]]
t["d_pred"] = clf.predict_proba(Xs[te])[:, idx].sum(axis=1) >= res["distress_threshold"]


def summarize(g):
    o = {"n_clips": len(g), "n_speakers": g.speaker.nunique()}
    o["CCC_arousal"] = ccc(g.arousal, g.pa)
    o["CCC_valence"] = ccc(g.valence, g.pv)
    o["UAR_state"] = recall_score(g.state, g.pred_state, average="macro",
                                  labels=sorted(g.state.unique()))
    pos, neg = g[g.distress_flag == 1], g[g.distress_flag == 0]
    o["distress_recall"] = pos.d_pred.mean() if len(pos) else np.nan
    o["false_alarm"] = neg.d_pred.mean() if len(neg) else np.nan
    return pd.Series(o)


metrics = ["CCC_arousal", "CCC_valence", "UAR_state", "distress_recall", "false_alarm"]
all_tables = []
for col in ["gender", "age_band", "dataset"]:
    sub = t.dropna(subset=[col])
    if sub[col].nunique() < 2:
        print(f"\n[{col}] skip (2 se kam group)")
        continue
    tab = sub.groupby(col, observed=True).apply(summarize, include_groups=False)
    print(f"\n===== {col.upper()} (test set) =====")
    print(tab.round(3).to_string())
    print("GAP (max - min):", {m: round(float(tab[m].max() - tab[m].min()), 3) for m in metrics})
    tab.insert(0, "group_by", col)
    all_tables.append(tab.reset_index().rename(columns={col: "group"}))

if all_tables:
    pd.concat(all_tables).round(4).to_csv(RESULTS / "fairness_breakdown.csv", index=False)
    print("\nSaved: results/fairness_breakdown.csv")