import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score

BASE = Path(__file__).resolve().parents[2]
DATA, RESULTS = BASE / "data", BASE / "results"

df = pd.read_csv(DATA / "metadata.csv")
W = np.load(DATA / "feat_wavlm.npy")
X = W[:, 3:10, :].mean(axis=1)  # avg_3_9 (Step 7 ka best feature)


def uar(y, p):
    return recall_score(y, p, average="macro")


def clf():
    return LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced")


# ---- CREMA-D ki sentences ko seen / unseen mein baanto ----
cd = df.dataset == "cremad"
sents = sorted(df.loc[cd, "text_id"].unique())
unseen = [s for i, s in enumerate(sents) if i % 3 == 0]   # 4 sentences
seen = [s for s in sents if s not in unseen]              # 8 sentences
print("Seen sentences  :", seen)
print("Unseen sentences:", unseen)

tr_seen = cd & (df.split == "train") & df.text_id.isin(seen)
te_seen = cd & (df.split == "test") & df.text_id.isin(seen)
te_unseen = cd & (df.split == "test") & df.text_id.isin(unseen)
print("train clips:", int(tr_seen.sum()), "| test seen:", int(te_seen.sum()),
      "| test unseen:", int(te_unseen.sum()))

scaler = StandardScaler().fit(X[tr_seen])
Z = scaler.transform(X)


# ---- Linear erasure: sentence wali direction hatao ----
def fit_eraser(Z, mask):
    sub = df[mask]
    Zs = Z[mask.values]
    # pehle emotion ka asar hatao, taaki sirf sentence ka fark bache
    resid = Zs - pd.DataFrame(Zs).groupby(sub["emotion"].values).transform("mean").values
    mu = pd.DataFrame(resid).groupby(sub["text_id"].values).mean().values
    mu = mu - mu.mean(axis=0)
    _, _, Vt = np.linalg.svd(mu, full_matrices=False)
    return Vt[: len(seen) - 1]


V = fit_eraser(Z, tr_seen)
Z_erased = Z - (Z @ V.T) @ V


def evaluate(Zf):
    m = clf().fit(Zf[tr_seen], df.loc[tr_seen, "state"])
    p = clf().fit(Zf[tr_seen], df.loc[tr_seen, "text_id"])
    return {
        "UAR_seen_sentences": uar(df.loc[te_seen, "state"], m.predict(Zf[te_seen])),
        "UAR_unseen_sentences": uar(df.loc[te_unseen, "state"], m.predict(Zf[te_unseen])),
        "sentence_probe_acc": float((p.predict(Zf[te_seen]) == df.loc[te_seen, "text_id"]).mean()),
    }


raw = evaluate(Z)
erased = evaluate(Z_erased)

# ---- Text-only baseline (sirf sentence ID se emotion) ----
T = pd.get_dummies(df["text_id"]).values.astype(float)
tm = clf().fit(T[tr_seen], df.loc[tr_seen, "state"])
text_uar = uar(df.loc[te_seen, "state"], tm.predict(T[te_seen]))

res = {"text_only_UAR": text_uar, "chance_UAR": 1 / 6,
       "sentence_probe_chance": 1 / len(seen), "raw_wavlm": raw, "erased_wavlm": erased}
json.dump(res, open(RESULTS / "content_invariance.json", "w"), indent=2)

print("\n===== CONTENT-INVARIANCE (CREMA-D, test speakers) =====")
print(f"Text-only baseline UAR (sentence ID se) : {text_uar:.3f}   (random = 0.167)\n")
print(f"{'':28s} {'WavLM raw':>10s} {'WavLM erased':>13s}")
for k in ["UAR_seen_sentences", "UAR_unseen_sentences", "sentence_probe_acc"]:
    print(f"{k:28s} {raw[k]:>10.3f} {erased[k]:>13.3f}")
print(f"\n(sentence_probe chance = {1/len(seen):.3f})")
print("Saved: results/content_invariance.json")