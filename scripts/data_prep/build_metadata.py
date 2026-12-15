import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
DATA = BASE / "data"

# Dataset ke emotion codes
RAV_EMO = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad",
           "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"}
CREMA_EMO = {"NEU": "neutral", "HAP": "happy", "SAD": "sad",
             "ANG": "angry", "FEA": "fearful", "DIS": "disgust"}

# Hamari mapping: emotion -> (arousal, valence)
AV = {
    "neutral":   (0.0, 0.0),
    "calm":      (-0.5, 0.3),
    "happy":     (0.5, 0.8),
    "sad":       (-0.5, -0.6),
    "angry":     (0.8, -0.7),
    "fearful":   (0.7, -0.7),
    "disgust":   (0.3, -0.6),
    "surprised": (0.7, 0.3),
}

# Hamari mapping: emotion -> project ki discrete state
STATE = {
    "neutral": "calm", "calm": "calm", "happy": "cooperative",
    "sad": "resigned", "angry": "angry", "fearful": "distressed",
    "disgust": "stressed", "surprised": "stressed",
}

rows = []

# ---- RAVDESS ----
for f in sorted((DATA / "ravdess").rglob("*.wav")):
    p = f.stem.split("-")
    emo = RAV_EMO[p[2]]
    actor = int(p[6])
    rows.append({
        "path": str(f.relative_to(BASE)), "dataset": "ravdess", "speaker": f"rav_{actor:02d}",
        "gender": "male" if actor % 2 == 1 else "female",
        "text_id": f"rav_{p[4]}", "emotion": emo,
    })

# ---- CREMA-D ----
for f in sorted((DATA / "cremad").rglob("*.wav")):
    p = f.stem.split("_")
    emo = CREMA_EMO[p[2]]
    rows.append({
        "path": str(f.relative_to(BASE)), "dataset": "cremad", "speaker": f"crema_{p[0]}",
        "gender": "unknown", "text_id": f"crema_{p[1]}", "emotion": emo,
    })

df = pd.DataFrame(rows)
df["arousal"] = df["emotion"].map(lambda e: AV[e][0])
df["valence"] = df["emotion"].map(lambda e: AV[e][1])
df["state"] = df["emotion"].map(STATE)
df["distress_flag"] = df["emotion"].isin(["fearful", "sad"]).astype(int)

# ---- Speaker-independent split ----
split_of = {}
# RAVDESS: actor 1-16 train, 17-20 val, 21-24 test (ladke-ladki barabar)
for a in range(1, 25):
    split_of[f"rav_{a:02d}"] = "train" if a <= 16 else ("val" if a <= 20 else "test")
# CREMA-D: speakers ko random (fixed seed) baantna
crema_spk = sorted(df[df.dataset == "cremad"]["speaker"].unique())
rng = np.random.default_rng(42)
rng.shuffle(crema_spk)
n = len(crema_spk)
n_train, n_val = int(0.7 * n), int(0.15 * n)
for i, s in enumerate(crema_spk):
    split_of[s] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")

df["split"] = df["speaker"].map(split_of)

# Safety check: koi speaker 2 splits mein nahi hona chahiye
assert (df.groupby("speaker")["split"].nunique() == 1).all()

df.to_csv(DATA / "metadata.csv", index=False)
print("Total files:", len(df))
print(df.groupby(["dataset", "split"]).size())
print()
print(df.groupby(["split", "state"]).size().unstack(fill_value=0))
print("\nSaved:", DATA / "metadata.csv")