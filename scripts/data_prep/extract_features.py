import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import opensmile
from joblib import Parallel, delayed

BASE = Path(__file__).resolve().parents[2]
DATA = BASE / "data"


def extract_one(path):
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    try:
        return smile.process_file(path).values[0]
    except Exception as e:
        print("Failed:", path, e)
        return np.full(88, np.nan)


if __name__ == "__main__":
    df = pd.read_csv(DATA / "metadata.csv")
    print("Files:", len(df), "- extracting, thoda time lagega...")

    feats = Parallel(n_jobs=-1, verbose=5)(
        delayed(extract_one)(p) for p in df["path"]
    )
    X = np.vstack(feats).astype("float32")

    np.save(DATA / "feat_egemaps.npy", X)
    print("Shape:", X.shape)
    print("NaN count:", int(np.isnan(X).sum()))
    print("Saved:", DATA / "feat_egemaps.npy")