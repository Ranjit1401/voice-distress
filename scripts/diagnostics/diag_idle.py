import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
BASE = Path(__file__).resolve().parents[2]

import time
import numpy as np
import pandas as pd
from src.audio_utils import SR, load_audio
from src.streaming import StreamingEngine

eng = StreamingEngine()
df = pd.read_csv(BASE / "data/metadata.csv")
paths = df[df.split == "test"].path.sample(6, random_state=3)
y = np.concatenate([load_audio(p) for p in paths])[: SR * 13]


def run(gap_s):
    eng.reset()
    lat = []
    for s in range(12):
        r = eng.feed(y[s * SR:(s + 1) * SR])
        if r["speech"]:
            lat.append(r["latency_ms"])
        time.sleep(gap_s)
    return np.array(lat)


run(0.0)  # warm-up
for name, gap in [("back-to-back", 0.0), ("real-time (gap)", 0.85)]:
    lat = run(gap)
    print(f"{name:18s} n={len(lat)}  mean={lat.mean():.0f} ms  "
          f"p95={np.percentile(lat, 95):.0f} ms  max={lat.max():.0f} ms")