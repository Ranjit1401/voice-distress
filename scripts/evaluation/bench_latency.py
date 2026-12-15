import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
BASE = Path(__file__).resolve().parents[2]

import json
import numpy as np
import pandas as pd
import torch
from src.audio_utils import SR, load_audio
from src.streaming import StreamingEngine

eng = StreamingEngine()
df = pd.read_csv(BASE / "data/metadata.csv")
test = df[df.split == "test"]
rng = np.random.default_rng(5)

# 20 lambi calls (~20 sec), taaki 3 sec ki window poori bhari rahe
calls = [np.concatenate([load_audio(p) for p in rng.choice(test.path, 8, replace=False)])
         for _ in range(20)]


def bench(threads):
    torch.set_num_threads(threads)
    eng.reset()
    eng.feed(calls[0][:SR * 3])  # warm-up
    lat = []
    for y in calls:
        eng.reset()
        for s in range(len(y) // SR):
            r = eng.feed(y[s * SR:(s + 1) * SR])
            if r["speech"]:
                lat.append(r["latency_ms"])
    return np.array(lat)


default_th = torch.get_num_threads()
print("torch default threads:", default_th)
results = {}
print(f"\n{'threads':>8s} {'n':>5s} {'mean':>7s} {'p95':>7s} {'p99':>7s} {'max':>7s} {'<500ms':>8s}")
for th in sorted({2, 4, default_th}):
    lat = bench(th)
    results[str(th)] = {"n": int(len(lat)), "mean_ms": float(lat.mean()),
                        "p95_ms": float(np.percentile(lat, 95)),
                        "p99_ms": float(np.percentile(lat, 99)),
                        "max_ms": float(lat.max()),
                        "frac_under_500ms": float((lat < 500).mean())}
    r = results[str(th)]
    print(f"{th:>8d} {r['n']:>5d} {r['mean_ms']:>7.0f} {r['p95_ms']:>7.0f} "
          f"{r['p99_ms']:>7.0f} {r['max_ms']:>7.0f} {r['frac_under_500ms']:>8.4f}")

json.dump(results, open(BASE / "results/latency_bench.json", "w"), indent=2)
print("Saved: results/latency_bench.json")