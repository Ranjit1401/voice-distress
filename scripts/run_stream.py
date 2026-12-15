import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
BASE = Path(__file__).resolve().parents[1]

import argparse
import json
import time
import numpy as np
import pandas as pd
from src.audio_utils import SR, load_audio
from src.streaming import StreamingEngine

ap = argparse.ArgumentParser()
ap.add_argument("--wav", nargs="*", help="apni wav files (nahi diya to test set ke random clips)")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--realtime", action="store_true", help="1 sec chunk ke beech sach mein ruko")
args = ap.parse_args()

eng = StreamingEngine()

if args.wav:
    items = [(p, "?") for p in args.wav]
else:
    df = pd.read_csv(BASE / "data/metadata.csv")
    sel = df[df.split == "test"].sample(args.n, random_state=1)
    items = list(zip(sel.path, sel.state))

lat = []
for i, (path, true_state) in enumerate(items):
    y = load_audio(path)
    eng.reset()  # har clip ek nayi call
    print(f"\n--- call {i + 1} | asli state: {true_state} | {Path(path).name}")
    for s in range(len(y) // SR):
        r = eng.feed(y[s * SR:(s + 1) * SR])
        if r["speech"]:
            lat.append(r["latency_ms"])
            print(f"t={r['t']:>4}s  a={r['arousal']:+.2f} v={r['valence']:+.2f}  "
                  f"{r['state']}({r['conf']:.2f})  p_distress={r['p_distress']:.2f}  "
                  f"-> {r['action']}  [{r['reason']}]  {r['latency_ms']:.0f} ms")
        else:
            print(f"t={r['t']:>4}s  {r['state']}")
        if args.realtime:
            time.sleep(max(0.0, 1.0 - r["latency_ms"] / 1000))

lat = np.array(lat)
stats = {"n_updates": int(len(lat)), "mean_ms": float(lat.mean()),
         "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
         "max_ms": float(lat.max()), "frac_under_500ms": float((lat < 500).mean()),
         "window_sec": 3.0, "device": "cpu"}
json.dump(stats, open(BASE / "results/streaming_latency.json", "w"), indent=2)

print("\n===== LATENCY (target: 500 ms se kam) =====")
for k, v in stats.items():
    print(f"{k:18s} {round(v, 1) if isinstance(v, float) else v}")
print("PASS" if stats["p95_ms"] < 500 else "FAIL (p95 500 ms se upar)")