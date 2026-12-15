import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
BASE = Path(__file__).resolve().parents[2]

import argparse
import json
import numpy as np
import pandas as pd
from src.audio_utils import SR, load_audio
from src.streaming import StreamingEngine

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3, help="har speaker ki kitni normal + kitni distress calls")
args = ap.parse_args()

df = pd.read_csv(BASE / "data/metadata.csv")
eng = StreamingEngine()
(BASE / "results").mkdir(exist_ok=True)
KEEP = ["t", "speech", "p_distress", "state", "conf", "arousal", "valence", "latency_ms"]


def make_call(paths):
    ys = [load_audio(str(p)) for p in paths]
    return np.concatenate(ys), [len(y) / SR for y in ys]


def run_call(y):
    eng.reset()
    ticks = []
    for s in range(len(y) // SR):
        r = eng.feed(y[s * SR:(s + 1) * SR])
        ticks.append({k: r.get(k) for k in KEEP})
    return ticks


for split in ["val", "test"]:
    out_file = BASE / f"results/sim_calls_{split}.json"
    if out_file.exists():
        print(split, "pehle se bana hua hai, skip")
        continue
    rng = np.random.default_rng(7 if split == "val" else 8)
    g_split = df[df.split == split]
    calls = []
    for spk in sorted(g_split.speaker.unique()):
        g = g_split[g_split.speaker == spk]
        dis = g[g.distress_flag == 1].path.tolist()
        non = g[g.distress_flag == 0].path.tolist()
        if len(dis) < 4 or len(non) < 12:
            continue
        for j in range(args.n):
            y, _ = make_call(rng.choice(non, 12, replace=False))
            calls.append(dict(id=f"{spk}_n{j}", speaker=spk, kind="normal",
                              onset=None, ticks=run_call(y)))
            pre, post = rng.choice(non, 5, replace=False), rng.choice(dis, 4, replace=False)
            y, durs = make_call(list(pre) + list(post))
            calls.append(dict(id=f"{spk}_d{j}", speaker=spk, kind="distress",
                              onset=float(sum(durs[:5])), ticks=run_call(y)))
        print(f"[{split}] {spk} done  (total calls so far: {len(calls)})", flush=True)
    json.dump(calls, open(out_file, "w"))
    print("Saved:", out_file)