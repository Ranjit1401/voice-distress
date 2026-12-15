import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
BASE = Path(__file__).resolve().parents[2]

import time
import numpy as np
import pandas as pd
import torch
from concurrent.futures import ThreadPoolExecutor
from src.audio_utils import SR, load_audio
from src.streaming import StreamingEngine

eng = StreamingEngine()
df = pd.read_csv(BASE / "data/metadata.csv")
paths = df[df.split == "test"].path.sample(6, random_state=3)
y = np.concatenate([load_audio(p) for p in paths])[: SR * 12]


def bench():
    eng.reset()
    tot, ext, fwd = [], [], []
    for s in range(10):
        r = eng.feed(y[s * SR:(s + 1) * SR])
        if r["speech"]:
            tot.append(r["latency_ms"])
    win = y[: SR * 3]
    for _ in range(5):
        t0 = time.perf_counter()
        inp = eng.fe(win, sampling_rate=SR, return_tensors="pt")
        t1 = time.perf_counter()
        with torch.inference_mode():
            eng.model(inp.input_values, output_hidden_states=True)
        t2 = time.perf_counter()
        ext.append((t1 - t0) * 1000)
        fwd.append((t2 - t1) * 1000)
    return dict(threads=torch.get_num_threads(), total_ms=np.mean(tot),
                extractor_ms=np.mean(ext), wavlm_ms=np.mean(fwd))


def worker_set4():
    torch.set_num_threads(4)
    bench()
    return bench()


def worker_default():
    bench()
    return bench()


bench()  # warm-up
rows = {"main thread": bench()}
with ThreadPoolExecutor(max_workers=1) as ex:
    rows["worker (default)"] = ex.submit(worker_default).result()
with ThreadPoolExecutor(max_workers=1) as ex:
    rows["worker (set 4)"] = ex.submit(worker_set4).result()

print(f"\n{'where':18s} {'threads':>7s} {'total':>8s} {'extractor':>10s} {'wavlm':>8s}")
for k, r in rows.items():
    print(f"{k:18s} {r['threads']:>7d} {r['total_ms']:>8.0f} {r['extractor_ms']:>10.0f} {r['wavlm_ms']:>8.0f}")