import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
BASE = Path(__file__).resolve().parents[2]

import sys
import time
import ctypes
import threading
from ctypes import wintypes

mode = sys.argv[1] if len(sys.argv) > 1 else "base"

import numpy as np
import pandas as pd
import torch
from src.audio_utils import SR, load_audio
from src.streaming import StreamingEngine


def disable_power_throttling():
    """Windows: process ko EcoQoS / power throttling se bahar nikalo + priority badhao."""
    class PTS(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                          ctypes.c_void_p, wintypes.DWORD]
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    h = k32.GetCurrentProcess()
    s = PTS(1, 0x1, 0x0)  # execution-speed throttling OFF
    ok = k32.SetProcessInformation(h, 4, ctypes.byref(s), ctypes.sizeof(s))
    k32.SetPriorityClass(h, 0x8000)  # ABOVE_NORMAL
    print("power throttling opt-out:", bool(ok))


def keep_warm(stop):
    x = torch.randn(256, 256)
    while not stop.is_set():
        for _ in range(20):
            x @ x
        time.sleep(0.002)


if mode in ("eco", "both"):
    disable_power_throttling()
stop = threading.Event()
if mode in ("warm", "both"):
    threading.Thread(target=keep_warm, args=(stop,), daemon=True).start()
    print("keep-warm thread chalu")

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
    print(f"[{mode}] {name:18s} n={len(lat)}  mean={lat.mean():.0f} ms  "
          f"p95={np.percentile(lat, 95):.0f} ms  max={lat.max():.0f} ms")
stop.set()