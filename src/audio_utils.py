from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import soundfile as sf

SR = 16000
ROOT = Path(__file__).resolve().parent.parent


def resample_torch(y, sr, target=SR):
    if sr == target:
        return y
    x = torch.from_numpy(y).float().view(1, 1, -1)
    if sr > target:
        cutoff = 0.5 * target / sr
        taps = 255
        n = torch.arange(taps).float() - (taps - 1) / 2
        h = 2 * cutoff * torch.sinc(2 * cutoff * n) * torch.hamming_window(taps, periodic=False)
        h = (h / h.sum()).view(1, 1, -1)
        x = F.conv1d(x, h, padding=taps // 2)
    new_len = int(round(x.shape[-1] * target / sr))
    x = F.interpolate(x, size=new_len, mode="linear", align_corners=False)
    return x.view(-1).numpy()


def load_audio(path):
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p  # metadata.csv stores repo-root-relative paths (data/...)
    y, sr = sf.read(p, dtype="float32", always_2d=True)
    return resample_torch(y.mean(axis=1), int(sr))


def trim_silence(y, top_db=30, frame=512, hop=256):
    if len(y) < frame:
        return y
    win = np.lib.stride_tricks.sliding_window_view(y, frame)[::hop]
    rms = np.sqrt((win ** 2).mean(axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-10) / max(rms.max(), 1e-10))
    keep = np.where(db > -top_db)[0]
    if len(keep) == 0:
        return y
    return y[keep[0] * hop: keep[-1] * hop + frame]