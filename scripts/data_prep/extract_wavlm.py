import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import soundfile as sf
from tqdm import tqdm
from transformers import AutoFeatureExtractor, WavLMModel

BASE = Path(__file__).resolve().parents[2]
DATA = BASE / "data"

MODEL_NAME = "microsoft/wavlm-base-plus"
SR = 16000
MAX_SEC = 6
SAVE_EVERY = 500

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

fe = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
model = WavLMModel.from_pretrained(MODEL_NAME, use_kernels=False).to(device).eval()


def resample_torch(y, sr, target=SR):
    """Pure-torch resampling: pehle low-pass filter, phir interpolate."""
    if sr == target:
        return y
    x = torch.from_numpy(y).float().view(1, 1, -1)
    if sr > target:  # downsample: aliasing rokne ke liye low-pass
        cutoff = 0.5 * target / sr            # normalized cutoff
        taps = 255
        n = torch.arange(taps).float() - (taps - 1) / 2
        h = 2 * cutoff * torch.sinc(2 * cutoff * n) * torch.hamming_window(taps, periodic=False)
        h = (h / h.sum()).view(1, 1, -1)
        x = F.conv1d(x, h, padding=taps // 2)
    new_len = int(round(x.shape[-1] * target / sr))
    x = F.interpolate(x, size=new_len, mode="linear", align_corners=False)
    return x.view(-1).numpy()


def load_audio(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)  # mono
    return resample_torch(y, int(sr))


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


df = pd.read_csv(DATA / "metadata.csv")
N = len(df)
out = np.zeros((N, 13, 768), dtype="float32")

partial_file = DATA / "feat_wavlm_partial.npy"
progress_file = DATA / "feat_wavlm_progress.txt"
start = 0
if partial_file.exists() and progress_file.exists():
    out = np.load(partial_file)
    start = int(progress_file.read_text())
    print("Resuming from file", start)

for i in tqdm(range(start, N), initial=start, total=N):
    y = load_audio(df.loc[i, "path"])
    y_trim = trim_silence(y)
    if len(y_trim) >= int(0.3 * SR):
        y = y_trim
    y = y[: SR * MAX_SEC]

    inputs = fe(y, sampling_rate=SR, return_tensors="pt")
    with torch.no_grad():
        hs = model(inputs.input_values.to(device), output_hidden_states=True).hidden_states
    out[i] = torch.stack([h.mean(dim=1).squeeze(0) for h in hs]).cpu().numpy()

    if (i + 1) % SAVE_EVERY == 0:
        np.save(partial_file, out)
        progress_file.write_text(str(i + 1))

np.save(DATA / "feat_wavlm.npy", out)
print("Shape:", out.shape)
print("NaN count:", int(np.isnan(out).sum()))
print("Saved:", DATA / "feat_wavlm.npy")