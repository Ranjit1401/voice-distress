import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
BASE = Path(__file__).resolve().parents[2]

import os

for name in ["ravdess" , "cremad"]:
    path = BASE / "data" / name
    count = 0
    for root, dirs, files in os.walk(path):
        count += len([f for f in files if f.endswith(".wav")])
    print(name, "->", count, "wav files")