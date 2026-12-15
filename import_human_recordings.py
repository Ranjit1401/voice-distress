#!/usr/bin/env python3
"""Import recordings from team-recruited participants (mp3 from Drive) into a private, blind-labelling-ready set.

Usage:
  python import_human_recordings.py --src ~/Downloads/drive_audio --out data/human_recordings_imported

Input names: S0X_<EN|HI>_<style>_<1-6>.mp3 (case/spelling variants such as clam, coop, stress, Distress are fixed).
Output (all under --out, which is git-ignored; NEVER commit it):
  audio/<rec_id>.wav            16 kHz mono PCM16, random rec_id (no style/speaker in the name)
  manifest_public.csv           rec_id, language, sentence_id, duration_s  (safe for annotators)
  private_key.csv               rec_id, speaker_code, language, sentence_id, style, source_file, qc flags
  completeness_report.txt       what is missing per speaker/language
Requires ffmpeg and numpy. Re-running overwrites --out.
"""
import argparse, csv, re, secrets, subprocess, sys, wave
from pathlib import Path
import numpy as np

STYLES = ["calm", "stressed", "angry", "distressed", "cooperative"]
ALIASES = {"calm": "calm", "clam": "calm", "stress": "stressed", "stressed": "stressed",
           "angry": "angry", "anger": "angry", "distress": "distressed", "distressed": "distressed",
           "coop": "cooperative", "cooperative": "cooperative", "cooperate": "cooperative"}
PAT = re.compile(r"^(S\d{2})_(EN|HI)_([A-Za-z]+)_(\d)\.mp3$", re.I)
SR = 16000

def convert(src: Path, dst: Path):
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1",
                        "-ar", str(SR), "-sample_fmt", "s16", str(dst)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip())

def qc(wav: Path):
    with wave.open(str(wav)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    dur = len(x) / SR
    peak = float(np.abs(x).max()) if len(x) else 0.0
    rms = float(np.sqrt((x ** 2).mean())) if len(x) else 0.0
    flags = []
    if dur < 1.0: flags.append("too_short")
    if dur > 12.0: flags.append("too_long")
    if peak >= 0.999: flags.append("clipped")
    if rms < 0.01: flags.append("very_quiet")
    return dur, ";".join(flags)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    found, skipped, dup = {}, [], []
    for f in sorted(src.rglob("*.mp3")):
        m = PAT.match(f.name)
        if not m or m.group(3).lower() not in ALIASES:
            skipped.append(f.name); continue
        sp, lang, sty, sid = m.group(1).upper(), m.group(2).upper(), ALIASES[m.group(3).lower()], int(m.group(4))
        if not 1 <= sid <= 6:
            skipped.append(f.name); continue
        key = (sp, lang, sty, sid)
        if key in found: dup.append(f.name); continue
        found[key] = f
    ids, rows = set(), []
    for key in sorted(found):
        sp, lang, sty, sid = key
        rid = None
        while rid is None or rid in ids:
            rid = "r" + secrets.token_hex(4)
        ids.add(rid)
        wav = out / "audio" / f"{rid}.wav"
        convert(found[key], wav)
        dur, flags = qc(wav)
        rows.append(dict(rec_id=rid, speaker_code=sp, language=lang, sentence_id=sid, style=sty,
                         source_file=found[key].name, duration_s=round(dur, 2), qc_flags=flags))
    # shuffle public manifest so row order does not leak style/speaker
    pub = sorted(rows, key=lambda r: r["rec_id"])
    with open(out / "manifest_public.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["rec_id", "language", "sentence_id", "duration_s"])
        for r in pub: w.writerow([r["rec_id"], r["language"], r["sentence_id"], r["duration_s"]])
    with open(out / "private_key.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    lines = [f"Imported {len(rows)} clips. Skipped (name not recognised): {len(skipped)}. Duplicates ignored: {len(dup)}."]
    for n in skipped: lines.append(f"  skipped: {n}")
    for n in dup: lines.append(f"  duplicate: {n}")
    for sp in sorted({k[0] for k in found}):
        for lang in ("EN", "HI"):
            have = {(k[2], k[3]) for k in found if k[0] == sp and k[1] == lang}
            if not have: continue
            miss = [(s, i) for s in STYLES for i in range(1, 7) if (s, i) not in have]
            status = "COMPLETE" if not miss else f"{len(have)}/30, missing " + ", ".join(f"{s}_{i}" for s, i in miss)
            lines.append(f"{sp} {lang}: {status}")
    bad = [r for r in rows if r["qc_flags"]]
    lines.append(f"QC flagged: {len(bad)}")
    for r in bad: lines.append(f"  {r['source_file']}: {r['qc_flags']}")
    (out / "completeness_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    sys.exit(main())
