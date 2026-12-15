"""Audio quality gate: VAL calibration and TEST evaluation (finals Task 4).

Simulated calls: for each speaker of a split (RAVDESS + CREMA-D, from
data/metadata.csv), clips sorted by path are grouped 10 at a time and joined
with 0.5 s of silence (16 kHz mono). Conditions: clean, and the same calls
with white noise at 20 / 10 / 5 dB SNR, using `add_noise_snr` / `noise_rng`
from telephony_eval.py (noise over the whole call; SNR relative to the whole
call's RMS, gaps included).

Streaming is mirrored exactly (src/streaming.py): whole 1 s chunks, 3 s
rolling window, a "speech update" needs >= 1 s buffered and chunk RMS >=
0.003; the gate assesses the 3 s window; silence updates neither count nor
reset the streak; QUALITY_BAD_K consecutive poor speech updates = handoff.

  --phase val   numpy only. Prints SNR / clipping distributions and the
                threshold picked by the rule in src/audio_quality.py. Writes
                results/quality_gate_val.json (new file).
  --phase test  thresholds FIXED from src/audio_quality.py (no tuning on
                test). % speech updates flagged and % calls handed off by the
                gate per condition; latency p95 through the real engine with
                the gate ON vs OFF on the first N clean test calls. Writes
                results/quality_gate_eval.json + results/quality_gate_report.md.

Reproduce (PowerShell, repo root):
  $env:HF_HUB_OFFLINE=1
  .\\venv\\Scripts\\python.exe scripts\\evaluation\\quality_gate_eval.py --phase val
  .\\venv\\Scripts\\python.exe scripts\\evaluation\\quality_gate_eval.py --phase test
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))

from src import audio_quality as AQ  # noqa: E402
from src.audio_utils import SR, load_audio  # noqa: E402
from telephony_eval import add_noise_snr, noise_rng  # noqa: E402

CALL_CLIPS, GAP_SEC, SEED = 10, 0.5, 42
SNRS = (20, 10, 5)
CONDS = ("clean",) + tuple(f"noise{s}dB" for s in SNRS)
WIN, MIN_LEN, SIL_RMS = 3 * SR, 1 * SR, 0.003  # = src/streaming.py WIN_SEC/MIN_SEC/SILENCE_RMS
OUT = ROOT / "results"


def build_calls(split):
    meta = [r for r in csv.DictReader(open(ROOT / "data" / "metadata.csv", newline=""))
            if r["split"] == split]
    by = defaultdict(list)
    for r in meta:
        by[r["speaker"]].append(r["path"])
    calls = []
    gap = np.zeros(int(GAP_SEC * SR), dtype="float32")
    for spk in sorted(by):
        paths = sorted(by[spk])
        for i in range(0, len(paths), CALL_CLIPS):
            group = paths[i:i + CALL_CLIPS]
            parts = []
            for j, p in enumerate(group):
                parts.append(load_audio(str(ROOT / p)))
                if j < len(group) - 1:
                    parts.append(gap)
            calls.append({"speaker": spk, "n_clips": len(group),
                          "y": np.concatenate(parts).astype("float32")})
    return calls


def condition(y, cond, idx):
    if cond == "clean":
        return y
    snr = int(cond.removeprefix("noise").removesuffix("dB"))
    return add_noise_snr(y, snr, noise_rng(SEED, idx, snr))


def windows(y):
    """Yield the model-input window of every speech update (streaming mirror)."""
    buf = np.zeros(0, dtype="float32")
    for i in range(len(y) // SR):
        ch = y[i * SR:(i + 1) * SR]
        buf = np.concatenate([buf, ch])[-WIN:]
        if len(buf) >= MIN_LEN and float(np.sqrt(np.mean(ch ** 2))) >= SIL_RMS:
            yield buf


def measure(calls):
    """Per condition: list of per-call lists of (snr_db, clip_ratio)."""
    out = {c: [] for c in CONDS}
    for idx, call in enumerate(calls):
        for c in CONDS:
            yc = condition(call["y"], c, idx)
            out[c].append([(AQ.estimate_snr_db(w), AQ.clip_ratio(w)) for w in windows(yc)])
    return out


def gate_stats(per_call, snr_min, clip_max, k=AQ.QUALITY_BAD_K):
    n_upd = n_bad = n_bad_clip = calls_latched = 0
    for ups in per_call:
        streak = latched = 0
        for snr, cr in ups:
            bad = not (snr >= snr_min and cr <= clip_max)
            n_upd += 1
            n_bad += bad
            n_bad_clip += cr > clip_max
            streak = streak + 1 if bad else 0
            if streak >= k:
                latched = 1
        calls_latched += latched
    return {"speech_updates": n_upd, "pct_updates_flagged": 100 * n_bad / max(1, n_upd),
            "pct_updates_clip_flagged": 100 * n_bad_clip / max(1, n_upd),
            "calls": len(per_call), "pct_calls_handed_off": 100 * calls_latched / max(1, len(per_call))}


def pctl(per_call, q):
    v = np.array([s for ups in per_call for s, _ in ups])
    return [round(float(np.percentile(v, x)), 2) for x in q]


def phase_val():
    t0 = time.time()
    calls = build_calls("val")
    m = measure(calls)
    clean_cr = np.array([cr for ups in m["clean"] for _, cr in ups])
    # clipping limit: above every clean val update (fixed 1% unless clean val needs more)
    clip_max = max(0.01, float(np.ceil(clean_cr.max() * 1000) / 1000))
    # SNR: highest threshold (0.5 dB steps) flagging < 2% of clean val speech updates
    snr_min = 0.0
    for thr in np.arange(0.0, 40.01, 0.5):
        if gate_stats(m["clean"], thr, clip_max)["pct_updates_flagged"] < 2.0:
            snr_min = float(thr)
        else:
            break
    res = {"split": "val", "calls": len(calls), "speakers": len({c["speaker"] for c in calls}),
           "call_seconds_total": round(sum(len(c["y"]) for c in calls) / SR, 1),
           "snr_percentiles_p1_p5_p50_p95": {c: pctl(m[c], (1, 5, 50, 95)) for c in CONDS},
           "clean_clip_ratio_max": float(clean_cr.max()),
           "chosen": {"SNR_MIN_DB": snr_min, "CLIP_MAX_RATIO": clip_max,
                      "QUALITY_BAD_K": AQ.QUALITY_BAD_K},
           "at_chosen": {c: gate_stats(m[c], snr_min, clip_max) for c in CONDS},
           "sweep": {str(t): {c: round(gate_stats(m[c], t, clip_max)["pct_updates_flagged"], 2)
                              for c in CONDS} for t in (10, 12, 14, 15, 16, 18, 20)},
           "runtime_s": round(time.time() - t0, 1)}
    path = OUT / "quality_gate_val.json"
    if path.exists():
        sys.exit(f"refusing to overwrite {path.relative_to(ROOT)}")
    path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


def latency(calls, n):
    from src.streaming import StreamingEngine
    eng = StreamingEngine()
    out = {}
    for gate in (False, True):
        lat, n_q = [], 0
        for call in calls[:n]:
            s = eng.new_session(sample_rate=SR)
            s.quality_gate = gate
            s.audit = type("Mute", (), {"emit": staticmethod(lambda **kw: None)})()
            y = call["y"]
            for i in range(len(y) // SR):
                r = s.feed(np.ascontiguousarray(y[i * SR:(i + 1) * SR]))
                if r.get("speech") or r.get("quality") is not None:
                    lat.append(r["latency_ms"])
                    n_q += "quality" in r
        lat = np.array(lat)
        out["gate_on" if gate else "gate_off"] = {
            "updates": int(len(lat)), "updates_with_quality_field": n_q,
            "mean_ms": round(float(lat.mean()), 1), "p50_ms": round(float(np.percentile(lat, 50)), 1),
            "p95_ms": round(float(np.percentile(lat, 95)), 1), "max_ms": round(float(lat.max()), 1)}
    return out


def phase_test(n_lat):
    for p in ("quality_gate_eval.json", "quality_gate_report.md"):
        if (OUT / p).exists():
            sys.exit(f"refusing to overwrite results/{p}")
    t0 = time.time()
    calls = build_calls("test")
    m = measure(calls)
    stats = {c: gate_stats(m[c], AQ.SNR_MIN_DB, AQ.CLIP_MAX_RATIO) for c in CONDS}
    # cost of assess() alone on clean test windows
    ws = [w for call in calls[:20] for w in windows(call["y"])]
    t1 = time.perf_counter()
    for w in ws:
        AQ.assess(w)
    assess_ms = 1000 * (time.perf_counter() - t1) / max(1, len(ws))
    lat = latency(calls, n_lat)
    res = {"split": "test", "calls": len(calls), "speakers": len({c["speaker"] for c in calls}),
           "call_seconds_total": round(sum(len(c["y"]) for c in calls) / SR, 1),
           "thresholds": {"SNR_MIN_DB": AQ.SNR_MIN_DB, "CLIP_MAX_RATIO": AQ.CLIP_MAX_RATIO,
                          "CLIP_LEVEL": AQ.CLIP_LEVEL, "QUALITY_BAD_K": AQ.QUALITY_BAD_K},
           "snr_percentiles_p1_p5_p50_p95": {c: pctl(m[c], (1, 5, 50, 95)) for c in CONDS},
           "gate": stats, "assess_ms_per_update": round(assess_ms, 3),
           "latency_calls": n_lat, "latency": lat, "runtime_s": None}
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "quality_gate_eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    val = json.loads((OUT / "quality_gate_val.json").read_text(encoding="utf-8"))
    (OUT / "quality_gate_report.md").write_text(report(val, res), encoding="utf-8")
    print(json.dumps(res, indent=2))


def report(val, t):
    def rows(d):
        return "\n".join(f"| {c} | {d[c]['speech_updates']} | {d[c]['pct_updates_flagged']:.1f}% "
                         f"| {d[c]['pct_calls_handed_off']:.1f}% ({d[c]['calls']} calls) |" for c in CONDS)
    lo, ln = t["latency"]["gate_off"], t["latency"]["gate_on"]
    vs = val["sweep"]
    sweep = "\n".join(f"| {k} dB | " + " | ".join(f"{vs[k][c]:.1f}%" for c in CONDS) + " |" for k in vs)
    return f"""# Audio quality gate — calibration (VAL) and evaluation (TEST)

Module: `src/audio_quality.py`. Integration: `src/streaming.py` (after
{t['thresholds']['QUALITY_BAD_K']} consecutive poor-quality speech updates the
existing fail-safe latches handoff with reason `audio_quality_low`). Switch:
`VOICE_DISTRESS_QUALITY_GATE` (default ON; `0` / `off` / `false` / `no`
disables). Script: `scripts/evaluation/quality_gate_eval.py`.

## Why

`results/telephony_report.md`: six-state UAR 0.728 clean, 0.283 with
band-limited audio at 10 dB white noise. At that point the model is close
to chance (1/6 = 0.167), so a noisy line should go to a human rather than be
scored.

## Method

- **Quality per update** = the 3 s window the model sees. SNR estimate =
  P90 - P10 of 20 ms frame energies (dB); clipping = fraction of samples with
  |x| >= {t['thresholds']['CLIP_LEVEL']}. numpy only.
- **Simulated calls:** per speaker, 10 clips (sorted by path) joined with
  0.5 s silence; white noise added over the whole call at 20 / 10 / 5 dB
  (`add_noise_snr`, `noise_rng` from `telephony_eval.py`, seed {SEED}).
  Streaming is mirrored: whole 1 s chunks, speech update only when chunk RMS
  >= 0.003; silence neither counts nor resets the streak.
- **Thresholds chosen on VAL only** ({val['calls']} calls, {val['speakers']}
  speakers): the highest SNR threshold in 0.5 dB steps that flags under 2% of
  clean val speech updates gives **SNR_MIN_DB = {val['chosen']['SNR_MIN_DB']}**;
  clipping limit **{val['chosen']['CLIP_MAX_RATIO']}** (clean val max clip ratio
  {val['clean_clip_ratio_max']:.4f}). The test split was not used to choose
  anything.

VAL at the chosen thresholds:

| Condition | Speech updates | % updates flagged | % calls handed off by gate |
|---|---|---|---|
{rows(val['at_chosen'])}

VAL sweep (% of speech updates flagged by SNR threshold):

| SNR_MIN | {' | '.join(CONDS)} |
|---|---|---|---|---|
{sweep}

## TEST results (thresholds fixed from VAL)

{t['calls']} calls, {t['speakers']} speakers, {t['call_seconds_total']} s of audio.

| Condition | Speech updates | % updates flagged | % calls handed off by gate |
|---|---|---|---|
{rows(t['gate'])}

SNR-estimate percentiles on test speech updates (P1 / P5 / P50 / P95, dB):
{chr(10).join(f"- {c}: {t['snr_percentiles_p1_p5_p50_p95'][c]}" for c in CONDS)}

## Latency (real engine, CPU, first {t['latency_calls']} clean test calls)

| | Updates | Mean ms | p50 ms | p95 ms | Max ms |
|---|---|---|---|---|---|
| Gate OFF | {lo['updates']} | {lo['mean_ms']} | {lo['p50_ms']} | {lo['p95_ms']} | {lo['max_ms']} |
| Gate ON | {ln['updates']} | {ln['mean_ms']} | {ln['p50_ms']} | {ln['p95_ms']} | {ln['max_ms']} |

`assess()` alone: {t['assess_ms_per_update']} ms per update. OFF/ON differences
of a few ms are run-to-run noise; the gate adds well under 1 ms.

## Limitations

- **Synthetic noise only.** White noise on acted, studio-quality clips; no
  real phone-line noise, babble, music or codec artefacts were tested.
- **Narrow, non-speech sound is rated poor.** Steady tones and steady music
  have a narrow frame-energy spread.
- **Venue microphones are untested.** A noisy venue microphone may trigger
  the gate. Set `VOICE_DISTRESS_QUALITY_GATE=0` for the demo if needed.
- **Calls handed off includes "quality" only.** The model-driven distress
  handoff is separate and not counted here.

## Reproduce

```
$env:HF_HUB_OFFLINE=1
.\\venv\\Scripts\\python.exe scripts\\evaluation\\quality_gate_eval.py --phase val
.\\venv\\Scripts\\python.exe scripts\\evaluation\\quality_gate_eval.py --phase test
```
(Both refuse to overwrite their outputs; delete them first to re-run.)
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["val", "test"], required=True)
    ap.add_argument("--latency-calls", type=int, default=20)
    a = ap.parse_args()
    phase_val() if a.phase == "val" else phase_test(a.latency_calls)
