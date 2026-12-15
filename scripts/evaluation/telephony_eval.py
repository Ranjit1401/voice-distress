r"""Telephony degradation robustness evaluation (Step 3).

Evaluates the EXISTING trained WavLM heads on deterministic degraded copies
of held-out test-split audio. No training, no threshold changes, original
audio files are never modified.

Degradation chain (all at 8 kHz unless noted clean):
  clean -> 8 kHz resample -> 300-3400 Hz FIR band-pass
        -> optional white-noise addition at a target SNR (pre-codec)
        -> optional G.711 mu-law encode/decode round-trip (audioop)
        -> resample back to 16 kHz for the existing 16 kHz model input.

AMR-NB: only probed/reported. If no real ffmpeg/amr_nb encoder is present it
is recorded as not implemented and is never approximated.

Reproduce:
  venv\Scripts\python.exe telephony_eval.py --per-state 30 --seed 42
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import audioop
import csv
import json
import shutil
import time

import numpy as np
from sklearn.metrics import recall_score

from src.audio_utils import SR, load_audio, resample_torch, trim_silence
from src.streaming import StreamingEngine, _pick

BASE = Path(__file__).resolve().parents[2]
DATA, RESULTS = BASE / "data", BASE / "results"
SR8 = 8000
BAND = (300.0, 3400.0)
GAIN = json.load(open(RESULTS / "wavlm_results.json"))
DISTRESS_THR = float(GAIN["distress_threshold"])

_FIR = None


def _bandpass_fir():
    global _FIR
    if _FIR is None:
        taps = 257
        n = np.arange(taps) - (taps - 1) / 2
        f1, f2 = BAND[0] / SR8, BAND[1] / SR8
        h = 2 * f2 * np.sinc(2 * f2 * n) - 2 * f1 * np.sinc(2 * f1 * n)
        h = h * np.hamming(taps)
        spec = np.fft.rfft(h, n=16384)
        freqs = np.fft.rfftfreq(16384, d=1.0 / SR8)
        passband = (freqs >= 400) & (freqs <= 3000)
        h = h / np.max(np.abs(spec[passband]))  # unit gain in the passband
        _FIR = h
    return _FIR


def bandpass_300_3400(y8):
    return np.convolve(y8, _bandpass_fir(), mode="same").astype("float32")


def mulaw_roundtrip(y8):
    """Real G.711 mu-law: float [-1,1] -> 8-bit code -> linear PCM float."""
    pcm16 = np.round(np.clip(y8, -1.0, 1.0) * 32767).astype("<i2")
    code = audioop.lin2ulaw(pcm16.tobytes(), 2)
    back = audioop.ulaw2lin(code, 2)
    return (np.frombuffer(back, dtype="<i2").astype("float32") / 32768.0)


def add_noise_snr(y8, snr_db, rng):
    sig_rms = float(np.sqrt(np.mean(y8.astype("float64") ** 2))) or 1e-9
    noise = rng.standard_normal(len(y8)).astype("float32")
    noise_rms = float(np.sqrt(np.mean(noise.astype("float64") ** 2))) or 1e-9
    target = sig_rms / (10 ** (snr_db / 20.0))
    out = y8 + noise * (target / noise_rms)
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.99:  # prevent clipping; duration preserved
        out = out * (0.99 / peak)
    return out.astype("float32")


def noise_rng(seed, clip_idx, snr_db):
    return np.random.default_rng(np.random.SeedSequence([seed, int(clip_idx), int(snr_db)]))


def degrade(y16, cond, seed, clip_idx):
    """Return a 16 kHz float32 waveform with the requested telephony degradation."""
    if cond == "clean":
        return y16
    y8 = resample_torch(y16, SR, SR8)
    if cond == "resample_8k":
        return resample_torch(y8, SR8, SR)
    y8 = bandpass_300_3400(y8)
    if cond == "bandlimited":
        return resample_torch(y8, SR8, SR)
    if cond == "bandlimited_g711":
        return resample_torch(mulaw_roundtrip(y8), SR8, SR)
    if cond.startswith("bandlimited_noise"):
        snr = int(cond.removeprefix("bandlimited_noise"))
        return resample_torch(add_noise_snr(y8, snr, noise_rng(seed, clip_idx, snr)), SR8, SR)
    if cond.startswith("combined_g711_noise"):
        snr = int(cond.removeprefix("combined_g711_noise"))
        y8 = add_noise_snr(y8, snr, noise_rng(seed, clip_idx, snr))  # noise, then codec
        return resample_torch(mulaw_roundtrip(y8), SR8, SR)
    raise ValueError(cond)


def predict(engine, y16):
    """Same preprocessing as offline extraction: trim silence, max 6 s, mean-pool."""
    y = trim_silence(y16)
    if len(y) < int(0.3 * SR):
        y = y16
    y = y[: 6 * SR]
    pooled = engine._pooled(np.ascontiguousarray(y, dtype="float32"))
    a = float(np.clip(engine.m_arousal.predict(_pick(pooled, engine.names["arousal"])[None])[0], -1, 1))
    v = float(np.clip(engine.m_valence.predict(_pick(pooled, engine.names["valence"])[None])[0], -1, 1))
    proba = engine.m_state.predict_proba(_pick(pooled, engine.names["state"])[None])[0]
    k = int(proba.argmax())
    return a, v, engine.classes[k], float(proba[engine.d_idx].sum())


def ccc(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    return float(2 * cov / (y.var() + p.var() + (y.mean() - p.mean()) ** 2))


def metrics_for(trues, preds, labels):
    ya = [t[0] for t in trues]; yv = [t[1] for t in trues]
    ys = [t[2] for t in trues]; yd = [t[3] for t in trues]
    pa = [p[0] for p in preds]; pv = [p[1] for p in preds]
    ps = [p[2] for p in preds]; pd_ = np.array([p[3] >= DISTRESS_THR for p in preds])
    yd = np.array(yd, dtype=int)
    return {
        "ccc_arousal": round(ccc(ya, pa), 4),
        "ccc_valence": round(ccc(yv, pv), 4),
        "uar": round(float(recall_score(ys, ps, average="macro", labels=labels)), 4),
        "distress_recall": round(float(pd_[yd == 1].mean()), 4) if (yd == 1).any() else None,
        "distress_false_alarm_rate": round(float(pd_[yd == 0].mean()), 4) if (yd == 0).any() else None,
        "n": len(trues),
    }


def select_samples(per_state, seed):
    with open(DATA / "metadata.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    by_state = {}
    for r in rows:
        by_state.setdefault(r["state"], []).append(r)
    rng = np.random.default_rng(seed)
    picked = []
    for state in sorted(by_state):
        cand = sorted(by_state[state], key=lambda r: r["path"])
        idx = rng.permutation(len(cand))[:per_state]
        picked.extend(cand[i] for i in idx)
    samples = [{
        "path": r["path"], "speaker": r["speaker"], "dataset": r["dataset"],
        "state": r["state"], "arousal": float(r["arousal"]), "valence": float(r["valence"]),
        "distress_flag": int(r["distress_flag"]),
    } for r in picked]
    return samples


def streaming_check(engine, samples, audios, seed, n_clips):
    """Feed combined-degraded (bandlimited + G.711 + noise10dB) audio, upsampled
    back to 16 kHz as a telephony gateway would, through one-second streaming."""
    lat, total_updates, speech_updates, errors = [], 0, 0, 0
    details = []
    idxs = np.linspace(0, len(samples) - 1,
                     num=min(n_clips, len(samples))).round().astype(int)
    for i in idxs:
        i = int(i)
        s = engine.new_session()
        y = degrade(audios[i], "combined_g711_noise10", seed, i)
        clip_lat = []
        try:
            for j in range(len(y) // SR):
                r = s.feed(y[j * SR:(j + 1) * SR])
                total_updates += 1
                if r.get("speech"):
                    speech_updates += 1
                    clip_lat.append(float(r["latency_ms"]))
                    lat.append(float(r["latency_ms"]))
            details.append({"clip": i, "state_true": samples[i]["state"], "ok": True,
                            "speech_updates": len(clip_lat)})
        except Exception as e:  # recorded, not hidden
            errors += 1
            details.append({"clip": i, "state_true": samples[i]["state"], "ok": False,
                            "error": str(e)})
    out = {
        "condition": "combined_g711_noise10 (bandlimited + noise 10 dB + G.711), upsampled to 16 kHz",
        "n_clips": int(min(n_clips, len(samples))),
        "total_updates": int(total_updates),
        "speech_updates": int(speech_updates),
        "errors": int(errors),
        "accepted_successfully": bool(errors == 0 and total_updates > 0),
        "one_second_updates_continue": bool(speech_updates > 0),
        "native_8khz_input_supported": False,
        "note": "StreamingEngine.feed assumes 16 kHz chunks (SR=16000); degraded audio was upsampled 8k->16k before feeding, as a gateway would. Native 8 kHz chunk input is not supported by the existing pipeline.",
        "clips": details,
    }
    if lat:
        arr = np.array(lat)
        out["speech_latency_ms"] = {
            "n": int(len(arr)), "mean": round(float(arr.mean()), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "max": round(float(arr.max()), 2),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-state", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--snrs", type=int, nargs="+", default=[20, 10, 5])
    ap.add_argument("--stream-n", type=int, default=6)
    ap.add_argument("--out", default=str(RESULTS / "telephony_results.json"))
    ap.add_argument("--report", default=str(RESULTS / "telephony_report.md"))
    args = ap.parse_args()

    t_start = time.time()
    conditions = [
        ("clean", "Original clean audio (16 kHz)"),
        ("resample_8k", "Resampled 16 kHz -> 8 kHz -> 16 kHz"),
        ("bandlimited", "8 kHz + 300-3400 Hz FIR band-pass"),
        ("bandlimited_g711", "Band-limited + G.711 mu-law encode/decode"),
    ]
    conditions += [(f"bandlimited_noise{s}", f"Band-limited + white noise @ {s} dB SNR")
                   for s in args.snrs]
    conditions += [(f"combined_g711_noise{s}", f"Band-limited + noise @ {s} dB SNR + G.711 mu-law")
                   for s in args.snrs]

    samples = select_samples(args.per_state, args.seed)
    print(f"Selected {len(samples)} test clips ({args.per_state}/state, seed={args.seed})")
    engine = StreamingEngine()
    print(f"Loaded shared StreamingEngine (layers: {engine.names}, thr={DISTRESS_THR})")

    audios = [load_audio(s["path"]) for s in samples]
    trues = [(s["arousal"], s["valence"], s["state"], s["distress_flag"]) for s in samples]
    labels = list(engine.classes)

    cond_results = {}
    for cond, label in conditions:
        t0 = time.time()
        preds = [predict(engine, degrade(audios[i], cond, args.seed, i))
                 for i in range(len(samples))]
        cond_results[cond] = {"label": label, **metrics_for(trues, preds, labels)}
        r = cond_results[cond]
        print(f"{cond:28s} CCC_A={r['ccc_arousal']:.4f} CCC_V={r['ccc_valence']:.4f} "
              f"UAR={r['uar']:.4f} DR={r['distress_recall']} FAR={r['distress_false_alarm_rate']} "
              f"({time.time() - t0:.1f}s)", flush=True)

    stream = streaming_check(engine, samples, audios, args.seed, args.stream_n)
    print("Streaming check:", json.dumps({k: stream[k] for k in
          ("n_clips", "total_updates", "speech_updates", "errors", "accepted_successfully")}))

    ffmpeg = shutil.which("ffmpeg")
    amr_status = ("not_implemented: ffmpeg executable not found in PATH; "
                  "no AMR-NB encoder available in this environment. AMR-NB was NOT approximated."
                  if not ffmpeg else
                  f"not_implemented_in_this_script: ffmpeg found at {ffmpeg}, but no AMR-NB "
                  "condition was run; AMR-NB was NOT approximated.")

    per_state_counts = {}
    for s in samples:
        per_state_counts[s["state"]] = per_state_counts.get(s["state"], 0) + 1
    from collections import Counter
    results = {
        "experiment": "Telephony degradation robustness of existing WavLM heads (no retraining)",
        "seed": args.seed,
        "samples": {
            "split": "test (speaker-independent, unchanged)",
            "selection": f"deterministic stratified subset: up to {args.per_state} clips per state, RNG seed {args.seed}, paths sorted before permutation",
            "n_total": len(samples),
            "per_state": per_state_counts,
            "n_speakers": len({s["speaker"] for s in samples}),
            "by_dataset": dict(Counter(s["dataset"] for s in samples)),
        },
        "thresholds": {"distress_threshold": DISTRESS_THR,
                       "source": "results/wavlm_results.json (validation-calibrated; unchanged)"},
        "conditions": cond_results,
        "degradation_order": "16kHz -> 8kHz resample -> 300-3400Hz FIR band-pass -> optional noise (white Gaussian, SNR vs band-limited RMS, peak-scaled to <=0.99 to prevent clipping) -> optional G.711 mu-law round-trip -> 16kHz resample for model input. Duration preserved (sample counts round +-1 on resample).",
        "g711": {"status": "implemented", "implementation": "audioop.lin2ulaw/ulaw2lin (ITU-T G.711 mu-law, 8-bit code, 16-bit linear PCM)"},
        "amr_nb": {"status": amr_status},
        "streaming_check": stream,
        "runtime_sec": round(time.time() - t_start, 1),
    }
    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out_path, "w"), indent=2)

    cmd = (f"venv\\Scripts\\python.exe telephony_eval.py --per-state {args.per_state} "
           f"--seed {args.seed} --snrs {' '.join(str(s) for s in args.snrs)}")
    lines = [
        "# Telephony degradation evaluation", "",
        "Existing trained WavLM heads evaluated on degraded copies of held-out test audio. "
        "No retraining or threshold changes; original audio files untouched.", "",
        f"- Samples: {results['samples']['n_total']} test clips, per state {per_state_counts}, "
        f"{results['samples']['n_speakers']} speakers, datasets {results['samples']['by_dataset']}.",
        f"- Selection: deterministic stratified subset (seed {args.seed}); same clips in every condition.",
        f"- Distress threshold: {DISTRESS_THR} (existing validation-calibrated value, unchanged).",
        "- G.711 mu-law: implemented via audioop (real G.711 encode/decode round-trip).",
        f"- AMR-NB: {amr_status}", "",
        "## Metrics by condition", "",
        "| Condition | CCC Arousal | CCC Valence | UAR | Distress recall | False-alarm rate | n |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in conditions:
        r = cond_results[key]
        lines.append(f"| {label} | {r['ccc_arousal']} | {r['ccc_valence']} | {r['uar']} | "
                     f"{r['distress_recall']} | {r['distress_false_alarm_rate']} | {r['n']} |")
    rejected = ()
    lines += [
        "", "## Streaming check", "",
        f"- Condition: {stream['condition']}",
        f"- Clips: {stream['n_clips']}, total 1-second updates: {stream['total_updates']}, "
        f"speech updates: {stream['speech_updates']}, errors: {stream['errors']}.",
        f"- Latency (speech updates): {stream.get('speech_latency_ms', 'not measured')}.",
        f"- Note: {stream['note']}", "",
        "## Limitations", "",
        "- Subset evaluation (see n per condition), not the full 1,464-clip test split; compare conditions against the `clean` row of this same subset.",
        "- Arousal/valence targets remain the project's proxy mapping from acted emotion categories.",
        "- Noise is deterministic white Gaussian noise at the stated SNRs; no room impulse responses, packet loss, jitter, echo, or real call recordings.",
        "- AMR-NB not evaluated (no encoder available); resampling alone is not a codec simulation and is labelled as such.",
        "- Passing this script does not by itself demonstrate improved telephony robustness or real-time telephony support.", "",
        "## Reproduce", "", "```powershell", cmd, "```", "",
    ]
    rep_path = Path(args.report); rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {out_path} and {rep_path} ({results['runtime_sec']}s total)")


if __name__ == "__main__":
    main()
