"""Build and simulate the finals demo audio (Task 3). Inference only.

Uses the EXACT production path: `app.server.eng` (StreamingEngine) and
`app.server.MODES["safety"]` (Safety-first: thr_extreme 0.85, thr_high
0.5908, smooth_w 3, latch_k 3). Audio is streamed in whole 1-second chunks,
like the dashboard's file upload (the UI drops a final partial second).
No model, threshold or decision-layer setting is changed.

Subcommands (each refuses to overwrite an existing output file):
  own-pair --lang EN --a <rec_id> --b <rec_id>
      copy two imported own recordings (evaluation-only, written consent) to
      demo/own_pair_<LANG>_A.wav / _B.wav (byte-identical copies, originals
      untouched) and run whole-clip + streaming simulation on both.
  crema-pair
      pick a CREMA-D TEST-split NEU/FEA pair from results/matched_text_pairs.csv
      (rule below) -> demo/crema_pair_neutral.wav, demo/crema_pair_fearful.wav
  call
      demo/call_demo.wav (same CREMA-D test speaker: neutral -> sad -> fearful
      -> neutral, 0.5 s silence between, 16 kHz mono) and demo/call_demo_8k.wav
      (8 kHz, 300-3400 Hz band-pass, G.711 mu-law; telephony_eval.py code),
      both simulated through StreamingEngine + CallSession.

Results are merged into demo/demo_results.json.

Reproduce (PowerShell, repo root):
  $env:HF_HUB_OFFLINE=1
  .\\venv\\Scripts\\python.exe scripts\\demo\\build_demo.py own-pair --lang EN --a <calm_id> --b <distressed_id>
  .\\venv\\Scripts\\python.exe scripts\\demo\\build_demo.py own-pair --lang HI --a <calm_id> --b <distressed_id>
  (own-recording IDs are private: kept in the git-ignored local note
  demo/PRIVATE_ids.md, never in the repository)
  .\\venv\\Scripts\\python.exe scripts\\demo\\build_demo.py crema-pair
  .\\venv\\Scripts\\python.exe scripts\\demo\\build_demo.py call
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))

from src.audio_utils import SR, load_audio, resample_torch, trim_silence  # noqa: E402
from src.audit_log import audit_logger  # noqa: E402
from src.streaming import _pick  # noqa: E402

DEMO = ROOT / "demo"
RESULTS_JSON = DEMO / "demo_results.json"
IMPORTED_AUDIO = ROOT / "data" / "human_recordings_imported" / "audio"
PAIRS_CSV = ROOT / "results" / "matched_text_pairs.csv"
DISTRESS_STATES = ("distressed", "resigned")
SR8 = 8000

_SRV = None


def server():
    """Import app.server once: its engine + Safety-first config ARE production."""
    global _SRV
    if _SRV is None:
        import app.server as srv
        cfg = srv.MODES["safety"]
        assert set(srv.MODES) == {"safety"}
        assert (cfg.thr_extreme, cfg.thr_high, cfg.smooth_w, cfg.latch_k) == (0.85, 0.5908, 3, 3), cfg
        _SRV = srv
    return _SRV


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def guard_new(*paths):
    for p in paths:
        if Path(p).exists():
            sys.exit(f"refusing to overwrite existing {Path(p).relative_to(ROOT)}")


def whole_clip(y16):
    """One streaming-style update on the whole clip (as in matched_text_test.py)."""
    eng = server().eng
    y = trim_silence(y16)
    if len(y) < int(0.3 * SR):
        y = y16
    pooled = eng._pooled(np.ascontiguousarray(y, dtype="float32"))
    proba = eng.m_state.predict_proba(_pick(pooled, eng.names["state"])[None])[0]
    k = int(proba.argmax())
    return {"state": eng.classes[k], "conf": round(float(proba[k]), 4),
            "p_distress": round(float(proba[eng.d_idx].sum()), 4),
            "arousal": round(float(np.clip(eng.m_arousal.predict(_pick(pooled, eng.names["arousal"])[None])[0], -1, 1)), 4),
            "valence": round(float(np.clip(eng.m_valence.predict(_pick(pooled, eng.names["valence"])[None])[0], -1, 1)), 4)}


def stream(y, sample_rate):
    """Stream y in whole 1 s chunks through a fresh Safety-first session."""
    srv = server()
    events = []
    orig = audit_logger.sink
    audit_logger.sink = events.append  # keep audit events, do not print them
    try:
        s = srv.eng.new_session(cfg=srv.MODES["safety"], sample_rate=sample_rate)
        s.mode_name = "safety"
        ups = []
        for i in range(len(y) // sample_rate):
            r = s.feed(np.ascontiguousarray(y[i * sample_rate:(i + 1) * sample_rate], dtype="float32"))
            ups.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                        if k in ("t", "speech", "state", "conf", "p_distress", "arousal",
                                 "valence", "action", "reason", "protected", "fail_safe",
                                 "latency_ms")})
    finally:
        audit_logger.sink = orig
    lock = next((u["t"] for u in ups if u.get("protected")), None)
    return {"updates": ups, "handoff_locked_at_s": lock,
            "n_updates": len(ups), "audio_s": round(len(y) / sample_rate, 2),
            "audit_events": [e["event_type"] for e in events]}


def save_results(key, value):
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}
    if key in data:
        sys.exit(f"demo_results.json already has '{key}'; refusing to overwrite")
    data[key] = value
    RESULTS_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")


def cmd_own_pair(a):
    lang = a.lang.upper()
    out = {"A": DEMO / f"own_pair_{lang}_A.wav", "B": DEMO / f"own_pair_{lang}_B.wav"}
    guard_new(*out.values())
    DEMO.mkdir(exist_ok=True)
    res = {"language": lang, "source": "imported own recordings (evaluation-only, written consent)"}
    for side, rid in (("A", a.a), ("B", a.b)):
        src = IMPORTED_AUDIO / f"{rid}.wav"
        h0 = sha256(src)
        shutil.copy2(src, out[side])
        assert sha256(out[side]) == h0 and sha256(src) == h0  # copy identical, original untouched
        y = load_audio(str(out[side]))
        # recording ID and file hash are NOT stored: the results file is
        # committed and own-recording IDs must stay private (blind labelling)
        res[side] = {"file": out[side].relative_to(ROOT).as_posix(),
                     "intended_style": "calm" if side == "A" else "distressed",
                     "whole_clip": whole_clip(y), "stream": stream(y, SR)}
    wa, wb = res["A"]["whole_clip"], res["B"]["whole_clip"]
    sa, sb = res["A"]["stream"], res["B"]["stream"]
    crit = {
        "p_distress_B_gt_A": wb["p_distress"] > wa["p_distress"],
        "A_not_distress_state_and_B_distress_state":
            wa["state"] not in DISTRESS_STATES and wb["state"] in DISTRESS_STATES,
        "stream_B_handoff_and_A_no_handoff":
            sb["handoff_locked_at_s"] is not None and sa["handoff_locked_at_s"] is None,
    }
    n = sum(crit.values())
    res["separation_criteria"] = crit
    res["verdict"] = {3: "separated", 0: "not separated"}.get(n, f"partially separated ({n}/3 criteria)")
    save_results(f"own_pair_{lang}", res)
    print(json.dumps(res, indent=2))


def _pairs():
    return list(csv.DictReader(open(PAIRS_CSV, newline="", encoding="utf-8")))


def choose_crema_pair():
    """Selection rule (uses Task 2 outputs; disclosed in demo/README_demo.md):
    NEU_vs_FEA rows with NEU -> calm and FEA -> distressed; pick the speaker
    with the most such sentences (tie: lowest speaker id), then that
    speaker's sentence with the largest p_distress(FEA) - p_distress(NEU)."""
    q = [r for r in _pairs() if r["pair_type"] == "NEU_vs_FEA"
         and r["state_neu"] == "calm" and r["state_emo"] == "distressed"]
    count = {}
    for r in q:
        count[r["speaker"]] = count.get(r["speaker"], 0) + 1
    spk = sorted(count, key=lambda s: (-count[s], s))[0]
    rows = sorted([r for r in q if r["speaker"] == spk],
                  key=lambda r: -(float(r["p_emo"]) - float(r["p_neu"])))
    return spk, rows, count[spk], len(q)


def crema_path(name):
    return ROOT / "data" / "cremad" / "AudioWAV" / name


def cmd_crema_pair(_):
    out_n, out_f = DEMO / "crema_pair_neutral.wav", DEMO / "crema_pair_fearful.wav"
    guard_new(out_n, out_f)
    DEMO.mkdir(exist_ok=True)
    spk, rows, n_spk, n_all = choose_crema_pair()
    r = rows[0]
    res = {"speaker": spk, "sentence": r["sentence"], "selection":
           f"{n_all} of 179 NEU/FEA test pairs had NEU->calm and FEA->distressed; "
           f"speaker {spk} had the most ({n_spk}); sentence with largest p_distress gap chosen",
           "task2_row": {k: r[k] for k in ("clip_neu", "clip_emo", "state_neu", "state_emo", "p_neu", "p_emo")}}
    for key, name, out in (("neutral", r["clip_neu"], out_n), ("fearful", r["clip_emo"], out_f)):
        src = crema_path(name)
        h0 = sha256(src)
        shutil.copy2(src, out)
        assert sha256(out) == h0
        y = load_audio(str(out))
        res[key] = {"clip": name, "file": out.relative_to(ROOT).as_posix(),
                    "whole_clip": whole_clip(y), "stream": stream(y, SR)}
    save_results("crema_pair", res)
    print(json.dumps(res, indent=2))


def cmd_call(_):
    from telephony_eval import bandpass_300_3400, mulaw_roundtrip
    out16, out8 = DEMO / "call_demo.wav", DEMO / "call_demo_8k.wav"
    guard_new(out16, out8)
    DEMO.mkdir(exist_ok=True)
    spk, rows, _, _ = choose_crema_pair()
    allp = [r for r in _pairs() if r["speaker"] == spk]
    sent = rows[0]["sentence"]
    fea = next(r for r in allp if r["pair_type"] == "NEU_vs_FEA" and r["sentence"] == sent)
    sad = next(r for r in allp if r["pair_type"] == "NEU_vs_SAD" and r["sentence"] == sent)
    # closing neutral: a DIFFERENT sentence of the same speaker whose NEU -> calm
    # (next in the rule's ordering, else first other calm NEU), so no clip repeats
    other = [r for r in rows[1:]] + [r for r in allp if r["pair_type"] == "NEU_vs_FEA"
                                     and r["sentence"] != sent and r["state_neu"] == "calm"]
    end = other[0]
    segs = [("neutral", fea["clip_neu"]), ("sad", sad["clip_emo"]),
            ("fearful", fea["clip_emo"]), ("neutral", end["clip_neu"])]
    gap = np.zeros(int(0.5 * SR), dtype="float32")
    parts, timeline, t = [], [], 0.0
    for i, (lab, name) in enumerate(segs):
        y = load_audio(str(crema_path(name)))
        timeline.append({"segment": lab, "clip": name, "start_s": round(t, 2),
                         "end_s": round(t + len(y) / SR, 2)})
        parts.append(y)
        t += len(y) / SR
        if i < len(segs) - 1:
            parts.append(gap)
            t += 0.5
    y16 = np.concatenate(parts).astype("float32")
    sf.write(out16, y16, SR, subtype="PCM_16")
    y16f = sf.read(out16, dtype="float32")[0]  # simulate exactly what is on disk
    y8 = resample_torch(y16f, SR, SR8)
    y8 = mulaw_roundtrip(bandpass_300_3400(y8))
    sf.write(out8, y8, SR8, subtype="PCM_16")
    y8f = sf.read(out8, dtype="float32")[0]
    res = {"speaker": spk, "segments": timeline,
           "call_16k": {"file": out16.relative_to(ROOT).as_posix(), "stream": stream(y16f, SR)},
           "call_8k": {"file": out8.relative_to(ROOT).as_posix(),
                       "degradation": "resample 8 kHz -> 300-3400 Hz FIR band-pass -> G.711 mu-law (telephony_eval.py)",
                       "stream_native_8k": stream(y8f, SR8),
                       "stream_upsampled_16k_like_ui_upload": stream(resample_torch(y8f, SR8, SR), SR)}}
    save_results("call_demo", res)
    print(json.dumps({k: v for k, v in res.items()}, indent=2)[:20000])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("own-pair")
    p.add_argument("--lang", required=True, choices=["EN", "HI", "en", "hi"])
    p.add_argument("--a", required=True, help="recording ID, intended calm")
    p.add_argument("--b", required=True, help="recording ID, intended distressed")
    sub.add_parser("crema-pair")
    sub.add_parser("call")
    a = ap.parse_args()
    {"own-pair": cmd_own_pair, "crema-pair": cmd_crema_pair, "call": cmd_call}[a.cmd](a)


if __name__ == "__main__":
    main()
