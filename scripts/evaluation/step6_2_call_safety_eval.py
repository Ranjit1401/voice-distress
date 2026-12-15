"""Step 6.2: isolated call-level safety/streaming comparison (evaluation only).

Models compared in isolated in-memory instances (files never modified):
production C=0.1 (models/wavlm_state.joblib), full-training candidates
C=0.003 and C=0.01 (Step 6/6.1 artifacts). Primary thresholds are the
validation-calibrated Step 6.1 FAR-matched thresholds per model; the existing
fixed threshold 0.5908 is also run for every model and reported separately.
Validation clips only (existing simulate_calls.py protocol, seed 7, n=3 per
speaker); the held-out test split is never selected. No deployed anything.

Phases:
  features  One pass through the real StreamingEngine feature path
            (_pooled on the rolling 3 s window, exactly as
            StreamingSession._feed) over the simulated validation calls,
            caching per-update state-head features + arousal/valence once
            (identical for all models). Verified tick-by-tick against the
            real eng.feed() on two calls with the production model/config.
            Cache lives in the OS temp dir, not in results/.
  calls     Per model x {calibrated, fixed-0.5908}: replay cached updates
            through the candidate state head + the UNMODIFIED decision-layer
            CallSession (cfg = production cfg fields with thr_high swapped,
            thr_low = 0.5*thr_high per config_from_results convention).
            Call-level metrics (see report for definitions).
  streaming Real eng.feed() latency on a subset of calls, 16 kHz and native
            8 kHz sessions, sequential per model (head swapped in memory
            between runs), plus a 3-session concurrent isolation run
            (production head). Engine-reported latency excludes audio
            loading/network/frontend - stated wherever used.
  safety    Decision-layer latch checks under each candidate cfg (invalid
            output, extreme, sustained, unsure streaks; post-latch calm
            cannot resume automated actions).

Run: venv\\Scripts\\python.exe step6_2_call_safety_eval.py --phase all
Writes: results/step6_2_call_safety_results.json (merged per phase)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import hashlib
import tempfile
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import joblib
import numpy as np

BASE = Path(__file__).resolve().parents[2]
DATA, MODELS, RESULTS = BASE / "data", BASE / "models", BASE / "results"
OUT = RESULTS / "step6_2_call_safety_results.json"
STEP61_JSON = RESULTS / "step6_1_candidate_results.json"
CACHE = Path(tempfile.gettempdir()) / "step6_2_feature_cache.npz"
CACHE_META = Path(tempfile.gettempdir()) / "step6_2_feature_cache_meta.json"
FIXED_THR = 0.5908
ARTIFACTS = {
    "production_C0.1": (BASE / "models/wavlm_state.joblib", "production_C0.1"),
    "candidate_C0.003": (BASE / "models/step6_candidate_wavlm_state_C0.003.joblib", "candidate_C0.003"),
    "candidate_C0.01": (BASE / "models/step6_candidate_wavlm_state_C0.01.joblib", "candidate_C0.01"),
}
SEED = 7
N_PER_SPEAKER = 3  # simulate_calls.py default


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_json(p):
    return json.load(open(p))


def save_json(d):
    OUT.write_text(json.dumps(d, indent=2, default=float), encoding="utf-8")


def load_out():
    return load_json(OUT) if OUT.exists() else {}


def cal_thresholds():
    d = load_json(STEP61_JSON)
    return {nm: float(d["full_training_candidates"][key]["at_production_FAR_constraint"]["threshold"])
            for nm, (_, key) in ARTIFACTS.items()}


def cfgs_for(engine_cfg):
    cal = cal_thresholds()
    out = {}
    for nm in ARTIFACTS:
        thr = cal[nm]
        out[nm] = replace(engine_cfg, thr_high=thr, thr_low=thr * 0.5)
    out["__fixed__"] = engine_cfg  # thr_high=0.5908 from wavlm_results via eng.cfg
    return cal, out


# ---------------------------------------------------------------- calls build
def build_calls():
    """simulate_calls.py val protocol (csv instead of pandas, same rng/order)."""
    from src.audio_utils import SR, load_audio  # noqa: F401  (SR used by callers)

    rows = list(csv.DictReader(open(DATA / "metadata.csv", encoding="utf-8")))
    val = [r for r in rows if r["split"] == "val"]
    assert val and all(r["split"] == "val" for r in val)
    rng = np.random.default_rng(SEED)
    calls = []
    for spk in sorted(set(r["speaker"] for r in val)):
        g = [r for r in val if r["speaker"] == spk]
        dis = [r["path"] for r in g if r["distress_flag"] == "1"]
        non = [r["path"] for r in g if r["distress_flag"] == "0"]
        if len(dis) < 4 or len(non) < 12:
            continue
        for j in range(N_PER_SPEAKER):
            sel = list(rng.choice(non, 12, replace=False))
            calls.append({"id": f"{spk}_n{j}", "speaker": spk, "kind": "normal",
                          "paths": [str(p) for p in sel], "onset": None})
            pre = list(rng.choice(non, 5, replace=False))
            post = list(rng.choice(dis, 4, replace=False))
            calls.append({"id": f"{spk}_d{j}", "speaker": spk, "kind": "distress",
                          "paths": [str(p) for p in pre] + [str(p) for p in post],
                          "onset_clips": 5})
    # durations/onset from actual audio lengths (as simulate_calls.make_call)
    for c in calls:
        durs = []
        for p in c["paths"]:
            from src.audio_utils import load_audio
            durs.append(len(load_audio(p)) / 16000)
        c["onset"] = float(sum(durs[:5])) if c["kind"] == "distress" else None
        c["n_clips"] = len(c["paths"])
    return calls


def call_audio(c):
    from src.audio_utils import load_audio
    return np.concatenate([load_audio(p) for p in c["paths"]])


# ------------------------------------------------------------------- features
def phase_features():
    from src.audio_utils import SR, trim_silence
    from src.streaming import MIN_SEC, SILENCE_RMS, StreamingEngine, _pick

    d = load_out()
    hashes_before = {nm: sha256(BASE / rel) for nm, (rel, _) in ARTIFACTS.items()}
    calls = build_calls()
    eng = StreamingEngine()
    cal, cfgs = cfgs_for(eng.cfg)
    all_X, all_a, all_v, all_speech, all_t = [], [], [], [], []
    upd_call = []
    verify = None
    for ci, c in enumerate(calls):
        y = call_audio(c)
        buf = np.zeros(0, dtype="float32")
        t = 0.0
        real_ticks = None
        if ci in (1, 2):  # one normal + one distress call for verification
            sess = eng.new_session()  # production cfg/head (thr 0.5908)
            real_ticks = []
            for s in range(len(y) // SR):
                real_ticks.append(sess.feed(y[s * SR:(s + 1) * SR]))
        rep_ticks = []
        for s in range(len(y) // SR):
            chunk = np.asarray(y[s * SR:(s + 1) * SR], dtype="float32")
            t += len(chunk) / SR
            buf = np.concatenate([buf, chunk])[-eng.win:]
            silent = float(np.sqrt(np.mean(chunk ** 2))) < SILENCE_RMS if len(chunk) else True
            if len(buf) < int(MIN_SEC * SR) or silent:
                all_X.append(np.zeros(768, dtype="float32"))
                all_a.append(0.0); all_v.append(0.0)
                rep_ticks.append({"t": round(t, 2), "speech": False})
            else:
                yy = trim_silence(buf)
                if len(yy) < int(0.3 * SR):
                    yy = buf
                with eng._infer_lock:
                    pooled = eng._pooled(yy)
                    a = float(np.clip(eng.m_arousal.predict(
                        _pick(pooled, eng.names["arousal"])[None])[0], -1, 1))
                    v = float(np.clip(eng.m_valence.predict(
                        _pick(pooled, eng.names["valence"])[None])[0], -1, 1))
                    xs = _pick(pooled, eng.names["state"]).astype("float32")
                all_X.append(xs); all_a.append(a); all_v.append(v)
                rep_ticks.append({"t": round(t, 2), "speech": True})
            all_speech.append(rep_ticks[-1]["speech"])
            all_t.append(round(t, 2))
            upd_call.append(ci)
        if real_ticks is not None:
            # replicate production ticks from cached features for this call
            from src.decision_layer import CallSession
            sess2 = CallSession(eng.cfg)
            start = sum(1 for u in upd_call[:0])  # placeholder (unused)
            # indices of this call in cache:
            idxs = [i for i, u in enumerate(upd_call) if u == ci]
            maxdp = 0.0
            allmatch = True
            for k, i in enumerate(idxs):
                rt = real_ticks[k]
                if rt["speech"] != rep_ticks[k]["speech"] or rt["t"] != rep_ticks[k]["t"]:
                    allmatch = False
                if rt["speech"]:
                    proba = eng.m_state.predict_proba(all_X[i][None])[0]
                    kk = int(proba.argmax())
                    pd_ = float(proba[eng.d_idx].sum())
                    maxdp = max(maxdp, abs(pd_ - rt["p_distress"]))
                    dec = sess2.step(pd_, eng.classes[kk], float(proba[kk]),
                                     all_a[i], all_v[i])
                    if eng.classes[kk] != rt["state"] or dec.action.value != rt["action"]:
                        allmatch = False
                if k == 0 and len(upd_call) > 0:
                    pass
            entry = {"call_id": c["id"], "kind": c["kind"],
                     "ticks_compared": len(real_ticks),
                     "max_abs_p_distress_diff": float(maxdp),
                     "state_action_speech_t_all_match": bool(allmatch)}
            verify = entry if verify is None else [verify, entry]
        if (ci + 1) % 10 == 0:
            print(f"features: {ci+1}/{len(calls)} calls", flush=True)
    if isinstance(verify, dict):
        verify = [verify]
    np.savez_compressed(CACHE, X=np.vstack(all_X), arousal=np.array(all_a),
                        valence=np.array(all_v), speech=np.array(all_speech),
                        t=np.array(all_t), upd_call=np.array(upd_call))
    meta = {"calls": [{k: c[k] for k in ("id", "speaker", "kind", "onset", "n_clips")}
                      for c in calls],
            "n_updates": int(len(all_t)), "n_speech_updates": int(sum(all_speech)),
            "verification_vs_real_feed": verify,
            "hashes_before": hashes_before}
    CACHE_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    d["feature_pass"] = {"n_calls": len(calls),
                         "n_speakers": int(len(set(c["speaker"] for c in calls))),
                         "n_updates": int(len(all_t)),
                         "n_speech_updates": int(sum(all_speech)),
                         "verification_vs_real_feed": verify,
                         "calibrated_thresholds_step6_1": cal}
    save_json(d)
    print("features done:", d["feature_pass"], flush=True)


# ---------------------------------------------------------------------- calls
def pct_stats(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return {"n": 0}
    a = np.array(v, float)
    return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
            "max": float(a.max()), "min": float(a.min())}


def run_one_config(model, cfg, cache, meta):
    from src.decision_layer import CallSession

    X, arr_a, arr_v = cache["X"], cache["arousal"], cache["valence"]
    speech, tt, upd = cache["speech"], cache["t"], cache["upd_call"]
    classes = list(model.classes_)
    didx = [classes.index(c) for c in ("distressed", "resigned")]
    # batch state-head probabilities over all speech updates (one call)
    spk_idx = np.where(speech)[0]
    proba_all = model.predict_proba(X[spk_idx]) if len(spk_idx) else np.zeros((0, 6))
    proba_map = {int(i): proba_all[k] for k, i in enumerate(spk_idx)}
    per_call = []
    action_counts = {"continue": 0, "slow_down_and_empathise": 0,
                     "offer_restructuring": 0, "handoff_to_human": 0}
    n_silence = 0
    for ci, c in enumerate(meta["calls"]):
        sess = CallSession(cfg)
        idxs = np.where(upd == ci)[0]
        ticks = []
        for i in idxs:
            if not speech[i]:
                n_silence += 1
                ticks.append({"t": float(tt[i]), "speech": False,
                              "state": "(silence)", "action": "(no update)",
                              "p_distress": None})
                continue
            proba = proba_map[int(i)]
            k = int(proba.argmax())
            pd_ = float(proba[didx].sum())
            dec = sess.step(pd_, classes[k], float(proba[k]),
                            float(arr_a[i]), float(arr_v[i]))
            action_counts[dec.action.value] = action_counts.get(dec.action.value, 0) + 1
            ticks.append({"t": float(tt[i]), "speech": True, "state": classes[k],
                          "action": dec.action.value, "p_distress": pd_})
        speech_ticks = [x for x in ticks if x["speech"]]
        ho = [x for x in ticks if x["action"] == "handoff_to_human"]
        qual = [x for x in speech_ticks if x["p_distress"] is not None
                and x["p_distress"] >= cfg.thr_high]
        states_seq = [x["state"] for x in speech_ticks]
        switches = sum(1 for a, b in zip(states_seq, states_seq[1:]) if a != b)
        per_call.append({
            "id": c["id"], "speaker": c["speaker"], "kind": c["kind"],
            "onset": c["onset"], "n_updates": len(ticks),
            "n_speech_updates": len(speech_ticks), "handed_off": bool(ho),
            "n_handoff_actions": len(ho),
            "first_handoff_t": ho[0]["t"] if ho else None,
            "first_qualifying_t": qual[0]["t"] if qual else None,
            "delay_since_qualifying": (ho[0]["t"] - qual[0]["t"])
                if ho and qual and ho[0]["t"] >= qual[0]["t"] else None,
            "handoff_without_prior_qualifying": bool(ho and not qual),
            "delay_since_onset": (ho[0]["t"] - c["onset"])
                if ho and c["onset"] is not None else None,
            "handoff_before_onset": bool(ho and c["onset"] is not None
                                         and ho[0]["t"] < c["onset"]),
            "state_switches": int(switches),
            "final_action": ticks[-1]["action"] if ticks else None,
        })
    dis = [p for p in per_call if p["kind"] == "distress"]
    non = [p for p in per_call if p["kind"] == "normal"]
    handed_dis = [p for p in dis if p["handed_off"]]
    handed_non = [p for p in non if p["handed_off"]]
    return {
        "n_calls": len(per_call), "n_speakers": len(set(p["speaker"] for p in per_call)),
        "n_distress_calls": len(dis), "n_normal_calls": len(non),
        "call_distress_recall": len(handed_dis) / len(dis) if dis else None,
        "correct_handoff_rate_among_distress_calls": len(handed_dis) / len(dis) if dis else None,
        "false_handoff_rate_non_distress": len(handed_non) / len(non) if non else None,
        "missed_distress_calls": [p["id"] for p in dis if not p["handed_off"]],
        "false_handoff_calls": [p["id"] for p in handed_non],
        "distress_calls_handed_off_before_onset": [p["id"] for p in dis if p["handoff_before_onset"]],
        "delay_qualifying_to_handoff_sec": pct_stats(
            [p["delay_since_qualifying"] for p in handed_dis]),
        "delay_onset_to_handoff_sec": pct_stats(
            [p["delay_since_onset"] for p in handed_dis]),
        "handoffs_without_prior_qualifying_p": int(
            sum(1 for p in handed_dis if p["handoff_without_prior_qualifying"])),
        "action_counts_speech_updates": action_counts,
        "silence_updates_skipped": int(n_silence),
        "state_switches": pct_stats([p["state_switches"] for p in per_call]),
        "calls_with_ge5_state_switches": [p["id"] for p in per_call if p["state_switches"] >= 5],
        "calls_with_repeated_handoff_actions": [p["id"] for p in per_call
                                                if p["n_handoff_actions"] > 1],
        "extra_handoff_updates_after_first": int(
            sum(p["n_handoff_actions"] - 1 for p in per_call if p["n_handoff_actions"])),
        "overall_call_accuracy_TP_TN": (len(handed_dis) + (len(non) - len(handed_non)))
            / len(per_call) if per_call else None,
        "per_call": per_call,
    }


def phase_calls():
    d = load_out()
    if not CACHE.exists():
        raise SystemExit("feature cache missing - run --phase features first")
    cache = np.load(CACHE)
    meta = load_json(CACHE_META)
    cal, cfgs = cfgs_for(None) if False else (None, None)
    # cfg construction without engine (production cfg fields are known defaults
    # plus thr_high from wavlm_results; rebuild exactly as config_from_results)
    from src.decision_layer import config_from_results
    base_cfg = config_from_results(str(RESULTS / "wavlm_results.json"))
    cal, cfgs = cfgs_for(base_cfg)
    results = {}
    for nm, (rel, _) in ARTIFACTS.items():
        model = joblib.load(BASE / rel)
        for tag, cfg in [("calibrated_step6_1", cfgs[nm]), ("fixed_0.5908", base_cfg)]:
            t0 = time.time()
            r = run_one_config(model, cfg, cache, meta)
            r["thr_high"] = cfg.thr_high
            r["thr_low"] = cfg.thr_low
            results[f"{nm}|{tag}"] = r
            print(f"{nm}|{tag}: recall={r['call_distress_recall']:.3f} "
                  f"falseHO={r['false_handoff_rate_non_distress']:.3f} "
                  f"missed={len(r['missed_distress_calls'])} ({time.time()-t0:.0f}s)",
                  flush=True)
    d["call_level"] = results
    d["calibrated_thresholds_step6_1"] = cal
    save_json(d)
    print("calls done", flush=True)


# ------------------------------------------------------------------ streaming
def lat_stats(vals):
    if not vals:
        return {"n": 0}
    a = np.array(vals, float)
    return {"n": int(len(a)), "mean_ms": float(a.mean()),
            "p50_ms": float(np.quantile(a, .5)), "p95_ms": float(np.quantile(a, .95)),
            "p99_ms": float(np.quantile(a, .99)), "max_ms": float(a.max())}


def phase_streaming():
    from src.audio_utils import SR, resample_torch
    from src.streaming import StreamingEngine

    d = load_out()
    meta = load_json(CACHE_META)
    calls_meta = meta["calls"]
    # subset: first two speakers (sorted) -> their _n0/_d0 calls, same all models
    spks = sorted(set(c["speaker"] for c in calls_meta))[:2]
    chosen_ids = [f"{s}_n0" for s in spks] + [f"{s}_d0" for s in spks]
    full_calls = {}
    # rebuild paths for chosen calls (same build_calls order)
    for c in build_calls():
        if c["id"] in chosen_ids:
            full_calls[c["id"]] = c
    audios = {cid: call_audio(full_calls[cid]) for cid in chosen_ids}

    eng = StreamingEngine()
    from src.decision_layer import config_from_results
    base_cfg = config_from_results(str(RESULTS / "wavlm_results.json"))
    cal, cfgs = cfgs_for(base_cfg)
    prod_model = eng.m_state
    res = {}
    for nm, (rel, _) in ARTIFACTS.items():
        eng.m_state = joblib.load(BASE / rel)
        eng.classes = list(eng.m_state.classes_)
        eng.d_idx = [eng.classes.index(c) for c in ("distressed", "resigned")]
        for rate in (16000, 8000):
            lat_e, lat_w, n_updates, n_speech, n_err, errs = [], [], 0, 0, 0, []
            finals = []
            for cid in chosen_ids:
                y = audios[cid]
                sess = eng.new_session(cfg=cfgs[nm], sample_rate=rate)
                for s in range(len(y) // SR):
                    chunk16 = y[s * SR:(s + 1) * SR]
                    chunk = chunk16 if rate == 16000 else resample_torch(
                        chunk16, SR, 8000).astype("float32")
                    t0 = time.perf_counter()
                    try:
                        r = sess.feed(chunk)
                    except Exception as e:
                        n_err += 1
                        errs.append(str(e)[:200])
                        continue
                    wall = (time.perf_counter() - t0) * 1000
                    n_updates += 1
                    n_speech += int(bool(r.get("speech")))
                    lat_e.append(float(r["latency_ms"]))
                    lat_w.append(wall)
                finals.append({"call": cid, "final_t": sess.t,
                               "expected_t": float(len(y) // SR)})
            res[f"{nm}|rate{rate}"] = {
                "updates": n_updates, "speech_updates": n_speech,
                "skipped_silence_updates": n_updates - n_speech,
                "errors": n_err, "error_messages": errs[:5],
                "engine_reported_latency_ms": lat_stats(lat_e),
                "wall_feed_call_ms": lat_stats(lat_w),
                "final_t_vs_expected": finals,
            }
            print(f"stream {nm} {rate}Hz: updates={n_updates} speech={n_speech} "
                  f"errors={n_err} p95={res[f'{nm}|rate{rate}']['engine_reported_latency_ms'].get('p95_ms')}",
                  flush=True)
    eng.m_state = prod_model
    eng.classes = list(prod_model.classes_)
    eng.d_idx = [eng.classes.index(c) for c in ("distressed", "resigned")]

    # concurrent isolated sessions (production head, 16 kHz)
    conc_ids = chosen_ids[:3]
    def run_concurrent(cid):
        y = audios[cid]
        sess = eng.new_session(cfg=cfgs["production_C0.1"])
        lats, errs2 = [], []
        for s in range(len(y) // SR):
            try:
                r = sess.feed(y[s * SR:(s + 1) * SR])
                lats.append(float(r["latency_ms"]))
            except Exception as e:
                errs2.append(str(e)[:200])
        return {"call": cid, "final_t": sess.t, "expected_t": float(len(y) // SR),
                "updates": len(lats), "errors": errs2, "latency": lat_stats(lats)}
    with ThreadPoolExecutor(max_workers=3) as ex:
        conc = list(ex.map(run_concurrent, conc_ids))
    res["concurrent_3_sessions_production_16k"] = conc
    d["streaming_latency"] = {
        "models": res,
        "note": "engine_reported latency_ms is measured inside StreamingSession.feed "
                "(buffer/resample/trim/WavLM/heads/decision); wall_feed_call_ms adds "
                "in-process call overhead. Neither includes audio loading, websocket, "
                "network or frontend - not application end-to-end latency. One engine "
                "shares one state head, so candidate runs are sequential in-memory "
                "swaps; concurrency is tested with the production head.",
        "subset_calls": chosen_ids,
    }
    save_json(d)
    print("streaming done", flush=True)


# --------------------------------------------------------------------- safety
def phase_safety():
    from src.decision_layer import CallSession, config_from_results

    d = load_out()
    base_cfg = config_from_results(str(RESULTS / "wavlm_results.json"))
    cal, cfgs = cfgs_for(base_cfg)
    out = {}
    for nm in ARTIFACTS:
        cfg = cfgs[nm]
        checks = {}

        def run(seq):
            s = CallSession(cfg)
            last = None
            for args in seq:
                last = s.step(*args)
            return s, last

        # extreme single update then calm x3 must stay handoff
        s, last = run([(0.99, "distressed", 0.9, 0.8, -0.7)]
                      + [(0.01, "calm", 0.99, -0.5, 0.3)] * 3)
        checks["extreme_latches_and_calm_cannot_resume"] = bool(
            s.protected and last.action.value == "handoff_to_human")
        # sustained >= thr_high x latch_k
        p = min(0.99, cfg.thr_high + 0.05)
        s, last = run([(p, "distressed", 0.8, 0.5, -0.5)] * cfg.latch_k
                      + [(0.01, "calm", 0.99, -0.5, 0.3)] * 2)
        checks["sustained_latches_and_calm_cannot_resume"] = bool(
            s.protected and last.action.value == "handoff_to_human")
        # invalid numeric output
        s, last = run([(float("nan"), "calm", 0.9, 0.0, 0.0),
                       (0.01, "calm", 0.99, -0.5, 0.3)])
        checks["invalid_nan_latches_and_stays"] = bool(
            s.protected and last.action.value == "handoff_to_human")
        # invalid confidence type
        s, last = run([(0.1, "calm", "bad", 0.0, 0.0),
                       (0.01, "calm", 0.99, -0.5, 0.3)])
        checks["invalid_conf_latches_and_stays"] = bool(
            s.protected and last.action.value == "handoff_to_human")
        # repeated unsure (low conf) x unsure_k
        s, last = run([(0.05, "calm", 0.10, 0.0, 0.0)] * cfg.unsure_k
                      + [(0.01, "calm", 0.99, -0.5, 0.3)])
        checks["unsure_streak_latches_and_stays"] = bool(
            s.protected and last.action.value == "handoff_to_human")
        checks["thr_extreme_unchanged_0.85"] = bool(cfg.thr_extreme == 0.85)
        checks["latch_k_unchanged"] = bool(cfg.latch_k == base_cfg.latch_k == 2)
        out[nm] = {"thr_high": cfg.thr_high, "thr_low": cfg.thr_low,
                   "thr_extreme": cfg.thr_extreme, "checks": checks,
                   "all_pass": bool(all(checks.values()))}
        print(f"safety {nm}: all_pass={out[nm]['all_pass']} {checks}", flush=True)
    d["safety_latch_checks_per_candidate_cfg"] = out
    save_json(d)
    print("safety done", flush=True)


def hashes_block():
    return {nm: sha256(BASE / rel) for nm, (rel, _) in ARTIFACTS.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all",
                    choices=["features", "calls", "streaming", "safety", "all"])
    args = ap.parse_args()
    d = load_out()
    d["hashes_before"] = hashes_block()
    d["calibrated_thresholds_step6_1"] = cal_thresholds()
    save_json(d)
    if args.phase in ("features", "all"):
        phase_features()
    if args.phase in ("calls", "all"):
        phase_calls()
    if args.phase in ("streaming", "all"):
        phase_streaming()
    if args.phase in ("safety", "all"):
        phase_safety()
    d = load_out()
    d["hashes_after"] = hashes_block()
    d["hashes_unchanged"] = d["hashes_before"] == d["hashes_after"]
    save_json(d)
    print("hashes unchanged:", d["hashes_unchanged"], flush=True)


if __name__ == "__main__":
    main()
