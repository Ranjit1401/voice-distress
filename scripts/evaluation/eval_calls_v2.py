import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
BASE = Path(__file__).resolve().parents[2]

import json
import math
import itertools
from dataclasses import replace, asdict
import numpy as np
from src.decision_layer import Action, CallSession, config_from_results

val = json.load(open(BASE / "results/sim_calls_val.json"))
test = json.load(open(BASE / "results/sim_calls_test.json"))
base = config_from_results(str(BASE / "results/wavlm_results.json"))
WINDOW = 10.0


def replay(call, cfg):
    s = CallSession(cfg)
    first, escaped = None, False
    for tk in call["ticks"]:
        if not tk["speech"]:
            continue
        d = s.step(tk["p_distress"], tk["state"], tk["conf"], tk["arousal"], tk["valence"])
        if d.action is Action.HANDOFF_HUMAN:
            if first is None:
                first = tk["t"]
        elif first is not None:
            escaped = True
    return first, escaped


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def evaluate(calls, cfg):
    dis = [c for c in calls if c["kind"] == "distress"]
    nor = [c for c in calls if c["kind"] == "normal"]
    clean = early = esc = false = 0
    delays = []
    for c in dis:
        first, e = replay(c, cfg)
        esc += e
        if first is not None:
            if first <= c["onset"]:
                early += 1                      # distress aane se pehle hi handoff
            elif first <= c["onset"] + WINDOW:
                clean += 1                      # sahi samay par pakda
                delays.append(first - c["onset"])
    for c in nor:
        first, e = replay(c, cfg)
        esc += e
        false += first is not None
    return {"clean_safe": clean / len(dis), "clean_ci": wilson(clean, len(dis)),
            "false": false / len(nor), "false_ci": wilson(false, len(nor)),
            "early": early / len(dis),
            "median_delay_s": float(np.median(delays)) if delays else None,
            "escapes": int(esc), "n_distress": len(dis), "n_normal": len(nor)}


# ---- Val calls par grid search (smoothing ke saath) ----
grid = itertools.product([1, 2, 3, 4], [0.85, 0.9, 0.95, 1.01], [0.4, 0.5, 0.6, 0.7, 0.8],
                         [1, 2, 3], [3, 5, 99])
print("Grid search chal raha hai (1 se 2 minute)...")
val_res = []
for w, te_, th_, lk, uk in grid:
    cfg = replace(base, smooth_w=w, thr_extreme=te_, thr_high=th_, latch_k=lk, unsure_k=uk)
    val_res.append((cfg, evaluate(val, cfg)))

# Rule pehle se tay: val par false <= cap rakhkar clean_safe sabse zyada wala config
rows = [("default (Step 10)", base)]
for cap in [0.10, 0.25, 0.40]:
    for label, pool in [("no-smooth", [x for x in val_res if x[0].smooth_w == 1]),
                        ("smooth", val_res)]:
        ok = [x for x in pool if x[1]["false"] <= cap]
        if ok:
            best = max(ok, key=lambda x: (x[1]["clean_safe"], -x[1]["false"]))[0]
            rows.append((f"{label} cap{int(cap * 100)}%", best))

# ---- Test calls par final score ----
out = []
print(f"\n{'config':20s} {'caught':>7s} {'false':>6s} {'early':>6s} {'delay':>6s} {'escapes':>8s}")
for name, cfg in rows:
    r = evaluate(test, cfg)
    dly = f"{r['median_delay_s']:.1f}s" if r["median_delay_s"] is not None else "-"
    print(f"{name:20s} {r['clean_safe']:>7.2f} {r['false']:>6.2f} {r['early']:>6.2f} "
          f"{dly:>6s} {r['escapes']:>8d}")
    print(f"{'':20s} w={cfg.smooth_w} extreme={cfg.thr_extreme} high={cfg.thr_high} "
          f"latch_k={cfg.latch_k} unsure_k={cfg.unsure_k}")
    out.append(dict(name=name, config=asdict(cfg), test=r, val=evaluate(val, cfg)))
print(f"\n(test calls: {r['n_distress']} distress + {r['n_normal']} normal)")
print("caught = distress shuru hone ke 10 sec ke andar sahi handoff (early wale shamil nahi)")

# ---- Demo ke liye operating point (cap 25% + smoothing) ----
pick = next((o for o in out if o["name"] == "smooth cap25%"), out[0])
lat = np.array([tk["latency_ms"] for c in test for tk in c["ticks"] if tk["speech"]])
lat_stats = {"n_updates": int(len(lat)), "mean_ms": float(lat.mean()),
             "p95_ms": float(np.percentile(lat, 95)), "p99_ms": float(np.percentile(lat, 99)),
             "max_ms": float(lat.max()), "frac_under_500ms": float((lat < 500).mean())}
print("\nLATENCY:", {k: round(v, 4) if isinstance(v, float) else v for k, v in lat_stats.items()})
json.dump({"operating_point": pick, "all": out, "latency": lat_stats},
          open(BASE / "results/operating_point.json", "w"), indent=2)
print("Saved: results/operating_point.json  (demo ka default =", pick["name"] + ")")