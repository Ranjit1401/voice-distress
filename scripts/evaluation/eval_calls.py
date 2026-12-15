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


def replay(call, cfg):
    s = CallSession(cfg)
    first, escaped = None, False
    for tk in call["ticks"]:
        if not tk["speech"]:
            continue
        d = s.step(tk["p_distress"], tk["state"], tk["conf"], tk["arousal"], tk["valence"])
        if d.action is Action.HANDOFF_HUMAN:
            first = tk["t"] if first is None else first
        elif first is not None:
            escaped = True
    return first, escaped


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def evaluate(calls, cfg, window=10.0):
    dis = [c for c in calls if c["kind"] == "distress"]
    nor = [c for c in calls if c["kind"] == "normal"]
    safe = early = esc = false = 0
    delays = []
    for c in dis:
        first, e = replay(c, cfg)
        esc += e
        if first is not None and first <= c["onset"] + window:
            safe += 1
            if first <= c["onset"]:
                early += 1          # distress shuru hone se pehle hi handoff
            else:
                delays.append(first - c["onset"])
    for c in nor:
        first, e = replay(c, cfg)
        esc += e
        false += first is not None
    return {"safe": safe / len(dis), "safe_ci": wilson(safe, len(dis)),
            "false_handoff": false / len(nor), "false_ci": wilson(false, len(nor)),
            "early_in_distress_calls": early / len(dis),
            "median_delay_s": float(np.median(delays)) if delays else None,
            "escapes": int(esc), "n_distress": len(dis), "n_normal": len(nor)}


# ---- Val calls par grid search ----
grid = itertools.product([0.85, 0.9, 0.95, 0.98, 1.01], [0.4, 0.5, 0.6, 0.7, 0.8],
                         [2, 3, 4], [3, 5, 99])
val_res = []
for te_, th_, lk, uk in grid:
    cfg = replace(base, thr_extreme=te_, thr_high=th_, latch_k=lk, unsure_k=uk)
    val_res.append((cfg, evaluate(val, cfg)))

rows = [("default (Step 10)", base)]
for max_false in [0.10, 0.25, 0.40, 0.60]:
    ok = [(c, r) for c, r in val_res if r["false_handoff"] <= max_false]
    if ok:
        c, _ = max(ok, key=lambda x: (x[1]["safe"], -x[1]["false_handoff"]))
        rows.append((f"tuned (val false<={max_false:.0%})", c))
    else:
        print(f"val par koi config false<={max_false:.0%} nahi de paya")

# ---- Test calls par final score ----
out = []
print(f"\n{'config':28s} {'safe(10s)':>9s} {'false':>7s} {'early':>6s} {'delay':>7s} {'escapes':>8s}")
for name, cfg in rows:
    r = evaluate(test, cfg)
    dly = f"{r['median_delay_s']:.1f}s" if r["median_delay_s"] is not None else "-"
    print(f"{name:28s} {r['safe']:>9.2f} {r['false_handoff']:>7.2f} "
          f"{r['early_in_distress_calls']:>6.2f} {dly:>7s} {r['escapes']:>8d}")
    print(f"{'':28s} params: extreme={cfg.thr_extreme} high={cfg.thr_high} "
          f"latch_k={cfg.latch_k} unsure_k={cfg.unsure_k}")
    print(f"{'':28s} 95% CI: safe={r['safe_ci']} false={r['false_ci']}")
    out.append(dict(name=name, config=asdict(cfg), test=r, val=evaluate(val, cfg)))
print(f"\n(test calls: {r['n_distress']} distress + {r['n_normal']} normal)")

# ---- Latency (hazaaron updates par) ----
lat = np.array([tk["latency_ms"] for c in test for tk in c["ticks"] if tk["speech"]])
lat_stats = {"n_updates": int(len(lat)), "mean_ms": float(lat.mean()),
             "p95_ms": float(np.percentile(lat, 95)), "max_ms": float(lat.max()),
             "frac_under_500ms": float((lat < 500).mean())}
print("\nLATENCY:", {k: round(v, 1) if isinstance(v, float) else v for k, v in lat_stats.items()})

json.dump({"operating_points": out, "latency": lat_stats},
          open(BASE / "results/call_level_results.json", "w"), indent=2)
print("Saved: results/call_level_results.json")