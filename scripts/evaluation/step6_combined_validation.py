"""Step 6: does Step 5's state-head regularisation transfer to the combined
CREMA-D + RAVDESS production setup? Validation-only; test split never used.

Predeclared protocol (fixed before running):
- Frozen features data/feat_wavlm.npy; production state representation avg_3_9
  (W[:, 3:10].mean). Production head form (train_wavlm.py clf_model):
  Pipeline(StandardScaler, LogisticRegression(C, max_iter=1000,
  class_weight='balanced')). Only C varies: [0.001, 0.003, 0.01, 0.03, 0.1].
  C=0.1 is the existing production setting (baseline).
- Regime A (content-generalisation evaluation): train on the combined train
  speakers restricted to the Step 5 sentence protocol - CREMA-D train clips with
  SEEN sentences only (original partition: unseen = every 3rd sorted text_id)
  PLUS all RAVDESS train clips (RAVDESS has only 2 sentences, rav_01/rav_02, and
  no unseen-sentence concept here). Unseen CREMA validation sentences are NOT in
  this training subset. Evaluate on validation only:
  crema_seen, crema_unseen, ravdess_val, crema_val_all, combined_val.
  No test-split index is ever selected (asserted in code).
- Selection (validation only): eligible if crema_seen UAR >= baseline - 0.03 AND
  combined_val UAR >= baseline_combined - 0.03; among eligible, maximise
  crema_unseen UAR. The selected C is then retrained on the COMPLETE combined
  train split (all CREMA sentences) as a separate candidate artifact
  (compatibility check only; production models/wavlm_state.joblib untouched).
- Speaker-cluster bootstrap: paired selected-vs-baseline UAR differences,
  resampling validation SPEAKERS with replacement (all their clips kept),
  B=2000, seed 42, on crema_unseen (13 speakers) and combined_val (17 speakers).
  With 13-17 clusters the interval is rough - reported as such, never described
  as clip-level evidence.
- Threshold analysis (validation only): distress score = P(distressed)+
  P(resigned). Production reference = existing models/wavlm_state.joblib at the
  production threshold 0.5908 on the SAME combined_val examples. For each
  candidate we report (a) metrics at fixed 0.5908 and (b) the validation sweep
  optimum: maximum recall subject to FAR <= production model's val FAR at
  0.5908, with its threshold/precision/confusion matrix. No test data anywhere.
- CCC context: production arousal (layer_07) / valence (avg_3_9) pipelines are
  FROZEN and merely evaluated on val subsets - not retrained, and (having been
  trained on all train sentences) their crema_unseen CCC is descriptive only.

Run: venv\\Scripts\\python.exe step6_combined_validation.py
Writes: results/step6_combined_results.json,
        models/step6_candidate_wavlm_state_C<sel>.joblib (separate candidate only)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import csv
import hashlib
import json
from collections import Counter

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parents[2]
DATA, MODELS, RESULTS = BASE / "data", BASE / "models", BASE / "results"
OUT = RESULTS / "step6_combined_results.json"
PROD_STATE = MODELS / "wavlm_state.joblib"
PROD_THR = 0.5908
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1]
BASE_C = 0.1
B_BOOT = 2000
SEED = 42

rows = list(csv.DictReader(open(DATA / "metadata.csv", encoding="utf-8")))
N = len(rows)
dataset = np.array([r["dataset"] for r in rows])
speaker = np.array([r["speaker"] for r in rows])
text_id = np.array([r["text_id"] for r in rows])
state = np.array([r["state"] for r in rows])
split = np.array([r["split"] for r in rows])
arousal = np.array([float(r["arousal"]) for r in rows])
valence = np.array([float(r["valence"]) for r in rows])
distress_flag = np.array([int(r["distress_flag"]) for r in rows])

W = np.load(DATA / "feat_wavlm.npy")  # frozen extractor output (8882, 13, 768)
assert W.shape[0] == N
X_avg39 = W[:, 3:10, :].mean(axis=1)   # production state representation
X_layer07 = W[:, 7, :]                 # production arousal representation

CREMA_SENTS = sorted(set(text_id[dataset == "cremad"]))
UNSEEN = [s for i, s in enumerate(CREMA_SENTS) if i % 3 == 0]
SEEN = [s for s in CREMA_SENTS if s not in UNSEEN]

# -- indices (validation protocol; test split is never selected)
tr_crema_seen = np.where((dataset == "cremad") & (split == "train")
                         & np.isin(text_id, SEEN))[0]
tr_rav = np.where((dataset == "ravdess") & (split == "train"))[0]
tr_regimeA = np.sort(np.concatenate([tr_crema_seen, tr_rav]))
tr_full = np.where(split == "train")[0]  # complete combined train (artifact only)

va_crema_seen = np.where((dataset == "cremad") & (split == "val")
                         & np.isin(text_id, SEEN))[0]
va_crema_unseen = np.where((dataset == "cremad") & (split == "val")
                           & np.isin(text_id, UNSEEN))[0]
va_crema_all = np.sort(np.concatenate([va_crema_seen, va_crema_unseen]))
va_rav = np.where((dataset == "ravdess") & (split == "val"))[0]
va_combined = np.sort(np.concatenate([va_crema_all, va_rav]))

SUBSETS = {"crema_seen": va_crema_seen, "crema_unseen": va_crema_unseen,
           "crema_val_all": va_crema_all, "ravdess_val": va_rav,
           "combined_val": va_combined}

# hard guarantee: no test-split row is used anywhere in this script
for name, idx in [("tr_regimeA", tr_regimeA), ("tr_full", tr_full)] + list(SUBSETS.items()):
    assert not (split[idx] == "test").any(), f"TEST LEAKAGE in {name}"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ccc(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    return float(2 * cov / (y.var() + p.var() + (y.mean() - p.mean()) ** 2))


def uar(idx, pred):
    return float(recall_score(state[idx], pred, average="macro", zero_division=0))


def dscore(model, X):
    classes = list(model.classes_)
    didx = [classes.index(c) for c in ("distressed", "resigned")]
    return model.predict_proba(X)[:, didx].sum(axis=1)


def bin_metrics(scores, y, thr):
    pred = scores >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    tn = int(((~pred) & (y == 0)).sum())
    return {
        "threshold": float(thr),
        "recall": tp / (tp + fn) if (tp + fn) else None,
        "FAR": fp / (fp + tn) if (fp + tn) else None,
        "precision": tp / (tp + fp) if (tp + fp) else None,
        "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
    }


def best_recall_under_far(scores, y, far_cap):
    """Validation sweep: max recall s.t. FAR <= far_cap (threshold = score cutoff)."""
    order = np.argsort(scores)[::-1]
    ys = y[order]
    ss = scores[order]
    P = int((y == 1).sum())
    Ng = int((y == 0).sum())
    tp = fp = 0
    best = {"recall": -1.0, "FAR": None, "threshold": None}
    i = 0
    while i < len(ss):
        j = i
        while j < len(ss) and ss[j] == ss[i]:
            if ys[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        far = fp / Ng
        rec = tp / P
        if far <= far_cap and rec > best["recall"]:
            best = {"recall": float(rec), "FAR": float(far),
                    "threshold": float(ss[i])}
        i = j
    return best


def speaker_bootstrap(idx, pred_base_map, ytrue_codes, pred_codes, B=B_BOOT):
    """pred_codes: dict name -> codes aligned with idx. Paired speaker-cluster bootstrap."""
    spk = speaker[idx]
    uniq = sorted(set(spk))
    groups = [np.where(spk == s)[0] for s in uniq]
    rng = np.random.default_rng(SEED)
    diffs = []
    names = list(pred_codes)
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        pos = np.concatenate([groups[i] for i in pick])
        yt = ytrue_codes[pos]
        vals = {}
        for nm in names:
            pc = pred_codes[nm][pos]
            cm = np.bincount(yt * 6 + pc, minlength=36).reshape(6, 6)
            rec = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
            vals[nm] = float(rec.mean())
        diffs.append(vals[names[0]] - vals[names[1]])
    diffs = np.array(diffs)
    return {
        "n_speakers": int(len(uniq)),
        "speakers": uniq,
        "repetitions": int(B),
        "mean_diff": float(diffs.mean()),
        "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
        "pct_positive": float((diffs > 0).mean()),
        "method": "speaker-cluster bootstrap (speakers resampled with replacement, "
                  "all clips of a speaker kept together), paired candidate-baseline",
    }


def main():
    prod_hash_before = sha256(PROD_STATE)
    res = {"protocol": {
        "C_grid": C_GRID, "baseline_C": BASE_C,
        "selection_rule": "eligible: crema_seen>=base-0.03 and combined_val>=base-0.03; "
                          "among eligible maximise crema_unseen UAR (validation only)",
        "regimeA_train": "CREMA train seen-sentences + all RAVDESS train",
        "unseen_sentences": UNSEEN, "seen_sentences": SEEN,
        "speaker_bootstrap_reps": B_BOOT, "production_threshold": PROD_THR,
        "test_split_used": False,
    }}
    counts = {}
    for nm, idx in [("regimeA_train", tr_regimeA)] + list(SUBSETS.items()):
        counts[nm] = {"clips": int(len(idx)),
                      "speakers": int(len(set(speaker[idx]))),
                      "speakers_by_dataset": {
                          d: int(len(set(speaker[idx][dataset[idx] == d])))
                          for d in ("cremad", "ravdess")}}
    counts["full_combined_train"] = {"clips": int(len(tr_full)),
                                     "speakers": int(len(set(speaker[tr_full])))}
    res["counts"] = counts
    print("counts:", json.dumps(counts), flush=True)

    # ---- Regime A candidates over C grid -------------------------------------
    cands = {}
    fitted = {}
    for C in C_GRID:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=C, max_iter=1000, class_weight="balanced"),
        ).fit(X_avg39[tr_regimeA], state[tr_regimeA])
        fitted[C] = model
        m = {f"UAR_{sn}": uar(idx, model.predict(X_avg39[idx]))
             for sn, idx in SUBSETS.items()}
        sc = dscore(model, X_avg39[va_combined])
        m["distress_at_fixed_thr_combined_val"] = bin_metrics(
            sc, distress_flag[va_combined], PROD_THR)
        cands[str(C)] = m
        print(f"C={C}: crema_unseen={m['UAR_crema_unseen']:.4f} "
              f"crema_seen={m['UAR_crema_seen']:.4f} combined={m['UAR_combined_val']:.4f} "
              f"rav={m['UAR_ravdess_val']:.4f} "
              f"rec@thr={m['distress_at_fixed_thr_combined_val']['recall']:.3f} "
              f"FAR@thr={m['distress_at_fixed_thr_combined_val']['FAR']:.3f}", flush=True)
    res["candidates_regimeA"] = cands

    base = cands[str(BASE_C)]
    eligible = [str(C) for C in C_GRID
                if cands[str(C)]["UAR_crema_seen"] >= base["UAR_crema_seen"] - 0.03
                and cands[str(C)]["UAR_combined_val"] >= base["UAR_combined_val"] - 0.03]
    sel_C = max((float(s) for s in eligible),
                key=lambda C: cands[str(C)]["UAR_crema_unseen"])
    res["selection"] = {"eligible_C": eligible, "selected_C": sel_C,
                        "baseline_C": BASE_C,
                        "selected_metrics": cands[str(sel_C)],
                        "point_diff_crema_unseen_vs_baseline":
                            cands[str(sel_C)]["UAR_crema_unseen"] - base["UAR_crema_unseen"]}
    print("SELECTED C:", sel_C, "eligible:", eligible, flush=True)

    # ---- Speaker-cluster bootstrap (paired, selected vs baseline) ------------
    classes = list(fitted[BASE_C].classes_)
    code = {c: i for i, c in enumerate(sorted(set(state)))}
    boot = {}
    for sn in ["crema_unseen", "combined_val"]:
        idx = SUBSETS[sn]
        ycodes = np.array([code[s] for s in state[idx]])
        pcodes = {}
        for nm, C in [("selected", sel_C), ("baseline", BASE_C)]:
            pcodes[nm] = np.array([code[p] for p in fitted[C].predict(X_avg39[idx])])
        boot[sn] = speaker_bootstrap(idx, None, ycodes, pcodes)
        print(f"bootstrap {sn}: diff={boot[sn]['mean_diff']:.4f} "
              f"CI={boot[sn]['ci95']} pct>0={boot[sn]['pct_positive']:.3f} "
              f"n_spk={boot[sn]['n_speakers']}", flush=True)
    res["speaker_cluster_bootstrap"] = boot

    # ---- Threshold analysis vs production model (same val examples) ----------
    prod = joblib.load(PROD_STATE)
    y_comb = distress_flag[va_combined]
    prod_scores = dscore(prod, X_avg39[va_combined])
    prod_fixed = bin_metrics(prod_scores, y_comb, PROD_THR)
    far_cap = prod_fixed["FAR"]
    thr_res = {"production_reference": {
        "model": "models/wavlm_state.joblib (C=0.1, trained on full combined train)",
        "at_production_threshold_0.5908_on_combined_val": prod_fixed,
        "UAR_combined_val": uar(va_combined, prod.predict(X_avg39[va_combined])),
        "UAR_crema_unseen": uar(va_crema_unseen, prod.predict(X_avg39[va_crema_unseen])),
    }, "far_cap_from_production_on_val": far_cap, "candidates": {}}
    # validation sweep table at several FAR caps, for every candidate
    far_targets = sorted(set([0.02, 0.05, far_cap, 0.10, 0.15, 0.20]))
    for C in C_GRID:
        sc = dscore(fitted[C], X_avg39[va_combined])
        entry = {
            "at_fixed_production_threshold": bin_metrics(sc, y_comb, PROD_THR),
            "sweep_at_far_targets": {},
        }
        for ft in far_targets:
            b = best_recall_under_far(sc, y_comb, ft)
            mm = bin_metrics(sc, y_comb, b["threshold"]) if b["threshold"] is not None else None
            entry["sweep_at_far_targets"][f"FAR<={ft:.4f}"] = {
                "threshold": b["threshold"], "recall": mm["recall"] if mm else None,
                "FAR": mm["FAR"] if mm else None,
                "precision": mm["precision"] if mm else None,
                "confusion": mm["confusion"] if mm else None}
        # headline: recall at production FAR constraint
        entry["at_production_FAR_constraint"] = entry["sweep_at_far_targets"][
            f"FAR<={far_cap:.4f}"]
        thr_res["candidates"][str(C)] = entry
    # production model under its own sweep (fairness reference)
    b = best_recall_under_far(prod_scores, y_comb, far_cap)
    thr_res["production_reference"]["sweep_optimum_at_own_FAR"] = bin_metrics(
        prod_scores, y_comb, b["threshold"])
    res["threshold_analysis_combined_val"] = thr_res
    print("production val FAR@0.5908:", far_cap, flush=True)

    # ---- CCC context (frozen production heads, descriptive only) -------------
    ccc_res = {}
    for tgt, mdl, X in [("arousal", "wavlm_arousal", X_layer07),
                        ("valence", "wavlm_valence", X_avg39)]:
        m = joblib.load(MODELS / f"{mdl}.joblib")
        ccc_res[tgt] = {}
        for sn, idx in SUBSETS.items():
            arr = arousal if tgt == "arousal" else valence
            ccc_res[tgt][sn] = ccc(arr[idx], np.clip(m.predict(X[idx]), -1, 1))
    res["ccc_context_frozen_production_heads"] = ccc_res
    res["ccc_context_note"] = ("Production CCC heads are frozen (not retrained in Step 6) and "
                               "were trained on all train sentences, so crema_unseen CCC here "
                               "is descriptive, not content-generalisation evidence.")
    print("CCC context:", json.dumps(ccc_res), flush=True)

    # ---- Candidate artifact: selected C retrained on FULL combined train -----
    art_name = f"step6_candidate_wavlm_state_C{sel_C:g}.joblib"
    art_path = MODELS / art_name
    already = art_path.exists()
    if not already:
        cand_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=sel_C, max_iter=1000, class_weight="balanced"),
        ).fit(X_avg39[tr_full], state[tr_full])
        joblib.dump(cand_model, art_path)
    loaded = joblib.load(art_path)
    step_types = [type(s).__name__ for _, s in loaded.steps]
    sample = X_avg39[va_combined][:260]
    proba = loaded.predict_proba(sample)
    compat = {
        "artifact": f"models/{art_name}",
        "already_existed_not_overwritten": bool(already),
        "pipeline_steps": step_types,
        "C": float(loaded.steps[-1][1].C),
        "classes": list(loaded.classes_),
        "production_classes": list(prod.classes_),
        "classes_match_production": list(loaded.classes_) == list(prod.classes_),
        "input_dim": int(sample.shape[1]),
        "predict_proba_shape_on_260_val_rows": list(proba.shape),
        "proba_row_sums_ok": bool(np.allclose(proba.sum(axis=1), 1.0)),
        "proba_range_ok": bool(proba.min() >= 0.0 and proba.max() <= 1.0),
        "interface": "Pipeline(classes_/predict/predict_proba) identical to production "
                     "state head used by src/streaming.py; production inference NOT switched",
        "trained_on": "complete combined train split (all CREMA sentences + RAVDESS train)",
        "sha256": sha256(art_path),
    }
    res["candidate_artifact"] = compat
    print("artifact:", json.dumps(compat), flush=True)

    # ---- production untouched?
    prod_hash_after = sha256(PROD_STATE)
    res["production_untouched"] = {
        "wavlm_state_sha256_before": prod_hash_before,
        "wavlm_state_sha256_after": prod_hash_after,
        "unchanged": prod_hash_before == prod_hash_after,
    }
    OUT.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
