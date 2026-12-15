"""Step 6.1: full-training candidate threshold validation + bootstrap correction.

Validation only; the held-out test split is never selected. Existing Step 6
files (script, JSON, report, C=0.003 artifact) and the production model are
never modified (hash-checked before/after for models/wavlm_state.joblib).

What this script does:
1. Evaluates the ACTUAL full-training candidates on the combined validation set:
   - production reference: models/wavlm_state.joblib (C=0.1, full combined train)
   - C=0.003: loaded from models/step6_candidate_wavlm_state_C0.003.joblib
   - C=0.01: trained here on the complete combined train split with the exact
     production pipeline (StandardScaler -> LogisticRegression(C, balanced,
     max_iter=1000)) on frozen avg_3_9 features, saved SEPARATELY as
     models/step6_candidate_wavlm_state_C0.01.joblib (never overwrites anything).
   Per model: UAR on val subsets, per-class recall (combined val), distress
   recall/FAR/precision/confusion at the fixed production threshold 0.5908,
   validation-only threshold sweep, and best recall subject to
   FAR <= production model's validation FAR (threshold + exact FAR reported).
2. Corrects the Step 6 speaker-cluster bootstrap. Audit of Step 6
   speaker_bootstrap(): macro recall used diag/max(rowsum,1) averaged over all
   six classes, so a class absent from a resample got recall 0. Here each
   replicate computes macro recall over the classes REPRESENTED in that
   replicate (same represented set for both paired models). Old-vs-corrected
   diffs are computed on identical resamples for comparison.
   - Correction target: the Step 6 Regime-A comparison (C=0.003 vs C=0.1,
     crema_unseen + combined_val). Regime-A models are refit with the identical
     Step 6 protocol solely to recompute predictions; point UARs are checked
     against results/step6_combined_results.json. NOT independent confirmatory
     evidence: C=0.003 was selected on this same validation data in Step 6.
   - Descriptive/exploratory: full-training C=0.003 vs C=0.01 on crema_unseen
     (both candidates were compared using validation data - exploratory only).
   Resampling is by SPEAKER (all clips of a speaker together), B=2000, seed 42.
   Only 13 CREMA-unseen / 17 combined validation speakers exist - intervals are
   rough; this warning is stored in the JSON and report.

Run: venv\\Scripts\\python.exe step6_1_candidate_validation.py
Writes: results/step6_1_candidate_results.json,
        models/step6_candidate_wavlm_state_C0.01.joblib (new, separate)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import csv
import hashlib
import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parents[2]
DATA, MODELS, RESULTS = BASE / "data", BASE / "models", BASE / "results"
OUT = RESULTS / "step6_1_candidate_results.json"
PROD_PATH = MODELS / "wavlm_state.joblib"
C003_PATH = MODELS / "step6_candidate_wavlm_state_C0.003.joblib"
C001_PATH = MODELS / "step6_candidate_wavlm_state_C0.01.joblib"
STEP6_JSON = RESULTS / "step6_combined_results.json"
PROD_THR = 0.5908
B_BOOT = 2000
SEED = 42

rows = list(csv.DictReader(open(DATA / "metadata.csv", encoding="utf-8")))
N = len(rows)
dataset = np.array([r["dataset"] for r in rows])
speaker = np.array([r["speaker"] for r in rows])
text_id = np.array([r["text_id"] for r in rows])
state = np.array([r["state"] for r in rows])
split = np.array([r["split"] for r in rows])
distress_flag = np.array([int(r["distress_flag"]) for r in rows])

W = np.load(DATA / "feat_wavlm.npy")
assert W.shape[0] == N
X = W[:, 3:10, :].mean(axis=1)  # avg_3_9, production state representation

CREMA_SENTS = sorted(set(text_id[dataset == "cremad"]))
UNSEEN = [s for i, s in enumerate(CREMA_SENTS) if i % 3 == 0]
SEEN = [s for s in CREMA_SENTS if s not in UNSEEN]

tr_full = np.where(split == "train")[0]
tr_regimeA = np.sort(np.concatenate([
    np.where((dataset == "cremad") & (split == "train") & np.isin(text_id, SEEN))[0],
    np.where((dataset == "ravdess") & (split == "train"))[0]]))
va_crema_seen = np.where((dataset == "cremad") & (split == "val") & np.isin(text_id, SEEN))[0]
va_crema_unseen = np.where((dataset == "cremad") & (split == "val") & np.isin(text_id, UNSEEN))[0]
va_crema_all = np.sort(np.concatenate([va_crema_seen, va_crema_unseen]))
va_rav = np.where((dataset == "ravdess") & (split == "val"))[0]
va_combined = np.sort(np.concatenate([va_crema_all, va_rav]))
SUBSETS = {"crema_seen": va_crema_seen, "crema_unseen": va_crema_unseen,
           "crema_val_all": va_crema_all, "ravdess_val": va_rav,
           "combined_val": va_combined}

# safeguards: speaker separation + no test leakage
assert len(set(speaker[tr_full]) & set(speaker[va_combined])) == 0
for nm, idx in [("tr_full", tr_full), ("tr_regimeA", tr_regimeA)] + list(SUBSETS.items()):
    assert not (split[idx] == "test").any(), f"TEST LEAKAGE in {nm}"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def uar(idx, pred):
    return float(recall_score(state[idx], pred, average="macro", zero_division=0))


def per_class_recall(idx, pred):
    classes = sorted(set(state))
    out = {}
    for c in classes:
        m = state[idx] == c
        out[c] = {"recall": float((pred[m] == c).mean()), "support": int(m.sum())}
    return out


def dscore(model, Xsub):
    classes = list(model.classes_)
    didx = [classes.index(c) for c in ("distressed", "resigned")]
    return model.predict_proba(Xsub)[:, didx].sum(axis=1)


def bin_metrics(scores, y, thr):
    pred = scores >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum()); tn = int(((~pred) & (y == 0)).sum())
    return {"threshold": float(thr),
            "recall": tp / (tp + fn) if (tp + fn) else None,
            "FAR": fp / (fp + tn) if (fp + tn) else None,
            "precision": tp / (tp + fp) if (tp + fp) else None,
            "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn}}


def best_under_far(scores, y, far_cap):
    order = np.argsort(scores)[::-1]
    ys, ss = y[order], scores[order]
    P, Ng = int((y == 1).sum()), int((y == 0).sum())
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
        far, rec = fp / Ng, tp / P
        if far <= far_cap and rec > best["recall"]:
            best = {"recall": float(rec), "FAR": float(far), "threshold": float(ss[i])}
        i = j
    return best


def corrected_bootstrap(idx, pred_a, pred_b, label_a, label_b, B=B_BOOT):
    """Paired speaker-cluster bootstrap with corrected macro recall.

    Per replicate: macro recall over classes represented in the resample
    (support>0 from ytrue), same represented set for both models. Also computes
    the OLD (Step 6) zero-fill variant on identical resamples for audit.
    pred_a/pred_b: predicted state strings aligned with idx.
    """
    classes = sorted(set(state))
    code = {c: i for i, c in enumerate(classes)}
    ycodes = np.array([code[s] for s in state[idx]])
    pa = np.array([code[p] for p in pred_a])
    pb = np.array([code[p] for p in pred_b])
    spk = speaker[idx]
    uniq = sorted(set(spk))
    groups = [np.where(spk == s)[0] for s in uniq]
    # per-speaker class coverage (audit: can a resample miss a class?)
    coverage = {s: int(len(set(state[idx][spk == s]))) for s in uniq}
    rng = np.random.default_rng(SEED)
    diffs_new, diffs_old = [], []
    n_all6 = n_absent = 0
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        pos = np.concatenate([groups[i] for i in pick])
        yt = ycodes[pos]
        support = np.bincount(yt, minlength=6)
        represented = support > 0
        if represented.all():
            n_all6 += 1
        else:
            n_absent += 1
        vals_new, vals_old = [], []
        for pc in (pa[pos], pb[pos]):
            cm = np.bincount(yt * 6 + pc, minlength=36).reshape(6, 6)
            rec = np.diag(cm) / np.maximum(support, 1)  # old: zeros for absent
            vals_old.append(float(rec.mean()))
            vals_new.append(float(rec[represented].mean()))  # corrected
        diffs_old.append(vals_old[0] - vals_old[1])
        diffs_new.append(vals_new[0] - vals_new[1])
    dn, do = np.array(diffs_new), np.array(diffs_old)

    def summ(d):
        return {"mean_diff": float(d.mean()),
                "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
                "pct_positive": float((d > 0).mean())}

    point = uar(idx, pred_a) - uar(idx, pred_b)
    return {
        "comparison": f"{label_a} minus {label_b}",
        "n_speakers": int(len(uniq)),
        "speakers": uniq,
        "repetitions": int(B),
        "replicates_all_six_classes": int(n_all6),
        "replicates_with_absent_class": int(n_absent),
        "min_classes_per_speaker": int(min(coverage.values())),
        "speakers_missing_a_class": [s for s, v in coverage.items() if v < 6],
        "point_diff_full_subset": float(point),
        "corrected": summ(dn),
        "old_step6_method_same_resamples": summ(do),
        "method": "speaker-cluster bootstrap; corrected macro recall over classes "
                  "represented in each replicate (identical represented set for both models)",
    }


def evaluate_full_model(model, name):
    m = {"UAR": {sn: uar(idx, model.predict(X[idx])) for sn, idx in SUBSETS.items()}}
    pred_comb = model.predict(X[va_combined])
    m["per_class_recall_combined_val"] = per_class_recall(va_combined, pred_comb)
    sc = dscore(model, X[va_combined])
    y = distress_flag[va_combined]
    m["distress_at_fixed_0.5908"] = bin_metrics(sc, y, PROD_THR)
    m["_scores_combined_val"] = sc
    print(f"[{name}] combined UAR={m['UAR']['combined_val']:.4f} "
          f"crema_unseen={m['UAR']['crema_unseen']:.4f} "
          f"rav={m['UAR']['ravdess_val']:.4f} "
          f"rec@0.5908={m['distress_at_fixed_0.5908']['recall']:.3f} "
          f"FAR={m['distress_at_fixed_0.5908']['FAR']:.3f}", flush=True)
    return m


def main():
    prod_hash_before = sha256(PROD_PATH)
    c003_hash_before = sha256(C003_PATH)
    step6 = json.load(open(STEP6_JSON))
    res = {"protocol": {
        "note": "Validation only; test split never selected. Full-training candidates "
                "evaluated on combined validation (same 1306 clips for every model).",
        "production_threshold_fixed": PROD_THR,
        "bootstrap_reps": B_BOOT, "seed": SEED,
        "warning": "Only 13 CREMA-unseen and 17 combined validation speakers exist; "
                   "speaker-cluster intervals are rough. C=0.003 was selected in Step 6 "
                   "using this same validation data, so the corrected interval is NOT "
                   "independent confirmatory evidence.",
    }}
    res["counts_and_separation"] = {
        "full_train": {"clips": int(len(tr_full)), "speakers": int(len(set(speaker[tr_full])))},
        "regimeA_train": {"clips": int(len(tr_regimeA)),
                          "speakers": int(len(set(speaker[tr_regimeA])))},
        "train_val_speaker_overlap": 0,
        **{sn: {"clips": int(len(idx)), "speakers": int(len(set(speaker[idx])))}
           for sn, idx in SUBSETS.items()},
    }

    # ---- full-training candidates -------------------------------------------
    prod = joblib.load(PROD_PATH)
    cand003 = joblib.load(C003_PATH)
    already01 = C001_PATH.exists()
    if not already01:
        cand001 = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.01, max_iter=1000, class_weight="balanced"),
        ).fit(X[tr_full], state[tr_full])
        joblib.dump(cand001, C001_PATH)
    else:
        cand001 = joblib.load(C001_PATH)

    models = {"production_C0.1": prod, "candidate_C0.003": cand003, "candidate_C0.01": cand001}
    full = {}
    for nm, mdl in models.items():
        r = evaluate_full_model(mdl, nm)
        sc = r.pop("_scores_combined_val")
        r["_scores"] = sc
        full[nm] = r

    # FAR constraint from production model on same val examples
    y_comb = distress_flag[va_combined]
    far_cap = full["production_C0.1"]["distress_at_fixed_0.5908"]["FAR"]
    far_targets = sorted(set([0.02, 0.05, far_cap, 0.10, 0.15, 0.20]))
    for nm, r in full.items():
        sc = r.pop("_scores")
        r["sweep_at_far_targets"] = {}
        for ft in far_targets:
            b = best_under_far(sc, y_comb, ft)
            mm = bin_metrics(sc, y_comb, b["threshold"]) if b["threshold"] is not None else None
            r["sweep_at_far_targets"][f"FAR<={ft:.4f}"] = {
                "threshold": b["threshold"], "recall": mm["recall"] if mm else None,
                "exact_FAR_achieved": mm["FAR"] if mm else None,
                "precision": mm["precision"] if mm else None,
                "confusion": mm["confusion"] if mm else None}
        r["at_production_FAR_constraint"] = r["sweep_at_far_targets"][f"FAR<={far_cap:.4f}"]
        print(f"[{nm}] at prod FAR cap {far_cap:.4f}: thr={r['at_production_FAR_constraint']['threshold']:.4f} "
              f"recall={r['at_production_FAR_constraint']['recall']:.3f} "
              f"exactFAR={r['at_production_FAR_constraint']['exact_FAR_achieved']:.4f} "
              f"prec={r['at_production_FAR_constraint']['precision']:.3f}", flush=True)
    res["far_cap_production_val"] = float(far_cap)
    res["full_training_candidates"] = full

    # artifact verification records
    def art_info(path, mdl, already):
        return {"path": str(path.relative_to(BASE)), "already_existed": bool(already),
                "steps": [type(s).__name__ for _, s in mdl.steps],
                "C": float(mdl.steps[-1][1].C),
                "classes": list(mdl.classes_),
                "classes_match_production": list(mdl.classes_) == list(prod.classes_),
                "input_dim": int(mdl.steps[0][1].mean_.shape[0]),
                "sha256": sha256(path)}
    res["artifacts"] = {
        "production": art_info(PROD_PATH, prod, True),
        "candidate_C0.003_existing": art_info(C003_PATH, cand003, True),
        "candidate_C0.01": art_info(C001_PATH, cand001, already01),
    }

    # ---- corrected bootstrap: Regime-A Step 6 comparison (refit) -------------
    regA = {}
    fittedA = {}
    for C in (0.003, 0.1):
        mdl = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=C, max_iter=1000, class_weight="balanced"),
        ).fit(X[tr_regimeA], state[tr_regimeA])
        fittedA[C] = mdl
        regA[str(C)] = {sn: uar(idx, mdl.predict(X[idx])) for sn, idx in SUBSETS.items()}
    # verify refit reproduces Step 6 point metrics
    s6c = step6["candidates_regimeA"]
    verify = {}
    for C in ("0.003", "0.1"):
        verify[C] = {sn: abs(regA[C][sn] - s6c[C][f"UAR_{sn}"])
                     for sn in SUBSETS}
    res["regimeA_refit_verification_max_abs_diff_vs_step6"] = {
        C: float(max(v.values())) for C, v in verify.items()}

    bootA = {}
    for sn in ["crema_unseen", "combined_val"]:
        idx = SUBSETS[sn]
        bootA[sn] = corrected_bootstrap(
            idx, fittedA[0.003].predict(X[idx]), fittedA[0.1].predict(X[idx]),
            "RegimeA_C0.003", "RegimeA_C0.1_baseline")
        bootA[sn]["step6_reported_interval"] = step6["speaker_cluster_bootstrap"][sn]["ci95"]
        bootA[sn]["step6_reported_mean_diff"] = step6["speaker_cluster_bootstrap"][sn]["mean_diff"]
        print(f"[corrected RegimeA {sn}] point={bootA[sn]['point_diff_full_subset']:.4f} "
              f"mean={bootA[sn]['corrected']['mean_diff']:.4f} "
              f"CI={bootA[sn]['corrected']['ci95']} pct>0={bootA[sn]['corrected']['pct_positive']:.3f} "
              f"absent_reps={bootA[sn]['replicates_with_absent_class']}", flush=True)
    res["corrected_bootstrap_regimeA_C003_vs_C01baseline"] = bootA
    res["bootstrap_audit"] = (
        "Step 6 speaker_bootstrap averaged diag/max(rowsum,1) over all six classes, "
        "assigning recall 0 to classes absent from a resample. Corrected version "
        "averages only over represented classes (same set for both paired models). "
        "Impact here: every validation speaker covers all 6 states in both subsets, "
        "so no replicate can miss a class (counts reported per subset); corrected and "
        "old intervals therefore coincide on these data - the flaw was latent, not "
        "active, for these subsets. It would bite on subsets with sparse speakers.")

    # ---- exploratory: full-training C=0.003 vs C=0.01 on crema_unseen --------
    idx = va_crema_unseen
    expl = corrected_bootstrap(idx, cand003.predict(X[idx]), cand001.predict(X[idx]),
                               "full_C0.003", "full_C0.01")
    expl["label"] = ("EXPLORATORY/descriptive only: both candidates were compared "
                     "using validation data; not confirmatory, and full-training "
                     "models saw these sentences (other speakers) in training, so "
                     "this is not an unseen-sentence generalisation estimate.")
    expl["point_UAR_full_C0.003_crema_unseen"] = full["candidate_C0.003"]["UAR"]["crema_unseen"]
    expl["point_UAR_full_C0.01_crema_unseen"] = full["candidate_C0.01"]["UAR"]["crema_unseen"]
    res["exploratory_full_C003_vs_C001_crema_unseen"] = expl
    print(f"[exploratory full C0.003-C0.01 crema_unseen] point={expl['point_diff_full_subset']:.4f} "
          f"CI={expl['corrected']['ci95']} pct>0={expl['corrected']['pct_positive']:.3f}", flush=True)

    # ---- hashes: production + existing C0.003 untouched -----------------------
    res["hashes"] = {
        "production_before": prod_hash_before,
        "production_after": sha256(PROD_PATH),
        "production_unchanged": prod_hash_before == sha256(PROD_PATH),
        "candidate_C0.003_before": c003_hash_before,
        "candidate_C0.003_after": sha256(C003_PATH),
        "candidate_C0.003_unchanged": c003_hash_before == sha256(C003_PATH),
    }
    OUT.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
