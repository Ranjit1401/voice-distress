"""Frozen-model evaluation against the imported human annotations (inference only).

What it does
- Reads data/human_recordings_imported/annotations.csv (single annotator) and
  keeps only rows that pass the annotation schema. Nothing is written to data/.
- Re-extracts WavLM features for ONLY the annotated recordings, using the same
  preprocessing as scripts/data_prep/extract_wavlm.py (src.audio_utils
  load_audio/trim_silence, 0.3 s trim guard, 6 s cap, full 13-layer mean-pool).
- Applies the FROZEN production heads (models/wavlm_{arousal,valence,state}
  .joblib) with the layer choices and distress threshold stored in
  results/wavlm_results.json. No fitting, refitting, calibration or tuning.
- Writes aggregate metrics only (no recording ids, speakers, styles, filenames
  or per-clip rows) to results/human_label_eval.{json,md}.

Parity check (--parity N, default 6): before evaluating, re-extracts N fixed
training-corpus clips listed in data/metadata.csv and compares them with the
stored data/feat_wavlm.npy rows, to prove the extraction matches training.

Usage:  .\\venv\\Scripts\\python.exe scripts\\evaluation\\human_label_eval.py
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

import joblib
import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix, recall_score
from transformers import AutoFeatureExtractor, WavLMModel

from src.audio_utils import SR, load_audio, trim_silence
from src.recording_store import ANNOTATION_FIELDS, ANNOTATION_STATES, PERCEIVED_DISTRESS

DATA, MODELS, RESULTS = BASE / "data", BASE / "models", BASE / "results"
IMP = DATA / "human_recordings_imported"
ANN_PATH = IMP / "annotations.csv"
MANIFEST = IMP / "manifest_public.csv"
OUT_JSON = RESULTS / "human_label_eval.json"
OUT_MD = RESULTS / "human_label_eval.md"

MODEL_NAME = "microsoft/wavlm-base-plus"  # same as extract_wavlm.py
MAX_SEC = 6                                # same as extract_wavlm.py
MIN_TRIM_SEC = 0.3                         # same as extract_wavlm.py
PROD_THR_EXPECTED = 0.5908
CLASSES = ["angry", "calm", "cooperative", "distressed", "resigned", "stressed"]
DISTRESS_CLASSES = ("distressed", "resigned")
B, SEED = 2000, 42


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------- annotations (read-only) ----------------
def _num(x, lo, hi):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and lo <= v <= hi else None


def load_annotations():
    manifest = {}
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            manifest[r["rec_id"]] = r["language"]
    with ANN_PATH.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != tuple(ANNOTATION_FIELDS):
            raise SystemExit("annotations.csv header does not match schema: stopping")
        rows = list(reader)
    counts = Counter(r["recording_id"] for r in rows)
    valid, rejected = [], Counter()
    for r in rows:
        if counts[r["recording_id"]] > 1:
            rejected["duplicate_recording_id"] += 1; continue
        if r["recording_id"] not in manifest:
            rejected["not_in_manifest"] += 1; continue
        if r["state"] not in ANNOTATION_STATES:
            rejected["invalid_state"] += 1; continue
        if r["perceived_distress"] not in PERCEIVED_DISTRESS:
            rejected["invalid_perceived_distress"] += 1; continue
        a, v = _num(r["arousal"], -1, 1), _num(r["valence"], -1, 1)
        if (a is None or v is None) and r["state"] != "uncertain":
            rejected["invalid_arousal_valence"] += 1; continue
        valid.append({"rid": r["recording_id"], "lang": manifest[r["recording_id"]],
                      "state": r["state"], "pd": r["perceived_distress"],
                      "arousal": a, "valence": v,
                      "annotator": r["annotator_pseudonym"].strip().lower()})
    return len(rows), valid, dict(rejected)


# ---------------- frozen feature extraction ----------------
class Extractor:
    """Mirror of scripts/data_prep/extract_wavlm.py lines 77-86 (full model,
    no layer truncation), CPU, eval mode, no gradients."""

    def __init__(self):
        torch.manual_seed(SEED)
        self.fe = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
        self.model = WavLMModel.from_pretrained(MODEL_NAME, use_kernels=False).eval()

    def __call__(self, path):
        y = load_audio(path)
        y_trim = trim_silence(y)
        if len(y_trim) >= int(MIN_TRIM_SEC * SR):
            y = y_trim
        y = y[: SR * MAX_SEC]
        inputs = self.fe(y, sampling_rate=SR, return_tensors="pt")
        with torch.no_grad():
            hs = self.model(inputs.input_values, output_hidden_states=True).hidden_states
        return torch.stack([h.mean(dim=1).squeeze(0) for h in hs]).numpy()  # (13, 768)


def pick(W, name):
    """Same representation rule as train_wavlm.py / src.streaming._pick."""
    if name == "avg_3_9":
        return W[:, 3:10, :].mean(axis=1)
    return W[:, int(name.split("_")[1]), :]


def parity_check(ext, n):
    if n <= 0:
        return {"skipped": True}
    meta = list(csv.DictReader(open(DATA / "metadata.csv", encoding="utf-8")))
    stored = np.load(DATA / "feat_wavlm.npy", mmap_mode="r")
    idx = [int(i) for i in np.linspace(0, len(meta) - 1, n)]  # fixed, spans both corpora
    diffs = []
    for i in idx:
        f = ext(meta[i]["path"])
        diffs.append(float(np.abs(f - stored[i]).max()))
    return {"n_clips": n, "datasets": dict(Counter(meta[i]["dataset"] for i in idx)),
            "max_abs_diff": max(diffs), "passed": max(diffs) < 1e-3}


# ---------------- metrics ----------------
def ccc(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    return float(2 * cov / (y.var() + p.var() + (y.mean() - p.mean()) ** 2))


def pearson(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.std() == 0 or p.std() == 0:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def uar(yt, yp):
    labels = sorted(set(yt))  # macro over classes the annotator actually used
    return float(recall_score(yt, yp, labels=labels, average="macro", zero_division=0))


def binary(yt, yp):
    yt, yp = np.asarray(yt, bool), np.asarray(yp, bool)
    tp, fp = int((yp & yt).sum()), int((yp & ~yt).sum())
    fn, tn = int((~yp & yt).sum()), int((~yp & ~yt).sum())
    return {"recall": tp / (tp + fn) if tp + fn else None,
            "FAR": fp / (fp + tn) if fp + tn else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "accuracy": (tp + tn) / len(yt),
            "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
            "n_positive": tp + fn, "n_negative": fp + tn}


def boot_ci(fn, n, rng):
    """Clip-level percentile bootstrap (95%). Resamples that make the metric
    undefined are skipped; the number used is reported."""
    vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        try:
            v = fn(i)
        except Exception:
            continue
        if v is not None and np.isfinite(v):
            vals.append(v)
    if len(vals) < B * 0.5:
        return {"ci95": None, "n_boot_valid": len(vals)}
    return {"ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "n_boot_valid": len(vals)}


def r4(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity", type=int, default=6)
    args = ap.parse_args()

    ann_sha_before = sha256(ANN_PATH)
    n_rows, ann, rejected = load_annotations()
    if not ann:
        raise SystemExit("no valid annotations: stopping")
    annotators = sorted({a["annotator"] for a in ann})

    cfg = json.load(open(RESULTS / "wavlm_results.json"))
    names = {k: cfg[f"best_layer_{k}"] for k in ("arousal", "valence", "state")}
    thr = float(cfg["distress_threshold"])
    if abs(thr - PROD_THR_EXPECTED) > 1e-9:
        raise SystemExit(f"distress threshold {thr} != frozen {PROD_THR_EXPECTED}: stopping")
    head_files = {k: MODELS / f"wavlm_{k}.joblib" for k in ("arousal", "valence", "state")}
    head_sha = {k: sha256(p) for k, p in head_files.items()}
    heads = {k: joblib.load(p) for k, p in head_files.items()}
    if sorted(heads["state"].classes_) != CLASSES:
        raise SystemExit("unexpected state-head classes: stopping")
    state_C = heads["state"].steps[-1][1].C

    ext = Extractor()
    parity = parity_check(ext, args.parity)
    if parity.get("passed") is False:
        raise SystemExit(f"feature parity check FAILED: {parity}")

    W = np.stack([ext(IMP / "audio" / f"{a['rid']}.wav") for a in ann])
    pa = heads["arousal"].predict(pick(W, names["arousal"]))
    pv = heads["valence"].predict(pick(W, names["valence"]))
    Xs = pick(W, names["state"])
    proba = heads["state"].predict_proba(Xs)
    classes = list(heads["state"].classes_)
    pstate = np.array(classes, dtype=object)[proba.argmax(axis=1)]
    dscore = proba[:, [classes.index(c) for c in DISTRESS_CLASSES]].sum(axis=1)
    pdist = dscore >= thr

    rng = np.random.default_rng(SEED)
    hs = np.array([a["state"] for a in ann], dtype=object)
    lang = np.array([a["lang"] for a in ann], dtype=object)
    res = {"n_annotation_rows": n_rows, "n_valid_annotations": len(ann),
           "rejected_rows": rejected, "annotators": len(annotators)}

    # ---- arousal / valence (all clips with numeric labels; evasive retained) ----
    dims = {}
    for key, pred in (("arousal", pa), ("valence", pv)):
        m = np.array([a[key] is not None for a in ann])
        y = np.array([a[key] for a in ann if a[key] is not None], float)
        p = pred[m]
        dims[key] = {"n": int(m.sum()), "CCC": r4(ccc(y, p)),
                     "CCC_ci": boot_ci(lambda i: ccc(y[i], p[i]), len(y), rng),
                     "pearson_r": r4(pearson(y, p)),
                     "pearson_ci": boot_ci(lambda i: pearson(y[i], p[i]), len(y), rng),
                     "MAE": r4(np.abs(y - p).mean()),
                     "human_mean_sd": [r4(y.mean()), r4(y.std())],
                     "model_mean_sd": [r4(p.mean()), r4(p.std())]}
    res["dimensional"] = dims

    # ---- six-state (evasive / uncertain excluded here only) ----
    m6 = np.isin(hs, CLASSES)
    yt, yp = hs[m6], pstate[m6]
    used = sorted(set(yt))
    cm = confusion_matrix(yt, yp, labels=CLASSES)
    res["six_state"] = {
        "n": int(m6.sum()),
        "excluded": dict(Counter(hs[~m6])),
        "UAR": r4(uar(yt, yp)),
        "UAR_ci": boot_ci(lambda i: uar(yt[i], yp[i]), len(yt), rng),
        "UAR_classes": used,
        "accuracy": r4((yt == yp).mean()),
        "cohen_kappa": r4(cohen_kappa_score(yt, yp, labels=CLASSES)),
        "chance_UAR": r4(1 / len(used)),
        "per_class": {c: {"support": int((yt == c).sum()),
                          "recall": r4((yp[yt == c] == c).mean()) if (yt == c).any() else None,
                          "predicted": int((yp == c).sum())} for c in CLASSES},
        "confusion_matrix": {"labels_rows_human_cols_model": CLASSES, "matrix": cm.tolist()},
        "model_predictions_on_excluded": dict(Counter(pstate[~m6])),
    }

    # ---- distress (all clips; evasive retained) ----
    dist = {"threshold": thr, "score_definition": "P(distressed)+P(resigned)"}
    mpd = np.array([a["pd"] in ("yes", "no") for a in ann])
    yd = np.array([a["pd"] == "yes" for a in ann])[mpd]
    pdd = pdist[mpd]
    dist["vs_perceived_distress"] = {
        **binary(yd, pdd), "n": int(mpd.sum()),
        "excluded_uncertain": int((~mpd).sum()),
        "recall_ci": boot_ci(lambda i: binary(yd[i], pdd[i])["recall"], len(yd), rng),
        "FAR_ci": boot_ci(lambda i: binary(yd[i], pdd[i])["FAR"], len(yd), rng)}
    ys = np.isin(hs, DISTRESS_CLASSES)
    dist["vs_human_state_distressed_or_resigned"] = {
        **binary(ys, pdist), "n": len(ys),
        "recall_ci": boot_ci(lambda i: binary(ys[i], pdist[i])["recall"], len(ys), rng),
        "FAR_ci": boot_ci(lambda i: binary(ys[i], pdist[i])["FAR"], len(ys), rng)}
    dist["score_mean_by_perceived"] = {
        "yes": r4(dscore[mpd][yd].mean()) if yd.any() else None,
        "no": r4(dscore[mpd][~yd].mean()) if (~yd).any() else None}
    dist["label_consistency_perceived_yes_but_state_not_distress_class"] = int(
        (np.array([a["pd"] == "yes" for a in ann]) & ~ys).sum())
    res["distress"] = dist

    # ---- language slices (descriptive) ----
    sl = {}
    for L in sorted(set(lang)):
        m = lang == L
        mm = m & m6
        sl[L] = {"n": int(m.sum()), "n_six_state": int(mm.sum()),
                 "UAR": r4(uar(hs[mm], pstate[mm])) if mm.any() else None,
                 "CCC_arousal": r4(ccc([ann[i]["arousal"] for i in np.where(m)[0]], pa[m])) if m.sum() > 2 else None}
    res["by_language"] = sl

    res["human_label_distribution"] = {
        "state": dict(Counter(hs)), "perceived_distress": dict(Counter(a["pd"] for a in ann)),
        "language": dict(Counter(lang))}
    res["model_state_distribution"] = dict(Counter(pstate))

    ann_sha_after = sha256(ANN_PATH)
    res["provenance"] = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inference_only": True, "no_training_refit_calibration_tuning": True,
        "wavlm": MODEL_NAME, "preprocessing": "src.audio_utils.load_audio + trim_silence(top_db=30), keep trim if >=0.3 s, cap 6 s, 13-layer mean-pool (= extract_wavlm.py)",
        "layers": names, "state_head_C": state_C, "distress_threshold": thr,
        "head_sha256": head_sha, "feature_parity_vs_feat_wavlm_npy": parity,
        "annotations_sha256_before": ann_sha_before, "annotations_sha256_after": ann_sha_after,
        "annotations_unchanged": ann_sha_before == ann_sha_after,
        "bootstrap": f"clip-level percentile, B={B}, seed={SEED}",
        "reference_step7_test": {"UAR": 0.7394, "CCC_arousal": 0.6873, "CCC_valence": 0.6631,
                                 "distress_recall": 0.768, "distress_FAR": 0.094},
    }
    if not res["provenance"]["annotations_unchanged"]:
        raise SystemExit("annotations.csv changed during run: stopping without writing results")

    blob = json.dumps(res, indent=2)
    for a in ann:  # privacy guard: no recording ids in outputs
        assert a["rid"] not in blob
    OUT_JSON.write_text(blob, encoding="utf-8")
    OUT_MD.write_text(render_md(res), encoding="utf-8")
    print(render_md(res))
    print(f"Saved: {OUT_JSON.relative_to(BASE)}, {OUT_MD.relative_to(BASE)}")


def _ci(d):
    c = d.get("ci95")
    return f"[{c[0]:.3f}, {c[1]:.3f}]" if c else "n/a"


def _f(x):
    return "n/a" if x is None else f"{x:.3f}"


def render_md(r):
    d, s, ds, p = r["dimensional"], r["six_state"], r["distress"], r["provenance"]
    vp, vs = ds["vs_perceived_distress"], ds["vs_human_state_distressed_or_resigned"]
    L = []
    L.append("# Frozen-model evaluation on human-annotated own recordings\n")
    L.append(f"Run (UTC): {p['run_utc']}. Inference only: frozen production heads, no training, refitting, recalibration or tuning.\n")
    L.append("## Data\n")
    L.append(f"- Annotation rows: **{r['n_annotation_rows']}**; valid, unique, in manifest: **{r['n_valid_annotations']}**; rejected: {r['rejected_rows'] or 'none'}.")
    L.append("- An earlier expected count of 51 was incorrect; the verified count is 50. No annotation was recovered, added or edited.")
    L.append(f"- Annotators: **{r['annotators']}** (one). Inter-annotator agreement **cannot be calculated**.")
    L.append(f"- Languages: {r['human_label_distribution']['language']}. The remaining imported recordings are unlabelled and are **not** used.")
    L.append(f"- Human state labels: {r['human_label_distribution']['state']}; perceived distress: {r['human_label_distribution']['perceived_distress']}.\n")
    L.append("## Frozen model\n")
    L.append(f"- WavLM `{p['wavlm']}`; layers {p['layers']}; state head C={p['state_head_C']}; distress threshold {p['distress_threshold']} (validation-calibrated, unchanged).")
    pc = p["feature_parity_vs_feat_wavlm_npy"]
    if not pc.get("skipped"):
        L.append(f"- Feature parity vs stored training features: {pc['n_clips']} clips {pc['datasets']}, max |diff| = {pc['max_abs_diff']:.2e} -> {'PASS' if pc['passed'] else 'FAIL'}.")
    L.append(f"- Annotations SHA-256 unchanged: {p['annotations_unchanged']}.\n")
    L.append("## Results (95% CI: clip-level bootstrap)\n")
    L.append("| metric | n | value | 95% CI | Step 7 test (acted, reference) |")
    L.append("|---|---:|---:|---|---:|")
    L.append(f"| CCC arousal | {d['arousal']['n']} | {_f(d['arousal']['CCC'])} | {_ci(d['arousal']['CCC_ci'])} | 0.687 |")
    L.append(f"| Pearson r arousal | {d['arousal']['n']} | {_f(d['arousal']['pearson_r'])} | {_ci(d['arousal']['pearson_ci'])} | - |")
    L.append(f"| CCC valence | {d['valence']['n']} | {_f(d['valence']['CCC'])} | {_ci(d['valence']['CCC_ci'])} | 0.663 |")
    L.append(f"| Pearson r valence | {d['valence']['n']} | {_f(d['valence']['pearson_r'])} | {_ci(d['valence']['pearson_ci'])} | - |")
    L.append(f"| Six-state UAR | {s['n']} | {_f(s['UAR'])} | {_ci(s['UAR_ci'])} | 0.739 |")
    L.append(f"| Six-state accuracy / Cohen's kappa | {s['n']} | {_f(s['accuracy'])} / {_f(s['cohen_kappa'])} | - | - |")
    L.append(f"| Distress recall vs perceived distress | {vp['n_positive']} pos | {_f(vp['recall'])} | {_ci(vp['recall_ci'])} | 0.768 |")
    L.append(f"| Distress FAR vs perceived distress | {vp['n_negative']} neg | {_f(vp['FAR'])} | {_ci(vp['FAR_ci'])} | 0.094 |")
    L.append(f"| Distress recall vs human state distressed/resigned | {vs['n_positive']} pos | {_f(vs['recall'])} | {_ci(vs['recall_ci'])} | 0.768 |")
    L.append(f"| Distress FAR vs human state distressed/resigned | {vs['n_negative']} neg | {_f(vs['FAR'])} | {_ci(vs['FAR_ci'])} | 0.094 |")
    L.append("")
    L.append(f"Six-state metrics exclude {s['excluded']} (no matching model class); those clips are kept for arousal/valence and distress. Chance UAR over the {len(s['UAR_classes'])} classes used: {_f(s['chance_UAR'])}.\n")
    L.append("### Per-class recall (six-state)\n")
    L.append("| human class | support | recall | model predicted this class |")
    L.append("|---|---:|---:|---:|")
    for c, v in s["per_class"].items():
        L.append(f"| {c} | {v['support']} | {_f(v['recall'])} | {v['predicted']} |")
    L.append("\n### Confusion matrix (rows = human, columns = model)\n")
    L.append("| | " + " | ".join(CLASSES) + " |")
    L.append("|---|" + "---:|" * len(CLASSES))
    for c, row in zip(CLASSES, s["confusion_matrix"]["matrix"]):
        L.append(f"| {c} | " + " | ".join(str(x) for x in row) + " |")
    L.append("\n### Distress confusion counts\n")
    L.append(f"- vs perceived distress: {vp['confusion']}; mean distress score yes={_f(ds['score_mean_by_perceived']['yes'])}, no={_f(ds['score_mean_by_perceived']['no'])}.")
    L.append(f"- vs human state: {vs['confusion']}.")
    L.append(f"- Clips the annotator marked perceived-distress=yes while choosing a non-distress state: {ds['label_consistency_perceived_yes_but_state_not_distress_class']} (the two references differ a lot; both are reported).\n")
    L.append("### By language (descriptive only)\n")
    L.append("| language | n | n six-state | UAR | CCC arousal |")
    L.append("|---|---:|---:|---:|---:|")
    for k, v in r["by_language"].items():
        L.append(f"| {k} | {v['n']} | {v['n_six_state']} | {_f(v['UAR'])} | {_f(v['CCC_arousal'])} |")
    L.append("\n## Limitations\n")
    for t in [
        "One annotator: labels are one person's perception; no inter-annotator agreement, no adjudication, unknown label reliability.",
        f"Small sample (n={r['n_valid_annotations']}): wide confidence intervals; per-class supports of 5-14 clips; per-language slices are indicative only.",
        "Class imbalance in human labels (cooperative most frequent; distressed/resigned few); UAR is macro over classes the annotator used.",
        "Clip-level bootstrap ignores clustering by speaker (several clips per speaker), so CIs are likely too narrow.",
        "The 50 clips are the first ones the random queue served, not a designed stratified sample; the other imported clips are unlabelled.",
        "Acted/read speech by family members; source audio was lossy MP3 converted to WAV, while the model was trained on WAV (RAVDESS/CREMA-D).",
        "Human labels are perceived states, not the intended recording condition; arousal/valence scales differ from the training proxy labels.",
        "'evasive' has no model class; those clips are excluded from six-state metrics only.",
        "Not comparable one-to-one with Step 7 (different labels, speakers, languages, recording conditions). Not a production-readiness claim.",
    ]:
        L.append(f"- {t}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
