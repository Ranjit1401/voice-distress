"""Step 5: content-invariance experiments on frozen WavLM features.

Protocol (predeclared before any run):
- Features: data/feat_wavlm.npy (frozen microsoft/wavlm-base-plus, 13 layers x 768).
  This script never retrains WavLM and never touches production models/pipeline.
- Main protocol is CREMA-D only (RAVDESS has just 2 sentences), exactly like the
  original content_invariance.py, using the ORIGINAL sentence partition:
  unseen = every 3rd sorted CREMA text_id (4 sentences), seen = other 8.
- Speaker splits are the existing build_metadata.py splits (disjoint speakers):
  train block (63 CREMA speakers) for ALL fitting (scaler, eraser, heads, probes),
  val block (13 speakers) for model selection ONLY,
  test block (15 speakers) touched ONLY in the final phase, for the selected
  approach vs the raw/erased baselines.
- Candidate selection rule (validation only): among candidates with
  val_seen UAR >= raw_avg_3_9 val_seen UAR - 0.03 and val sentence-probe acc
  <= raw probe acc + 0.02, pick the highest val UNSEEN-sentence UAR.
  Adoption recommendation additionally requires val_unseen improvement > +0.01
  over raw and a paired-bootstrap 95% CI (val_unseen clips) excluding 0.
- Distress recall/FAR use the FIXED production threshold 0.5908 (no tuning here).
- State head: LogisticRegression(C, balanced) on StandardScaler features fit on
  train_seen (production style C=0.1 unless the candidate varies it).
  CCC heads: Ridge(alpha=100). Sentence probe: LogisticRegression(C=0.1).
  Speaker probe (closed-set): RidgeClassifier trained on train_seen speakers,
  tested on train_unseen clips (same speakers, unseen sentences).

Phases (each merges into results/step5_content_results.json):
  diag        audit checks, confound probes (emotion-stratified sentence probe,
              dataset probe, speaker probe per layer, sentence durations)
  layers      raw layer / layer-average sweep, evaluated on val
  candidates1 centroid erasure (original replication) + INLP-style erasure
  candidates2 feature selection, PCA, state-head C sweep
  adversarial tiny adversarial projection head (encoder frozen), GRL lambdas
  final       validation-based selection, then ONE test evaluation of
              selected vs raw_avg_3_9 vs erased, bootstrap CI, sentence-partition
              rotation robustness on val

Run: venv\\Scripts\\python.exe step5_content_experiment.py --phase diag
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import json
import time
from collections import Counter, defaultdict

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.metrics import recall_score
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parents[2]
DATA, RESULTS = BASE / "data", BASE / "results"
OUT = RESULTS / "step5_content_results.json"
DISTRESS_THR = 0.5908  # production threshold from results/wavlm_results.json (fixed)
SEED = 42

# ---------------------------------------------------------------- meta / data
rows = list(csv.DictReader(open(DATA / "metadata.csv", encoding="utf-8")))
N = len(rows)
dataset = np.array([r["dataset"] for r in rows])
speaker = np.array([r["speaker"] for r in rows])
text_id = np.array([r["text_id"] for r in rows])
emotion = np.array([r["emotion"] for r in rows])
state = np.array([r["state"] for r in rows])
split = np.array([r["split"] for r in rows])
arousal = np.array([float(r["arousal"]) for r in rows])
valence = np.array([float(r["valence"]) for r in rows])
distress_flag = np.array([int(r["distress_flag"]) for r in rows])
paths = [r["path"] for r in rows]

W = np.load(DATA / "feat_wavlm.npy")  # (8882, 13, 768) float32, frozen extractor output
assert W.shape[0] == N

CREMA_SENTS = sorted(set(text_id[dataset == "cremad"]))


def unseen_of(seen):
    return [s for s in CREMA_SENTS if s not in set(seen)]


def original_seen():
    unseen = [s for i, s in enumerate(CREMA_SENTS) if i % 3 == 0]
    return [s for s in CREMA_SENTS if s not in unseen]


def rotation_seen(k):
    """Sentence partition rotated by k: unseen = i % 3 == k."""
    unseen = [s for i, s in enumerate(CREMA_SENTS) if i % 3 == k]
    return [s for s in CREMA_SENTS if s not in unseen]


def masks_for(seen):
    seen_set, unseen_set = set(seen), set(unseen_of(seen))
    m = {}
    for tag, sp in [("tr", "train"), ("va", "val"), ("te", "test")]:
        base = (dataset == "cremad") & (split == sp)
        m[f"{tag}_seen"] = np.where(base & np.isin(text_id, list(seen_set)))[0]
        m[f"{tag}_unseen"] = np.where(base & np.isin(text_id, list(unseen_set)))[0]
    return m


# ------------------------------------------------------------------- features
def layer_matrix(name):
    if name.startswith("layer_"):
        return W[:, int(name.split("_")[1]), :]
    if name == "avg_3_9":
        return W[:, 3:10, :].mean(axis=1)
    if name == "avg_0_2":
        return W[:, 0:3, :].mean(axis=1)
    if name == "avg_3_6":
        return W[:, 3:7, :].mean(axis=1)
    if name == "avg_7_9":
        return W[:, 7:10, :].mean(axis=1)
    if name == "avg_10_12":
        return W[:, 10:13, :].mean(axis=1)
    raise ValueError(name)


def _scaled(name, tr_idx):
    X = layer_matrix(name).astype(np.float64)
    sc = StandardScaler().fit(X[tr_idx])
    return sc.transform(X)


def _take(Z, masks):
    return {k: Z[idx] for k, idx in masks.items()}


def _residualize_by(Z, labels):
    R = Z.copy()
    for lab in np.unique(labels):
        m = labels == lab
        R[m] -= Z[m].mean(axis=0)
    return R


def _centroid_dirs(Ztr, emo_tr, sent_tr, k):
    """Original eraser directions: SVD of emotion-residualized sentence centroids."""
    resid = _residualize_by(Ztr, emo_tr)
    cents = []
    for s in sorted(np.unique(sent_tr)):
        cents.append(resid[sent_tr == s].mean(axis=0))
    mu = np.vstack(cents)
    mu = mu - mu.mean(axis=0)
    _, _, Vt = np.linalg.svd(mu, full_matrices=False)
    return Vt[:k]


# ------------------------------------------------------------------ builders
def build_raw(layer, seen):
    masks = masks_for(seen)
    Z = _scaled(layer, masks["tr_seen"])
    return _take(Z, masks), masks


def build_centroid_erasure(layer, seen, k=7):
    masks = masks_for(seen)
    Z = _scaled(layer, masks["tr_seen"])
    V = _centroid_dirs(Z[masks["tr_seen"]], emotion[masks["tr_seen"]],
                       text_id[masks["tr_seen"]], k)
    return _take(Z - (Z @ V.T) @ V, masks), masks


def build_inlp(layer, seen, iters, dirs_per_iter=7):
    masks = masks_for(seen)
    Z = _scaled(layer, masks["tr_seen"])
    tr = masks["tr_seen"]
    for _ in range(iters):
        resid = _residualize_by(Z[tr], emotion[tr])
        probe = LogisticRegression(C=0.1, max_iter=1000,
                                   class_weight="balanced").fit(resid, text_id[tr])
        _, _, Vt = np.linalg.svd(probe.coef_, full_matrices=False)
        V = Vt[:dirs_per_iter]
        Z = Z - (Z @ V.T) @ V
    return _take(Z, masks), masks


def _oneway_F(X, labels):
    grand = X.mean(axis=0)
    ssb = np.zeros(X.shape[1])
    ssw = np.zeros(X.shape[1])
    for lab in np.unique(labels):
        m = labels == lab
        mu = X[m].mean(axis=0)
        ssb += m.sum() * (mu - grand) ** 2
        ssw += ((X[m] - mu) ** 2).sum(axis=0)
    dfb = len(np.unique(labels)) - 1
    dfw = len(X) - len(np.unique(labels))
    return (ssb / dfb) / np.maximum(ssw / dfw, 1e-12)


def build_feature_selection(layer, seen, topk):
    masks = masks_for(seen)
    Z = _scaled(layer, masks["tr_seen"])
    tr = masks["tr_seen"]
    f_state = _oneway_F(Z[tr], state[tr])
    resid = _residualize_by(Z[tr], emotion[tr])
    f_sent = _oneway_F(resid, text_id[tr])
    score = f_state / (1.0 + f_sent)
    keep = np.argsort(score)[::-1][:topk]
    keep.sort()
    return _take(Z[:, keep], masks), masks


def build_pca(layer, seen, ncomp):
    masks = masks_for(seen)
    Z = _scaled(layer, masks["tr_seen"])
    tr = masks["tr_seen"]
    pca = PCA(n_components=ncomp, svd_solver="randomized", random_state=SEED).fit(Z[tr])
    return _take(pca.transform(Z), masks), masks


def build_adversarial(layer, seen, lam, epochs=30, dim=128):
    import torch
    import torch.nn as nn

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    masks = masks_for(seen)
    Z = _scaled(layer, masks["tr_seen"]).astype(np.float32)
    tr = masks["tr_seen"]
    state_classes = sorted(np.unique(state[tr]))
    sent_classes = sorted(np.unique(text_id[tr]))
    s_map = {c: i for i, c in enumerate(state_classes)}
    t_map = {c: i for i, c in enumerate(sent_classes)}
    Xtr = torch.from_numpy(Z[tr])
    ytr = torch.tensor([s_map[s] for s in state[tr]], dtype=torch.long)
    ttr = torch.tensor([t_map[s] for s in text_id[tr]], dtype=torch.long)

    class GRL(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lmbda):
            ctx.lmbda = lmbda
            return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            return -ctx.lmbda * g, None

    proj = nn.Sequential(nn.Linear(Z.shape[1], dim), nn.GELU())
    head_s = nn.Linear(dim, len(state_classes))
    head_t = nn.Linear(dim, len(sent_classes))
    opt = torch.optim.Adam(list(proj.parameters()) + list(head_s.parameters())
                           + list(head_t.parameters()), lr=3e-3, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    n = len(Xtr)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            xb, yb, tb = Xtr[b], ytr[b], ttr[b]
            h = proj(xb)
            loss = ce(head_s(h), yb) + ce(head_t(GRL.apply(h, lam)), tb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        H = proj(torch.from_numpy(Z)).numpy().astype(np.float64)
    return _take(H, masks), masks


LAYERS = [f"layer_{i:02d}" for i in range(13)] + \
         ["avg_3_9", "avg_0_2", "avg_3_6", "avg_7_9", "avg_10_12"]


def make_candidate(name, seen):
    """Returns (repr_dict, masks, state_C). Fit data = CREMA train speakers only."""
    if name.startswith("raw_"):
        layer = name[4:]
        reprd, masks = build_raw(layer, seen)
        return reprd, masks, 0.1
    if name.startswith("regC_"):
        reprd, masks = build_raw("avg_3_9", seen)
        return reprd, masks, float(name[5:])
    if name == "erased_centroid7_avg_3_9":
        r, m = build_centroid_erasure("avg_3_9", seen, 7)
        return r, m, 0.1
    if name == "erased_centroid7_layer_07":
        r, m = build_centroid_erasure("layer_07", seen, 7)
        return r, m, 0.1
    if name.startswith("inlp"):
        it = int(name[4:].split("_")[0])
        r, m = build_inlp("avg_3_9", seen, it)
        return r, m, 0.1
    if name.startswith("fs"):
        k = int(name[2:].split("_")[0])
        r, m = build_feature_selection("avg_3_9", seen, k)
        return r, m, 0.1
    if name.startswith("pca"):
        k = int(name[3:].split("_")[0])
        r, m = build_pca("avg_3_9", seen, k)
        return r, m, 0.1
    if name.startswith("adv_"):
        lam = float(name[4:])
        r, m = build_adversarial("avg_3_9", seen, lam)
        return r, m, 0.1
    raise ValueError(name)


# ------------------------------------------------------------------ metrics
def ccc(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    return float(2 * cov / (y.var() + p.var() + (y.mean() - p.mean()) ** 2))


def uar(idx, pred):
    return float(recall_score(state[idx], pred, average="macro", zero_division=0))


def evaluate(reprd, masks, state_C=0.1, eval_test=False, speaker_probe=True):
    tr = masks["tr_seen"]
    out = {}
    clf = LogisticRegression(C=state_C, max_iter=1000,
                             class_weight="balanced").fit(reprd["tr_seen"], state[tr])
    out["val_UAR_seen"] = uar(masks["va_seen"], clf.predict(reprd["va_seen"]))
    out["val_UAR_unseen"] = uar(masks["va_unseen"], clf.predict(reprd["va_unseen"]))
    if eval_test:
        out["test_UAR_seen"] = uar(masks["te_seen"], clf.predict(reprd["te_seen"]))
        out["test_UAR_unseen"] = uar(masks["te_unseen"], clf.predict(reprd["te_unseen"]))
    probe = LogisticRegression(C=0.1, max_iter=1000,
                               class_weight="balanced").fit(reprd["tr_seen"], text_id[tr])
    out["val_sentence_probe_acc_seen"] = float(
        (probe.predict(reprd["va_seen"]) == text_id[masks["va_seen"]]).mean())
    if eval_test:
        out["test_sentence_probe_acc_seen"] = float(
            (probe.predict(reprd["te_seen"]) == text_id[masks["te_seen"]]).mean())
    for tgt, arr in [("arousal", arousal), ("valence", valence)]:
        reg = Ridge(alpha=100.0).fit(reprd["tr_seen"], arr[tr])
        out[f"CCC_{tgt}_val_seen"] = ccc(arr[masks["va_seen"]],
                                        np.clip(reg.predict(reprd["va_seen"]), -1, 1))
        out[f"CCC_{tgt}_val_unseen"] = ccc(arr[masks["va_unseen"]],
                                          np.clip(reg.predict(reprd["va_unseen"]), -1, 1))
        if eval_test:
            out[f"CCC_{tgt}_test_seen"] = ccc(arr[masks["te_seen"]],
                                             np.clip(reg.predict(reprd["te_seen"]), -1, 1))
            out[f"CCC_{tgt}_test_unseen"] = ccc(arr[masks["te_unseen"]],
                                               np.clip(reg.predict(reprd["te_unseen"]), -1, 1))
    classes = list(clf.classes_)
    didx = [classes.index(c) for c in ["distressed", "resigned"]]
    for tag, keys in [("val", ["va_seen", "va_unseen"])] + \
                     ([("test", ["te_seen", "te_unseen"])] if eval_test else []):
        idx = np.concatenate([masks[k] for k in keys])
        X = np.vstack([reprd[k] for k in keys])
        sc = clf.predict_proba(X)[:, didx].sum(axis=1)
        pred = sc >= DISTRESS_THR
        y = distress_flag[idx] == 1
        out[f"distress_recall_{tag}"] = float(pred[y].mean()) if y.any() else None
        out[f"distress_FAR_{tag}"] = float(pred[~y].mean()) if (~y).any() else None
    if speaker_probe:
        sp = RidgeClassifier(alpha=100.0).fit(reprd["tr_seen"], speaker[tr])
        out["speaker_probe_acc_cross_sentence"] = float(
            (sp.predict(reprd["tr_unseen"]) == speaker[masks["tr_unseen"]]).mean())
        out["speaker_probe_chance_majority"] = float(
            Counter(speaker[masks["tr_unseen"]]).most_common(1)[0][1]
            / len(masks["tr_unseen"]))
    out["state_C"] = state_C
    out["repr_dim"] = int(reprd["tr_seen"].shape[1])
    return out


# ---------------------------------------------------------------------- io
def load_out():
    if OUT.exists():
        return json.load(open(OUT))
    return {}


def save_out(d):
    OUT.write_text(json.dumps(d, indent=2, default=float), encoding="utf-8")


def run_candidates(names, section, seen=None):
    seen = seen or original_seen()
    d = load_out()
    d.setdefault(section, {})
    for name in names:
        if name in d[section]:  # resume-safe: incremental saves per candidate
            print(f"[{name}] already done, skipping", flush=True)
            continue
        t0 = time.time()
        reprd, masks, c = make_candidate(name, seen)
        d[section][name] = evaluate(reprd, masks, state_C=c)
        save_out(d)
        m = d[section][name]
        print(f"[{name}] seenUAR={m['val_UAR_seen']:.4f} unseenUAR={m['val_UAR_unseen']:.4f} "
              f"CCC-Au={m['CCC_arousal_val_unseen']:.4f} CCC-Vu={m['CCC_valence_val_unseen']:.4f} "
              f"probe={m['val_sentence_probe_acc_seen']:.4f} "
              f"spk={m['speaker_probe_acc_cross_sentence']:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    return d


# ---------------------------------------------------------------------- diag
def phase_diag():
    seen = original_seen()
    masks = masks_for(seen)
    d = load_out()
    diag = {}
    # -- split integrity
    spk_splits = defaultdict(set)
    for s, sp in zip(speaker, split):
        spk_splits[s].add(sp)
    diag["speakers_with_multiple_splits"] = int(
        sum(1 for v in spk_splits.values() if len(v) > 1))
    diag["counts"] = {k: int(len(v)) for k, v in masks.items()}
    diag["speakers_per_block"] = {
        b: int(len(set(speaker[masks[f"{b}_seen"]]) | set(speaker[masks[f"{b}_unseen"]])))
        for b in ["tr", "va", "te"]}
    diag["seen_unseen_speaker_sets_equal"] = {
        b: bool(set(speaker[masks[f"{b}_seen"]]) == set(speaker[masks[f"{b}_unseen"]]))
        for b in ["tr", "va", "te"]}
    cells = Counter(zip(text_id[dataset == "cremad"], emotion[dataset == "cremad"]))
    diag["crema_sentence_x_emotion_cell_min_max"] = [int(min(cells.values())),
                                                     int(max(cells.values()))]
    diag["ravdess_sentences"] = sorted(set(text_id[dataset == "ravdess"]))
    diag["original_unseen_sentences"] = unseen_of(seen)
    diag["original_seen_sentences"] = seen
    # -- verify task-reported values against saved results
    orig = json.load(open(RESULTS / "content_invariance.json"))
    diag["verified_original_results"] = orig
    diag["task_reported_match"] = {
        "raw_probe_0.9988": abs(orig["raw_wavlm"]["sentence_probe_acc"] - 0.9988) < 5e-4,
        "erased_probe_0.2257": abs(orig["erased_wavlm"]["sentence_probe_acc"] - 0.2257) < 5e-4,
        "raw_unseen_UAR_0.5583": abs(orig["raw_wavlm"]["UAR_unseen_sentences"] - 0.5583) < 5e-4,
        "erased_unseen_UAR_0.5611": abs(orig["erased_wavlm"]["UAR_unseen_sentences"] - 0.5611) < 5e-4,
    }
    # -- emotion-stratified sentence probe (avg_3_9): is the probe just emotion?
    reprd, _ = build_raw("avg_3_9", seen)
    tr = masks["tr_seen"]
    probe = LogisticRegression(C=0.1, max_iter=1000,
                               class_weight="balanced").fit(reprd["tr_seen"], text_id[tr])
    pred = probe.predict(reprd["va_seen"])
    diag["sentence_probe_acc_by_emotion_val_seen"] = {
        e: float((pred[emotion[masks["va_seen"]] == e]
                  == text_id[masks["va_seen"]][emotion[masks["va_seen"]] == e]).mean())
        for e in sorted(np.unique(emotion[masks["va_seen"]]))}
    diag["sentence_probe_acc_val_seen_avg39"] = float(
        (pred == text_id[masks["va_seen"]]).mean())
    # -- dataset probe (ravdess vs cremad), train speakers -> val speakers
    tr_all = np.where(split == "train")[0]
    va_all = np.where(split == "val")[0]
    dprobe = {}
    for layer in ["avg_3_9", "layer_07", "layer_03"]:
        X = layer_matrix(layer).astype(np.float64)
        sc = StandardScaler().fit(X[tr_all])
        clf = LogisticRegression(C=0.1, max_iter=1000,
                                 class_weight="balanced").fit(sc.transform(X[tr_all]),
                                                              dataset[tr_all])
        dprobe[layer] = float((clf.predict(sc.transform(X[va_all]))
                               == dataset[va_all]).mean())
    diag["dataset_probe_acc_val"] = dprobe
    # -- speaker probe (closed-set, cross-sentence) per layer, raw
    diag["speaker_probe_by_layer"] = {}
    for layer in ["layer_00", "layer_03", "layer_07", "layer_09", "layer_12", "avg_3_9"]:
        r, _ = build_raw(layer, seen)
        sp = RidgeClassifier(alpha=100.0).fit(r["tr_seen"], speaker[tr])
        diag["speaker_probe_by_layer"][layer] = float(
            (sp.predict(r["tr_unseen"]) == speaker[masks["tr_unseen"]]).mean())
    diag["speaker_probe_chance_majority"] = float(
        Counter(speaker[masks["tr_unseen"]]).most_common(1)[0][1] / len(masks["tr_unseen"]))
    # -- sentence duration confound (CREMA-D)
    import soundfile as sf
    dur = defaultdict(list)
    for i in np.where(dataset == "cremad")[0]:
        try:
            info = sf.info(paths[i])
            dur[text_id[i]].append(info.frames / info.samplerate)
        except Exception:
            pass
    diag["sentence_duration_sec_mean_sd"] = {
        k: [float(np.mean(v)), float(np.std(v)), int(len(v))]
        for k, v in sorted(dur.items())}
    # duration-only sentence probe: how much of the probe is just clip length?
    dur_arr = np.full(N, np.nan)
    for i in np.where(dataset == "cremad")[0]:
        try:
            info = sf.info(paths[i])
            dur_arr[i] = info.frames / info.samplerate
        except Exception:
            pass
    Xd_tr = dur_arr[masks["tr_seen"]].reshape(-1, 1)
    scd = StandardScaler().fit(Xd_tr)
    dclf = LogisticRegression(C=0.1, max_iter=1000,
                              class_weight="balanced").fit(scd.transform(Xd_tr),
                                                           text_id[masks["tr_seen"]])
    diag["duration_only_sentence_probe_acc_val_seen"] = float(
        (dclf.predict(scd.transform(dur_arr[masks["va_seen"]].reshape(-1, 1)))
         == text_id[masks["va_seen"]]).mean())
    d["diagnostics"] = diag
    save_out(d)
    print(json.dumps(diag, indent=2, default=float)[:4000])
    print("diag saved")


# ---------------------------------------------------------------------- final
def phase_final():
    seen = original_seen()
    d = load_out()
    cands = d.get("candidates_val", {})
    assert "raw_avg_3_9" in cands, "run layers phase first"
    raw = cands["raw_avg_3_9"]
    eligible = {n: m for n, m in cands.items()
                if m["val_UAR_seen"] >= raw["val_UAR_seen"] - 0.03
                and m["val_sentence_probe_acc_seen"]
                <= raw["val_sentence_probe_acc_seen"] + 0.02}
    selected = max(eligible, key=lambda n: eligible[n]["val_UAR_unseen"])
    d["selection"] = {
        "rule": "max val_unseen UAR among eligible (val_seen >= raw-0.03, probe <= raw+0.02)",
        "raw_val_UAR_seen": raw["val_UAR_seen"],
        "raw_val_UAR_unseen": raw["val_UAR_unseen"],
        "eligible": sorted(eligible),
        "selected": selected,
        "selected_val": cands[selected],
    }
    save_out(d)
    print("SELECTED (by val):", selected, flush=True)

    # ---- single test evaluation: selected vs raw vs erased (original method)
    test_res = {}
    preds_val_unseen = {}
    for name in dict.fromkeys([selected, "raw_avg_3_9", "erased_centroid7_avg_3_9"]):
        reprd, masks, c = make_candidate(name, seen)
        test_res[name] = evaluate(reprd, masks, state_C=c, eval_test=True)
        clf = LogisticRegression(C=c, max_iter=1000,
                                 class_weight="balanced").fit(reprd["tr_seen"],
                                                              state[masks["tr_seen"]])
        preds_val_unseen[name] = clf.predict(reprd["va_unseen"])
        save_out(d)
        print(f"TEST [{name}] seen={test_res[name]['test_UAR_seen']:.4f} "
              f"unseen={test_res[name]['test_UAR_unseen']:.4f} "
              f"probe={test_res[name]['test_sentence_probe_acc_seen']:.4f}", flush=True)
    d["test_evaluation"] = test_res

    # ---- paired bootstrap on val_unseen: selected vs raw
    if selected != "raw_avg_3_9":
        masks = masks_for(seen)
        idx = masks["va_unseen"]
        y = state[idx]
        rng = np.random.default_rng(SEED)
        diffs = []
        p_sel, p_raw = preds_val_unseen[selected], preds_val_unseen["raw_avg_3_9"]
        for _ in range(1000):
            b = rng.integers(0, len(idx), len(idx))
            u_sel = recall_score(y[b], p_sel[b], average="macro", zero_division=0)
            u_raw = recall_score(y[b], p_raw[b], average="macro", zero_division=0)
            diffs.append(u_sel - u_raw)
        diffs = np.array(diffs)
        d["bootstrap_val_unseen"] = {
            "selected": selected,
            "mean_diff": float(diffs.mean()),
            "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
            "frac_gt_0": float((diffs > 0).mean()),
        }
    else:
        d["bootstrap_val_unseen"] = {"selected": selected, "note": "selected is raw itself"}

    # ---- sentence-partition rotation robustness (val only, never test)
    rot = {}
    for k in (1, 2):
        rseen = rotation_seen(k)
        rot[f"rotation{k}"] = {}
        for name in dict.fromkeys([selected, "raw_avg_3_9"]):
            reprd, masks, c = make_candidate(name, rseen)
            rot[f"rotation{k}"][name] = evaluate(reprd, masks, state_C=c)
            save_out(d)
    d["rotation_robustness_val"] = rot
    save_out(d)
    print("final saved")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=["diag", "layers", "candidates1", "candidates2",
                             "adversarial", "final"])
    args = ap.parse_args()
    if args.phase == "diag":
        phase_diag()
    elif args.phase == "layers":
        run_candidates([f"raw_{l}" for l in LAYERS], "candidates_val")
    elif args.phase == "candidates1":
        run_candidates(["erased_centroid7_avg_3_9", "erased_centroid7_layer_07",
                        "inlp3_avg_3_9", "inlp6_avg_3_9"], "candidates_val")
    elif args.phase == "candidates2":
        run_candidates(["fs128_avg_3_9", "fs256_avg_3_9", "pca64_avg_3_9",
                        "pca128_avg_3_9", "regC_0.001", "regC_0.01", "regC_1.0"],
                       "candidates_val")
    elif args.phase == "adversarial":
        run_candidates(["adv_0.0", "adv_0.5", "adv_2.0"], "candidates_val")
    elif args.phase == "final":
        phase_final()


if __name__ == "__main__":
    main()
