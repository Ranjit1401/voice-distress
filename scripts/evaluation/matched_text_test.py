"""Matched-text pair test (finals Task 2): same speaker, same sentence,
different emotion -> does the frozen production model separate them?

Data   : CREMA-D clips of the speaker-independent TEST split only
         (data/metadata.csv, split == "test"). RAVDESS is not used here.
Pairs  : for every (speaker, sentence) with both a neutral (NEU) and a
         fearful (FEA) clip -> one NEU-FEA pair; same for NEU vs sad (SAD).
         Sentence IEO is recorded at several intensities (NEU only at XX;
         FEA/SAD at LO/MD/HI). Fixed rule, chosen before looking at any
         result: use the MD (medium) clip, so every (speaker, sentence) gives
         exactly one pair.
Model  : production models only (models/wavlm_*.joblib, C=0.1), inference
         only. Feature path identical to one streaming update in
         src/streaming.py: load_audio (16 kHz mono) -> trim_silence (keep
         untrimmed if < 0.3 s) -> engine._pooled (frozen WavLM, truncated)
         -> arousal / valence / state heads; p_distress = P(distressed) +
         P(resigned). Each clip is processed whole (one window).
         No training, refitting, recalibration or threshold change.
Outputs (NEW files only):
  results/matched_text_pairs.csv
  results/matched_text_report.md

Reproduce:
  set HF_HUB_OFFLINE=1   (PowerShell: $env:HF_HUB_OFFLINE=1)
  .\\venv\\Scripts\\python.exe scripts\\evaluation\\matched_text_test.py
"""
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.audio_utils import SR, load_audio, trim_silence  # noqa: E402
from src.streaming import StreamingEngine, _pick  # noqa: E402

OUT_CSV = ROOT / "results" / "matched_text_pairs.csv"
OUT_MD = ROOT / "results" / "matched_text_report.md"
THR = 0.5908  # production distress threshold (results/wavlm_results.json)
DISTRESS_STATES = ("distressed", "resigned")
N_BOOT, SEED = 2000, 0


def intensity(path):
    return Path(path).stem.rsplit("_", 1)[1]


def pick_clip(clips):
    """One clip per (speaker, sentence, emotion): the only clip, or MD for IEO."""
    if len(clips) == 1:
        return clips[0]
    md = [c for c in clips if intensity(c["path"]) == "MD"]
    assert len(md) == 1, [c["path"] for c in clips]
    return md[0]


def predict(eng, path):
    y = load_audio(str(ROOT / path))
    dur = len(y) / SR
    yt = trim_silence(y)
    if len(yt) < int(0.3 * SR):
        yt = y
    pooled = eng._pooled(yt)
    a = float(np.clip(eng.m_arousal.predict(_pick(pooled, eng.names["arousal"])[None])[0], -1, 1))
    v = float(np.clip(eng.m_valence.predict(_pick(pooled, eng.names["valence"])[None])[0], -1, 1))
    proba = eng.m_state.predict_proba(_pick(pooled, eng.names["state"])[None])[0]
    k = int(proba.argmax())
    return {"state": eng.classes[k], "conf": float(proba[k]),
            "p_distress": float(proba[eng.d_idx].sum()), "arousal": a,
            "valence": v, "dur_s": dur}


def summarise(rows):
    n = len(rows)
    if n == 0:
        return None
    higher = np.array([r["p_emo"] > r["p_neu"] for r in rows], float)
    both = np.array([r["state_neu"] == "calm" and r["state_emo"] in DISTRESS_STATES
                     for r in rows], float)
    da = np.array([r["a_emo"] - r["a_neu"] for r in rows])
    emo_thr = np.array([r["p_emo"] >= THR for r in rows], float)
    neu_thr = np.array([r["p_neu"] >= THR for r in rows], float)
    # speaker-clustered bootstrap (resample speakers) for 95% CIs
    spk = sorted({r["speaker"] for r in rows})
    idx = {s: [i for i, r in enumerate(rows) if r["speaker"] == s] for s in spk}
    rng = np.random.default_rng(SEED)
    boots = {"higher": [], "both": [], "da": []}
    for _ in range(N_BOOT):
        ii = np.concatenate([idx[s] for s in rng.choice(spk, len(spk), replace=True)])
        boots["higher"].append(higher[ii].mean())
        boots["both"].append(both[ii].mean())
        boots["da"].append(da[ii].mean())
    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
          for k, v in boots.items()}
    return {"n_pairs": n, "n_speakers": len(spk), "n_sentences": len({r["sentence"] for r in rows}),
            "pct_higher": float(higher.mean()), "pct_both": float(both.mean()),
            "mean_da": float(da.mean()), "median_da": float(np.median(da)),
            "pct_emo_ge_thr": float(emo_thr.mean()), "pct_neu_ge_thr": float(neu_thr.mean()),
            "ci": ci}


def main():
    t0 = time.time()
    meta = [r for r in csv.DictReader(open(ROOT / "data" / "metadata.csv", newline=""))
            if r["dataset"] == "cremad" and r["split"] == "test"]
    groups = defaultdict(list)
    for r in meta:
        groups[(r["speaker"], r["text_id"], r["emotion"])].append(r)

    eng = StreamingEngine()
    cache = {}

    def pred(clip):
        if clip["path"] not in cache:
            cache[clip["path"]] = predict(eng, clip["path"])
        return cache[clip["path"]]

    pairs = []
    keys = sorted({(s, t) for (s, t, _) in groups})
    for emo, code in (("fearful", "FEA"), ("sad", "SAD")):
        for spk, sent in keys:
            if (spk, sent, "neutral") not in groups or (spk, sent, emo) not in groups:
                continue
            cn = pick_clip(groups[(spk, sent, "neutral")])
            ce = pick_clip(groups[(spk, sent, emo)])
            pn, pe = pred(cn), pred(ce)
            pairs.append({
                "pair_type": f"NEU_vs_{code}", "speaker": spk, "gender": cn["gender"],
                "sentence": sent.replace("crema_", ""),
                "clip_neu": Path(cn["path"]).name, "clip_emo": Path(ce["path"]).name,
                "state_neu": pn["state"], "state_emo": pe["state"],
                "p_neu": pn["p_distress"], "p_emo": pe["p_distress"],
                "conf_neu": pn["conf"], "conf_emo": pe["conf"],
                "a_neu": pn["arousal"], "a_emo": pe["arousal"],
                "v_neu": pn["valence"], "v_emo": pe["valence"],
                "dur_neu_s": pn["dur_s"], "dur_emo_s": pe["dur_s"],
            })

    fields = list(pairs[0].keys())
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for p in pairs:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in p.items()})

    S = {code: summarise([p for p in pairs if p["pair_type"] == f"NEU_vs_{code}"])
         for code in ("FEA", "SAD")}
    durs = np.array([d["dur_s"] for d in cache.values()])
    elapsed = time.time() - t0

    def pct(x):
        return f"{100 * x:.1f}%"

    def row(label, key, fmt):
        return (f"| {label} | " + " | ".join(
            f"{fmt(S[c][key])} [{fmt(S[c]['ci'][k][0])}, {fmt(S[c]['ci'][k][1])}]"
            if (k := {'pct_higher': 'higher', 'pct_both': 'both', 'mean_da': 'da'}.get(key))
            else fmt(S[c][key]) for c in ("FEA", "SAD")) + " |")

    md = f"""# Matched-text pair test (CREMA-D, Step 7 TEST split)

Same speaker, same sentence, different acted emotion. Frozen **production**
model (C=0.1, distress threshold {THR}), inference only: no training,
refitting, recalibration or threshold change. Feature path = one streaming
update (`load_audio` -> `trim_silence` -> `engine._pooled` -> heads), each clip
processed whole. Script: `scripts/evaluation/matched_text_test.py`.
Per-pair rows: `results/matched_text_pairs.csv`.

| Metric | NEU vs FEA | NEU vs SAD |
|---|---|---|
| Pairs (speaker x sentence) | {S['FEA']['n_pairs']} | {S['SAD']['n_pairs']} |
| Speakers / sentences | {S['FEA']['n_speakers']} / {S['FEA']['n_sentences']} | {S['SAD']['n_speakers']} / {S['SAD']['n_sentences']} |
{row('p_distress(emotion) > p_distress(NEU)', 'pct_higher', pct)}
{row('NEU -> calm AND emotion -> distressed/resigned', 'pct_both', pct)}
{row('Mean arousal difference (emotion - NEU)', 'mean_da', lambda x: f"{x:+.3f}")}
| Median arousal difference | {S['FEA']['median_da']:+.3f} | {S['SAD']['median_da']:+.3f} |
| Emotion clip p_distress >= {THR} | {pct(S['FEA']['pct_emo_ge_thr'])} | {pct(S['SAD']['pct_emo_ge_thr'])} |
| NEU clip p_distress >= {THR} | {pct(S['FEA']['pct_neu_ge_thr'])} | {pct(S['SAD']['pct_neu_ge_thr'])} |

95% CIs in brackets: speaker-clustered bootstrap ({N_BOOT} resamples of the
{S['FEA']['n_speakers']} speakers, seed {SEED}).

## Notes

- **Data:** CREMA-D clips with `split == "test"` in `data/metadata.csv`
  (15 held-out speakers; never used for training, thresholds or model
  selection). {S['FEA']['n_speakers']} speakers x {S['FEA']['n_sentences']} sentences = {S['FEA']['n_speakers'] * S['FEA']['n_sentences']} possible
  pairs; {S['FEA']['n_speakers'] * S['FEA']['n_sentences'] - S['FEA']['n_pairs']} (speaker, sentence) combination(s) have no clips in the
  dataset, giving {S['FEA']['n_pairs']} pairs.
- **IEO intensity rule (fixed before results):** neutral exists only at XX;
  fearful/sad use the MD clip. LO/HI clips are not used.
- **What this shows:** whether the model's output changes with emotional
  delivery when the words and the speaker are held constant. It is a
  within-pair comparison on **acted** speech; it does not show performance
  on real calls, and it does not show that lexical content is absent from the
  features (sentence probe 0.99884, `results/content_invariance.json`).
- Same test clips were already scored in Step 7; this is a different
  *analysis* of the frozen model on them, not a re-tuning. No result here was
  used to change the model, thresholds or decision layer.
- Clip durations: median {np.median(durs):.2f} s, max {durs.max():.2f} s;
  {int((durs > 3.0).sum())} of {len(durs)} clips exceed the 3 s streaming
  window (processed whole here).
- Runtime: {elapsed:.0f} s on CPU.

## Reproduce

```
$env:HF_HUB_OFFLINE=1
.\\venv\\Scripts\\python.exe scripts\\evaluation\\matched_text_test.py
```
"""
    OUT_MD.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    for p in (OUT_CSV, OUT_MD):
        if p.exists():
            sys.exit(f"refusing to overwrite existing {p.relative_to(ROOT)}; "
                     "delete it first if a re-run is intended")
    main()
