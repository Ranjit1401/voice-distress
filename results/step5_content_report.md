# Step 5 — Content Invariance Investigation

**Question:** does the frozen-WavLM distress model rely on lexical (sentence) content,
and can a lightweight change improve generalisation to unseen sentences without
hurting emotional-state detection?

**Short answer:** Sentence information is present in *every* WavLM layer
(linear probe ≈ 0.96–1.00) and removing it (linear erasure) does **not** improve
unseen-sentence UAR. What *does* improve unseen-sentence (and unseen-speaker)
generalisation is much stronger L2 regularisation of the state head
(`C=0.1 → 0.001`): validation unseen-sentence UAR 0.5385 → 0.6218, held-out test
0.5583 → 0.7028, at a small seen-sentence cost and with a distress-recall/threshold
caveat. The representation itself remains fully sentence-decodable — this is a
head-regularisation win, **not** lexical independence.

Artifacts: `step5_content_experiment.py` (reproducible, phased),
`results/step5_content_results.json` (all numbers below). Nothing in the existing
model, results, thresholds, smoothing, decision layer, or production pipeline was
modified.

---

## Phase 1 — Audit of the existing experiment (verified)

Existing experiment: `content_invariance.py` → `results/content_invariance.json`.
CREMA-D only, `avg_3_9` features (`data/feat_wavlm.npy`, frozen
`microsoft/wavlm-base-plus`, layers 0–12 × 768-d, mean-pooled),
emotion-residualised sentence-centroid SVD erasure (top 7 directions),
state/probe heads trained on train speakers + 8 seen sentences, evaluated on
test speakers. Task-reported values match the saved JSON **exactly**:

| metric | reported | saved file |
|---|---|---|
| raw sentence-probe acc | ≈0.9988 | 0.99884 |
| erased sentence-probe acc | ≈0.2257 | 0.22569 |
| chance (8 sentences) | 0.125 | 0.125 |
| raw unseen-sentence UAR | ≈0.5583 | 0.55833 |
| erased unseen-sentence UAR | ≈0.5611 | 0.56111 |

Also in the saved file: text-only (sentence-ID → state) UAR 0.1960 vs chance
0.1667; raw seen UAR 0.7354, erased seen UAR 0.7318.

Production heads for reference (`train_wavlm.py`, `results/wavlm_results.json`):
arousal `layer_07`, valence/state `avg_3_9`, both datasets, speaker-independent
splits, distress threshold 0.5908 derived on val. **The content experiment is a
separate CREMA-only probe study — it does not measure the production model directly.**

## Phase 2 — Diagnosis

1. **Is sentence information concentrated in particular layers? No.**
   Linear sentence probe (train speakers → val speakers, seen sentences):
   layer_00 0.964, layers 01–12 and `avg_3_9` 0.989–0.997. Lexical/phonetic
   content is distributed across the whole stack; no layer is content-free.
   (For contrast, *speaker* information is concentrated early: closed-set
   cross-sentence speaker probe 0.88 at layers 01–02, 0.86 at layer_03,
   0.49 at layer_07, 0.23 at layers 09–12, 0.68 for `avg_3_9`; majority
   chance 0.016.)
2. **Speaker / dataset / recording confounds of the probe?**
   - *Emotion:* sentence-probe accuracy within each single emotion on val is
     0.992–1.000 — the probe is not exploiting emotion–sentence correlation.
   - *Speaker:* probes are trained on train speakers and tested on disjoint val
     speakers, so speaker memorisation cannot explain 0.997.
   - *Duration:* CREMA sentence mean durations differ (2.28–2.99 s); a
     duration-only probe reaches 0.276 (chance 0.125) — a real but minor channel,
     nowhere near 0.997.
   - *Dataset/recording:* a RAVDESS-vs-CREMA-D probe is 1.000 at every layer
     tested — recording conditions are perfectly separable. This confounds
     *combined-dataset* production training, but not the CREMA-only sentence
     probe (within one dataset, across disjoint speakers).
   Conclusion: the high probe accuracy is genuine phonetic/lexical encoding in
   WavLM mean-pooled features.
3. **Sentence leakage in the split?** Speakers are perfectly split-disjoint
   (0 of 115 speakers in >1 split, verified). All 12 CREMA sentences appear in
   every split by design; "unseen" is defined only relative to the experiment's
   training subset (trained on 8 sentences, tested on the other 4). RAVDESS has
   only 2 sentences, hence CREMA-only protocol. Sentence×emotion cells are
   imbalanced (90–273 clips/cell; e.g. `crema_IEO` has 1,456 clips vs ~545 for
   others), which is why the text-only baseline (0.196) sits slightly above chance.
4. **Does erasure remove useful emotional information?** Barely, on seen data
   (val seen UAR 0.6821 → 0.6750; test seen 0.7354 → 0.7318; CCCs unchanged),
   and it does not help unseen data (val 0.5385 → 0.5481; test 0.5583 → 0.5611).
   The 7 centroid directions are largely orthogonal to what the state head uses,
   yet a retrained probe still recovers sentence identity at 0.20–0.23
   (chance 0.125) — erasure is incomplete *and* unnecessary for the head.
5. **Is the unseen-sentence test speaker-independent? Yes, and paired.**
   Seen and unseen test subsets use the *identical* 15 test speakers (val: 13,
   train: 63; verified set equality), none of whom appear in training. The
   seen→unseen drop therefore isolates sentence novelty for fixed unseen speakers.

## Phase 3 — Controlled experiments (frozen features only)

All fitting (scaler, eraser, selectors, heads, adversarial projection) on CREMA
**train speakers + seen sentences only** (3,647 clips). **Val speakers** (754 seen /
312 unseen clips) used for selection only. **Test speakers** (864 / 360) touched
once, in the final phase, for the selected approach vs raw/erased baselines.
32 candidates: 13 layers + 5 layer-averages (raw); centroid erasure ×2;
INLP-style iterative probe-direction erasure (3 and 6 rounds);
supervised feature selection (top-128/256 by emotion-F/(1+sentence-F));
PCA-64/128; state-head C ∈ {0.001, 0.01, 1.0} (baseline 0.1); adversarial
GRL projection (768→128 GELU, λ ∈ {0, 0.5, 2.0}, encoder frozen).

Predeclared selection rule: among candidates with val-seen UAR ≥ raw − 0.03 and
val sentence-probe ≤ raw + 0.02, maximise val **unseen**-sentence UAR; adoption
additionally requires > +0.01 over raw and a paired-bootstrap 95% CI excluding 0.
Distress recall/FAR at the fixed production threshold 0.5908 (no tuning here).

## Phase 4 — Results (validation, unless marked test)

| candidate | val seen UAR | val unseen UAR | CCC-A unseen | CCC-V unseen | sentence probe | speaker probe | distress rec / FAR (val) |
|---|---|---|---|---|---|---|---|
| raw `avg_3_9` (C=0.1) | 0.6821 | 0.5385 | 0.466 | 0.468 | 0.9973 | 0.684 | 0.602 / 0.067 |
| raw `layer_06` (best raw layer) | 0.6824 | 0.5673 | 0.508 | 0.554 | 0.9960 | 0.657 | 0.596 / 0.075 |
| centroid-erased `avg_3_9` | 0.6750 | 0.5481 | 0.466 | 0.469 | 0.2029 | 0.686 | 0.607 / 0.068 |
| INLP-6 `avg_3_9` | 0.6715 | 0.5417 | 0.477 | 0.475 | 0.5690 | 0.648 | 0.604 / 0.068 |
| feature-select-256 | 0.6647 | 0.5897 | 0.505 | 0.429 | 0.9973 | 0.550 | 0.618 / 0.077 |
| PCA-64 | 0.6756 | 0.5801 | 0.559 | 0.464 | 0.9973 | 0.491 | 0.566 / 0.063 |
| **regC_0.001 (selected)** | 0.6715 | **0.6218** | 0.466 | 0.468 | 0.9973 | 0.684 | 0.470 / 0.038 |
| regC_0.01 | 0.6897 | 0.5962 | 0.466 | 0.468 | 0.9973 | 0.684 | 0.574 / 0.054 |
| regC_1.0 | 0.6554 | 0.4647 | 0.466 | 0.468 | 0.9973 | 0.684 | 0.615 / 0.093 |
| adversarial λ=0.5 | 0.6321 | 0.5962 | 0.573 | 0.510 | 0.9960 | 0.258 | 0.599 / 0.088 |
| adversarial λ=2.0 | 0.6446 | 0.5897 | 0.566 | 0.479 | 0.9947 | 0.265 | 0.566 / 0.060 |

(Full 32-candidate table, incl. every layer, in `results/step5_content_results.json`.)

Key candidate findings:
- **Erasure** (centroid) is the only method that removes linearly decodable
  sentence information (probe 0.997 → 0.20 on val), but unseen UAR gain is
  negligible (+0.010 val, +0.003 test). INLP is strictly worse at probe removal
  on held-out speakers (0.57–0.83) with no gain either.
- **Feature selection / PCA** do not remove sentence information at all
  (probe stays 0.997 — it is redundantly distributed), though they modestly
  help unseen UAR via dimensionality reduction.
- **Adversarial GRL failed at its stated purpose**: a linear probe still
  recovers sentence identity at ≥0.99 even at λ=2.0 (the 128-d GELU projection
  retains/re-encodes it; the linear adversary is too weak against a retrained
  probe). It did sharply reduce *speaker* probe accuracy (0.68 → 0.26) and gave
  decent unseen UAR, but seen UAR fell below the eligibility guardrail
  (raw − 0.03), so it was not selectable.
- **Stronger head regularisation** (`C=0.001`, and `C=0.01` close behind) is the
  only approach with a large, consistent unseen-sentence gain. It changes only
  the state head — representation, CCC regressors, probes are untouched — so it
  works by stopping the head from exploiting the many weak sentence-correlated
  directions, not by removing sentence information.

Selection evidence for `regC_0.001`:
- Val unseen UAR 0.6218 vs raw 0.5385 (**+0.083**); paired bootstrap on the 312
  val-unseen clips: mean diff +0.083, 95% CI **[+0.029, +0.133]**, 99.9% of
  resamples > 0.
- Sentence-partition rotations (val only): unseen UAR gains of **+0.083**
  (rotation 1) and **+0.042** (rotation 2) over raw — the gain is not specific
  to the original partition.

### Single held-out test evaluation (final phase only)

| approach | test seen UAR | test unseen UAR | CCC-A unseen | CCC-V unseen | sentence probe | distress rec / FAR @0.5908 |
|---|---|---|---|---|---|---|
| raw `avg_3_9` | 0.7354 | 0.5583 | 0.4938 | 0.5555 | 0.9988 | 0.7344 / 0.0943 |
| erased (original method) | 0.7318 | 0.5611 | 0.4938 | 0.5558 | 0.2292 | 0.7368 / 0.0918 |
| **selected: C=0.001** | 0.7220 | **0.7028** | 0.4938 | 0.5555 | 0.9988 | 0.6005 / 0.0484 |

The erased row replicates the original saved test results exactly on UAR
(0.7318 / 0.5611) and within 0.004 on probe accuracy (0.2292 vs 0.2257; solver
nondeterminism), confirming pipeline equivalence. Test was *not* used for any
selection decision above.

**Distress-threshold caveat:** at the fixed production threshold 0.5908, the
strongly regularised head's probabilities shrink toward the prior, so distress
recall falls (test 0.734 → 0.601) while false alarms also fall (0.094 → 0.048).
This operating-point shift must be handled by threshold recalibration on val —
the production protocol — before any adoption. It is not a discrimination loss
per se (UAR/CCCs are threshold-free), but it is safety-relevant.

## Phase 5 — Recommendation

**Adopt stronger state-head regularisation as the next production candidate —
do not deploy yet, and do not claim lexical independence.**

- Genuine, replicated improvement in the seen→unseen generalisation gap
  (val gap 0.144 → 0.050; test gap 0.177 → 0.019) with a small seen-sentence
  cost (−0.011 val / −0.013 test UAR). Evidence: bootstrap CI excludes 0,
  both sentence-partition rotations agree, test confirms (+0.145 unseen).
- This is a head-level fix. Sentence information remains fully decodable from
  the representation (probe 0.999). Any claim of "content invariance" for the
  representation would be false; the correct claim is reduced head reliance on
  sentence-correlated directions.
- Erasure is **not** recommended for production: it removes probe-decodable
  sentence info but buys no unseen-sentence performance, and adds a fragile
  train-only subspace step. Adversarial, feature-selection, and PCA variants
  likewise do not justify production complexity here.

Recommended next step (separate, approved change): retrain the production
state head on the *combined* train split with a small val-selected C grid
around {0.001, 0.01} (this study is CREMA-only), recalibrate the distress
threshold on val per the existing protocol, then re-run the standard
call-level simulation + safety suites before replacing `models/wavlm_state.joblib`.

## Limitations

- Acted, read speech only (RAVDESS + CREMA-D); sentences are fixed scripts, and
  sentence×emotion imbalance (text-only UAR 0.196) is far milder than in
  spontaneous calls, where lexical shortcuts could be stronger.
- CREMA-only unseen-sentence protocol (RAVDESS has 2 sentences); val unseen set
  is 312 clips / 13 speakers — hence bootstrap CIs and rotation checks; a finer
  C grid was deliberately *not* explored to avoid val overfitting.
- Probes are linear; nonlinear sentence decodability after erasure/adversarial
  training was not measured (linear erasure guarantees only degrade linear readout).
- CCC heads were not regularisation-swept (Ridge α=100 fixed as in production);
  valence CCC-unseen remains modest (~0.47–0.56) for all candidates.
- Distress recall/FAR use the fixed production threshold for comparability;
  candidate-specific recalibrated operating points are future work tied to adoption.
