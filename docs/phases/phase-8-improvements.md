# Phase 8 — Accuracy improvements without new data

Plan: `C:\Users\gewei\.claude\plans\golden-snacking-pillow-of-443700dc-c7bb-438a-b83f-708f4c30803f.md`.
Rules: every choice on val, keep a step only if its val gain 95% CI (family bootstrap, 1000 resamples) excludes 0,
official test run once for the final verification setup. Seed 42 everywhere.

## Stage A — cheap wins (done)

- [x] **1. Flip test-time augmentation.** `--flip` in `scripts/embed_faces.py` (crop + mirrored crop, average,
  re-normalise); `scripts/kaggle_embed.py --flip`; re-embedded on Kaggle GPU → `data/embeddings/buffalo_l_flip_{pool,test}.npz`.
- [x] **2. Cohort s-norm.** `cohort_mu` + `scores(..., mu)` + `--snorm-k` in `scripts/eval_baseline.py`; `mu=` in
  `search()` of `scripts/search_eval.py`. k chosen on val from {10, 50, 200}.
- [x] **3. Learned family score.** Logistic regression on 10 per-family features (parents / siblings: mean of means,
  max, top-2 mean, log photo count, present flag), fit on 339 train-family probes × 379 train families.
- [x] Everything is run by `scripts/phase8_stageA.py` → `results/phase8_stageA.json` (configs, seeds, CIs).

### Results (plain language)

| Step | Val result | Verdict |
|---|---|---|
| Flip TTA | verification val AUC 0.8060 → 0.8084, gain CI [+0.0009, +0.0041] | **kept** (small but real) |
| s-norm (best k=10) | val AUC 0.8084 → 0.8044, CI [−0.0071, −0.0005]; search mAP gain CI [−0.030, −0.002] | **dropped** — it makes things slightly worse |
| Learned family score | search rung-5 mAP 0.800 → 0.877, gain CI [+0.038, +0.116]; top-1 0.709 → 0.818; top-10 0.941 → 0.959 | **kept** |

Official test, verification (run once, flip embeddings, cosine, val threshold 0.063):
accuracy **76.1%** (baseline 75.8%), AUC **0.842** (baseline 0.839). A gain of about +0.2 points: real but tiny,
as expected for flip TTA. Per relation the largest changes are +0.4 (md) and +0.3–0.5 (bb, sibs); grandparent
pairs stay weak (58–67%).

Search (val families, Phase 4 protocol, rung 5 = everything + gender filter), baseline → Stage A:
top-1 0.700 → 0.818, top-10 0.946 → 0.959, mAP 0.786 → 0.877 (flip alone: top-1 0.709, top-10 0.941, mAP 0.800).
Test accuracy is below 80%, so the leakage check was not needed.

### Caveats
- Search has no separate held-out set in this protocol: gallery and probes are the 157 val families (as in Phase 4),
  so the learned-score gain is measured on the same families that choose "keep or drop". The LR itself is fit only on
  train families, and the CI is a family bootstrap, but the search numbers are not an untouched test.
- The flip effect on search (+0.015 mAP) has a CI that barely excludes 0 ([+0.002, +0.030]).
- The `metric_id` head (76.4% test) was not re-run on flip embeddings; Stage B (fine-tuning) is the planned lever.

## Log

- 2026-12-01 — Stage A implemented and run. First Kaggle push failed (missing `FLAG` in kernel source, fixed), second ran clean:
  flip embeddings agree with the plain ones (mean cosine 0.990), same detections (ok mask identical).
- 2026-12-01 — Sanity: plain-cosine search with the new code reproduces Phase 4 rung-5 mAP (asserted in the script).
- Not done: re-generating `results/summary.md`, `phase4_search.json` or the demo with the flip embeddings / learned score
  (the demo is being rebuilt by another session). Stages B–C pending.
