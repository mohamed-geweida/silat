# Phase 2 — Baseline (no training)

**Goal:** measure how much kinship a pretrained face-recognition model already captures.

## Approach

1. Detect and align every face (5 landmarks → 112×112).
2. Embed with a frozen pretrained face encoder (ArcFace-style, e.g. from `insightface`).
3. Cache embeddings to `data/embeddings/` (one file per split).
4. Kinship score = cosine similarity between the two embeddings.
5. Pick the decision threshold on **validation**, apply to test.

## Tasks

- [x] Alignment + embedding script, with caching
- [x] Verification evaluation: accuracy, ROC-AUC, per-relation accuracy
- [x] Random baseline (50% for balanced pairs) for reference
- [ ] Try 2 encoders if time allows (skipped for now, user decision) (e.g. ArcFace vs another backbone)
- [x] Save metrics to `results/phase2_baseline.json`
- [x] Plot score distributions: kin vs non-kin, per relation

## Deliverables

- Baseline numbers per relation type
- Score-distribution figure

## Done when

- [x] Test results reported on official FIW split, threshold chosen on validation only

## Notes

Plain identity embeddings are trained to *separate* different people, including relatives,
so this baseline is expected to be modest. That gap motivates Phase 3.

## Log

- 2026-12-01 — Embeddings: `scripts/embed_faces.py` (buffalo_l `w600k_r50`, same alignment as Phase 1) run on
  Kaggle GPU via `scripts/kaggle_embed.py` (~5 min; local CPU ~45 min). 20,067/20,080 pool and 4,947/4,949 test
  faces embedded. Fixed a bug where insightface's `app.get()` also ran recognition on every face (2× work, unbatched).
- 2026-12-01 — Test-overlap check (`scripts/check_test_leakage.py`, `results/test_leakage_check.json`): 66 of 4,947
  test faces (1.3%, nearest pool faces in 11 families) are closer to a pool face than 99.9% of val→train faces
  (expected by chance ≈ 5), so a few test people also appear in the pool. They touch 2.0% of test pairs; accuracy
  without them is 75.82% vs 75.84% with them → no effect on the result.
- 2026-12-01 — Baseline (`scripts/eval_baseline.py`, seed 42, 5 image pairs per val member pair, no same-photo pairs):
  global threshold 0.060 chosen on val. Official test, 99,962 pairs: **accuracy 75.8%, AUC 0.839** (random 50%);
  mean over relations 71.8%. Per relation: bb 87.3, ss 82.1, md 75.9, sibs 74.6, ms 74.5, fs 72.9, fd 69.6,
  gmgs 66.9, gmgd 64.5, gfgs 62.7, gfgd 58.7. Per-relation thresholds do not help overall. Siblings are easiest,
  grandparents hardest (age gap). Figure: `results/figures/phase2_score_dist.png`. Metrics: `results/phase2_baseline.json`.
  Caveat: test faces are anonymised, so same-photo pairs cannot be removed from the official test; the high
  sibling scores may partly come from shared-photo cues.
