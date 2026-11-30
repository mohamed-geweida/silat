# Phase 2 — Baseline (no training)

**Goal:** measure how much kinship a pretrained face-recognition model already captures.

## Approach

1. Detect and align every face (5 landmarks → 112×112).
2. Embed with a frozen pretrained face encoder (ArcFace-style, e.g. from `insightface`).
3. Cache embeddings to `data/embeddings/` (one file per split).
4. Kinship score = cosine similarity between the two embeddings.
5. Pick the decision threshold on **validation**, apply to test.

## Tasks

- [ ] Alignment + embedding script, with caching
- [ ] Verification evaluation: accuracy, ROC-AUC, per-relation accuracy
- [ ] Random baseline (50% for balanced pairs) for reference
- [ ] Try 2 encoders if time allows (e.g. ArcFace vs another backbone)
- [ ] Save metrics to `results/phase2_baseline.json`
- [ ] Plot score distributions: kin vs non-kin, per relation

## Deliverables

- Baseline numbers per relation type
- Score-distribution figure

## Done when

- [ ] Test results reported on official FIW split, threshold chosen on validation only

## Notes

Plain identity embeddings are trained to *separate* different people, including relatives,
so this baseline is expected to be modest. That gap motivates Phase 3.

## Log
