# Phase 3 — Trained kinship model

**Goal:** learn a kinship-specific comparison on top of face embeddings and beat the baseline.

## Approach (start simple)

- Keep the face encoder frozen; train a small head on embedding pairs.
- Pair features: `[e1*e2, |e1-e2|, (e1-e2)^2, e1+e2]` → MLP → kin probability.
- Alternative: metric learning (contrastive / triplet loss) on kin vs non-kin pairs.
- Hard-negative mining: non-kin pairs with matching gender and age group are harder and more realistic.
- Optional later: fine-tune the last encoder blocks with a low learning rate.

## Tasks

- [ ] Training script reading cached embeddings (fast; trains on Kaggle or locally)
- [ ] Config file per experiment in `configs/`
- [ ] Train MLP head; compare with baseline
- [ ] Try one or two variations (contrastive loss; hard negatives; relation-specific heads)
- [ ] Per-relation accuracy table + ROC curves
- [ ] Cross-dataset test on KinFaceW-I (no retraining)
- [ ] Save metrics to `results/phase3_*.json`

## Deliverables

- Best trained model checkpoint (kept out of git, saved to Kaggle output)
- Comparison table: baseline vs trained, per relation, FIW and KinFaceW-I

## Done when

- [ ] Trained model beats the Phase 2 baseline on FIW test
- [ ] Results are in a plausible range (≈70–80%). If far higher, run the leakage checks again.

## Log
