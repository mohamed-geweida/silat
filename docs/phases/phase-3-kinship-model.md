# Phase 3 — Trained kinship model

**Goal:** learn a kinship-specific comparison on top of face embeddings and beat the baseline.

## Approach (start simple)

- Keep the face encoder frozen; train a small head on embedding pairs.
- Pair features: `[e1*e2, |e1-e2|, (e1-e2)^2, e1+e2]` → MLP → kin probability.
- Alternative: metric learning (contrastive / triplet loss) on kin vs non-kin pairs.
- Hard-negative mining: non-kin pairs with matching gender and age group are harder and more realistic.
- Optional later: fine-tune the last encoder blocks with a low learning rate.

## Tasks

- [x] Training script reading cached embeddings (fast; trains on Kaggle or locally)
- [x] Config file per experiment in `configs/`
- [x] Train MLP head; compare with baseline
- [x] Try one or two variations (contrastive loss; hard negatives; relation-specific heads)
- [x] Per-relation accuracy table + ROC curves
- [ ] Cross-dataset test on KinFaceW-I (no retraining) — waiting for the dataset (request from authors)
- [x] Save metrics to `results/phase3_*.json`

## Deliverables

- Best trained model checkpoint (kept out of git, saved to Kaggle output)
- Comparison table: baseline vs trained, per relation, FIW and KinFaceW-I

## Done when

- [x] Trained model beats the Phase 2 baseline on FIW test
- [x] Results are in a plausible range (≈70–80%). If far higher, run the leakage checks again.

## Log

- 2026-12-01 — `scripts/train_kin.py` + `configs/phase3_*.json`: heads on frozen buffalo_l embeddings, CPU, ~20 s
  per run. Train pairs from the 621 train families, resampled each epoch (8 image pairs per member pair, no
  same-photo pairs, negatives keep relation roles, other family); val = the Phase 2 val pairs (early stopping,
  threshold); official test scored once. Seed 42.
- 2026-12-01 — Heads trained from random init all lose to cosine on val (AUC: mlp 0.797, mlp+relation 0.805,
  metric 0.754 vs cosine 0.806): they memorise the ~3,000 training identities and peak after 2–3 epochs.
- 2026-12-01 — Fix: heads that **start at the cosine baseline** and learn a correction (epoch −1 val AUC = 0.806):
  residual MLP (`scale·cos + bias + MLP`, last layer zero-init) and a 512×512 projection initialised to the identity
  with an `‖W − I‖²` penalty (`metric_id`). Chosen on val: `metric_id`, val AUC 0.816, gain +0.010
  (95% CI +0.007 to +0.014, bootstrap over val families) — small but not noise.
- 2026-12-01 — Official test, `metric_id` vs Phase 2 cosine: **accuracy 76.4% vs 75.8%, AUC 0.845 vs 0.839**;
  without the 66 pool-overlap faces 76.3%. Gains mainly on parent–child (md +0.5, ms +0.5, fs +0.6 pts) and sibs
  (+1.0); grandparents unchanged or slightly worse (small val sets). Table: `scripts/compare_phase3.py` →
  `results/phase3_comparison.json`; ROC: `results/figures/phase3_roc.png`. Answer to RQ2 so far: a head on frozen
  embeddings adds only ~0.5 pts; frozen ArcFace cosine is already a strong kinship score. Larger gains would need
  fine-tuning the encoder (optional task) or more training families.
