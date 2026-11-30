# Phase 4 — Tri-subject verification and family search

**Goal:** move from pairs to the real task: rank searching families for a found person.

## Approach

- **Tri-subject:** score(child, father) and score(child, mother) → combine (mean, max, or learned).
- **Siblings:** add sibling scores when available.
- **Family score:** aggregate over all relatives and all their photos (mean / top-k mean / learned weights).
- **Search:** for each probe (found person), rank all gallery families by family score.
- **Filters:** drop families inconsistent with metadata (gender of missing child, age range).
  On FIW, simulate metadata from available labels; document assumptions.

## Tasks

- [ ] Tri-subject evaluation (FIW T-2 protocol)
- [ ] Search evaluation (FIW T-3 protocol): top-1/5/10 accuracy, mAP
- [ ] Experiment ladder, each a separate row in results:
  1. one parent
  2. both parents
  3. parents + siblings
  4. + multiple photos per person
  5. + metadata filtering
- [ ] Random-chance baselines for every top-k number
- [ ] Ablation bar chart: top-10 accuracy for each rung of the ladder
- [ ] Save metrics to `results/phase4_search.json`

## Deliverables

- Search pipeline working end to end
- Ablation chart (`results/figures/phase4_ladder.png`)

## Done when

- [ ] Each added evidence source has a measured effect (positive or not)

## Log
