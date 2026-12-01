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

- [x] Tri-subject evaluation (FIW T-2 protocol) — own T-2-style protocol, official T-2 lists not available
- [x] Search evaluation (FIW T-3 protocol): top-1/5/10 accuracy, mAP — own family-search protocol + T-3-style face-level mAP
- [x] Experiment ladder, each a separate row in results:
  1. one parent
  2. both parents
  3. parents + siblings
  4. + multiple photos per person
  5. + metadata filtering
- [x] Random-chance baselines for every top-k number
- [x] Ablation bar chart: top-10 accuracy for each rung of the ladder
- [x] Save metrics to `results/phase4_search.json`

## Deliverables

- Search pipeline working end to end
- Ablation chart (`results/figures/phase4_ladder.png`)

## Done when

- [x] Each added evidence source has a measured effect (positive or not)

## Log

- 2026-12-01 — Protocol (`scripts/search_eval.py`, details in `docs/DATA.md`): official T-2/T-3 lists are not in
  the Kaggle FIW copy and the official test faces are anonymised, so test = our 157 val families (user decision;
  they were used in Phase 3 for early stopping/threshold — mild reuse). Only **85** val families have an eligible
  child (both parents + ≥1 sibling with faces) → gallery 85 families, 243 eligible probes, 220 evaluated (see correction) (not ~150 families as first estimated;
  chance top-10 = 11.8%). All choices made on train families with the cosine scorer: aggregation = mean over
  photos, mean over relatives (mAP 0.556 vs ≤ 0.432 for max variants). **Strict photo rule (headline):** relative
  images from any photo that contains the probe are dropped (a found child is never in the family's photos of that
  moment); non-strict (only the probe's own photo) is a sensitivity check (+3–5 pts).
- 2026-12-01 — Tri-subject (strict, 428 triplets, same-gender negatives): cosine AUC father+mother 0.842 vs father
  only 0.782 / mother only 0.763; accuracy 75.7% at the train-chosen threshold. metric_id head 0.859.
- 2026-12-01 — Search ladder (strict, cosine; metric_id within noise of cosine, 95% CIs include 0 for mAP).
  **Corrected** (see last entry): 220 probes whose own family keeps usable evidence after the strict photo rule.

  | Rung | top-1 | top-5 | top-10 | mAP | search AUC | chance top-10 / mAP |
  |---|---|---|---|---|---|---|
  | 1 one parent | 0.191 | 0.386 | 0.500 | 0.294 | 0.794 | 0.118 / 0.059 |
  | 2 both parents | 0.336 | 0.568 | 0.664 | 0.455 | 0.864 | 0.118 / 0.059 |
  | 3 + siblings | 0.523 | 0.791 | 0.859 | 0.638 | 0.940 | 0.118 / 0.059 |
  | 4 + all photos | 0.623 | 0.836 | 0.900 | 0.725 | 0.958 | 0.118 / 0.059 |
  | 5 + gender filter | 0.700 | 0.895 | 0.946 | 0.786 | 0.957 | 0.233 / 0.101 |

  Every step helps (family-bootstrap 95% CI of the mAP gain excludes 0): both parents +0.11..+0.21, siblings
  +0.13..+0.24 (largest), all photos +0.05..+0.13, gender filter +0.04..+0.08 (halves the gallery; lift over chance
  drops from 12.3× to 7.8× mAP). Figure `results/figures/phase4_ladder.png`; numbers `results/phase4_search.json`;
  non-strict sensitivity `results/phase4_search_nonstrict.json` (rung 5 top-10 0.950, mAP 0.817).
- 2026-12-01 — Leakage checks before reporting (numbers far above the ~18% literature search mAP):
  (1) harness fairness: rung-1 search AUC 0.79 ≈ pair-level parent AUC 0.76–0.80, rung-2 0.86 ≈ tri-subject 0.84;
  (2) literature-style face-level retrieval (rank 3,094 val faces, relevant = the probe's relatives): mAP **0.146**
  strict / 0.184 non-strict, in line with ~18%. The high family-level numbers come from the easier task (85 families,
  pooled evidence, one relevant family), not leakage. Never compare family mAP with the 18% face-level figure.
  No identity duplicates: best sibling image vs probe median cosine 0.25 (same child, other photo: 0.47).
- 2026-12-01 — **Correction** (found while building the Phase 7 failure gallery): under the strict rule some
  probes' own family had no usable photo left (23/243 at rung 1, 11 at rung 2, 7 at rungs 3–4), so it scored −∞ and
  ranked last for reasons unrelated to the model, and the "both parents" step looked bigger than it is. Now only
  probes whose family keeps evidence at rung 1 are evaluated (`usable_probes`, 220 probes; same set at every rung).
  Numbers above are the corrected ones; commit da38872 had the earlier ones (e.g. rung 5 top-10 0.914).
