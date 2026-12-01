# Phase 5 — Multi-evidence fusion

**Goal:** combine kinship evidence with face-matching evidence and age-matched comparisons.

## Evidence sources

| Source | When available | Method |
|---|---|---|
| Kinship: parents, siblings | always (families searching) | Phase 3–4 model |
| Old childhood photo vs found person | sometimes | age-invariant face matching (pretrained encoder; test on FG-NET / AgeDB age gaps) |
| **Age-matched family photos** | when family has childhood photos of parents/siblings | kinship score between faces of similar age |
| Metadata | always | hard filters |

## Tasks

- [ ] Age-gap study for plain face matching (AgeDB 5/10/20/30-year protocols, FG-NET children) — FIW proxy done (estimated ages); AgeDB/FG-NET pending (datasets not downloaded)
- [x] Age-matched kinship experiment: compare child vs **young** parent photo vs **old** parent photo — FIW proxy with estimated ages; UB KinFace pending
      (UB KinFace has young and old parent photos; FIW where ages allow)
- [x] Score fusion:
  - simple: weighted sum with weights tuned on validation
  - learned: logistic regression over available scores, handling missing sources
- [x] Confidence analysis: accuracy vs coverage curve ("when the model is confident, it is right X%")
- [x] Save metrics to `results/phase5_fusion.json`

## Deliverables

- Fusion results vs each source alone
- Accuracy-vs-coverage figure
- Age-matched vs non-age-matched comparison (RQ4)

## Done when

- [x] Clear answer to RQ4 and RQ5 with numbers (FIW proxy; to be confirmed on UB KinFace / FG-NET / Egyptian set)

## Log

- 2026-12-01 — Ages: FIW has none, so `scripts/estimate_ages.py` estimates age/gender for every pool face with
  buffalo_l `genderage` (same face as the embeddings; ~44 min on CPU; `data/embeddings/buffalo_l_pool_age.npz`).
  Estimates are noisy (±~8 years). FIW is mostly adults: median estimated age 40, only 3.1% under 18.
- 2026-12-01 — `scripts/fusion_eval.py` (strict photo rule, cosine scorer, same 85 val families / 220 probes as
  Phase 4; all choices on train families). Results `results/phase5_fusion.json`.
- 2026-12-01 — **RQ4 (age matching), FIW proxy:** child photo vs the parent photo of most similar estimated age
  (median gap 3 y) AUC **0.820** vs the parent photo with the largest gap (median 27 y) AUC **0.809**; gain 95% CI
  −0.021..+0.045 (295 child–parent pairs, 78 families) → **no measurable benefit** on FIW. Kinship AUC is nearly flat
  over estimated age gap (0.81 at 0–10 y → 0.76 at 40+ y), while same-person face matching drops from 0.97 to 0.93
  (`results/figures/phase5_age_gap.png`). Caveat: FIW "young" parent photos are still adult photos; a real test
  needs childhood photos of parents (UB KinFace, Egyptian set).
- 2026-12-01 — **RQ5 (childhood photo + kinship), FIW proxy:** the family holds an old photo of the missing child
  (here: the child's youngest-looking other photo, never the probe's source photo; median estimated gap to the
  probe photo 12.5 y), available for a seeded 50% of families (80 of 220 probes' own families).

  | Ranker (all 220 probes, gender filter on) | top-1 | top-10 | mAP |
  |---|---|---|---|
  | kinship only (Phase 4 rung 5) | 0.700 | 0.946 | 0.786 |
  | childhood photo only | 0.318 | 0.354 | 0.357 |
  | weighted sum (w = 0.25, chosen on train) | 0.732 | 0.950 | 0.804 |
  | **logistic regression [kin, photo, available]** (fit on train) | **0.823** | **0.964** | **0.867** |

  Logistic regression beats kinship alone (mAP gain 95% CI +0.045..+0.120); the weighted sum does not (−0.026..+0.067).
  When the true family has the photo, top-1 is 0.93–0.98. LR also helps probes whose family has **no** photo
  (mAP 0.771 → 0.827): its weights (photo +17.3, available −3.2) treat "this family has an old photo and it does not
  look like the found person" as evidence against that family — which the weighted sum cannot do (it drops to 0.704
  for those probes). Caveat: 97% of FIW faces are adults, so this "childhood photo" is far easier than a real one
  (literature: child face verification falls to ~71% after 8 years) → the photo's value is an upper bound here.
- 2026-12-01 — **Confidence vs coverage** (`results/figures/phase5_coverage.png`, confidence = score margin between
  rank-1 and rank-2 family): with LR fusion, the most confident 50% of probes have top-1 97.3%, 70% → 96.1%,
  all → 82.3%; top-10 is 100% up to 60% coverage.
