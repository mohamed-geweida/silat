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

- [ ] Age-gap study for plain face matching (AgeDB 5/10/20/30-year protocols, FG-NET children)
- [ ] Age-matched kinship experiment: compare child vs **young** parent photo vs **old** parent photo
      (UB KinFace has young and old parent photos; FIW where ages allow)
- [ ] Score fusion:
  - simple: weighted sum with weights tuned on validation
  - learned: logistic regression over available scores, handling missing sources
- [ ] Confidence analysis: accuracy vs coverage curve ("when the model is confident, it is right X%")
- [ ] Save metrics to `results/phase5_fusion.json`

## Deliverables

- Fusion results vs each source alone
- Accuracy-vs-coverage figure
- Age-matched vs non-age-matched comparison (RQ4)

## Done when

- [ ] Clear answer to RQ4 and RQ5 with numbers

## Log
