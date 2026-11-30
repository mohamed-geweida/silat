# Phase 1 — Data

**Goal:** download FIW (and KinFaceW-I), understand its structure, and build leak-free splits.

## Tasks

- [ ] Download FIW (Kaggle competition data, FiftyOne zoo, or official SMILE Lab page)
- [ ] Download KinFaceW-I (second test set)
- [ ] Exploration notebook (`notebooks/01_data_exploration.ipynb`):
  - number of families, people, images; images per person
  - pairs per relation type (FD, FS, MD, MS, BB, SS, SIBS, grandparent pairs)
  - sample grids of families
- [ ] Use the **official FIW train / val / test splits**; record their sizes
- [ ] **Leakage audit:**
  - confirm no family ID appears in more than one split
  - flag pairs that may be cropped from the same photo (same source image ID / near-duplicate check)
- [ ] Face detection + alignment check: what % of images give a usable aligned 112×112 face?
- [ ] Write split statistics to `results/data_stats.json`
- [ ] Start Phase 6 collection in parallel (see `phase-6-egyptian-set.md`)

## Deliverables

- Data exploration notebook
- `results/data_stats.json`
- Short "data audit" section in `docs/DATA.md`

## Done when

- [ ] Splits are confirmed family-disjoint
- [ ] Every relation type has a known pair count per split

## Log
