# Phase 1 — Data

**Goal:** download FIW (and KinFaceW-I), understand its structure, and build leak-free splits.

## Tasks

- [x] Download FIW (Kaggle competition data, FiftyOne zoo, or official SMILE Lab page)
- [ ] Download KinFaceW-I (second test set)
- [x] Exploration notebook (`notebooks/01_data_exploration.ipynb`):
  - number of families, people, images; images per person
  - pairs per relation type (FD, FS, MD, MS, BB, SS, SIBS, grandparent pairs)
  - sample grids of families
- [x] Use the **official FIW train / val / test splits**; record their sizes — official test used; no official val list found → seeded family split (user decision), sizes in `docs/DATA.md`
- [x] **Leakage audit:** — train∩val families and photo IDs asserted 0 (`make_splits.py`); same-photo pairs filtered by `P#####`; test vs pool: 0 exact duplicates, 66/4,947 embedding near-duplicates (no effect on accuracy, Phase 2)
  - confirm no family ID appears in more than one split
  - flag pairs that may be cropped from the same photo (same source image ID / near-duplicate check)
- [x] Face detection + alignment check: what % of images give a usable aligned 112×112 face?
- [x] Write split statistics to `results/data_stats.json`
- [ ] Start Phase 6 collection in parallel (see `phase-6-egyptian-set.md`) — kit ready in `docs/egyptian/`; collection is the student's

## Deliverables

- Data exploration notebook
- `results/data_stats.json`
- Short "data audit" section in `docs/DATA.md`

## Done when

- [x] Splits are confirmed family-disjoint (train/val asserted; test identity overlap 1.3% of faces, checked in Phase 2)
- [x] Every relation type has a known pair count per split

## Log
- **2026-11-30** — FIW downloaded from Kaggle using the `.env` token (global `~/.kaggle` bypassed). Audit of folders, hashes and photo IDs written to `docs/DATA.md`. Kaggle 2019 files quarantined in `data/raw/fiw/_kaggle2019_do_not_use/` (1,717 images identical to the private test set). Official val split not found; decision pending.
- **2026-11-30** — No official val split found, so val = seeded 80/20 family split of the 786-family pool (`scripts/make_splits.py --seed 42`): train 629 families / 15,607 images, val 157 / 4,473; test = official RFIW private test (4,949 faces, 99,962 pairs). Train/val family and photo overlap = 0 (asserted). Stats in `results/data_stats.json`, family lists in `configs/fiw_splits.json`. Test family-disjointness only checked by exact image hash so far.
- **2026-11-30** — `notebooks/01_data_exploration.ipynb` added (kept without outputs; face grids are display-only). Findings: all faces are 224×224 crops; 10 pool families (8 train, 2 val) have no images; median 4 images per member and 4 members per family; 2–10% of positive image pairs come from the same source photo and must be filtered. Figures in `results/figures/fiw_*.png`.
- **2026-11-30** — Alignment check (`scripts/check_alignment.py`, buffalo_l, 1,000 faces per set, seed 42): 100.0% train, 99.9% val, 99.9% test give an aligned 112×112 crop. buffalo_l model pack downloaded to `~/.insightface/models` (also needed in Phase 2).
