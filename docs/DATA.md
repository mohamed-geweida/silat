# Data

## Datasets

| Dataset | Use | Size | Access | Notes |
|---|---|---|---|---|
| **FIW** (Families in the Wild) | Train + main test | 26,642 images, 978 families, 11 relations | Kaggle competition *Recognizing Faces in the Wild* (`recognizing-faces-in-the-wild`), FiftyOne zoo (`fiw`), or SMILE Lab site | MIT licence; official test labels are public |
| **KinFaceW-I** | Second test (cross-dataset) | 533 kin pairs, 1,066 images | Request from authors' site | Mainly Caucasian subjects |
| KinFaceW-II | Do **not** use as main test | 1,000 pairs | Same | Positive pairs cropped from the same photo → inflated scores |
| **UB KinFace** | Age-matched experiment (Phase 5) | 600 images, 400 pairs | Authors' site | Young and old photos of parents |
| TSKinFace | Optional tri-subject test | — | Authors' site | Father–mother–child triplets |
| **FG-NET** | Childhood-photo / age-gap study | 1,002 images, 82 people, ages 0–69 | Public mirrors | Many childhood photos |
| **AgeDB** | Age-gap study | 16,488 images, 568 people | Request from authors | 5/10/20/30-year protocols |
| **Egyptian set** (ours) | Test only | 20–30 families | Consented volunteers | See Phase 6 |

## Folder layout (all git-ignored)

```
data/
├── raw/            original downloads (fiw/, kinfacew1/, ubkin/, fgnet/, agedb/)
├── aligned/        112×112 aligned face crops
├── embeddings/     cached embeddings per split and encoder
└── egyptian/       volunteer photos + metadata.csv (delete after grading)
```

## Split rules

1. Use official FIW splits; splits are **family-disjoint**.
2. Never put two faces from the same original photo into an evaluation pair.
3. Thresholds and fusion weights are chosen on validation only.
4. The Egyptian set is test-only.

## Download (once Kaggle is configured)

```bash
# after joining the competition on kaggle.com and accepting its rules
kaggle competitions download -c recognizing-faces-in-the-wild -p data/raw/fiw
```

Alternative: `fiftyone` zoo dataset `fiw`.

## Data audit (fill in during Phase 1)

### What the Kaggle download contains (`data/raw/fiw/`, 2026-11-30)

macOS junk (`._*`, `.DS_Store`, 30,465 files) was deleted after unzipping. Counts are real `.jpg` files.

| Folder | What it is | Images | Families | Use |
|---|---|---|---|---|
| `train-faces/` | Labelled faces, `F####/MID#/P#####_face#.jpg` | 20,080 | 786 | Train + val pool (candidate) |
| `test-public-faces/` | Same 786 families: 20,071 identical images + 472 extra (80 families) − 9 | 20,726 (20,543 unique) | 786 | Alternative pool; 2 images identical to private test |
| `test-public-lists/` | `p1,p2` member-level pairs per relation, **positives only** (no label column, despite the README) | 6,433 pairs | — | Positive pairs; negatives must be sampled |
| `test-private-faces/` | Blind test faces `face#.jpg` | 4,949 (4,921 unique) | unknown (anonymised) | **Test** |
| `test-private-lists/` + `-labels/` | 11 relation lists, balanced 50/50 kin/non-kin, labels given | 99,962 pairs | — | **Test** |
| `_kaggle2019_do_not_use/` | 2019 Kaggle competition `train/`, `test/`, `test-faces/`, `train_relationships.csv`, `sample_submission.csv` | — | 470 (train) | **Quarantined: leaks the test set** |

**Why the 2019 files are quarantined:** MD5 hashes show 1,717 images in the 2019 `train/` are byte-identical
to private test faces, and 104 of its 470 families are outside the 786-family pool. Training on it would
leak test families. `test/` and `test-faces/` have no public labels. Do not use anything in that folder.

- Pool vs private test exact duplicates: `train-faces` 0, `test-public-faces` 2. Zero exact duplicates is
  necessary but does not prove the test set is family-disjoint; re-check with embedding near-duplicates in Phase 2.
- Photo IDs (`P#####`): 8,625 in the pool, none shared between families → same-photo filter for train/val pairs
  = "never pair two faces with the same `P#####`". Not possible on the anonymised test faces.
- Official val split: not found in the competition data, the FIW_KRT GitHub repo or the FIW project pages
  (searched 2026-11-30).

### Splits (`scripts/make_splits.py --seed 42`, family lists in `configs/fiw_splits.json`)

Val is **our own** seeded 80/20 family split of the 786-family pool (no official val list was found).
Test is the **official** RFIW private test, so test numbers compare with published work.

- Families / people / images per split: train 629 / 3,185 (3,115 with images) / 15,607 · val 157 / 780 (766) / 4,473 ·
  test: 4,949 anonymised faces.
- Pairs per relation per split: full table in `results/data_stats.json`. Train/val counts are listed **positive**
  member pairs; test pairs are balanced 50/50. `fd` test labels ship with one stray trailing `1` (dropped).

  | Relation | bb | fd | fs | gfgd | gfgs | gmgd | gmgs | md | ms | sibs | ss |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | Train positives | 440 | 758 | 821 | 150 | 135 | 137 | 122 | 759 | 795 | 745 | 385 |
  | Val positives | 83 | 178 | 179 | 26 | 27 | 19 | 24 | 199 | 177 | 168 | 106 |
  | Test pairs | 18,196 | 15,040 | 18,166 | 838 | 1,588 | 952 | 1,470 | 14,394 | 14,806 | 9,716 | 4,796 |

- Family overlap check: train ∩ val = 0 families (asserted). Pool vs test: 0 identical images in `train-faces`;
  embedding check (Phase 2): 66 test faces (1.3%) are near-duplicates of pool faces; removing their pairs changes accuracy by 0.02 pts (`results/test_leakage_check.json`).
- Same-photo pair check: train ∩ val = 0 shared photo IDs (asserted). Within a split, never pair two faces with
  the same `P#####`. Of all positive image pairs, 2–10% per relation (train 3–10%, val 0–7%) come from the same
  source photo → these must be filtered out (`notebooks/01_data_exploration.ipynb`, section 4).
- Other findings: all faces are 224×224 crops (pool and test); 10 pool families (8 train, 2 val) have empty
  folders; median 4 images per member and 4 members per family; train/val distributions look alike
  (`results/figures/fiw_images_members.png`).
- Alignment success rate (`scripts/check_alignment.py`, insightface `buffalo_l` detector, 64 px padding,
  score ≥ 0.5, seed 42, 1,000 random faces per set): train 100.0%, val 99.9%, test 99.9%; median detector
  score 0.84; 0–3 images per 1,000 contain a second face (the most central one is used). ~25 ms/image on CPU.
  Results in `results/alignment_check.json`.

### Phase 4 search protocol (`scripts/search_eval.py`, our own — no official T-2/T-3 lists in the Kaggle copy)

- Roles from the public relation lists: `fd/fs/md/ms` give each child's father/mother and everyone's gender;
  `bb/ss/sibs` give siblings. No ages exist in FIW, so only a **gender** metadata filter is simulated.
- Test = val families (85 of 157 have an *eligible* child: faces for the child, both parents and ≥ 1 sibling);
  tune = train families (cosine scorer only, since the Phase 3 head was trained on them). Seed 42.
- Each gallery family declares one eligible child as missing (seeded); its evidence is that child's parents and
  siblings, never the child. Probe = every eligible val child, one photo (seeded); its own family declares it.
- Strict photo rule (headline): drop relative faces from any photo that contains the probe. 235 of 243 probes
  have a sibling face cropped from a group photo that also contains the probe. Probes whose own family has no
  usable evidence left after this rule (23) are not evaluated.
- Family score = mean over relatives of (mean over that relative's photos of cosine with the probe).
- Metrics: top-1/5/10, mAP (one relevant family → AP = 1/rank), search AUC, exact chance for the gallery size,
  family-bootstrap 95% CIs. Also a literature-style face-level retrieval mAP for comparison with published numbers.
