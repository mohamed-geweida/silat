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

- Families / people / images per split:
- Pairs per relation per split:
- Family overlap check:
- Same-photo pair check:
- Alignment success rate:
