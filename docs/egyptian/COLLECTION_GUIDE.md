# Egyptian set — collection guide and data layout

Read `docs/ETHICS.md` first. No photo is collected before the signed consent form (`CONSENT_FORM.md`).

## Per family (as available)

| Role | Photos | Notes |
|---|---|---|
| `father`, `mother` | 2–3 recent each | different days if possible |
| `probe` (the volunteer playing the found person) | 1–2 recent | an adult son or daughter is easiest |
| `probe` childhood | 1–2 | the "old photo the family kept"; approx age at the time |
| `sibling` | 1–2 recent each | optional childhood photo too |
| parents' childhood photos | optional | enables the age-matched comparison (RQ4) |

Avoid group photos where the probe and a relative appear together; if you only have group photos, give each face
its own `photo_id` and the same `source_photo` (the evaluation drops relative faces from any source photo that
contains the probe, exactly as on FIW).

## Folder layout (all git-ignored, delete after grading)

```
data/egyptian/
├── metadata.csv
└── photos/EG07/EG07-P2_01.jpg   (one face per file is easiest; group photos are fine, the most central face is used)
```

## `metadata.csv` columns

| column | example | meaning |
|---|---|---|
| `family_id` | `EG07` | |
| `person_id` | `EG07-P2` | |
| `role` | `father` / `mother` / `probe` / `sibling` | role relative to the probe |
| `gender` | `M` / `F` | |
| `photo_file` | `photos/EG07/EG07-P2_01.jpg` | relative to `data/egyptian/` |
| `source_photo` | `EG07-S03` | same value for faces cropped from one picture |
| `approx_age` | `8` | age in this photo, best guess |
| `childhood` | `1` / `0` | 1 for old/childhood photos |
| `conditions` | `hijab;glasses;print` | free tags: `hijab`, `glasses`, `print` (photo of a print), `damaged`, `low_light` |

Template: `docs/egyptian/metadata_template.csv`. Run the evaluation with
`python scripts/eval_egyptian.py` (test only — nothing is trained or tuned on this set).
