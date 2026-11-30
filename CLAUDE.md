# CLAUDE.md — Silat

Context and rules for Claude Code working in this repository.

## What this project is

Silat is an academic computer vision project: **multi-evidence kinship search for missing
children**. Given a found person's face and a gallery of searching families, rank the families
using parents' faces, siblings' faces, age-matched family photos, an old childhood photo (if any),
and simple metadata filters. Output is a ranked shortlist for human volunteers; DNA confirms.

Read these before doing substantial work:
- `docs/PLAN.md` — phases and current status (update the status table when a phase changes)
- `docs/phases/phase-N-*.md` — the detailed plan for the phase being worked on
- `docs/DATA.md` — datasets and split rules
- `docs/ETHICS.md` — non-negotiable privacy rules

## Working style

- Work **one phase at a time**. Before starting a phase, read its file and confirm the tasks.
- When finishing a task, tick it in the phase file and add a short note under "Log".
- Prefer small, reviewable changes. Explain results in plain language with the numbers.
- Every experiment writes its metrics to `results/` (CSV or JSON) with the config that produced it.
- Set random seeds everywhere and record them.

## Compute

- The user's main GPU is **Kaggle Notebooks** (free GPU quota). Heavy training runs there.
- Local machine is Windows (`D:\4- Projects\silat`). Keep scripts cross-platform (use `pathlib`).
- Use the Kaggle API (`kaggle` CLI / `kagglehub`) to download data and push/pull notebooks.

## Evaluation rules (do not break these)

1. **No family overlap** between train, validation and test. Split by family ID, never by image or pair.
2. **No same-photo pairs** in evaluation (faces cropped from one picture leak lighting/camera cues).
3. Report results on the **official FIW splits** so they compare with published work.
4. Balanced positive/negative pairs for verification; report per-relation accuracy (FD, FS, MD, MS, sibs, grandparents).
5. For search, report **top-1, top-5, top-10 accuracy and mAP**, plus random-chance baselines.
6. Never tune on the test set. Use validation for all choices.
7. The Egyptian family set is **test-only**. Never train or tune on it.

Realistic targets (from literature): FIW verification ≈ 78–80%, tri-subject ≈ 79%, search mAP ≈ 18%.
Results far above these on FIW almost certainly mean leakage — investigate before reporting.

## Privacy and security (non-negotiable)

- Never commit data, face images, embeddings of real people, or credentials.
- `kaggle.json`, `access_token`, `.env` must never be read aloud, printed, logged or committed.
- Egyptian volunteer photos live only in `data/egyptian/` (git-ignored) and are deleted after grading.
- No scraping of real missing-children pages or social media. Use only public research datasets and
  consented volunteers.
- The system output is always worded as "candidates to check", never "match found".

## Tech defaults

- Python 3.10+, PyTorch, `insightface` / ArcFace-style pretrained face encoder (frozen at first).
- Face detection + 5-point alignment to 112×112 crops before embedding.
- Cache embeddings to disk (`data/embeddings/`) so experiments are fast.
- Plots with matplotlib; keep figures in `results/figures/`.

## Commands

- `python scripts/check_kaggle.py` — verifies Kaggle credentials and data access.
