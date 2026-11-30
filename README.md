# Silat (صِلة) — Finding Missing Children Through Family Resemblance

**Silat** means "bond / family tie" in Arabic. This is a computer vision course project that ranks
searching families by how likely they are to be related to a found person, using face images of
parents, siblings, old childhood photos and age-matched family photos.

> The system produces a **shortlist for human volunteers**. It never declares a match.
> Identity is always confirmed by DNA and by the authorities.

## The problem

Egypt's largest missing-children effort is a volunteer Facebook initiative (Atfal Mafkoda) with
millions of followers and the largest photo database of missing children in the country. Cases can
take decades to solve. Volunteers compare faces by eye, and a child's old photo is often useless
because the child was a baby or many years have passed.

Face recognition degrades sharply on children across years, and is worst for children who went
missing at ages 3–5. **Parents' faces, however, barely change.** Silat uses family resemblance
(kinship) plus every other photo a family has to narrow the search.

## Core idea: multi-evidence kinship search

```
found person's face
        │
        ▼
 ┌──────────────────────── evidence per searching family ────────────────────────┐
 │ parents' faces │ siblings' faces │ age-matched family photos │ old child photo │
 └───────────────────────────────────────────────────────────────────────────────┘
        │                    + metadata filters (gender, age range, dates)
        ▼
 fused kinship score per family  ──►  ranked top-10 list for volunteers  ──►  DNA confirms
```

## Inputs and outputs

| Task | Input | Output |
|---|---|---|
| Verification | 2 faces (relative + found person) | kinship score 0–1 |
| Tri-subject | father + mother + found person | kinship score 0–1 |
| Search | found person + gallery of families | ranked list of families |

## Data

- **Training / main benchmark:** Families in the Wild (FIW), ~1,000 families, 11 relation types, MIT licence.
- **Second test:** KinFaceW-I.
- **Childhood-photo part:** FG-NET, AgeDB.
- **Original contribution:** a small, consented **Egyptian family test set** (test only, never training).

See [docs/DATA.md](docs/DATA.md).

## Plan

The work is split into 8 phases — see [docs/PLAN.md](docs/PLAN.md).

## Repository layout

```
silat/
├── CLAUDE.md            instructions for Claude Code working in this repo
├── README.md
├── docs/
│   ├── PLAN.md          phase overview + status
│   ├── phases/          one file per phase
│   ├── RESEARCH.md      background, numbers, references
│   ├── DATA.md          datasets, splits, Egyptian set protocol
│   ├── ETHICS.md        privacy, consent, risks
│   └── KAGGLE_SETUP.md  connecting your Kaggle account
├── configs/             experiment configs
├── data/                local data (git-ignored)
├── notebooks/           exploration + Kaggle notebooks
├── results/             metrics, figures (small files only)
├── scripts/             CLI scripts (e.g. check_kaggle.py)
└── src/silat/           project package
```

## Quick start

1. Set up Kaggle credentials: [docs/KAGGLE_SETUP.md](docs/KAGGLE_SETUP.md)
2. `pip install -r requirements.txt`
3. `python scripts/check_kaggle.py`
4. Open Claude Code in this folder and start with Phase 0.
