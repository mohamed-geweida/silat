# Phase 0 — Setup

**Goal:** a working environment on Windows + Kaggle, with the API connected and the repo ready.

## Tasks

- [x] Create a Python 3.10+ virtual environment (`python -m venv .venv`) and activate it
- [x] `pip install -r requirements.txt`
- [x] Set up Kaggle credentials yourself, following `docs/KAGGLE_SETUP.md`
- [x] Run `python scripts/check_kaggle.py` — it must report authenticated
- [x] Join the Kaggle competition *Recognizing Faces in the Wild* and accept its rules (needed to download FIW from Kaggle)
- [x] `git init`, first commit (check `.gitignore` covers `data/`, `.env`, `kaggle.json`)
- [x] (Optional) push to a **private** GitHub repo
- [x] Create a Kaggle notebook with GPU enabled to confirm the GPU quota works

## Deliverables

- Environment works locally
- `check_kaggle.py` passes
- Repo initialised with first commit

## Done when

- [x] `kaggle competitions list` runs without a 401 error
- [x] `git status` shows no credential or data files

## Log

- **2026-11-30** — `.venv` created with Python 3.11.9; requirements installed (torch 2.15.0+cpu locally, insightface 2.1, onnxruntime 1.32). `check_kaggle.py` passes: authenticated, 12 FIW competition files visible. `kaggle competitions list` runs without 401. Fixed `.gitignore` (`data/` → `data/*`) so `data/README.md` is tracked; verified data, `.env`, `kaggle.json`, `access_token`, `.venv` are ignored. First commit `4ea30df`. Remaining: confirm Kaggle GPU notebook.
- **2026-11-30** — Pushed `master` to private repo `github.com/mohamed-geweida/silat` (tracks `origin/master`).
- **2026-11-30** — Kaggle notebook with GPU accelerator confirmed working (user-verified). Kaggle API token in `.env` (`KAGGLE_API_TOKEN`) also tested: authenticates and sees FIW files. Phase 0 complete.
