# Phase 0 — Setup

**Goal:** a working environment on Windows + Kaggle, with the API connected and the repo ready.

## Tasks

- [ ] Create a Python 3.10+ virtual environment (`python -m venv .venv`) and activate it
- [ ] `pip install -r requirements.txt`
- [ ] Set up Kaggle credentials yourself, following `docs/KAGGLE_SETUP.md`
- [ ] Run `python scripts/check_kaggle.py` — it must report authenticated
- [ ] Join the Kaggle competition *Recognizing Faces in the Wild* and accept its rules (needed to download FIW from Kaggle)
- [ ] `git init`, first commit (check `.gitignore` covers `data/`, `.env`, `kaggle.json`)
- [ ] (Optional) push to a **private** GitHub repo
- [ ] Create a Kaggle notebook with GPU enabled to confirm the GPU quota works

## Deliverables

- Environment works locally
- `check_kaggle.py` passes
- Repo initialised with first commit

## Done when

- [ ] `kaggle competitions list` runs without a 401 error
- [ ] `git status` shows no credential or data files

## Log

_(add notes here as tasks are completed)_
