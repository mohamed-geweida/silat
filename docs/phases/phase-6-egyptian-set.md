# Phase 6 — Egyptian family test set

**Goal:** test whether the system works on Egyptian families. This is the project's original contribution.

> ⚠️ Start **collecting** during Phase 1. Recruiting families and getting consent takes weeks.

## Target

- 20–30 families (more is better, quality over quantity)
- Per family, as available:
  - father and mother: 2–3 recent photos each
  - the "probe" child (a volunteer playing the found person): 1–2 recent photos
  - siblings: 1–2 photos each
  - **childhood photos** of the probe child and of parents/siblings at similar ages (scans or phone photos of prints)
  - approximate age in each photo, gender

## Protocol

- [ ] Get approval from your supervisor (and ethics committee if your university requires it)
- [x] Prepare a one-page consent form in Arabic and English (see `docs/ETHICS.md`); every adult signs, parents sign for minors — draft in `docs/egyptian/CONSENT_FORM.md`, needs supervisor review
- [ ] Prefer adult volunteers (university students + their parents/siblings)
- [ ] Collect via a private channel; never post photos publicly
- [ ] Store only in `data/egyptian/` (git-ignored), with IDs instead of names
- [ ] Record metadata in `data/egyptian/metadata.csv` (family_id, person_id, role, approx_age, photo_id) — schema + template in `docs/egyptian/`
- [ ] Note special conditions: hijab, glasses, old/damaged prints, photo of a photo

## Evaluation

- [ ] Run the best Phase 5 pipeline unchanged (test only — no training or tuning)
- [ ] Gallery = all Egyptian families (optionally mixed with FIW families as distractors)
- [ ] Report verification accuracy, top-k search accuracy, and compare with FIW
- [ ] Sub-analyses where sample size allows: hijab vs not, old print vs digital, age-matched vs not

## Deliverables

- Egyptian results table vs FIW
- Honest discussion of sample size and limitations

## After grading

- [ ] Delete all volunteer photos and embeddings, and tell volunteers it is done

## Log

- 2026-12-01 — Prepared (no volunteer data exists yet; collection, consent and supervisor approval are the
  student's tasks):
  - `docs/egyptian/CONSENT_FORM.md` — bilingual (Arabic/English) consent form covering every item of the
    `docs/ETHICS.md` checklist; draft, review with the supervisor before use.
  - `docs/egyptian/COLLECTION_GUIDE.md` + `metadata_template.csv` — what to collect, folder layout, CSV schema
    (adds `gender`, `source_photo`, `childhood`, `conditions` to the planned columns).
  - `scripts/eval_egyptian.py` — test-only evaluation with every choice fixed on FIW: buffalo_l + same alignment,
    cosine kinship, Phase 2 threshold, Phase 4 family score, Phase 5 logistic-regression fusion weights, strict
    photo rule. Reports verification (parent/sibling AUC, balanced accuracy at the FIW threshold), the search
    ladder 1–6 with chance, and top-10 by condition tag (hijab, print, …). Embeddings cached inside
    `data/egyptian/` so deleting that folder deletes everything.
- 2026-12-01 — Pipeline test only (not a result): `scripts/make_egyptian_dryrun.py` formats the 85 FIW val
  families as an Egyptian `metadata.csv` (youngest-looking photo of the probe as its childhood photo); the script
  runs end to end (~8 min CPU, then cached): parent AUC 0.83, sibling AUC 0.88. Families whose relative photos all
  share a source photo with the probe are not evaluated (same rule as Phase 4; 10 of 85 in the dry run) and are listed
  in the output; any run outside `data/egyptian/` is flagged `"dry_run": true` so it can never be reported as RQ7.
  Dry-run ladder top-10 (75 probes): 0.57 → 0.75 → 0.85 → 0.85 → 0.92 → 0.97 with the childhood photo (top-1 0.91).
  Not comparable with Phase 4 (different probe photos; the "childhood" photo is the youngest-looking FIW photo).
- Still to do (student): supervisor/ethics approval, recruit 20–30 families, signed forms, collect into
  `data/egyptian/`, run `python scripts/eval_egyptian.py`, then delete everything after grading.
