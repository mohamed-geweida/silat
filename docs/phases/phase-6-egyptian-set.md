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
- [ ] Prepare a one-page consent form in Arabic and English (see `docs/ETHICS.md`); every adult signs, parents sign for minors
- [ ] Prefer adult volunteers (university students + their parents/siblings)
- [ ] Collect via a private channel; never post photos publicly
- [ ] Store only in `data/egyptian/` (git-ignored), with IDs instead of names
- [ ] Record metadata in `data/egyptian/metadata.csv` (family_id, person_id, role, approx_age, photo_id)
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
