# Phase 7 — Analysis, demo and report

**Goal:** turn the results into a clear story, a working demo and a strong report.

## Tasks

- [x] Results tables (per phase) consolidated into one `results/summary.md`
- [x] Key figures (FIW vs Egyptian pending the Egyptian set):
  - per-relation accuracy (baseline vs trained)
  - evidence ladder (top-10 accuracy as evidence is added)
  - accuracy vs age gap (face matching) vs kinship (flat over time)
  - accuracy vs coverage (confidence)
  - FIW vs Egyptian results
- [x] Failure-case gallery (with public FIW images only; never volunteer photos without consent)
- [x] Demo: upload a "found person" photo + a small gallery of FIW families → ranked list with scores
      (Streamlit or Gradio). Wording: "candidates to check", never "match".
- [x] Report sections: problem, related work, data, method, experiments, results, Egypt study,
      ethics & limitations, conclusion
- [ ] Slides + rehearsal

## Done when

- [ ] Every research question RQ1–RQ7 has an answer with numbers — RQ1–RQ6 done (RQ4–RQ5 as FIW proxy); RQ7 needs the Egyptian set
- [x] Ethics and limitations section written

## Log

- 2026-12-01 — `scripts/make_summary.py` → `results/summary.md`: every number read from `results/*.json`.
- 2026-12-01 — Figures: `phase7_per_relation.png` (new, `scripts/make_figures.py`), `phase4_ladder.png`,
  `phase5_age_gap.png`, `phase5_coverage.png`. FIW-vs-Egypt figure pending the Egyptian set.
- 2026-12-01 — Failure gallery: `data/private_figures/failure_cases.png` (FIW faces → git-ignored, not committed).
  The six worst searches are all young-child probe photos vs adult relatives, often with sunglasses, head turns or
  old prints.
- 2026-12-01 — Demo: `python scripts/demo_app.py` (Gradio, local only, http://127.0.0.1:7860). Gallery = the 85 val
  families; upload a photo, optional gender filter, shortlist with scores + top-5 thumbnails; wording "candidates to
  check" + DNA disclaimer. Checked: UI loads; with the declared missing child's own photo (never part of the gallery
  evidence) for 20 families, its family ranks first 13/20 and top-10 18/20 (demo does not apply the strict photo rule).
  `gradio` added to requirements.txt.
- 2026-12-01 — Drafts: `docs/REPORT.md` (all sections; Egypt study marked TODO) and `docs/SLIDES.md` (12-slide
  outline + headline sentence). Slides themselves and rehearsal are the student's.
