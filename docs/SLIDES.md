# Slides outline (12 slides, ~12 minutes) — draft

1. **Title** — Silat: multi-evidence kinship search for missing children. Name, supervisor, date.
2. **The problem** — Egyptian families search with old photos of a small child; the found person is years older.
   Child face matching collapses over years (~71% after 8 years).
3. **Idea** — compare the found person with the family's *current* faces (parents, siblings), plus any old photo.
   Output = shortlist of candidate families to check; DNA confirms.
4. **Data and rules** — FIW (786 families + official test), family-disjoint split, no same-photo pairs, quarantined
   leaky 2019 files, test-overlap check.
5. **Pipeline** — detect → align → frozen ArcFace → kinship score → family score → filters → fusion.
6. **RQ1–RQ2 verification** — 75.8% → 76.4% (chance 50%); figure `phase7_per_relation.png`; "training adds little,
   evidence adds a lot".
7. **RQ3/RQ6 evidence ladder** — figure `phase4_ladder.png`: top-10 50% → 66% → 86% → 90% → 95%.
8. **Is it too good?** — leakage checks: fair harness, face-level mAP 0.146 ≈ literature 18%; different task.
9. **RQ4/RQ5 age and childhood photo** — `phase5_age_gap.png`: kinship flat over age, face matching drops;
   LR fusion mAP 0.786 → 0.867.
10. **Confidence** — `phase5_coverage.png`: confident half → 97% top-1.
11. **Egypt (RQ7) + ethics** — consent kit, test-only protocol; shortlist not verdict, bias, misuse, deletion.
12. **Demo + conclusion** — live Gradio demo (`scripts/demo_app.py`); headline sentence; next steps
    (Egyptian set, KinFaceW-I, encoder fine-tuning).

Headline: *"With both parents, siblings, several photos and a gender filter, the true family is in the top 10 in 95%
of searches over 85 FIW families — about 4× the 23% chance level — and for the most confident half of searches it ranks
the true family first 95% of the time (97% when an old photo of the child is fused in)."* (FIW val families, own protocol.)
