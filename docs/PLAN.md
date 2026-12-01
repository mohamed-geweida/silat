# Silat — Project Plan

The project is split into 9 phases. Each phase has its own file in `docs/phases/` with goals,
tasks, deliverables and a "done when" checklist.

| # | Phase | Goal | Main deliverable | Est. time | Status |
|---|---|---|---|---|---|
| 0 | [Setup](phases/phase-0-setup.md) | Environment, Kaggle API, repo | Working env + `check_kaggle.py` passes | 2–3 days | ✅ Done |
| 1 | [Data](phases/phase-1-data.md) | Download, audit and understand FIW | Data audit notebook + split report | 1 week | 🟡 Done except KinFaceW-I (request from authors) |
| 2 | [Baseline](phases/phase-2-baseline.md) | Pretrained face embeddings, no training | Baseline verification results | 1 week | ✅ Done |
| 3 | [Kinship model](phases/phase-3-kinship-model.md) | Train a kinship head on FIW | Trained model + per-relation results | 1.5 weeks | 🟡 Trained (KinFaceW-I test pending) |
| 4 | [Tri-subject & search](phases/phase-4-search.md) | Both parents, siblings, top-k search, filters | Search results (top-k, mAP) | 1.5 weeks | ✅ Done (own protocol) |
| 5 | [Multi-evidence fusion](phases/phase-5-fusion.md) | Add childhood photo + age-matched photos, fuse scores | Fusion results + ablation chart | 1.5 weeks | ✅ Done (FIW proxy; age datasets pending) |
| 6 | [Egyptian test set](phases/phase-6-egyptian-set.md) | Collect consented families, evaluate | Egyptian results vs FIW | 2 weeks (start collecting early!) | 🟡 Kit + eval script ready; collection pending |
| 7 | [Report & demo](phases/phase-7-report.md) | Analysis, demo, write-up, slides | Final report + demo | 1.5 weeks | 🟡 Drafts, demo, summary done; Egypt results + slides pending |
| 8 | [Accuracy improvements](phases/phase-8-improvements.md) | Raise accuracy without new data | `results/phase8_*.json` | ~1 week | 🟡 Stage A done (flip TTA + learned family score kept, s-norm dropped); Stage B done (fine-tuned last stage: test 82.3% / AUC 0.905); Stage C pending |

Total: roughly 10–12 weeks. Phase 6 **collection** should start in parallel with Phase 1,
because finding families and getting consent takes the longest.

## Research questions

1. **RQ1 — Baseline:** how well do off-the-shelf face embeddings capture kinship on FIW?
2. **RQ2 — Learning:** how much does a trained kinship model improve over the baseline, per relation?
3. **RQ3 — More relatives:** how much do both parents and siblings improve over one parent?
4. **RQ4 — Age matching:** does comparing faces photographed at similar ages beat comparing child vs adult parent?
5. **RQ5 — Fusion:** does combining kinship with an old childhood photo beat either alone?
6. **RQ6 — Search:** with filtering and all evidence, how often is the true family in the top 10?
7. **RQ7 — Egypt:** does performance hold on Egyptian families?

## Headline result we aim for

> "With multiple family photos and simple filtering, the true family appears in the top 10 in X% of
> cases — Y times better than chance — and the model's high-confidence predictions are right Z% of the time."

Realistic expectations: FIW verification ≈ 70–78%; search is much harder than verification.
Top-10 with filtering and full evidence is where high numbers (possibly 90%+) are honestly reachable.

## Milestones

- **M1 (end of Phase 2):** baseline numbers — enough for a progress presentation.
- **M2 (end of Phase 4):** search pipeline working end to end.
- **M3 (end of Phase 6):** all results in.
- **M4 (end of Phase 7):** submission.
