# Silat: multi-evidence kinship search for missing children — report draft

> Draft written from the logged results (`results/summary.md`, `docs/phases/*`). Every number below comes from a
> file in `results/`. Sections marked **TODO (student)** need data or input only the student can provide.

## 1. Problem

In Egypt, families of missing children search largely through volunteer initiatives that share photos online
(`docs/RESEARCH.md`). When a person is found years later, the photo the family kept shows a small child, while the
found person is a teenager or adult. Plain face matching degrades sharply over such gaps (child verification falls
to ~71% after 8 years). Silat asks a different question: given the found person's face, **which searching families
look most like their relatives?** Parents and siblings are photographed *now*, so their resemblance does not age away.
The output is a ranked shortlist of **candidate families to check** for human volunteers; only DNA confirms.

Research questions: RQ1 baseline kinship from face embeddings; RQ2 gain from training; RQ3 gain from more
relatives; RQ4 age-matched photos; RQ5 fusing a childhood photo with kinship; RQ6 top-10 search with all evidence;
RQ7 performance on Egyptian families.

## 2. Related work

Families in the Wild (FIW; 1,000 families, 11 relation types) and its RFIW challenges define verification (T-1),
tri-subject (T-2) and search (T-3); published state of the art is about 78–80% verification, ~79% tri-subject and
~18% search mAP. ArcFace-style encoders won RFIW 2020. "Same-photo" pairs inflate kinship results, which is why
KinFaceW-II is avoided and why we filter by source photo. Child face recognition across years and age-progression
work (CLF, YFA) motivate kinship as a complement to face matching. Sources: `docs/RESEARCH.md`.

## 3. Data

- **FIW** (Kaggle *Recognizing Faces in the Wild* copy): 786-family labelled pool (20,080 faces) and the official
  private test (4,949 anonymised faces, 99,962 balanced pairs). The 2019 competition files were quarantined because
  1,717 of their images are identical to test faces.
- **Split:** seeded 80/20 *family-disjoint* split of the pool (629 train / 157 val families, seed 42); test = official.
- **Leakage controls:** no family or source-photo overlap between train and val; no pairs from the same source photo;
  66 of 4,947 test faces are near-duplicates of pool faces (expected by chance ≈ 5) — removing them changes test
  accuracy by < 0.1 pt; thresholds and choices only on validation / train.
- **Search protocol (ours):** the Kaggle copy has no official T-2/T-3 lists and the test faces are anonymised, so
  search is evaluated on the 157 val families (85 have a child with both parents and a sibling → gallery of 85
  families, 220 probes). Strict photo rule: relatives' faces from *any* photo that contains the probe are dropped.
- **Ages:** FIW has none; Phase 5 uses buffalo_l age *estimates* (median 40 years, only 3% under 18).
- **Not yet available:** KinFaceW-I, UB KinFace, FG-NET, AgeDB (request from authors) and the Egyptian volunteer set.

## 4. Method

1. Detect and align every face (insightface buffalo_l, 64 px padding, most central face, 5-point `norm_crop` to
   112×112; 99.9–100% success). Embed with frozen ArcFace (`w600k_r50`), L2-normalised, cached.
2. **Pair score:** cosine similarity (Phase 2). **Trained head** (Phase 3): a 512×512 projection *initialised to the
   identity* with an ‖W − I‖² penalty, trained on train-family pairs; heads trained from scratch memorised the
   ~3,000 training identities and lost to cosine.
3. **Family score** (Phase 4): mean over relatives of the mean cosine over each relative's photos (chosen on train
   families over max-based variants), optional gender filter.
4. **Fusion** (Phase 5): logistic regression over [kinship family score, childhood-photo score, photo available],
   fit on train families; ranks families even when only some have an old photo.
5. **Confidence:** score margin between the first and second family; used for accuracy-vs-coverage.
6. **Accuracy improvements** (Phase 8): flip test-time augmentation, a learned family score (logistic regression over
   per-family features) and **fine-tuning the last ResNet stage** of the encoder on train-family kin pairs (symmetric
   InfoNCE, other families as negatives, never the same source photo). See the Phase 8 results below.

## 5. Experiments and results

### RQ1–RQ2: verification (official FIW test)

Frozen ArcFace cosine: **75.8% accuracy, AUC 0.839** (chance 50%; mean over relations 71.8%). Trained head
(`metric_id`, chosen on val): **76.4%, AUC 0.845**; val AUC gain +0.010 (95% CI +0.007..+0.014). Siblings are
easiest (brother–brother 87.6%), grandparents hardest (60–66%). Figure: `results/figures/phase7_per_relation.png`.
*Answer:* off-the-shelf face embeddings already capture most of the kinship signal; a head on frozen embeddings adds
about half a point. Fine-tuning the encoder is the remaining lever, and it is the one that works (Phase 8 below).

### RQ3 + RQ6: evidence ladder (search, strict, 85-family gallery)

| Evidence | top-1 | top-10 | mAP | chance top-10 |
|---|---|---|---|---|
| one parent, one photo | 0.191 | 0.500 | 0.294 | 0.118 |
| both parents | 0.336 | 0.664 | 0.455 | 0.118 |
| + siblings | 0.523 | 0.859 | 0.638 | 0.118 |
| + all photos | 0.623 | 0.900 | 0.725 | 0.118 |
| + gender filter | 0.700 | 0.946 | 0.786 | 0.233 |
| + childhood photo (LR fusion, 50% of families have one) | 0.823 | 0.964 | 0.867 | 0.233 |

Every step's gain is significant (family bootstrap). Siblings are the largest single gain. Tri-subject: both
parents AUC 0.842 vs one parent 0.76–0.78. Figure: `results/figures/phase4_ladder.png`.
*Sanity checks:* the harness is fair (rung-1 search AUC 0.79 ≈ pair-level parent AUC), and a literature-style
face-level retrieval gives mAP 0.146 — in line with the published ~18%. The high family-level numbers come from the
easier, more realistic task (one relevant family among 85, pooled evidence), not from leakage, and must not be
compared with face-level mAP.

### RQ4: age matching (FIW proxy)

Child vs parent photo of similar estimated age AUC 0.820 vs largest age gap 0.809 (gain CI −0.021..+0.045):
**no measurable benefit on FIW**. Kinship AUC is almost flat over age gap (0.81 → 0.76 at 40+ years), while same-person
matching falls 0.97 → 0.93 (`results/figures/phase5_age_gap.png`). Limitation: FIW "young" photos are adults.

### RQ5: childhood photo + kinship (FIW proxy)

Logistic-regression fusion raises mAP from 0.786 to **0.867** (CI +0.045..+0.120); a fixed weighted sum does not
help significantly. LR also helps when the true family has *no* photo, because a family whose old photo clearly does
not resemble the found person is pushed down. Upper bound: the FIW "childhood photo" is mostly an adult photo
(median estimated gap 12.5 years).

### Confidence

With LR fusion, the most confident 50% of searches have the true family at rank 1 in 97.3% of cases (all searches:
82.3%); top-10 is 100% up to 60% coverage (`results/figures/phase5_coverage.png`).

### Failure cases

The worst-ranked searches (`data/private_figures/failure_cases.png`, kept out of git) are all photos of **young
children** compared with adult relatives, often with sunglasses, strong head turns, or old low-quality prints —
exactly the hard case the project targets, and a reason to prefer recent photos of the found person.

### Phase 8: accuracy improvements (flip, learned family score, fine-tuned encoder)

Same rules as before: every choice on validation, a step is kept only if its validation gain has a 95% family-bootstrap
confidence interval that excludes 0, and the official test is scored once. Seed 42 (`docs/phases/phase-8-improvements.md`,
`results/phase8_*.json`).

| Step | Validation result | Verdict |
|---|---|---|
| Flip test-time augmentation | verification AUC 0.8060 → 0.8084, gain CI [+0.0009, +0.0041] | kept (small but real) |
| Cohort s-norm | AUC 0.8084 → 0.8044, CI [−0.0071, −0.0005] | dropped (slightly worse) |
| Learned family score | search rung-5 mAP 0.800 → 0.877, gain CI [+0.038, +0.116] | kept |
| Fine-tuned encoder | verification AUC 0.808 → 0.906, gain CI [+0.087, +0.112] | kept |

**Verification, official FIW test (99,962 pairs, run once):**

| Encoder | Accuracy | AUC |
|---|---|---|
| Frozen ArcFace, cosine (Phase 2) | 75.8% | 0.839 |
| + flip test-time augmentation | 76.1% | 0.842 |
| **Fine-tuned last stage + flip** | **82.3%** | **0.905** |

Per relation, fine-tuning lifts the parent–child pairs most (father–daughter 69.5 → 80.2%, father–son 72.9 → 81.6%,
mother–daughter 75.9 → 83.0%, mother–son 74.5 → 83.4%) and grandparent pairs from 58–67% to 65–74%; brother–brother
stays at 87.3%. The kinship head from Phase 3 (+0.5 pt) is superseded.

**Search (85 validation families, strict photo rule, rung 5 = all evidence + gender filter):**

| Scorer | top-1 | top-10 | mAP |
|---|---|---|---|
| Phase 4 cosine | 0.700 | 0.946 | 0.786 |
| flip, cosine | 0.709 | 0.941 | 0.800 |
| flip + learned family score | 0.818 | 0.959 | 0.877 |
| fine-tuned, cosine | 0.795 | 0.977 | 0.861 |
| fine-tuned + learned family score | 0.818 | 0.982 | 0.876 |

The fine-tuned cosine alone beats the flip cosine (mAP gain CI [+0.024, +0.097]). Adding the learned family score on top
gives no further significant gain (CI [−0.030, +0.027]): fine-tuning already captures what the learned score was adding.

**Robustness.** The first run is not a one-seed accident: a second seed and a lower learning rate give the same ceiling.

| Run | best val AUC | test accuracy | test AUC | search top-1 / top-10 / mAP |
|---|---|---|---|---|
| seed 42, lr 1e-5 | 0.906 | 82.3% | 0.905 | 0.795 / 0.977 / 0.861 |
| seed 7, lr 1e-5 | 0.908 | 82.1% | 0.905 | 0.800 / 0.986 / 0.863 |
| seed 42, lr 3e-6 | 0.906 | 82.3% | 0.905 | 0.795 / 0.968 / 0.859 |

The lower rate peaks later and more smoothly but stops at the same accuracy, so the limit looks like the data (about
3,000 training identities), not the optimiser. Seed 7 with lr 3e-6 was not run (the Kaggle competition data failed to
mount twice).

**Leakage check.** 82% is above the 78–80% in the literature, so the test was checked for overlap: 79 of 4,947 test
faces (1.6%, about 11 families) are near-duplicates of pool faces, close to the frozen encoder's 66 (1.3%). Accuracy
without pairs touching them is 82.2%, and validation (disjoint families) and test AUC agree (0.906 / 0.905). The check
was done for the first run only.

*Caveats:* search has no held-out set (the gallery is the validation families that also make the keep/drop choices); the
Phase 4–5 tables above (childhood-photo fusion, confidence) were not re-run on the fine-tuned encoder, so they still
describe the frozen one; Egyptian performance is unmeasured.

### Demo and test cases

`scripts/demo_real.py` is a local Gradio app for the real use of the system: a volunteer uploads a found person and the
photos of each searching family (father, mother, siblings) and gets a ranked shortlist, worded as candidates to check.

- **Same method as the experiments:** each photo of a relative is compared with the found person; a family's score is the
  mean over its relatives of the mean over their photos (the Phase 4 aggregation). The encoder is the Phase 8
  fine-tuned model (frozen `buffalo_l` if the weights are missing). Faces are detected and aligned like in training.
- **Evidence is visible:** the result shows the actual faces of each family with a similarity bar per photo, so a
  volunteer can see which relatives drive a score.
- **Metadata filter:** an optional gender field for the found person and for each family's missing child; a family is
  dropped only when both are known and differ, and dropped families are listed.
- **Dataset search:** a switch also ranks the found person against the 85 FIW validation families (never seen in
  training), shows the chance level (about 12% for top-10 among 85), and skips a dataset family that was also uploaded.
- **No hint of the answer:** the app has no control or marker that knows the true family. The earlier "add real family"
  button was removed so that a reviewer cannot say it biases the model. Extra families come only from the "add random
  family" button or the dataset switch.
- **Test cases:** `test_cases/` has six cases, each a found person plus that person's real family (two photos each of
  father, mother and siblings) from FIW validation families; `scripts/make_test_cases.py` rebuilds them (fixed seed).

Sanity check on the six cases, scored by the demo's own pipeline against all 85 validation families (the dataset copy of the case's own family left out, as in the app): the real family ranks first in 5 cases and within the top
4 in all 6; with the gender filter it is first in 5 and second in the sixth (`results/test_cases_check.json`). This is a smoke test, not an accuracy estimate: six cases is
too few, and the families are validation families that were also used to make choices, so it is not a held-out test.

## 6. Egypt study (RQ7) — **TODO (student)**

Consent kit (`docs/egyptian/`), collection guide and a test-only evaluation script (`scripts/eval_egyptian.py`, all
choices frozen from FIW) are ready and were tested end to end on FIW families. After collecting 20–30 consented
families: run the script, add the FIW-vs-Egypt table/figure, sub-analyses (hijab, prints, age-matched), and discuss
the small sample honestly.

## 7. Ethics and limitations

- **Shortlist, not verdict:** every output is "candidates to check"; DNA and the authorities confirm.
- **False hope:** a wrong family ranked high can cause distress; the confidence analysis supports showing short lists
  only when the margin is high.
- **Non-biological families** (adoption, step-relations) break the kinship assumption.
- **Misuse:** the same technique could expose private family relations or be used in paternity disputes; scope is
  consented missing-person search only.
- **Bias:** FIW is mostly Western and adult; Egyptian performance must be measured, not assumed.
- **Protocol limits:** our search protocol uses 85 val families (also used for Phase 3 early stopping); the fine-tuned
  82.3% is above published numbers and was leakage-checked once; Phases 4–5 were not re-run on the fine-tuned encoder; ages are
  estimates; the "childhood photo" is a proxy; KinFaceW-I and age datasets are pending.
- **Demo data:** the demo's test cases and dataset search use FIW validation families, so they are demonstrations, not a
  held-out evaluation. The case folders contain FIW research-dataset faces; the app keeps uploads in
  memory and its upload cache is cleared every few minutes.
- **Privacy:** no real missing-children data; volunteer photos stay local and are deleted after grading.

## 8. Conclusion

Frozen face embeddings carry a strong kinship signal (75.8% on the official FIW test; a head on top adds ~0.5 pt).
**Fine-tuning the last ResNet stage of the encoder on train-family kin pairs raises it to 82.3% (AUC 0.905)**, and the
gain held across a second seed and a lower learning rate; search with all evidence improves to top-10 97.7% and
mAP 0.861 on the 85-family gallery. The evidence ladder that follows was measured with the frozen encoder. The
largest gains come from **evidence**: going from one parent to both parents, siblings, all photos and a gender filter
raises top-10 search accuracy from 50% to 95% on an 85-family gallery (chance after the gender filter: 23%), and fusing an old photo of the
child lifts top-1 from 70% to 82% (FIW proxy, upper bound: the "childhood" photo is mostly an adult photo). For the
most confident half of searches the true family is ranked first 95.5% of the time with kinship alone (97.3% with the
fused photo, same caveat). Whether this holds for
Egyptian families (RQ7) is the remaining question.

## Reproduce

`scripts/embed_faces.py` (or `kaggle_embed.py` on Kaggle GPU) → `eval_baseline.py`, `check_test_leakage.py` →
`train_kin.py configs/phase3_*.json`, `compare_phase3.py` → `search_eval.py` → `estimate_ages.py`, `fusion_eval.py`
→ `make_figures.py`, `make_summary.py`. Phase 8: `phase8_stageA.py` (flip, learned family score), `kaggle_finetune.py` →
`phase8_stageB.py [--tag ...]` (fine-tuned encoder). Demos: `python scripts/demo_app.py` (replays the
evaluation), `python scripts/demo_real.py` (upload your own found person and families); `scripts/make_test_cases.py` builds `test_cases/`.
