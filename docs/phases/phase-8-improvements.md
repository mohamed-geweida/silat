# Phase 8 — Accuracy improvements without new data

Plan: `C:\Users\gewei\.claude\plans\golden-snacking-pillow-of-443700dc-c7bb-438a-b83f-708f4c30803f.md`.
Rules: every choice on val, keep a step only if its val gain 95% CI (family bootstrap, 1000 resamples) excludes 0,
official test run once for the final verification setup. Seed 42 everywhere.

## Stage A — cheap wins (done)

- [x] **1. Flip test-time augmentation.** `--flip` in `scripts/embed_faces.py` (crop + mirrored crop, average,
  re-normalise); `scripts/kaggle_embed.py --flip`; re-embedded on Kaggle GPU → `data/embeddings/buffalo_l_flip_{pool,test}.npz`.
- [x] **2. Cohort s-norm.** `cohort_mu` + `scores(..., mu)` + `--snorm-k` in `scripts/eval_baseline.py`; `mu=` in
  `search()` of `scripts/search_eval.py`. k chosen on val from {10, 50, 200}.
- [x] **3. Learned family score.** Logistic regression on 10 per-family features (parents / siblings: mean of means,
  max, top-2 mean, log photo count, present flag), fit on 339 train-family probes × 379 train families.
- [x] Everything is run by `scripts/phase8_stageA.py` → `results/phase8_stageA.json` (configs, seeds, CIs).

### Results (plain language)

| Step | Val result | Verdict |
|---|---|---|
| Flip TTA | verification val AUC 0.8060 → 0.8084, gain CI [+0.0009, +0.0041] | **kept** (small but real) |
| s-norm (best k=10) | val AUC 0.8084 → 0.8044, CI [−0.0071, −0.0005]; search mAP gain CI [−0.030, −0.002] | **dropped** — it makes things slightly worse |
| Learned family score | search rung-5 mAP 0.800 → 0.877, gain CI [+0.038, +0.116]; top-1 0.709 → 0.818; top-10 0.941 → 0.959 | **kept** |

Official test, verification (run once, flip embeddings, cosine, val threshold 0.063):
accuracy **76.1%** (baseline 75.8%), AUC **0.842** (baseline 0.839). A gain of about +0.2 points: real but tiny,
as expected for flip TTA. Per relation the largest changes are +0.4 (md) and +0.3–0.5 (bb, sibs); grandparent
pairs stay weak (58–67%).

Search (val families, Phase 4 protocol, rung 5 = everything + gender filter), baseline → Stage A:
top-1 0.700 → 0.818, top-10 0.946 → 0.959, mAP 0.786 → 0.877 (flip alone: top-1 0.709, top-10 0.941, mAP 0.800).
Test accuracy is below 80%, so the leakage check was not needed.

### Caveats
- Search has no separate held-out set in this protocol: gallery and probes are the 157 val families (as in Phase 4),
  so the learned-score gain is measured on the same families that choose "keep or drop". The LR itself is fit only on
  train families, and the CI is a family bootstrap, but the search numbers are not an untouched test.
- The flip effect on search (+0.015 mAP) has a CI that barely excludes 0 ([+0.002, +0.030]).
- The `metric_id` head (76.4% test) was not re-run on flip embeddings; Stage B (fine-tuning) is the planned lever.

## Log

- 2026-12-01 — Stage A implemented and run. First Kaggle push failed (missing `FLAG` in kernel source, fixed), second ran clean:
  flip embeddings agree with the plain ones (mean cosine 0.990), same detections (ok mask identical).
- 2026-12-01 — Sanity: plain-cosine search with the new code reproduces Phase 4 rung-5 mAP (asserted in the script).
- Not done: re-generating `results/summary.md`, `phase4_search.json` or the demo with the flip embeddings / learned score
  (the demo is being rebuilt by another session). Stages B–C pending.

## Stage B — fine-tune the encoder (done, first run)

- [x] `onnx2torch` conversion of `w600k_r50.onnx`; output matches onnxruntime (max diff 4e-6) and the pipeline reproduces the cached flip embeddings (cosine 0.99997).
- [x] `scripts/finetune_encoder.py` + `configs/phase8_finetune.json` + `scripts/kaggle_finetune.py` (kernel `geweida/silat-finetune`).
  Unfreeze the last ResNet stage and the embedding layer (24.8M of 43.6M weights); BN statistics frozen; symmetric InfoNCE over
  train-family kin pairs from different source photos (about 18.5k pairs/epoch), in-batch negatives from other families, flip/colour/shift
  augmentation, lr 1e-5, early stopping on val AUC. Output `data/embeddings/buffalo_l_ft_{pool,test}.npz`, weights `data/models/ft_r50_last_stage.pt` (git-ignored).
- [x] Evaluation: `scripts/phase8_stageB.py` → `results/phase8_stageB.json`.

### Results (plain language)

Val verification AUC **0.808 → 0.906** after one epoch (gain CI [+0.087, +0.112]); it then falls (0.904, 0.900, 0.896) so the best epoch is
epoch 0 — the model overfits the ~3,000 train identities quickly; early stopping caught it. A lower learning rate, fewer unfrozen layers or a
mix with the frozen embedding could do better.

Official test verification (run once): accuracy **82.3%** (Stage A 76.1%, Phase 2 75.8%), AUC **0.905** (0.842 / 0.839).
Per relation accuracy: fd 80.2, fs 81.6, md 83.0, ms 83.4, bb 87.3, ss 85.9, sibs 79.4; grandparents 65–74 (was 58–67).

Search (val families, rung 5): top-1 / top-10 / mAP
- Stage A flip cosine: 0.709 / 0.941 / 0.801; Stage A + learned family score: 0.818 / 0.959 / 0.877
- fine-tuned cosine: 0.795 / 0.977 / 0.861 (mAP gain over flip cosine CI [+0.024, +0.097])
- fine-tuned + learned family score: 0.818 / 0.982 / 0.876 (vs Stage A learned score: CI [−0.030, +0.027], i.e. no extra gain once the learned score is used)

### Leakage check (test accuracy above 80%)
`check_test_leakage.py --model buffalo_l_ft` (saved as `results/phase8_stageB_leakage_ft.json`): 79 of 4,947 test faces (1.6%) are near-duplicates of
pool faces, from about 11 families — the same small overlap as with the frozen encoder (66 faces, 1.3%). Test accuracy without pairs touching those
faces: 82.2% (all pairs 82.3%), so it does not drive the result. Val (disjoint families) and test AUC agree (0.906 / 0.905). Still, 82% is above the
78–80% in the literature, so treat it with care: val families are disjoint from train by construction and the fine-tune never saw val or test labels, but
a second seed would be a useful confirmation.

### Caveats
- One run, one seed, one learning rate. The best epoch was the first one, so the result is sensitive to the schedule.
- Search still has no held-out set (see Stage A caveat).
- `results/summary.md`, the demo and the report still show the frozen-encoder numbers; not regenerated.
- Stage C (extra public datasets) not started; it needs registrations the user must do.

### Log
- 2026-12-01 — Stage B run on Kaggle (T4/P100 queue): epoch 0 val AUC 0.906 (65 s/epoch), then early stopped after 4 epochs. `check_test_leakage.py` outputs kept in `results/phase8_stageB_leakage_ft.json` (the original `test_leakage_check.json` was restored unchanged).

### Stage B robustness check (second seed, lower learning rate)

Same pipeline, configs `configs/phase8_finetune_*.json`; evaluated with `scripts/phase8_stageB.py --tag <tag>` → `results/phase8_stageB_<tag>.json`.

| Run | best val AUC (epoch) | test acc | test AUC | search rung 5 top-1 / top-10 / mAP (cosine) |
|---|---|---|---|---|
| seed 42, lr 1e-5 (first run) | 0.906 (0) | 82.3% | 0.905 | 0.795 / 0.977 / 0.861 |
| seed 7, lr 1e-5 | 0.908 (0) | 82.1% | 0.905 | 0.800 / 0.986 / 0.863 |
| seed 42, lr 3e-6 | 0.906 (4) | 82.3% | 0.905 | 0.795 / 0.968 / 0.859 |

Plain language: the gain is not a one-seed accident. Two seeds and two learning rates all land at 82.1–82.3% test accuracy and AUC 0.905; the lower
rate peaks later (epoch 4) and more smoothly but reaches the same ceiling, so the limit comes from the data (about 3,000 train identities) rather than the
learning rate. Learned family score on top still adds nothing significant over the fine-tuned cosine (CI includes 0 for all three).
Not run: seed 7 with lr 3e-6 (two Kaggle attempts failed with the competition data not mounted; infrastructure error, not code).
Leakage check was done for the first run only (same encoder family, same test faces); not repeated.
