"""Phase 2 baseline: kinship score = cosine similarity of frozen face embeddings.

Val pairs (built here, seeded): for every positive member pair of a val family in the public
relation lists, up to --per-pair image pairs that do NOT share a source photo (CLAUDE.md rule 2).
Negatives keep the relation roles: p1 stays, p2 is replaced by the p2 of a random other positive
pair of the same relation from a different family. Balanced 50/50.

Threshold: chosen on val only (max accuracy), applied unchanged to the official test pairs.

Usage:
    python scripts/eval_baseline.py [--model buffalo_l] [--seed 42] [--per-pair 5]

Writes results/phase2_baseline.json and results/figures/phase2_score_dist.png.
"""
import argparse
import json
import random
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from make_splits import FIW, PRIV_LISTS, PUB_LISTS, ROOT, read_pairs, read_test_labels

RELATIONS = ["fd", "fs", "md", "ms", "bb", "ss", "sibs", "gfgd", "gfgs", "gmgd", "gmgs"]


def load(model, name):
    d = np.load(ROOT / "data" / "embeddings" / f"{model}_{name}.npz")
    return {p: (e, o) for p, e, o in zip(d["paths"], d["emb"], d["ok"])}


def val_pairs(pool, val_fams, per_pair, rng):
    """Returns {relation: (list of (path_a, path_b), labels)}."""
    imgs = defaultdict(list)  # "F0001/MID1" -> [(path, photo_id)] with a detected face
    for p, (_, ok) in pool.items():
        fam, mid, name = p.split("/")[1:]
        if ok and fam in val_fams:
            imgs[f"{fam}/{mid}"].append((p, name.split("_")[0]))

    def image_pairs(m1, m2):
        cand = [(a, b) for a, pa in imgs[m1] for b, pb in imgs[m2] if pa != pb]
        return rng.sample(cand, min(per_pair, len(cand)))

    out = {}
    for rel in RELATIONS:
        member_pairs = [(a.strip("/"), b.strip("/")) for a, b in read_pairs(PUB_LISTS / f"{rel}.csv")]
        member_pairs = [(a, b) for a, b in member_pairs if a.split("/")[0] in val_fams and imgs[a] and imgs[b]]
        pos, neg = [], []
        for m1, m2 in member_pairs:
            ps = image_pairs(m1, m2)
            others = [o2 for o1, o2 in member_pairs if o2.split("/")[0] != m1.split("/")[0]]
            for a, _ in ps:
                pos.append((a, _))
                neg.append((a, rng.choice(imgs[rng.choice(others)])[0]))
        assert all(x.split("/")[1] != y.split("/")[1] for x, y in neg), "negative pair within one family"
        out[rel] = (pos + neg, [1] * len(pos) + [0] * len(neg))
    return out


def test_pairs():
    out = {}
    for rel in RELATIONS:
        lst = PRIV_LISTS / f"{rel}.csv"
        labels, _ = read_test_labels(lst)
        pre = "test-private-faces/test-private-faces/"
        out[rel] = ([(pre + a, pre + b) for a, b in read_pairs(lst)], labels)
    return out


def scores(emb, pairs):
    """Cosine similarity; a pair with an undetected face scores 0 (counted in the results)."""
    s = np.array([float(emb[a][0] @ emb[b][0]) for a, b in pairs])
    missing = sum(1 for a, b in pairs if not (emb[a][1] and emb[b][1]))
    return s, missing


def best_threshold(s, y):
    cand = np.unique(np.round(s, 4))
    accs = [((s >= t) == y).mean() for t in cand]
    return float(cand[int(np.argmax(accs))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="buffalo_l")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-pair", type=int, default=5)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    pool, test = load(args.model, "pool"), load(args.model, "test")
    val_fams = set(json.loads((ROOT / "configs" / "fiw_splits.json").read_text())["val"])
    V, T = val_pairs(pool, val_fams, args.per_pair, rng), test_pairs()

    val_s = {r: scores(pool, V[r][0])[0] for r in RELATIONS}
    val_y = {r: np.array(V[r][1]) for r in RELATIONS}
    t_global = best_threshold(np.concatenate(list(val_s.values())), np.concatenate(list(val_y.values())))
    t_rel = {r: best_threshold(val_s[r], val_y[r]) for r in RELATIONS}

    res = {"config": vars(args) | {"score": "cosine", "threshold_global": t_global, "threshold_per_relation": t_rel},
           "random_baseline_accuracy": 0.5, "val": {}, "test": {}}
    all_s, all_y, test_s = [], [], {}
    for r in RELATIONS:
        vs, vy = val_s[r], val_y[r]
        ts, missing = scores(test, T[r][0])
        ty = np.array(T[r][1])
        test_s[r] = (ts, ty)
        all_s.append(ts); all_y.append(ty)
        res["val"][r] = {"pairs": len(vy), "acc": round(((vs >= t_global) == vy).mean(), 4),
                         "auc": round(roc_auc_score(vy, vs), 4)}
        res["test"][r] = {"pairs": len(ty), "pairs_missing_face": missing,
                          "acc": round(((ts >= t_global) == ty).mean(), 4),
                          "acc_per_relation_threshold": round(((ts >= t_rel[r]) == ty).mean(), 4),
                          "auc": round(roc_auc_score(ty, ts), 4)}
    s, y = np.concatenate(all_s), np.concatenate(all_y)
    res["test"]["all"] = {"pairs": len(y), "acc": round(((s >= t_global) == y).mean(), 4),
                          "auc": round(roc_auc_score(y, s), 4),
                          "mean_acc_over_relations": round(np.mean([res["test"][r]["acc"] for r in RELATIONS]), 4)}
    (ROOT / "results" / "phase2_baseline.json").write_text(json.dumps(res, indent=2))

    fig, axes = plt.subplots(3, 4, figsize=(14, 9), sharex=True)
    for ax, r in zip(axes.flat, RELATIONS):
        ts, ty = test_s[r]
        ax.hist(ts[ty == 1], bins=50, alpha=0.6, density=True, label="kin")
        ax.hist(ts[ty == 0], bins=50, alpha=0.6, density=True, label="non-kin")
        ax.axvline(t_global, color="k", ls="--", lw=1)
        ax.set_title(f"{r}  acc {res['test'][r]['acc']:.3f}  AUC {res['test'][r]['auc']:.3f}", fontsize=9)
    axes.flat[-1].axis("off")
    axes.flat[0].legend()
    fig.suptitle(f"Test cosine similarity, {args.model} (dashed = val threshold {t_global:.3f})")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "phase2_score_dist.png", dpi=110)

    print(f"global threshold (val): {t_global:.4f}")
    print(f"{'rel':6} {'val acc':>8} {'test acc':>9} {'test acc*':>10} {'test AUC':>9} {'pairs':>7}")
    for r in RELATIONS:
        v, t = res["val"][r], res["test"][r]
        print(f"{r:6} {v['acc']:8.3f} {t['acc']:9.3f} {t['acc_per_relation_threshold']:10.3f} {t['auc']:9.3f} {t['pairs']:7}")
    print("test all:", res["test"]["all"], "| * = per-relation threshold from val")


if __name__ == "__main__":
    main()
