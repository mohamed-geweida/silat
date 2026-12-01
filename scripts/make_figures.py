"""Phase 7 figures that combine earlier results.

    results/figures/phase7_per_relation.png   test accuracy per relation: Phase 2 cosine vs Phase 3 head
    data/private_figures/failure_cases.png    FIW search failures (contains faces -> git-ignored, never commit)

Other key figures already exist: phase4_ladder.png, phase5_age_gap.png, phase5_coverage.png.

Usage:
    python scripts/make_figures.py
"""
import json
import random
from collections import defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval_baseline import RELATIONS
from make_splits import FIW, ROOT
from search_eval import Families, banned_photos, fam_of, load_roles, usable_probes

NAMES = {"fd": "father-daughter", "fs": "father-son", "md": "mother-daughter", "ms": "mother-son",
         "bb": "brother-brother", "ss": "sister-sister", "sibs": "brother-sister", "gfgd": "grandfather-granddaughter",
         "gfgs": "grandfather-grandson", "gmgd": "grandmother-granddaughter", "gmgs": "grandmother-grandson"}


def per_relation():
    cmp_ = json.loads((ROOT / "results" / "phase3_comparison.json").read_text())
    best = cmp_["chosen_on_val"]
    a = [cmp_["baseline_cosine"]["test_acc_per_relation"][r] for r in RELATIONS]
    b = [cmp_["runs"][best]["test_acc_per_relation"][r] for r in RELATIONS]
    x = np.arange(len(RELATIONS))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(x - 0.2, a, 0.4, label="Phase 2: frozen ArcFace cosine")
    ax.bar(x + 0.2, b, 0.4, label=f"Phase 3: trained head ({best})")
    ax.axhline(0.5, color="k", ls=":", lw=1, label="random chance")
    ax.set_xticks(x, [NAMES[r] for r in RELATIONS], rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0.4, 1); ax.set_ylabel("accuracy, official FIW test"); ax.legend(fontsize=8)
    ax.set_title("Kinship verification per relation (threshold chosen on val)")
    fig.tight_layout(); fig.savefig(ROOT / "results" / "figures" / "phase7_per_relation.png", dpi=110)


def failure_cases(n=6, seed=42):
    """Worst-ranked true families in the strict Phase 4 search (cosine, all evidence)."""
    d = np.load(ROOT / "data" / "embeddings" / "buffalo_l_pool.npz")
    E = d["emb"]
    split = json.loads((ROOT / "configs" / "fiw_splits.json").read_text())
    imgs = defaultdict(list)
    for i, (p, ok) in enumerate(zip(d["paths"], d["ok"])):
        if ok:
            _, fam, mid, name = p.split("/")
            imgs[f"{fam}/{mid}"].append((i, name.split("_")[0]))
    parents, sibs, gender = load_roles()
    F = Families(set(split["val"]), imgs, parents, sibs, gender, seed)
    rows = []
    for c in usable_probes(F, F.eligible, True):
        pi = F.imgs[c][F.probe_photo[c]][0]
        banned = banned_photos(F, c, True)
        s = E @ E[pi]
        sc = {f: F.family_score(s, c if f == fam_of(c) else F.declared[f], 3, banned, "mean", "mean") for f in F.declared}
        best_wrong = max((v, f) for f, v in sc.items() if f != fam_of(c))
        rank = 1 + sum(v > sc[fam_of(c)] for v in sc.values())
        rows.append((rank, c, pi, best_wrong[1]))
    rows.sort(reverse=True)
    fig, axes = plt.subplots(n, 3, figsize=(6, 2.1 * n))
    load = lambda i: cv2.cvtColor(cv2.imread(str(FIW / d["paths"][i])), cv2.COLOR_BGR2RGB)
    for ax_row, (rank, c, pi, wrong) in zip(axes, rows[:n]):
        p_true = F.parents[c]["F"]
        p_wrong = F.parents[F.declared[wrong]]["F"]
        for ax, i, t in zip(ax_row, [pi, F.imgs[p_true][0][0], F.imgs[p_wrong][0][0]],
                            [f"probe {c}", f"true father (rank {rank})", f"top wrong family {wrong}"]):
            ax.imshow(load(i)); ax.set_title(t, fontsize=7); ax.axis("off")
    fig.suptitle("Search failures (FIW val, strict) — private, contains faces", fontsize=9)
    fig.tight_layout()
    out = ROOT / "data" / "private_figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "failure_cases.png", dpi=100)
    return [(int(r), c) for r, c, _, _ in rows[:n]]


if __name__ == "__main__":
    random.seed(42)
    per_relation()
    print("worst cases (rank, probe):", failure_cases())
