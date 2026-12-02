"""Phase 8 figures, drawn only from results/*.json (no numbers typed by hand).

    results/figures/phase8_per_relation.{png,pdf}   test accuracy per relation: frozen vs flip TTA vs fine-tuned
    results/figures/phase8_ladder.{png,pdf}         search top-10 per evidence rung: flip cosine vs fine-tuned cosine
    results/figures/phase8_search_rung5.{png,pdf}   rung-5 top-1 / top-10 / mAP for the five scorers
    results/figures/phase8_training_curves.{png,pdf} validation AUC per epoch for the three fine-tuning runs

Usage:  python scripts/make_figures_phase8.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval_baseline import RELATIONS
from make_splits import ROOT

R, OUT = ROOT / "results", ROOT / "results" / "figures"
NAMES = {"fd": "father-daughter", "fs": "father-son", "md": "mother-daughter", "ms": "mother-son", "bb": "brother-brother",
         "ss": "sister-sister", "sibs": "brother-sister", "gfgd": "grandfather-\ngranddaughter", "gfgs": "grandfather-\ngrandson",
         "gmgd": "grandmother-\ngranddaughter", "gmgs": "grandmother-\ngrandson"}
C = {"frozen": "#9AA5B8", "flip": "#5B7BD5", "ft": "#1F2F8F", "chance": "#222222"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.axisbelow": True})
load = lambda n: json.loads((R / n).read_text())


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", name)


def per_relation():
    a, b = load("phase8_stageA.json")["final_verification_test"], load("phase8_stageB.json")["test_verification"]
    series = [("Frozen ArcFace (Phase 2)", [a["baseline_per_relation_acc"][r] for r in RELATIONS], C["frozen"]),
              ("+ flip TTA", [a["per_relation"][r]["acc"] for r in RELATIONS], C["flip"]),
              ("Fine-tuned last stage", [b["per_relation"][r]["acc"] for r in RELATIONS], C["ft"])]
    x, w = np.arange(len(RELATIONS)), 0.27
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (lab, v, c) in enumerate(series):
        ax.bar(x + (i - 1) * w, v, w, label=lab, color=c)
    ax.axhline(0.5, color=C["chance"], ls=":", lw=1, label="random chance")
    ax.set_xticks(x, [NAMES[r] for r in RELATIONS], fontsize=7.5)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("accuracy, official FIW test")
    ax.set_title("Kinship verification per relation")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    save(fig, "phase8_per_relation")


def ladder():
    s = load("phase8_stageB.json")["search_val_families"]
    old, new = s["buffalo_l_flip/cosine"], s["buffalo_l_ft/cosine"]
    rungs = list(old)
    x, w = np.arange(len(rungs)), 0.36
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, (lab, d, c) in enumerate([("Frozen + flip, cosine", old, C["flip"]), ("Fine-tuned, cosine", new, C["ft"])]):
        v = [d[r]["top10"] for r in rungs]
        bars = ax.bar(x + (i - 0.5) * w, v, w, label=lab, color=c)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
    chance = [old[r]["chance"]["top10"] for r in rungs]
    ax.step(np.r_[x - 0.5, x[-1] + 0.5], np.r_[chance, chance[-1]], where="post", color=C["chance"], ls="--", lw=1, label="random chance")
    ax.set_xticks(x, [r.replace(" ", "\n", 1) for r in rungs], fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("top-10 accuracy")
    ax.set_title("Family search, 85 validation families, 220 probes")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "phase8_ladder")


def rung5():
    a, b = load("phase8_stageA.json")["search_val_families"], load("phase8_stageB.json")["search_val_families"]
    k = "5 + gender filter"
    rows = [("Frozen, cosine\n(Phase 4)", a["baseline_phase4_cosine"][k], C["frozen"]),
            ("Frozen + flip,\ncosine", b["buffalo_l_flip/cosine"][k], C["flip"]),
            ("Frozen + flip,\nlearned score", b["buffalo_l_flip/learned_family_score"][k], "#8FA6E8"),
            ("Fine-tuned,\ncosine", b["buffalo_l_ft/cosine"][k], C["ft"]),
            ("Fine-tuned,\nlearned score", b["buffalo_l_ft/learned_family_score"][k], "#5A66B8")]
    metrics = [("top1", "top-1"), ("top10", "top-10"), ("mAP", "mAP")]
    x, w = np.arange(len(metrics)), 0.16
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (lab, d, c) in enumerate(rows):
        bars = ax.bar(x + (i - 2) * w, [d[m] for m, _ in metrics], w, label=lab.replace("\n", " "), color=c)
        ax.bar_label(bars, fmt="%.2f", fontsize=6.5, padding=1)
    ax.set_xticks(x, [n for _, n in metrics])
    ax.set_ylim(0, 1.12)
    ax.set_title("Rung 5 (all evidence + gender filter), 85 validation families")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=7.5, ncol=3, frameon=False)
    save(fig, "phase8_search_rung5")


def curves():
    runs = [("seed 42, lr 1e-5", "phase8_stageB.json", C["ft"]), ("seed 7, lr 1e-5", "phase8_stageB_ft_s7.json", "#C47A1E"),
            ("seed 42, lr 3e-6", "phase8_stageB_ft_lr3e6.json", "#2E8B57")]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for lab, f, c in runs:
        h = load(f)["log"]["history"]
        ax.plot([e["epoch"] for e in h], [e["val_auc"] for e in h], marker="o", ms=4, color=c, label=lab)
    ax.axvline(-0.5, color="#888", lw=0.8, ls=":")
    ax.text(-0.42, 0.814, "epoch -1: frozen encoder", fontsize=7, color="#555")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation AUC")
    ax.set_title("Fine-tuning: validation AUC per epoch")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "phase8_training_curves")


if __name__ == "__main__":
    per_relation(); ladder(); rung5(); curves()
