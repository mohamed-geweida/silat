"""Compare Phase 3 heads with the Phase 2 cosine baseline.

Model choice uses val only (CLAUDE.md rule 6): val AUC, with a paired bootstrap over val families
(resample families with replacement) for the AUC gain over cosine. Test numbers are reported, not used to choose.

Usage:
    python scripts/compare_phase3.py [--runs mlp mlp_rel ...] [--boot 1000]
Reads data/scores/<run>_{val,test}.npz and results/phase3_<run>.json (from train_kin.py).
Writes results/phase3_comparison.json and results/figures/phase3_roc.png.
"""
import argparse
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from eval_baseline import RELATIONS, load, scores, test_pairs, val_pairs
from make_splits import ROOT

RUNS = ["mlp", "mlp_rel", "metric", "res_mlp_rel", "res_mlp_rel_nosum", "metric_id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Phase 2 cosine scores, in the same pair order train_kin.py uses
    pool, test = load("buffalo_l", "pool"), load("buffalo_l", "test")
    val_fams = set(json.loads((ROOT / "configs" / "fiw_splits.json").read_text())["val"])
    V, T = val_pairs(pool, val_fams, 5, random.Random(42)), test_pairs()
    base_val = np.concatenate([scores(pool, V[r][0])[0] for r in RELATIONS])
    base_test = np.concatenate([scores(test, T[r][0])[0] for r in RELATIONS])
    base = json.loads((ROOT / "results" / "phase2_baseline.json").read_text())

    runs = {r: (np.load(ROOT / "data" / "scores" / f"{r}_val.npz"), np.load(ROOT / "data" / "scores" / f"{r}_test.npz"),
                json.loads((ROOT / "results" / f"phase3_{r}.json").read_text())) for r in args.runs}
    first_val, first_test = next(iter(runs.values()))[:2]
    vy, fam, ty = first_val["label"], first_val["fam"], first_test["label"]
    for v, t, _ in runs.values():  # all runs scored the same pairs in the same order
        assert (v["label"] == vy).all() and (v["fam"] == fam).all() and (t["label"] == ty).all()
    assert len(base_val) == len(vy) and len(base_test) == len(ty)

    # Paired family bootstrap of the val AUC gain over cosine
    rng = np.random.default_rng(args.seed)
    fams = np.unique(fam)
    rows = {f: np.flatnonzero(fam == f) for f in fams}
    boots = [np.concatenate([rows[f] for f in rng.choice(fams, len(fams))]) for _ in range(args.boot)]
    base_auc_val = roc_auc_score(vy, base_val)

    out = {"baseline_cosine": {"val_auc": round(base_auc_val, 4), "test_acc": base["test"]["all"]["acc"],
                               "test_auc": base["test"]["all"]["auc"],
                               "test_acc_per_relation": {r: base["test"][r]["acc"] for r in RELATIONS}},
           "runs": {}, "bootstrap": {"n": args.boot, "unit": "val family", "seed": args.seed}}
    for name, (v, t, res) in runs.items():
        gain = [roc_auc_score(vy[i], v["score"][i]) - roc_auc_score(vy[i], base_val[i]) for i in boots]
        out["runs"][name] = {"val_auc": res["val"]["all"]["auc"],
                             "val_auc_gain_over_cosine": round(res["val"]["all"]["auc"] - base_auc_val, 4),
                             "gain_95ci": [round(float(np.quantile(gain, q)), 4) for q in (0.025, 0.975)],
                             "gain_share_positive": round(float(np.mean(np.array(gain) > 0)), 3),
                             "test_acc": res["test"]["all"]["acc"], "test_auc": res["test"]["all"]["auc"],
                             "test_acc_per_relation": {r: res["test"][r]["acc"] for r in RELATIONS}}
    best = max(out["runs"], key=lambda n: out["runs"][n]["val_auc"])
    out["chosen_on_val"] = best
    (ROOT / "results" / "phase3_comparison.json").write_text(json.dumps(out, indent=2))

    # Table
    hdr = f"{'run':20} {'valAUC':>7} {'gain [95% CI]':>22} {'testAcc':>8} {'testAUC':>8}  " + " ".join(f"{r:>5}" for r in RELATIONS)
    print(hdr)
    b = out["baseline_cosine"]
    print(f"{'cosine (Phase 2)':20} {b['val_auc']:7.4f} {'':>22} {b['test_acc']:8.4f} {b['test_auc']:8.4f}  "
          + " ".join(f"{b['test_acc_per_relation'][r]:5.3f}" for r in RELATIONS))
    for n, x in out["runs"].items():
        ci = f"{x['val_auc_gain_over_cosine']:+.4f} [{x['gain_95ci'][0]:+.3f},{x['gain_95ci'][1]:+.3f}]"
        print(f"{n:20} {x['val_auc']:7.4f} {ci:>22} {x['test_acc']:8.4f} {x['test_auc']:8.4f}  "
              + " ".join(f"{x['test_acc_per_relation'][r]:5.3f}" for r in RELATIONS))
    print("chosen on val:", best)

    # ROC on test: cosine vs the val-chosen head, all pairs + per relation
    trel = runs[best][1]["rel"]
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    panels = [("all", np.ones(len(ty), bool))] + [(r, trel == i) for i, r in enumerate(RELATIONS)]
    for ax, (title, m) in zip(axes.flat, panels):
        for lab, sc in (("cosine", base_test), (best, runs[best][1]["score"])):
            fpr, tpr, _ = roc_curve(ty[m], sc[m])
            ax.plot(fpr, tpr, label=f"{lab} {roc_auc_score(ty[m], sc[m]):.3f}")
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_title(title, fontsize=9); ax.legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Official FIW test ROC: Phase 2 cosine vs Phase 3 '{best}' (chosen on val)")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "phase3_roc.png", dpi=110)


if __name__ == "__main__":
    main()
