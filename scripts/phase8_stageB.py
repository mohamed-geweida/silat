"""Phase 8 Stage B evaluation: fine-tuned encoder (buffalo_l_ft_*.npz, from finetune_encoder.py) vs Stage A (flip TTA).

Same protocol and keep rule as phase8_stageA.py: val AUC gain with a paired family bootstrap, kept only if the 95% CI
excludes 0; official test scored once with the val threshold. Search: val families (Phase 4 protocol), plain cosine and the
Stage A learned family score refit on the new embeddings (train families only).
Writes results/phase8_stageB.json.   Usage: python scripts/phase8_stageB.py [--boot 1000]
"""
import argparse
import json
import random
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from eval_baseline import RELATIONS, best_threshold, load, scores, test_pairs, val_pairs
from make_splits import ROOT
from phase8_stageA import auc_gain, feature_table, lr_ranks, pair_fams
from search_eval import RUNGS, Families, bootstrap, fam_of, load_roles, scorers, search, summarise, usable_probes

OLD = "buffalo_l_flip"
NEW = "buffalo_l_ft"  # set from --tag in main()


def lr_search(tune, test, X, tprobes, probes):
    tab = feature_table(tune, X, tprobes, None)
    Xtr = np.concatenate([t[0] for t in tab])
    ytr = np.concatenate([np.arange(len(t[0])) == t[2] for t in tab])
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(sc.transform(Xtr), ytr)
    return lr_ranks(feature_table(test, X, probes, None), lr, sc, True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--tune-probes", type=int, default=400)
    ap.add_argument("--tag", default="ft", help="embeddings buffalo_l_<tag>_{pool,test}.npz; non-default tags write phase8_stageB_<tag>.json")
    args = ap.parse_args()
    global NEW
    NEW = f"buffalo_l_{args.tag}"
    split = json.loads((ROOT / "configs" / "fiw_splits.json").read_text())
    val_fams, train_fams = set(split["val"]), set(split["train"])
    res = {"config": vars(args), "log": json.loads((ROOT / "data" / "models" / f"ft_r50_{args.tag}_train_log.json").read_text())
           if args.tag != "ft" else None}

    pools = {m: load(m, "pool") for m in (OLD, NEW)}
    assert all(pools[OLD][p][1] == pools[NEW][p][1] for p in pools[OLD]), "ok masks differ"
    V = val_pairs(pools[OLD], val_fams, 5, random.Random(args.seed))
    pairs = [x for r in RELATIONS for x in V[r][0]]
    y = np.concatenate([V[r][1] for r in RELATIONS])
    fams = pair_fams(V)
    rng = np.random.default_rng(args.seed)
    uf = np.unique(fams)
    rows = {f: np.flatnonzero(fams == f) for f in uf}
    boots = [np.concatenate([rows[f] for f in rng.choice(uf, len(uf))]) for _ in range(args.boot)]
    sv = {m: scores(pools[m], pairs)[0] for m in pools}
    gain = auc_gain(y, sv[NEW], sv[OLD], fams, boots)
    res["verification_val"] = {"auc_stageA_flip": round(roc_auc_score(y, sv[OLD]), 4), "auc_finetuned": round(roc_auc_score(y, sv[NEW]), 4),
                               "gain_95ci": gain, "kept": bool(gain[0] > 0)}
    print(res["verification_val"], flush=True)

    # search on val families
    parents, sibs, gender = load_roles()
    agg = json.loads((ROOT / "results" / "phase4_search.json").read_text())["aggregation"]
    X, imgs, d = {}, defaultdict(list), None
    for m in (OLD, NEW):
        d, Xm = scorers(m)
        X[m] = Xm["cosine"]
    for i, (p, ok) in enumerate(zip(d["paths"], d["ok"])):
        if ok:
            _, fam, mid, name = p.split("/")
            imgs[f"{fam}/{mid}"].append((i, name.split("_")[0]))
    tune = Families(train_fams, imgs, parents, sibs, gender, args.seed)
    test = Families(val_fams, imgs, parents, sibs, gender, args.seed)
    probes = usable_probes(test, test.eligible, True)
    tprobes = usable_probes(tune, random.Random(args.seed).sample(tune.eligible, min(args.tune_probes, len(tune.eligible))), True)
    fam_arr = np.array([fam_of(c) for c in probes])
    out, raws = {}, {}
    for m in (OLD, NEW):
        summ, raw = search(test, X[m], probes, agg["relatives"], agg["photos"], True)
        out[f"{m}/cosine"] = summ
        raws[f"{m}/cosine"] = raw[4][0]
        rk, n = lr_search(tune, test, X[m], tprobes, probes)
        out[f"{m}/learned_family_score"] = {RUNGS[4]: summarise(rk, n)}
        raws[f"{m}/learned"] = rk
    cmp = {(f"{OLD}/cosine", f"{NEW}/cosine"): None, (f"{OLD}/learned", f"{NEW}/learned"): None}
    res["search_val_families"] = out
    res["search_rung5_gain_95ci"] = bootstrap(raws | cmp, fam_arr, args.boot, args.seed)
    res["search_rung5_gain_95ci"] = {k: v for k, v in res["search_rung5_gain_95ci"].items() if " - " in k}
    print(res["search_rung5_gain_95ci"], flush=True)

    # official test, once, for the fine-tuned encoder
    tp, T = load(NEW, "test"), test_pairs()
    thr = best_threshold(np.concatenate([scores(pools[NEW], V[r][0])[0] for r in RELATIONS]), y)
    s_all, y_all, per = [], [], {}
    for r in RELATIONS:
        ts, _ = scores(tp, T[r][0])
        ty = np.array(T[r][1])
        s_all.append(ts); y_all.append(ty)
        per[r] = {"acc": round(float(((ts >= thr) == ty).mean()), 4), "auc": round(roc_auc_score(ty, ts), 4)}
    s, yy = np.concatenate(s_all), np.concatenate(y_all)
    st = json.loads((ROOT / "results" / "phase8_stageA.json").read_text())["final_verification_test"]
    res["test_verification"] = {"embeddings": NEW, "val_threshold": thr, "acc": round(float(((s >= thr) == yy).mean()), 4),
                                "auc": round(roc_auc_score(yy, s), 4), "per_relation": per,
                                "stageA_acc": st["test_acc"], "stageA_auc": st["test_auc"], "phase2_acc": st["baseline_test_acc"],
                                "phase2_auc": st["baseline_test_auc"], "leakage_check_needed": bool(((s >= thr) == yy).mean() > 0.80)}
    print(res["test_verification"], flush=True)
    (ROOT / "results" / ("phase8_stageB.json" if args.tag == "ft" else f"phase8_stageB_{args.tag}.json")).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
