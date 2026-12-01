"""Phase 8 Stage A: flip TTA, cohort s-norm, learned family score. Every step is judged on VAL first.

Verification: val pairs and thresholds exactly as eval_baseline.py (seed 42, 5 pairs per member pair);
  gain = val AUC difference, paired family bootstrap (resample val families).
Search: our Phase 4 protocol (search_eval.py): gallery/probes = val families, train families only for fitting.
  gain = mAP difference at rung 5, paired probe-family bootstrap (search_eval.bootstrap).
A step is kept only if its 95% CI excludes 0. The official test is scored once, for the final verification setup.

Usage:
    python scripts/phase8_stageA.py [--seed 42] [--boot 1000] [--ks 10 50 200] [--tune-probes 400]
Writes results/phase8_stageA.json.
"""
import argparse
import json
import random
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from eval_baseline import RELATIONS, best_threshold, cohort_mu, load, scores, test_pairs, val_pairs
from make_splits import ROOT
from search_eval import RUNGS, Families, banned_photos, bootstrap, fam_of, load_roles, scorers, search, usable_probes

ci = lambda v: [round(float(np.quantile(v, q)), 4) for q in (0.025, 0.975)]


def pair_fams(V):
    return np.array([a.split("/")[1] for r in RELATIONS for a, _ in V[r][0]])


def auc_gain(y, s_new, s_old, fam, boots_idx):
    return ci([roc_auc_score(y[i], s_new[i]) - roc_auc_score(y[i], s_old[i]) for i in boots_idx])


def family_feats(F, s, child, banned):
    """Per-family features at rung 4 (all photos): parents and siblings separately."""
    out = []
    for group in (("F", "M"), None):
        mem = [F.parents[child][g] for g in group] if group else F.sibs[child]
        per = [[s[i] for i in F.images(m, 3, banned)] for m in mem]
        per = [p for p in per if p]
        allv = np.sort(np.concatenate(per)) if per else np.zeros(0)
        out += [np.mean([np.mean(p) for p in per]), allv.max(), allv[-2:].mean(), len(allv), 1.0] if per else [0, 0, 0, 0, 0.0]
    return out


def feature_table(F, X, probes, mu):
    tabs = []
    for c in probes:
        pi = F.imgs[c][F.probe_photo[c]][0]
        banned = banned_photos(F, c, True)
        s = X @ X[pi] - (0.5 * mu if mu is not None else 0)
        fams = list(F.declared)
        feats = np.array([family_feats(F, s, c if f == fam_of(c) else F.declared[f], banned) for f in fams], float)
        feats[:, [3, 8]] = np.log1p(feats[:, [3, 8]])
        same_gender = np.array([F.gender[F.declared[f] if f != fam_of(c) else c] == F.gender[c] for f in fams])
        tabs.append((feats, same_gender, fams.index(fam_of(c))))
    return tabs


def lr_ranks(tabs, lr, sc, rung5):
    ranks, sizes = [], []
    for feats, sg, true in tabs:
        z = lr.decision_function(sc.transform(feats))
        m = sg if rung5 else np.ones(len(z), bool)
        ranks.append(1 + int((z[m] > z[true]).sum())); sizes.append(int(m.sum()))
    return np.array(ranks), np.array(sizes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 50, 200])
    ap.add_argument("--tune-probes", type=int, default=400)
    args = ap.parse_args()
    split = json.loads((ROOT / "configs" / "fiw_splits.json").read_text())
    val_fams, train_fams = set(split["val"]), set(split["train"])
    res = {"config": vars(args) | {"seeds": "val pairs seed=seed, search families/probes seed=seed, bootstrap seed=seed",
                                   "k_grid": args.ks, "cohort": "all train-family faces with a detected face"},
           "decisions": {}}

    # ---------- verification, VAL ----------
    pools = {m: load(m, "pool") for m in ("buffalo_l", "buffalo_l_flip")}
    assert all(pools["buffalo_l"][p][1] == pools["buffalo_l_flip"][p][1] for p in pools["buffalo_l"]), "ok masks differ"
    V = val_pairs(pools["buffalo_l"], val_fams, 5, random.Random(args.seed))  # same pairs as the Phase 2 baseline
    pairs = [x for r in RELATIONS for x in V[r][0]]
    y = np.concatenate([V[r][1] for r in RELATIONS])
    fams = pair_fams(V)
    rng = np.random.default_rng(args.seed)
    uf = np.unique(fams)
    rows = {f: np.flatnonzero(fams == f) for f in uf}
    boots = [np.concatenate([rows[f] for f in rng.choice(uf, len(uf))]) for _ in range(args.boot)]

    def cohort_and_mu(model, ks):
        pool = pools[model]
        C = np.stack([e for p, (e, o) in pool.items() if o and p.split("/")[1] in train_fams])
        paths = list(pool)
        m = cohort_mu(np.stack([pool[p][0] for p in paths]), C, ks)
        return {k: dict(zip(paths, v)) for k, v in m.items()}

    val = {"cosine": {}, "snorm": {}}
    sv = {m: scores(pools[m], pairs)[0] for m in pools}
    for m in pools:
        val["cosine"][m] = round(roc_auc_score(y, sv[m]), 4)
    flip_gain = auc_gain(y, sv["buffalo_l_flip"], sv["buffalo_l"], fams, boots)
    keep_flip = flip_gain[0] > 0
    model = "buffalo_l_flip" if keep_flip else "buffalo_l"
    res["decisions"]["flip"] = {"val_auc_base": val["cosine"]["buffalo_l"], "val_auc_flip": val["cosine"]["buffalo_l_flip"],
                                "gain_95ci": flip_gain, "kept": bool(keep_flip)}
    print("flip", res["decisions"]["flip"], flush=True)

    mus = {m: cohort_and_mu(m, args.ks) for m in pools}
    sn = {k: scores(pools[model], pairs, mus[model][k])[0] for k in args.ks}
    val["snorm"] = {k: round(roc_auc_score(y, sn[k]), 4) for k in args.ks}
    k_best = max(sn, key=lambda k: val["snorm"][k])
    sn_gain = auc_gain(y, sn[k_best], sv[model], fams, boots)
    keep_sn_ver = sn_gain[0] > 0
    res["decisions"]["snorm_verification"] = {"base_setup": model, "val_auc_by_k": val["snorm"], "k_chosen_on_val": k_best,
                                              "val_auc_cosine": val["cosine"][model], "gain_95ci": sn_gain,
                                              "kept": bool(keep_sn_ver)}
    print("snorm ver", res["decisions"]["snorm_verification"], flush=True)

    # ---------- search, VAL families ----------
    agg = json.loads((ROOT / "results" / "phase4_search.json").read_text())["aggregation"]
    ra, pa = agg["relatives"], agg["photos"]
    parents, sibs, gender = load_roles()
    sres = {}
    searches = {}  # label -> (X, mu)
    for m in pools:
        d, X = scorers(m)
        imgs = defaultdict(list)
        for i, (p, ok) in enumerate(zip(d["paths"], d["ok"])):
            if ok:
                _, fam, mid, name = p.split("/")
                imgs[f"{fam}/{mid}"].append((i, name.split("_")[0]))
        if m == "buffalo_l":
            tune = Families(train_fams, imgs, parents, sibs, gender, args.seed)
            test = Families(val_fams, imgs, parents, sibs, gender, args.seed)
            probes = usable_probes(test, test.eligible, True)
            tprobes = usable_probes(tune, random.Random(args.seed).sample(tune.eligible, min(args.tune_probes, len(tune.eligible))), True)
        mu_arr = lambda k, m=m, d=d: np.array([mus[m][k][p] for p in d["paths"]], np.float32)
        searches[(m, "cos")] = (X["cosine"], None)
        k = k_best
        searches[(m, "snorm")] = (X["cosine"], mu_arr(k))
    fam_arr = np.array([fam_of(c) for c in probes])
    raws = {}
    for (m, kind), (X, mu) in searches.items():
        summ, raw = search(test, X, probes, ra, pa, True, mu=mu)
        sres[f"{m}/{kind}"] = summ
        raws[f"{m}/{kind}"] = raw[4][0]  # rung 5 ranks
        raws[f"{m}/{kind}|r4"] = raw[3][0]
    # sanity: the plain setup reproduces the published Phase 4 numbers
    p4 = json.loads((ROOT / "results" / "phase4_search.json").read_text())["search"]["cosine"][RUNGS[4]]
    assert abs(sres["buffalo_l/cos"][RUNGS[4]]["mAP"] - p4["mAP"]) < 1e-3, (sres["buffalo_l/cos"][RUNGS[4]], p4)
    cmp = {("buffalo_l/cos", "buffalo_l_flip/cos"): None, (f"{model}/cos", f"{model}/snorm"): None}
    bs = bootstrap(raws | cmp, fam_arr, args.boot, args.seed)
    flip_s = bs["mAP buffalo_l_flip/cos - buffalo_l/cos"]
    sn_s = bs[f"mAP {model}/snorm - {model}/cos"]
    keep_sn_search = sn_s[0] > 0
    res["decisions"]["flip"]["search_rung5_mAP_gain_95ci"] = flip_s
    res["decisions"]["snorm_search"] = {"k": k_best, "rung5_mAP_gain_95ci": sn_s, "kept": bool(keep_sn_search),
                                        "note": "search has no separate test: gallery = val families (Phase 4 protocol)"}
    print("search flip gain", flip_s, "snorm gain", sn_s, flush=True)
    sel = (model, "snorm" if keep_sn_search else "cos")
    X_sel, mu_sel = searches[sel]
    base_label = f"{model}/{sel[1]}"

    # ---------- learned family score ----------
    tab_tune = feature_table(tune, X_sel, tprobes, mu_sel)
    Xtr = np.concatenate([t[0] for t in tab_tune])
    ytr = np.concatenate([np.arange(len(t[0])) == t[2] for t in tab_tune])
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(sc.transform(Xtr), ytr)
    tab_val = feature_table(test, X_sel, probes, mu_sel)
    rk5, n5 = lr_ranks(tab_val, lr, sc, True)
    rk4, n4 = lr_ranks(tab_val, lr, sc, False)
    from search_eval import summarise
    lr_summ = {RUNGS[3]: summarise(rk4, n4), RUNGS[4]: summarise(rk5, n5)}
    bs2 = bootstrap({base_label: raws[base_label], "LR": rk5, (base_label, "LR"): None}, fam_arr, args.boot, args.seed)
    lr_gain = bs2[f"mAP LR - {base_label}"]
    keep_lr = lr_gain[0] > 0
    names = ["parents mean-of-means", "parents max", "parents top2", "parents log1p photos", "parents present",
             "sibs mean-of-means", "sibs max", "sibs top2", "sibs log1p photos", "sibs present"]
    res["decisions"]["learned_family_score"] = {
        "fit_on": f"{len(tprobes)} train-family probes x {len(tune.declared)} train families, rung 4 features",
        "features": names, "coef_standardised": [round(float(c), 3) for c in lr.coef_[0]],
        "rung5_mAP_gain_95ci_vs_" + base_label: lr_gain, "rung5": lr_summ[RUNGS[4]], "rung4": lr_summ[RUNGS[3]],
        "kept": bool(keep_lr)}
    print("LR", res["decisions"]["learned_family_score"], flush=True)

    # ---------- final: search ladder and official TEST verification (once) ----------
    final_search = sres[base_label]
    res["search_val_families"] = {"baseline_phase4_cosine": json.loads((ROOT / "results" / "phase4_search.json").read_text())["search"]["cosine"],
                                  "final_scorer": base_label, "final_scorer_ladder": final_search,
                                  "learned_family_score_rungs_4_5": lr_summ if keep_lr else None}
    use_sn = keep_sn_ver
    fin = {"embeddings": model, "snorm_k": k_best if use_sn else 0}
    tp, T = load(model, "test"), test_pairs()
    mu_pool = mus[model][k_best] if use_sn else None
    C = np.stack([e for p, (e, o) in pools[model].items() if o and p.split("/")[1] in train_fams])
    mu_test = dict(zip(tp, cohort_mu(np.stack([e for e, _ in tp.values()]), C, [k_best])[k_best])) if use_sn else None
    vs = {r: scores(pools[model], V[r][0], mu_pool)[0] for r in RELATIONS}
    thr = best_threshold(np.concatenate(list(vs.values())), y)
    allt_s, allt_y, per = [], [], {}
    for r in RELATIONS:
        ts, miss = scores(tp, T[r][0], mu_test)
        ty = np.array(T[r][1])
        allt_s.append(ts); allt_y.append(ty)
        per[r] = {"acc": round(float(((ts >= thr) == ty).mean()), 4), "auc": round(roc_auc_score(ty, ts), 4), "pairs": len(ty)}
    s_all, y_all = np.concatenate(allt_s), np.concatenate(allt_y)
    base = json.loads((ROOT / "results" / "phase2_baseline.json").read_text())["test"]
    fin |= {"val_threshold": thr, "test_acc": round(float(((s_all >= thr) == y_all).mean()), 4),
            "test_auc": round(roc_auc_score(y_all, s_all), 4), "per_relation": per,
            "baseline_test_acc": base["all"]["acc"], "baseline_test_auc": base["all"]["auc"],
            "baseline_per_relation_acc": {r: base[r]["acc"] for r in RELATIONS}}
    res["final_verification_test"] = fin
    print("TEST", {k: v for k, v in fin.items() if k != "per_relation"}, flush=True)
    (ROOT / "results" / "phase8_stageA.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
