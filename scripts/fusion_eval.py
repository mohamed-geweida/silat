"""Phase 5: age-matched kinship (RQ4), childhood-photo fusion (RQ5) and confidence/coverage, on FIW.

FIW has no ages: ages are buffalo_l genderage *estimates* (scripts/estimate_ages.py, roughly +-8 years), and
no AgeDB / FG-NET / UB KinFace yet, so everything here is an FIW proxy and labelled as such.

Same families, probes, strict photo rule and scorer (frozen buffalo_l cosine) as Phase 4 (search_eval.py).
Tune = train families, test = val families. Seed 42.

RQ4  child photo vs parent photo of similar estimated age ("age-matched") vs the parent photo with the largest
     age gap ("mismatched"), for parents with >= 2 photos whose ages differ by >= --min-spread years.
     Negatives: the same rule applied to a same-role parent of another family. AUC + family bootstrap.
     Also AUC vs estimated age gap for kinship pairs and for same-person pairs (face matching).
RQ5  Search with a "childhood photo" of the missing child: the declared child's youngest-looking photo (never the
     probe's own source photo), available for a seeded 50% of families. Rankers: kinship only, photo only,
     weighted sum (weight tuned on train), logistic regression [kin, photo, available] (fit on train).
     Gender filter on (full Phase 4 system).
Coverage: confidence = score margin between rank-1 and rank-2 family; top-1/top-10 accuracy vs coverage.

Usage:
    python scripts/fusion_eval.py [--seed 42] [--min-spread 10] [--photo-share 0.5]
Writes results/phase5_fusion.json, results/figures/phase5_age_gap.png, results/figures/phase5_coverage.png.
"""
import argparse
import json
import random
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from make_splits import ROOT
from search_eval import Families, banned_photos, fam_of, load_roles, scorers, summarise, usable_probes


def auc_ci(y, s, fams, n_boot, rng):
    uf = np.unique(fams)
    rows = {f: np.flatnonzero(fams == f) for f in uf}
    vals = []
    for _ in range(n_boot):
        i = np.concatenate([rows[f] for f in rng.choice(uf, len(uf))])
        if 0 < y[i].sum() < len(i):
            vals.append(roc_auc_score(y[i], s[i]))
    return [round(float(np.quantile(vals, q)), 4) for q in (0.025, 0.975)]


def rq4(F, E, age, rng, min_spread, n_boot):
    """Age-matched vs mismatched parent photo, same child photo."""
    kids = [c for c in F.parents if fam_of(c) in {fam_of(x) for x in F.eligible} and F.imgs[c]
            and len(F.parents[c]) == 2 and all(F.imgs[p] for p in F.parents[c].values())]
    kids.sort()
    by_role = defaultdict(list)
    for c in kids:
        for g, p in F.parents[c].items():
            by_role[g].append(p)

    def pick(p, a_c, banned):
        cand = [i for i, ph in F.imgs[p] if ph not in banned and age[i] >= 0]
        if len(cand) < 2:
            return None
        gaps = np.abs(age[cand] - a_c)
        if age[cand].max() - age[cand].min() < min_spread:
            return None
        return cand[int(np.argmin(gaps))], cand[int(np.argmax(gaps))]

    rows = []  # (label, s_matched, s_mismatched, gap_matched, gap_mismatched, family)
    for c in kids:
        ci = F.imgs[c][rng.randrange(len(F.imgs[c]))][0]
        if age[ci] < 0:
            continue
        banned = {ph for _, ph in F.imgs[c]}
        for g, p in F.parents[c].items():
            pos = pick(p, age[ci], banned)
            if pos is None:
                continue
            for _ in range(50):  # negative parent with the same photo rule
                q = rng.choice(by_role[g])
                if fam_of(q) != fam_of(c) and (neg := pick(q, age[ci], set())) is not None:
                    break
            else:
                continue
            for lab, (m, mm) in ((1, pos), (0, neg)):
                rows.append((lab, float(E[m] @ E[ci]), float(E[mm] @ E[ci]),
                             abs(int(age[m]) - int(age[ci])), abs(int(age[mm]) - int(age[ci])), fam_of(c)))
    y = np.array([r[0] for r in rows]); sm = np.array([r[1] for r in rows]); smm = np.array([r[2] for r in rows])
    fams = np.array([r[5] for r in rows])
    brng = np.random.default_rng(0)
    uf = np.unique(fams); idx = {f: np.flatnonzero(fams == f) for f in uf}
    diffs = []
    for _ in range(n_boot):
        i = np.concatenate([idx[f] for f in brng.choice(uf, len(uf))])
        diffs.append(roc_auc_score(y[i], sm[i]) - roc_auc_score(y[i], smm[i]))
    pos = y == 1
    return {"pairs": int(len(y)), "positives": int(pos.sum()), "families": int(len(uf)),
            "auc_age_matched": round(roc_auc_score(y, sm), 4), "auc_age_mismatched": round(roc_auc_score(y, smm), 4),
            "auc_gain_95ci": [round(float(np.quantile(diffs, q)), 4) for q in (0.025, 0.975)],
            "median_est_age_gap_matched": float(np.median([r[3] for r in rows if r[0]])),
            "median_est_age_gap_mismatched": float(np.median([r[4] for r in rows if r[0]]))}


def age_gap_curves(F, E, age, rng, bins):
    """AUC per estimated-age-gap bin: kinship (child-parent) and face matching (same person, other photo)."""
    kin, ident = defaultdict(lambda: ([], [])), defaultdict(lambda: ([], []))
    members = sorted(m for m in F.imgs if fam_of(m) in {fam_of(x) for x in F.eligible} and F.imgs[m])
    people_by_gender = defaultdict(list)
    for m in members:
        if m in F.gender:
            people_by_gender[F.gender[m]].append(m)
    binof = lambda g: next(b for b in bins if b[0] <= g < b[1])
    for c in [c for c in members if c in F.parents]:
        for p in F.parents[c].values():
            others = [q for q in members if q in F.gender and F.gender[q] == F.gender[p] and fam_of(q) != fam_of(c)]
            if not F.imgs[p] or not others:
                continue
            for i, phi in F.imgs[c]:
                for lab, person in ((1, p), (0, rng.choice(others))):
                    for j, phj in F.imgs[person]:
                        if phi != phj and age[i] >= 0 and age[j] >= 0:
                            b = binof(abs(int(age[i]) - int(age[j])))
                            kin[b][0].append(lab); kin[b][1].append(float(E[i] @ E[j]))
    for m in members:
        if m not in F.gender:
            continue
        others = [q for q in people_by_gender[F.gender[m]] if fam_of(q) != fam_of(m)]
        im = F.imgs[m]
        for x in range(len(im)):
            for y in range(x + 1, len(im)):
                (i, phi), (j, phj) = im[x], im[y]
                if phi == phj or age[i] < 0 or age[j] < 0:
                    continue
                b = binof(abs(int(age[i]) - int(age[j])))
                ident[b][0].append(1); ident[b][1].append(float(E[i] @ E[j]))
                k, _ = rng.choice(F.imgs[rng.choice(others)])
                if age[k] >= 0:  # negative: other person, same gender, binned by its own gap
                    b2 = binof(abs(int(age[i]) - int(age[k])))
                    ident[b2][0].append(0); ident[b2][1].append(float(E[i] @ E[k]))
    out = {}
    for name, d in (("kinship_child_parent", kin), ("face_matching_same_person", ident)):
        out[name] = {f"{b[0]}-{b[1]}": {"pairs": len(d[b][0]), "positives": int(sum(d[b][0])),
                                         "auc": round(roc_auc_score(*d[b]), 4) if 0 < sum(d[b][0]) < len(d[b][0]) else None}
                     for b in bins if b in d}
    return out


def probe_tables(F, E, age, probes, avail, rel_agg="mean", photo_agg="mean"):
    """Per probe: families (gender-filtered), kinship score, childhood-photo score, availability, true index."""
    tabs = []
    for c in probes:
        pi, pph = F.imgs[c][F.probe_photo[c]]
        banned = banned_photos(F, c, True)
        s = E @ E[pi]
        fams = [f for f in F.declared if F.gender[F.declared[f] if f != fam_of(c) else c] == F.gender[c]]
        kin, ph, av = [], [], []
        for f in fams:
            d = c if f == fam_of(c) else F.declared[f]
            kin.append(F.family_score(s, d, 3, banned, rel_agg, photo_agg))
            cand = [i for i, q in F.imgs[d] if not (d == c and q == pph) and age[i] >= 0]
            ok = avail[f] and bool(cand)
            av.append(ok)
            young = min(cand, key=lambda i: age[i]) if cand else None  # youngest-looking photo
            ph.append(float(s[young]) if ok else 0.0)
            if d == c:
                gap = abs(int(age[young]) - int(age[pi])) if ok and age[pi] >= 0 else None
        tabs.append({"probe": c, "kin": np.array(kin), "photo": np.array(ph), "avail": np.array(av, bool),
                     "true": fams.index(fam_of(c)), "photo_age_gap": gap})
    return tabs


def rank_all(tabs, fn):
    ranks, sizes, margins = [], [], []
    for t in tabs:
        sc = fn(t)
        ranks.append(1 + int((sc > sc[t["true"]]).sum()))
        sizes.append(len(sc))
        top2 = np.sort(sc)[-2:]
        margins.append(float(top2[1] - top2[0]))
    return np.array(ranks), np.array(sizes), np.array(margins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-spread", type=int, default=10)
    ap.add_argument("--photo-share", type=float, default=0.5)
    ap.add_argument("--tune-probes", type=int, default=400)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()

    d, X = scorers()
    E = X["cosine"]
    ad = np.load(ROOT / "data" / "embeddings" / "buffalo_l_pool_age.npz")
    assert (ad["paths"] == d["paths"]).all()
    age = ad["age"].astype(int)
    split = json.loads((ROOT / "configs" / "fiw_splits.json").read_text())
    imgs = defaultdict(list)
    for i, (p, ok) in enumerate(zip(d["paths"], d["ok"])):
        if ok:
            _, fam, mid, name = p.split("/")
            imgs[f"{fam}/{mid}"].append((i, name.split("_")[0]))
    parents, sibs, gender = load_roles()
    tune = Families(set(split["train"]), imgs, parents, sibs, gender, args.seed)
    test = Families(set(split["val"]), imgs, parents, sibs, gender, args.seed)
    res = {"note": "FIW proxy: ages are model estimates; childhood photo = youngest-looking other photo of the child",
           "seed": args.seed, "scorer": "buffalo_l cosine (frozen)", "strict_photos": True}

    # RQ4
    rng = random.Random(args.seed)
    res["rq4_age_matched"] = rq4(test, E, age, rng, args.min_spread, args.boot)
    bins = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 100)]
    res["age_gap_curves"] = age_gap_curves(test, E, age, random.Random(args.seed), bins)
    print("RQ4:", res["rq4_age_matched"], flush=True)
    print("age-gap AUC:", json.dumps(res["age_gap_curves"]), flush=True)

    # RQ5: availability of a childhood photo per family (seeded), same rule on train and val
    arng = random.Random(args.seed + 1)
    avail_tune = {f: arng.random() < args.photo_share for f in sorted(tune.declared)}
    avail_test = {f: arng.random() < args.photo_share for f in sorted(test.declared)}
    tprobes = usable_probes(tune, random.Random(args.seed).sample(tune.eligible, min(args.tune_probes, len(tune.eligible))), True)
    T_tune = probe_tables(tune, E, age, tprobes, avail_tune)
    T_test = probe_tables(test, E, age, usable_probes(test, test.eligible, True), avail_test)

    # weighted sum: weight on the photo score, tuned on train families by mAP
    grid = [0, 0.25, 0.5, 1, 2, 4, 8]
    wsum = lambda w: (lambda t: t["kin"] + w * t["photo"] * t["avail"])
    tune_map = {w: float((1 / rank_all(T_tune, wsum(w))[0]).mean()) for w in grid}
    w_best = max(tune_map, key=tune_map.get)
    # logistic regression on (probe, family) rows from train families
    Xtr = np.concatenate([np.c_[t["kin"], t["photo"] * t["avail"], t["avail"]] for t in T_tune])
    ytr = np.concatenate([np.arange(len(t["kin"])) == t["true"] for t in T_tune])
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Xtr, ytr)
    lr_fn = lambda t: lr.decision_function(np.c_[t["kin"], t["photo"] * t["avail"], t["avail"]])
    rankers = {"kinship only": lambda t: t["kin"],
               "childhood photo only": lambda t: np.where(t["avail"], t["photo"], -np.inf),
               f"weighted sum (w={w_best})": wsum(w_best),
               "logistic regression": lr_fn}
    res["rq5_fusion"] = {"photo_share": args.photo_share, "weighted_sum_tune_mAP": tune_map, "weight_chosen": w_best,
                         "lr_coef [kin, photo, available]": [round(float(c), 3) for c in lr.coef_[0]],
                         "test_probes": len(T_test),
                         "true_family_has_photo": int(sum(t["avail"][t["true"]] for t in T_test)),
                         "est_age_gap_probe_vs_childhood_photo": {
                             k: float(f(gaps)) for k, f in (("median", np.median), ("p90", lambda a: np.quantile(a, .9)))}
                         if (gaps := [t["photo_age_gap"] for t in T_test if t["photo_age_gap"] is not None]) else None,
                         "all_probes": {}, "probes_with_photo": {}, "probes_without_photo": {}}
    has = np.array([t["avail"][t["true"]] for t in T_test])
    fams = np.array([fam_of(t["probe"]) for t in T_test])
    raws = {}
    for name, fn in rankers.items():
        rk, n, mg = rank_all(T_test, fn)
        raws[name] = (rk, n, mg)
        res["rq5_fusion"]["all_probes"][name] = summarise(rk, n)
        res["rq5_fusion"]["probes_with_photo"][name] = summarise(rk[has], n[has])
        res["rq5_fusion"]["probes_without_photo"][name] = summarise(rk[~has], n[~has])
    # bootstrap: fused - kinship only, mAP, all probes
    brng = np.random.default_rng(args.seed)
    uf = np.unique(fams); idx = {f: np.flatnonzero(fams == f) for f in uf}
    boots = [np.concatenate([idx[f] for f in brng.choice(uf, len(uf))]) for _ in range(args.boot)]
    base = raws["kinship only"][0]
    res["rq5_fusion"]["mAP_gain_over_kinship_95ci"] = {
        name: [round(float(np.quantile([(1 / raws[name][0][i]).mean() - (1 / base[i]).mean() for i in boots], q)), 4)
               for q in (0.025, 0.975)] for name in rankers if name != "kinship only"}
    for part in ("all_probes", "probes_with_photo", "probes_without_photo"):
        print(part)
        for name, v in res["rq5_fusion"][part].items():
            print(f"  {name:26} top1 {v['top1']:.3f} top10 {v['top10']:.3f} mAP {v['mAP']:.3f} (n={v['probes']})")
    print("gain CIs:", res["rq5_fusion"]["mAP_gain_over_kinship_95ci"])

    # Coverage: best fused ranker (by train mAP between the two fusion methods -> choose on tune)
    tune_lr = float((1 / rank_all(T_tune, lr_fn)[0]).mean())
    chosen = "logistic regression" if tune_lr >= tune_map[w_best] else f"weighted sum (w={w_best})"
    res["coverage"] = {"ranker": chosen, "chosen_on": "train families mAP", "curve": {}}
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name in ("kinship only", chosen):
        rk, _, mg = raws[name]
        order = np.argsort(-mg)
        cov = np.linspace(0.1, 1, 10)
        top1 = [float((rk[order[:max(1, int(round(q * len(rk))))]] <= 1).mean()) for q in cov]
        top10 = [float((rk[order[:max(1, int(round(q * len(rk))))]] <= 10).mean()) for q in cov]
        res["coverage"]["curve"][name] = {"coverage": [round(float(q), 2) for q in cov],
                                          "top1": [round(v, 4) for v in top1], "top10": [round(v, 4) for v in top10]}
        ax.plot(cov, top1, marker="o", label=f"{name}: top-1")
        ax.plot(cov, top10, marker="s", ls="--", label=f"{name}: top-10")
    ax.set_xlabel("coverage (share of probes, most confident first)"); ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.02); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    ax.set_title("Confidence vs accuracy, val families (candidates to check)", fontsize=10)
    fig.tight_layout(); fig.savefig(ROOT / "results" / "figures" / "phase5_coverage.png", dpi=110)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, d_ in res["age_gap_curves"].items():
        labs = [k for k, v in d_.items() if v["auc"] is not None]
        ax.plot(labs, [d_[k]["auc"] for k in labs], marker="o", label=name.replace("_", " "))
    ax.set_xlabel("estimated age gap between the two photos (years)"); ax.set_ylabel("AUC")
    ax.set_ylim(0.5, 1); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_title("FIW val: AUC vs estimated age gap (ages are model estimates)", fontsize=10)
    fig.tight_layout(); fig.savefig(ROOT / "results" / "figures" / "phase5_age_gap.png", dpi=110)

    (ROOT / "results" / "phase5_fusion.json").write_text(json.dumps(res, indent=2))
    print("coverage:", json.dumps(res["coverage"]))


if __name__ == "__main__":
    main()
