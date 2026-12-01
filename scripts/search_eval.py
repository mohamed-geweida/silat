"""Phase 4: tri-subject verification and family search on FIW (our protocol, see docs/DATA.md).

The Kaggle FIW copy has no official T-2/T-3 lists and the official test faces are anonymised, so:
  test families  = our 157 val families (user decision; they were used in Phase 3 for early stopping/threshold)
  tune families  = train families, cosine scorer only (aggregation choice + tri-subject threshold)

Roles come from the public relation lists: fd/fs/md/ms give parents and gender, bb/ss/sibs give siblings.
Eligible child = has faces, both parents have faces, >= 1 sibling has faces.

Search: each gallery family declares one eligible child as its missing child (seeded); its evidence is
that child's parents and siblings, never the child itself. A probe is an eligible child (one photo, seeded);
its own family declares the probe. Relative images cut from the probe's source photo are dropped;
--strict (default) also drops relative images from ANY photo the probe appears in (group photos),
since a real found child is never in the family's photos at the same moment.
Ladder: 1 one parent (1 photo) / 2 both parents / 3 + siblings / 4 + all photos / 5 + gender filter.
Metrics: top-1/5/10, mAP (one relevant family -> AP = 1/rank), exact random chance for the gallery size.

Tri-subject: (father, mother, child) one photo each, no shared photos; negative = child swapped for a
same-gender eligible child of another family. Score = relative aggregation over the two parents.

Usage:
    python scripts/search_eval.py [--seed 42] [--tune-probes 400]
Writes results/phase4_search.json and results/figures/phase4_ladder.png.
"""
import argparse
import json
import random
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from eval_baseline import best_threshold
from make_splits import PUB_LISTS, ROOT, read_pairs

RUNGS = ["1 one parent", "2 both parents", "3 + siblings", "4 + all photos", "5 + gender filter"]
AGG = {"mean": np.mean, "max": np.max}
fam_of = lambda m: m.split("/")[0]


def load_roles():
    parents, sibs, gender = defaultdict(dict), defaultdict(set), {}
    for rel, (g1, g2) in {"fd": "FD", "fs": "FS", "md": "MD", "ms": "MS"}.items():
        for a, b in read_pairs(PUB_LISTS / f"{rel}.csv"):
            parents[b][g1] = a
            gender[a], gender[b] = ("M" if g1 == "F" else "F"), ("F" if g2 == "D" else "M")
    for rel in ("bb", "ss", "sibs"):
        for a, b in read_pairs(PUB_LISTS / f"{rel}.csv"):
            sibs[a].add(b); sibs[b].add(a)
    return parents, sibs, gender


def scorers(model="buffalo_l"):
    d = np.load(ROOT / "data" / "embeddings" / f"{model}_pool.npz")
    E = d["emb"]
    W = torch.load(ROOT / "data" / "models" / "metric_id.pt")["state_dict"]["proj.weight"].numpy()
    P = E @ W.T
    P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-9)
    P[~d["ok"]] = 0
    # monotone per pair: the head's logit is scale*cos(projected)+bias, so projected cosine ranks identically
    return d, {"cosine": E, "metric_id": P}


class Families:
    def __init__(self, fams, imgs, parents, sibs, gender, seed):
        rng = random.Random(seed)
        self.imgs, self.parents, self.gender = imgs, parents, gender
        self.sibs = {c: sorted(s for s in sibs[c] if imgs[s]) for c in parents}
        self.eligible = sorted(c for c in parents if fam_of(c) in fams and imgs[c] and len(parents[c]) == 2
                               and all(imgs[p] for p in parents[c].values()) and self.sibs[c])
        by_fam = defaultdict(list)
        for c in self.eligible:
            by_fam[fam_of(c)].append(c)
        self.declared = {f: rng.choice(cs) for f, cs in sorted(by_fam.items())}
        self.one_parent = {c: rng.choice("FM") for c in self.eligible}
        members = {m for c in self.eligible for m in [c, *parents[c].values(), *self.sibs[c]]}
        self.one_photo = {m: rng.randrange(len(imgs[m])) for m in sorted(members)}
        self.probe_photo = {c: rng.randrange(len(imgs[c])) for c in self.eligible}

    def relatives(self, child, rung):
        p = self.parents[child]
        if rung == 0:
            return [p[self.one_parent[child]]]
        return [p["F"], p["M"]] + (self.sibs[child] if rung >= 2 else [])

    def images(self, m, rung, banned_photo):
        """Pool indices of member m usable as evidence (never from the probe's source photo)."""
        allowed = [(i, ph) for i, ph in self.imgs[m] if ph not in banned_photo]
        if rung >= 3:
            return [i for i, _ in allowed]
        fixed = self.imgs[m][self.one_photo[m]]
        return [fixed[0]] if fixed[1] not in banned_photo else [i for i, _ in allowed[:1]]

    def family_score(self, s, child, rung, banned, rel_agg, photo_agg):
        per = [AGG[photo_agg](s[ix]) for m in self.relatives(child, rung) if (ix := self.images(m, rung, banned))]
        return AGG[rel_agg](per) if per else -np.inf


def banned_photos(F, c, strict):
    """Photo ids whose faces may not be used as evidence for probe c."""
    return {ph for _, ph in F.imgs[c]} if strict else {F.imgs[c][F.probe_photo[c]][1]}


def summarise(rk, n):
    """Metrics for ranks rk of the true family in galleries of size n."""
    return {"probes": len(rk), "gallery_mean": round(float(n.mean()), 1),
            **{f"top{k}": round(float((rk <= k).mean()), 4) for k in (1, 5, 10)},
            "mAP": round(float((1 / rk).mean()), 4),
            # share of wrong families the true family beats; comparable to a pair-level AUC
            "search_auc": round(float(np.mean(1 - (rk - 1) / (n - 1))), 4),
            "chance": {**{f"top{k}": round(float(np.mean(np.minimum(k, n) / n)), 4) for k in (1, 5, 10)},
                       "mAP": round(float(np.mean([np.sum(1 / np.arange(1, m + 1)) / m for m in n])), 4)}}


def usable_probes(F, probes, strict):
    """Probes whose own family keeps evidence at rung 1 after the photo rule (so every rung has evidence).
    Without this, a family left with no usable photo ranks last for reasons unrelated to the model."""
    return [c for c in probes if F.images(F.relatives(c, 0)[0], 0, banned_photos(F, c, strict))]


def search(F, X, probes, rel_agg, photo_agg, strict, rungs=range(5), mu=None):
    """Returns ({rung: metrics}, {rung: (ranks, gallery sizes)}). X = embeddings for the scorer.
    mu = per-face s-norm offsets (eval_baseline.cohort_mu); the probe's own term is constant per probe, so dropped."""
    ranks, sizes = defaultdict(list), defaultdict(list)
    for c in probes:
        pi = F.imgs[c][F.probe_photo[c]][0]
        banned = banned_photos(F, c, strict)
        s = X @ X[pi] - (0.5 * mu if mu is not None else 0)
        for r in rungs:
            fams = [f for f in F.declared if r < 4 or F.gender[F.declared[f] if f != fam_of(c) else c] == F.gender[c]]
            sc = {f: F.family_score(s, c if f == fam_of(c) else F.declared[f], min(r, 3), banned, rel_agg, photo_agg)
                  for f in fams}
            true = sc[fam_of(c)]
            ranks[r].append(1 + sum(v > true for v in sc.values()))
            sizes[r].append(len(fams))
    raw = {r: (np.array(ranks[r]), np.array(sizes[r])) for r in rungs}
    return {RUNGS[r]: summarise(*raw[r]) for r in rungs}, raw


def face_level_map(F, X, probes, strict):
    """Literature-style retrieval: rank every other test face for the probe image; relevant = faces of the
    probe's relatives (same family). The probe's own faces and banned photos are removed."""
    idx = np.array(sorted({i for m, v in F.imgs.items() if fam_of(m) in F.declared for i, _ in v}))
    fam_idx = {i: fam_of(m) for m, v in F.imgs.items() if fam_of(m) in F.declared for i, _ in v}
    photo = {i: ph for m, v in F.imgs.items() for i, ph in v}
    aps = []
    for c in probes:
        pi = F.imgs[c][F.probe_photo[c]][0]
        own = {i for i, _ in F.imgs[c]}
        banned = banned_photos(F, c, strict)
        keep = np.array([i for i in idx if i not in own and photo[i] not in banned])
        rel = np.array([fam_idx[i] == fam_of(c) for i in keep])
        if not rel.any():
            continue
        order = np.argsort(-(X[keep] @ X[pi]))
        hits = rel[order]
        prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        aps.append(float(prec[hits].mean()))
    return {"probes": len(aps), "gallery_faces": int(len(idx)), "mAP": round(float(np.mean(aps)), 4)}


def bootstrap(raws, fams, n_boot, seed):
    """Family bootstrap (probes resampled by family). raws: {label: ranks}. Returns 95% CIs for mAP and
    top-10, and for paired differences given as (label_a, label_b) keys."""
    rng = np.random.default_rng(seed)
    uf = np.unique(fams)
    rows = {f: np.flatnonzero(fams == f) for f in uf}
    boots = [np.concatenate([rows[f] for f in rng.choice(uf, len(uf))]) for _ in range(n_boot)]
    ci = lambda v: [round(float(np.quantile(v, q)), 4) for q in (0.025, 0.975)]
    metric = {"mAP": lambda rk: (1 / rk).mean(), "top10": lambda rk: (rk <= 10).mean()}
    out = {}
    for key, val in raws.items():
        for m, fn in metric.items():
            if isinstance(key, tuple):
                a, b = (raws[k] for k in key)
                out[f"{m} {key[1]} - {key[0]}"] = ci([fn(b[i]) - fn(a[i]) for i in boots])
            else:
                out[f"{m} {key}"] = ci([fn(val[i]) for i in boots])
    return out


def triplets(F, rng, strict):
    """[(father idx, mother idx, child idx, label)], one photo each, no shared source photo."""
    by_gender = defaultdict(list)
    for c in F.eligible:
        by_gender[F.gender[c]].append(c)
    out = []
    for c in F.eligible:
        ci = F.imgs[c][F.probe_photo[c]][0]
        par = [F.images(F.parents[c][g], 0, banned_photos(F, c, strict)) for g in "FM"]
        if not all(par):
            continue
        neg = rng.choice([o for o in by_gender[F.gender[c]] if fam_of(o) != fam_of(c)])
        out += [(par[0][0], par[1][0], ci, 1), (par[0][0], par[1][0], F.imgs[neg][F.probe_photo[neg]][0], 0)]
    return np.array(out)


def tri_scores(X, t, rel_agg):
    f, m = (X[t[:, 0]] * X[t[:, 2]]).sum(1), (X[t[:, 1]] * X[t[:, 2]]).sum(1)
    return AGG[rel_agg](np.stack([f, m]), axis=0), f, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tune-probes", type=int, default=400)
    ap.add_argument("--no-strict", dest="strict", action="store_false",
                    help="only drop the probe's own source photo (rule 2 minimum)")
    args = ap.parse_args()

    d, X = scorers()
    split = json.loads((ROOT / "configs" / "fiw_splits.json").read_text())
    imgs = defaultdict(list)  # member -> [(pool idx, photo id)]
    for i, (p, ok) in enumerate(zip(d["paths"], d["ok"])):
        if ok:
            _, fam, mid, name = p.split("/")
            imgs[f"{fam}/{mid}"].append((i, name.split("_")[0]))
    parents, sibs, gender = load_roles()
    tune = Families(set(split["train"]), imgs, parents, sibs, gender, args.seed)
    test = Families(set(split["val"]), imgs, parents, sibs, gender, args.seed)
    assert not {fam_of(c) for c in tune.eligible} & {fam_of(c) for c in test.eligible}

    # 1) Aggregation choice on train families, cosine only, rung 4 (all evidence, no filter), by mAP
    tprobes = usable_probes(tune, random.Random(args.seed).sample(tune.eligible, min(args.tune_probes, len(tune.eligible))), args.strict)
    probes = usable_probes(test, test.eligible, args.strict)
    choice = {f"{ra}/{pa}": search(tune, X["cosine"], tprobes, ra, pa, args.strict, rungs=[3])[0][RUNGS[3]]["mAP"]
              for ra in AGG for pa in AGG}
    rel_agg, photo_agg = max(choice, key=choice.get).split("/")
    print("tune (train families, cosine, rung 4 mAP):", choice, "->", rel_agg, photo_agg, flush=True)

    # 2) Tri-subject threshold on train triplets (cosine), applied to both scorers on test
    t_tune, t_test = triplets(tune, random.Random(args.seed), args.strict), triplets(test, random.Random(args.seed), args.strict)
    thr = best_threshold(tri_scores(X["cosine"], t_tune, rel_agg)[0], t_tune[:, 3])

    res = {"protocol": "our FIW search protocol (docs/DATA.md); test = val families, tune = train families",
           "seed": args.seed, "strict_photos": args.strict, "aggregation": {"relatives": rel_agg, "photos": photo_agg, "tune_mAP": choice},
           "test_families_in_gallery": len(test.declared), "test_probes": len(probes),
           "test_probes_dropped_no_usable_evidence": len(test.eligible) - len(probes),
           "tri_subject": {}, "search": {}, "face_level_retrieval": {}}
    raws = {}
    y = t_test[:, 3]
    for name, E in X.items():
        s, f, m = tri_scores(E, t_test, rel_agg)
        res["tri_subject"][name] = {"triplets": len(y), "auc_father_mother": round(roc_auc_score(y, s), 4),
                                    "auc_father_only": round(roc_auc_score(y, f), 4),
                                    "auc_mother_only": round(roc_auc_score(y, m), 4)}
        if name == "cosine":
            res["tri_subject"][name] |= {"threshold_from_train": round(thr, 4), "acc": round(float(((s >= thr) == y).mean()), 4)}
        res["search"][name], raw = search(test, E, probes, rel_agg, photo_agg, args.strict)
        raws.update({f"{name} | {RUNGS[r]}": raw[r][0] for r in raw})
        res["face_level_retrieval"][name] = face_level_map(test, E, probes, args.strict)
        print(name, json.dumps(res["tri_subject"][name]), flush=True)
        for r, v in res["search"][name].items():
            print(f"  {r:20} top1 {v['top1']:.3f} top5 {v['top5']:.3f} top10 {v['top10']:.3f} mAP {v['mAP']:.3f}"
                  f" sAUC {v['search_auc']:.3f} | chance top10 {v['chance']['top10']:.3f} mAP {v['chance']['mAP']:.3f}"
                  f" | gallery {v['gallery_mean']}")
    # Uncertainty: family bootstrap for each rung, each ladder step, and metric_id vs cosine
    pairs = {}
    for name in X:
        for r in range(1, 5):
            pairs[(f"{name} | {RUNGS[r - 1]}", f"{name} | {RUNGS[r]}")] = None
    for r in RUNGS:
        pairs[(f"cosine | {r}", f"metric_id | {r}")] = None
    fams = np.array([fam_of(c) for c in probes])
    res["bootstrap_95ci"] = {"n": 1000, "unit": "probe family", **bootstrap(raws | pairs, fams, 1000, args.seed)}
    print("face-level retrieval (literature-style):", res["face_level_retrieval"])
    for k, v in res["bootstrap_95ci"].items():
        if " - " in k:
            print(f"  {k:70} {v}")
    tag = "" if args.strict else "_nonstrict"
    (ROOT / "results" / f"phase4_search{tag}.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.38
    for j, name in enumerate(X):
        v = [res["search"][name][r]["top10"] for r in RUNGS]
        bars = ax.bar(np.arange(5) + (j - 0.5) * w, v, w, label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.step(np.arange(6) - 0.5, [res["search"]["cosine"][r]["chance"]["top10"] for r in RUNGS] +
            [res["search"]["cosine"][RUNGS[-1]]["chance"]["top10"]], where="post", color="k", ls="--", label="random chance")
    ax.set_xticks(range(5), RUNGS, fontsize=8)
    ax.set_ylabel("top-10 accuracy"); ax.set_ylim(0, 1); ax.legend(fontsize=8)
    ax.set_title(f"Family search on {len(test.declared)} val families, {len(probes)} probes (candidates to check)")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / f"phase4_ladder{tag}.png", dpi=110)


if __name__ == "__main__":
    main()
