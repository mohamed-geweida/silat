"""Phase 3: train a kinship head on frozen face embeddings (data/embeddings/<encoder>_pool.npz).

Train pairs: train families only, resampled every epoch. Positives = listed member pairs (public
relation lists), image pairs never from the same source photo (CLAUDE.md rule 2). Negatives keep the
relation roles: p1 stays, p2 is swapped for the p2 of another pair of the same relation from a
different family. Balanced 50/50.
Val pairs: identical to Phase 2 (eval_baseline.val_pairs, seed 42) -> early stopping + threshold.
Test: official FIW private test, scored once with the val threshold.

Models (config "model"):
    mlp     [e1*e2, |e1-e2|, (e1-e2)^2, e1+e2] (+ relation one-hot if "use_relation") -> MLP -> logit
            "residual": logit = scale*cos(e1,e2) + bias + MLP(...), last layer zero-init -> starts at Phase 2
    metric  linear projection, L2-normalised; logit = scale * cosine + bias (logistic contrastive)
            "init_identity": 512x512 projection starting at I, loss += lambda_id * ||W - I||^2
Epoch -1 in the history = before training (for residual / identity heads it equals the Phase 2 cosine).

Usage:
    python scripts/train_kin.py configs/phase3_mlp.json
Writes results/phase3_<name>.json, data/models/<name>.pt, data/scores/<name>_test.npz (git-ignored).
"""
import argparse
import json
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from eval_baseline import RELATIONS, best_threshold, test_pairs, val_pairs
from make_splits import PUB_LISTS, ROOT, read_pairs


FEATURES = {"prod": lambda a, b: a * b, "absdiff": lambda a, b: (a - b).abs(),
            "sqdiff": lambda a, b: (a - b) ** 2, "sum": lambda a, b: a + b}  # all symmetric in (a, b)


class MLPHead(nn.Module):
    def __init__(self, dim, hidden, dropout, n_rel, features, residual):
        super().__init__()
        self.n_rel, self.features, self.residual = n_rel, features, residual
        self.net = nn.Sequential(nn.Linear(len(features) * dim + n_rel, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden // 4), nn.ReLU(), nn.Linear(hidden // 4, 1))
        if residual:
            nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
            self.scale, self.bias = nn.Parameter(torch.tensor(10.0)), nn.Parameter(torch.tensor(-0.6))

    def forward(self, a, b, rel):
        x = [FEATURES[f](a, b) for f in self.features]
        if self.n_rel:
            x.append(F.one_hot(rel, self.n_rel).float())
        out = self.net(torch.cat(x, 1)).squeeze(1)
        return out + self.scale * (a * b).sum(1) + self.bias if self.residual else out

    def penalty(self):
        return 0.0


class MetricHead(nn.Module):
    def __init__(self, dim, out_dim, init_identity, lambda_id):
        super().__init__()
        self.proj = nn.Linear(dim, out_dim, bias=False)
        self.lambda_id = lambda_id if init_identity else 0.0
        if init_identity:
            assert out_dim == dim
            nn.init.eye_(self.proj.weight)
        self.scale, self.bias = nn.Parameter(torch.tensor(10.0)), nn.Parameter(torch.tensor(-0.6))

    def penalty(self):
        if not self.lambda_id:
            return 0.0
        return self.lambda_id * (self.proj.weight - torch.eye(self.proj.weight.shape[0])).pow(2).sum()

    def forward(self, a, b, rel):
        cos = (F.normalize(self.proj(a), dim=1) * F.normalize(self.proj(b), dim=1)).sum(1)
        return self.scale * cos + self.bias


def train_member_pairs(imgs, train_fams):
    """{relation: [(member1, member2)]} for train families where both members have embedded faces."""
    out = {}
    for rel in RELATIONS:
        mp = [(a, b) for a, b in read_pairs(PUB_LISTS / f"{rel}.csv")]
        out[rel] = [(a, b) for a, b in mp if a.split("/")[0] in train_fams and imgs[a] and imgs[b]]
    return out


def sample_epoch(member_pairs, imgs, per_pair, rng):
    """Fresh positives and negatives: lists of (idx_a, idx_b, rel_id, label)."""
    rows = []
    for r, rel in enumerate(RELATIONS):
        mps = member_pairs[rel]
        for m1, m2 in mps:
            cand = [(a, b) for a, pa in imgs[m1] for b, pb in imgs[m2] if pa != pb]
            for a, b in rng.sample(cand, min(per_pair, len(cand))):
                rows.append((a, b, r, 1))
                while True:  # negative: same relation roles, other family
                    o1, o2 = rng.choice(mps)
                    if o2.split("/")[0] != m1.split("/")[0]:
                        break
                rows.append((a, rng.choice(imgs[o2])[0], r, 0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    cfg = json.loads(open(ap.parse_args().config).read())
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = random.Random(seed)

    d = np.load(ROOT / "data" / "embeddings" / f"{cfg['encoder']}_pool.npz")
    paths, E, ok = list(d["paths"]), torch.from_numpy(d["emb"]), d["ok"]
    pidx = {p: i for i, p in enumerate(paths)}
    split = json.loads((ROOT / "configs" / "fiw_splits.json").read_text())
    train_fams, val_fams = set(split["train"]), set(split["val"])
    assert not train_fams & val_fams

    imgs = defaultdict(list)  # "F0001/MID1" -> [(pool index, photo id)], train families only
    for i, p in enumerate(paths):
        fam, mid, name = p.split("/")[1:]
        if ok[i] and fam in train_fams:
            imgs[f"{fam}/{mid}"].append((i, name.split("_")[0]))
    member_pairs = train_member_pairs(imgs, train_fams)

    # Val: same pairs as Phase 2 (fresh Random(42), first call)
    pool = {p: (e, o) for p, e, o in zip(d["paths"], d["emb"], d["ok"])}
    V = val_pairs(pool, val_fams, 5, random.Random(42))
    val_fam_of = lambda p: p.split("/")[1]
    assert all(val_fam_of(a) in val_fams and val_fam_of(b) in val_fams for r in V for a, b in V[r][0])
    va = torch.tensor([pidx[a] for r in RELATIONS for a, _ in V[r][0]])
    vb = torch.tensor([pidx[b] for r in RELATIONS for _, b in V[r][0]])
    vr = torch.tensor([i for i, r in enumerate(RELATIONS) for _ in V[r][0]])
    vy = np.concatenate([V[r][1] for r in RELATIONS])

    n_rel = len(RELATIONS) if cfg.get("use_relation") else 0
    model = (MLPHead(512, cfg["hidden"], cfg["dropout"], n_rel,
                     cfg.get("features", ["prod", "absdiff", "sqdiff", "sum"]), cfg.get("residual", False))
             if cfg["model"] == "mlp" else
             MetricHead(512, cfg["out_dim"], cfg.get("init_identity", False), cfg.get("lambda_id", 0.0)))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    def predict(a, b, r):
        model.eval()
        with torch.no_grad():
            return torch.sigmoid(model(E[a], E[b], r)).numpy()

    auc0 = roc_auc_score(vy, predict(va, vb, vr))
    history = [{"epoch": -1, "val_auc": round(auc0, 4)}]  # before any training step
    print(history[-1], flush=True)
    best, best_state, bad = auc0, {k: v.clone() for k, v in model.state_dict().items()}, 0
    for epoch in range(cfg["epochs"]):
        rows = sample_epoch(member_pairs, imgs, cfg["per_pair"], rng)
        t = torch.tensor(rows)
        perm = torch.randperm(len(t))
        model.train()
        total = 0.0
        for s in range(0, len(t), cfg["batch"]):
            b = t[perm[s:s + cfg["batch"]]]
            loss = F.binary_cross_entropy_with_logits(model(E[b[:, 0]], E[b[:, 1]], b[:, 2]), b[:, 3].float())
            loss = loss + model.penalty()
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(b)
        auc = roc_auc_score(vy, predict(va, vb, vr))
        history.append({"epoch": epoch, "train_pairs": len(t), "loss": round(total / len(t), 4), "val_auc": round(auc, 4)})
        print(history[-1], flush=True)
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif (bad := bad + 1) >= cfg["patience"]:
            break
    model.load_state_dict(best_state)

    # Threshold on val, then the official test once
    vs = predict(va, vb, vr)
    thr = best_threshold(vs, vy)
    td = np.load(ROOT / "data" / "embeddings" / f"{cfg['encoder']}_test.npz")
    tidx = {p: i for i, p in enumerate(td["paths"])}
    TE, tok = torch.from_numpy(td["emb"]), td["ok"]
    T = test_pairs()
    leak = json.loads((ROOT / "results" / "test_leakage_check.json").read_text())
    P = d["emb"][ok]
    near = (td["emb"] @ P.T).max(1)  # test faces close to a pool face (Phase 2 leak check)
    flagged = near > leak["flag_threshold (reference p99.9)"]

    res = {"config": cfg, "val_threshold": thr, "history": history, "val": {}, "test": {}}
    all_s, all_y, all_k, all_r = [], [], [], []
    for r, rel in enumerate(RELATIONS):
        ia = torch.tensor([tidx[a] for a, _ in T[rel][0]]); ib = torch.tensor([tidx[b] for _, b in T[rel][0]])
        model.eval()
        with torch.no_grad():
            ts = torch.sigmoid(model(TE[ia], TE[ib], torch.full((len(ia),), r))).numpy()
        ts[~(tok[ia.numpy()] & tok[ib.numpy()])] = 0.0  # no face found -> predict non-kin (as Phase 2)
        ty = np.array(T[rel][1])
        m = vr.numpy() == r
        res["val"][rel] = {"acc": round(float(((vs[m] >= thr) == vy[m]).mean()), 4), "auc": round(roc_auc_score(vy[m], vs[m]), 4)}
        res["test"][rel] = {"pairs": len(ty), "acc": round(float(((ts >= thr) == ty).mean()), 4),
                            "auc": round(roc_auc_score(ty, ts), 4)}
        all_s.append(ts); all_y.append(ty); all_r.append(np.full(len(ty), r))
        all_k.append(~(flagged[ia.numpy()] | flagged[ib.numpy()]))
    s, y, k, rr = map(np.concatenate, (all_s, all_y, all_k, all_r))
    res["test"]["all"] = {"pairs": len(y), "acc": round(float(((s >= thr) == y).mean()), 4),
                          "auc": round(roc_auc_score(y, s), 4),
                          "mean_acc_over_relations": round(float(np.mean([res["test"][r]["acc"] for r in RELATIONS])), 4),
                          "acc_without_pool_overlap_faces": round(float(((s[k] >= thr) == y[k]).mean()), 4)}
    res["val"]["all"] = {"acc": round(float(((vs >= thr) == vy).mean()), 4), "auc": round(roc_auc_score(vy, vs), 4)}

    name = cfg["name"]
    for sub in ("models", "scores"):
        (ROOT / "data" / sub).mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "state_dict": best_state, "val_threshold": thr}, ROOT / "data" / "models" / f"{name}.pt")
    np.savez(ROOT / "data" / "scores" / f"{name}_test.npz", score=s, label=y, rel=rr)
    vfam = np.array([val_fam_of(x) for r in RELATIONS for x, _ in V[r][0]])  # family of p1, for bootstrap
    np.savez(ROOT / "data" / "scores" / f"{name}_val.npz", score=vs, label=vy, rel=vr.numpy(), fam=vfam)
    (ROOT / "results" / f"phase3_{name}.json").write_text(json.dumps(res, indent=2))
    print(f"val threshold {thr:.4f} | val {res['val']['all']} | test {res['test']['all']}")
    print(" ".join(f"{r}:{res['test'][r]['acc']:.3f}" for r in RELATIONS))


if __name__ == "__main__":
    main()
