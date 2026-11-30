"""Is the official test set identity-disjoint from our training pool? (CLAUDE.md rule 1)

Test faces are anonymised, so compare distributions of nearest-neighbour cosine similarity:
    reference: each val face -> nearest train face   (families known to be disjoint)
    check:     each test face -> nearest pool face   (train + val)
plus the same-person level: same member, different photo, within the pool.
A test face whose nearest pool face is above the reference 99.9th percentile is flagged.

Usage:
    python scripts/check_test_leakage.py [--model buffalo_l]
Writes results/test_leakage_check.json.
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from make_splits import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="buffalo_l")
    args = ap.parse_args()

    pool = np.load(ROOT / "data" / "embeddings" / f"{args.model}_pool.npz")
    test = np.load(ROOT / "data" / "embeddings" / f"{args.model}_test.npz")
    split = json.loads((ROOT / "configs" / "fiw_splits.json").read_text())
    val_f = set(split["val"])

    P, paths = pool["emb"][pool["ok"]], pool["paths"][pool["ok"]]
    fam = np.array([p.split("/")[1] for p in paths])
    is_val = np.isin(fam, list(val_f))
    T = test["emb"][test["ok"]]

    ref = (P[is_val] @ P[~is_val].T).max(1)  # val -> nearest train
    nn = T @ P.T
    chk, nn_idx = nn.max(1), nn.argmax(1)  # test -> nearest pool

    by_member = defaultdict(list)
    for i, p in enumerate(paths):
        by_member[p.rsplit("/", 1)[0]].append(i)
    same = []
    for idx in by_member.values():
        photo = [paths[i].split("/")[-1].split("_")[0] for i in idx]
        same += [float(P[a] @ P[b]) for x, a in enumerate(idx) for y, b in enumerate(idx[x + 1:], x + 1)
                 if photo[x] != photo[y]]
    same = np.array(same)

    cut = float(np.quantile(ref, 0.999))
    flagged = chk > cut
    q = lambda a: {k: round(float(np.quantile(a, v)), 3) for k, v in
                   {"p50": .5, "p90": .9, "p99": .99, "p99.9": .999, "max": 1}.items()}
    res = {
        "model": args.model,
        "val_to_train_nearest (disjoint reference)": q(ref),
        "test_to_pool_nearest": q(chk),
        "same_member_different_photo": q(same),
        "flag_threshold (reference p99.9)": round(cut, 3),
        "test_faces": int(len(T)),
        "test_faces_flagged": int(flagged.sum()),
        "flagged_share": round(float(flagged.mean()), 4),
        "flagged_nearest_pool_families": int(len(set(fam[nn_idx[flagged]]))),
        "expected_by_chance": round(0.001 * len(T), 1),
    }
    (ROOT / "results" / "test_leakage_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
