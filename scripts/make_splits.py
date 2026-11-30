"""Make the family-disjoint train/val split of the FIW pool and write split statistics.

Pool  = data/raw/fiw/train-faces (786 families, labelled).  Split 80/20 by family with a fixed seed.
Test  = official RFIW private test (data/raw/fiw/test-private-*), used as-is.

Writes:
    configs/fiw_splits.json   family IDs per split + seed (no images, safe to commit)
    results/data_stats.json   counts per split and per relation

Usage:
    python scripts/make_splits.py [--seed 42] [--val-frac 0.2]
"""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIW = ROOT / "data" / "raw" / "fiw"
POOL = FIW / "train-faces"
PUB_LISTS = FIW / "test-public-lists" / "test-public-lists"
PRIV_FACES = FIW / "test-private-faces" / "test-private-faces"
PRIV_LISTS = FIW / "test-private-lists" / "test-private-lists"
PRIV_LABELS = FIW / "test-private-labels" / "test-private-labels"


def read_pairs(path):
    with open(path, newline="") as f:
        return [(r["p1"].strip("/"), r["p2"].strip("/")) for r in csv.DictReader(f)]


def read_test_labels(lst):
    """Labels for one official test list, aligned with read_pairs(lst). Returns (labels, note)."""
    n_pairs = len(read_pairs(lst))
    # some label files start with a "label" header line, others don't
    labels = [int(l) for l in (PRIV_LABELS / lst.name).read_text().split() if l.isdigit()]
    note = ""
    if len(labels) == n_pairs + 1 and labels[-1] == 1 and sum(labels[:-1]) * 2 == n_pairs:
        # fd.csv ships with one stray trailing "1" (7520×1, 7520×0, 1×1); every list is half 1s then half 0s
        labels, note = labels[:-1], "dropped 1 stray trailing label"
    assert len(labels) == n_pairs, f"{lst.name}: {n_pairs} pairs vs {len(labels)} labels"
    return labels, note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args()

    families = sorted(p.name for p in POOL.iterdir() if p.is_dir())
    rng = random.Random(args.seed)
    shuffled = families[:]
    rng.shuffle(shuffled)
    n_val = round(len(families) * args.val_frac)
    split_of = {f: "val" for f in shuffled[:n_val]} | {f: "train" for f in shuffled[n_val:]}

    # Images per member; photo IDs per split
    images = {}  # "F0001/MID1" -> list of filenames
    for fam in families:
        for mid in (POOL / fam).iterdir():
            if mid.is_dir():
                images[f"{fam}/{mid.name}"] = [p.name for p in mid.glob("*.jpg")]

    stats = {"seed": args.seed, "val_frac": args.val_frac, "pool_dir": "data/raw/fiw/train-faces"}
    photo_ids = {}
    for s in ("train", "val"):
        fams = [f for f in families if split_of[f] == s]
        members = [m for m in images if split_of[m.split("/")[0]] == s]
        photo_ids[s] = {n.split("_")[0] for m in members for n in images[m]}
        stats[s] = {
            "families": len(fams),
            "members": len(members),
            "members_with_images": sum(1 for m in members if images[m]),
            "images": sum(len(images[m]) for m in members),
            "photos": len(photo_ids[s]),
            "positive_pairs_per_relation": {},
        }

    # Positive member pairs per relation (public lists are positives only)
    for lst in sorted(PUB_LISTS.glob("*.csv")):
        rel = lst.stem
        counts, usable = Counter(), Counter()
        for p1, p2 in read_pairs(lst):
            s1, s2 = split_of[p1.split("/")[0]], split_of[p2.split("/")[0]]
            assert s1 == s2, f"pair crosses splits: {p1} {p2}"
            counts[s1] += 1
            usable[s1] += bool(images.get(p1)) and bool(images.get(p2))
        for s in ("train", "val"):
            stats[s]["positive_pairs_per_relation"][rel] = {"listed": counts[s], "both_have_images": usable[s]}

    # Official test set
    test = {"faces": len(list(PRIV_FACES.glob("*.jpg"))), "pairs_per_relation": {}}
    for lst in sorted(PRIV_LISTS.glob("*.csv")):
        labels, note = read_test_labels(lst)
        test["pairs_per_relation"][lst.stem] = {"pairs": len(labels), "positive": sum(labels)} | ({"note": note} if note else {})
    stats["test"] = test

    # Leakage self-checks (CLAUDE.md rules 1 and 2)
    train_f = {f for f in families if split_of[f] == "train"}
    val_f = {f for f in families if split_of[f] == "val"}
    assert not train_f & val_f and len(train_f) + len(val_f) == len(families)
    assert not photo_ids["train"] & photo_ids["val"], "a source photo appears in both splits"
    stats["checks"] = {"family_overlap_train_val": 0, "photo_overlap_train_val": 0}

    (ROOT / "configs" / "fiw_splits.json").write_text(json.dumps(
        {"seed": args.seed, "val_frac": args.val_frac, "train": sorted(train_f), "val": sorted(val_f),
         "test": "official RFIW private test (data/raw/fiw/test-private-*)"}, indent=1))
    (ROOT / "results" / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: stats[k] if k == "checks" else {x: y for x, y in stats[k].items()
                      if x not in ("positive_pairs_per_relation", "pairs_per_relation")}
                      for k in ("train", "val", "test", "checks")}, indent=1))


if __name__ == "__main__":
    main()
