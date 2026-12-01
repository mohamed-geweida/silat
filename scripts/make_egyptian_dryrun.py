"""Build a DRY-RUN copy of the Egyptian metadata.csv from FIW val families, to test scripts/eval_egyptian.py
before real volunteer data exists. No images are copied: photo_file holds absolute paths into data/raw/fiw.

Per FIW val family (Phase 4 declared child as the probe): probe recent photos + its youngest-looking photo as the
"childhood" photo (estimated ages), father/mother up to 3 photos, siblings up to 2.

Usage:
    python scripts/make_egyptian_dryrun.py OUT_DIR
    python scripts/eval_egyptian.py --root OUT_DIR --out OUT_DIR/result.json
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from make_splits import FIW, ROOT
from search_eval import Families, load_roles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    d = np.load(ROOT / "data" / "embeddings" / "buffalo_l_pool.npz")
    age = np.load(ROOT / "data" / "embeddings" / "buffalo_l_pool_age.npz")["age"]
    split = json.loads((ROOT / "configs" / "fiw_splits.json").read_text())
    imgs = defaultdict(list)
    for i, (p, ok) in enumerate(zip(d["paths"], d["ok"])):
        if ok:
            _, fam, mid, name = p.split("/")
            imgs[f"{fam}/{mid}"].append((i, name.split("_")[0]))
    parents, sibs, gender = load_roles()
    F = Families(set(split["val"]), imgs, parents, sibs, gender, 42)
    rows = []
    for k, (fam, child) in enumerate(sorted(F.declared.items())):
        fid = f"EG{k + 1:03d}"
        people = [("probe", child)] + [(r, parents[child][g]) for r, g in (("father", "F"), ("mother", "M"))] + \
                 [("sibling", s) for s in F.sibs[child]]
        for role, m in people:
            ims = sorted(imgs[m], key=lambda x: age[x[0]])
            young = ims[0][0] if role == "probe" and len(ims) >= 2 else None
            keep = ims if role == "probe" else ims[:3] if role in ("father", "mother") else ims[:2]
            for i, ph in keep:
                rows.append({"family_id": fid, "person_id": f"{fid}-{m.split('/')[1]}", "role": role,
                             "gender": gender.get(m, ""), "photo_file": str(FIW / d["paths"][i]),
                             "source_photo": f"{fam}-{ph}", "approx_age": int(age[i]),
                             "childhood": int(i == young), "conditions": ""})
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows, {len(F.declared)} families -> {args.out / 'metadata.csv'}")


if __name__ == "__main__":
    main()
