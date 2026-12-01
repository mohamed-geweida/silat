"""Phase 6: evaluate the FIW-built pipeline on the Egyptian volunteer set. TEST ONLY: nothing is trained or
tuned here (CLAUDE.md rule 7); every choice is fixed from FIW:
    encoder buffalo_l (frozen) + same alignment; kinship = cosine;
    verification threshold = Phase 2 val threshold (results/phase2_baseline.json);
    family score = mean over relatives of mean over photos (Phase 4, chosen on train families);
    childhood-photo fusion = Phase 5 logistic regression weights [kin, photo, available], fit on FIW train
    families (results/phase5_fusion.json); the intercept does not change a ranking.

Input: <root>/metadata.csv (docs/egyptian/COLLECTION_GUIDE.md) with photo_file relative to <root>.
Each family has one `probe` (the volunteer playing the found person): recent photos (childhood=0) are the
"found" photos; childhood=1 photos are the family's old photo of the missing child. Relative faces that share a
source_photo with any probe photo are dropped (strict rule, as on FIW).

Usage:
    python scripts/eval_egyptian.py [--root data/egyptian] [--out results/phase6_egyptian.json]
Embeddings are cached in <root>/embeddings.npz (inside the git-ignored folder; delete with the photos).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from sklearn.metrics import roc_auc_score

from check_alignment import best_face
from make_splits import ROOT
from search_eval import summarise

RUNGS = ["1 one parent", "2 both parents", "3 + siblings", "4 + all photos", "5 + gender filter", "6 + childhood photo"]


def embed(root, rows):
    cache = root / "embeddings.npz"
    files = sorted({r["photo_file"] for r in rows})
    if cache.exists():
        c = np.load(cache)
        if list(c["files"]) == files:
            return dict(zip(files, c["emb"])), dict(zip(files, c["ok"]))
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"], providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(352, 352))
    rec = app.models.pop("recognition")  # detection only inside app.get (see embed_faces.py)
    emb, ok = np.zeros((len(files), 512), np.float32), np.zeros(len(files), bool)
    for k, f in enumerate(files):
        img = cv2.imread(str(root / f))
        crop = best_face(app, img, 0.5)[0] if img is not None else None
        if crop is not None:
            e = rec.get_feat([crop])[0]
            emb[k], ok[k] = e / np.linalg.norm(e), True
    np.savez(cache, files=np.array(files), emb=emb, ok=ok)
    return dict(zip(files, emb)), dict(zip(files, ok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "data" / "egyptian")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "phase6_egyptian.json")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.root / "metadata.csv", newline="", encoding="utf-8")))
    E, OK = embed(args.root, rows)
    rows = [r for r in rows if OK[r["photo_file"]]]
    thr = json.loads((ROOT / "results" / "phase2_baseline.json").read_text())["config"]["threshold_global"]
    c_kin, c_photo, c_avail = json.loads((ROOT / "results" / "phase5_fusion.json").read_text())["rq5_fusion"]["lr_coef [kin, photo, available]"]

    fam = defaultdict(lambda: defaultdict(list))  # family -> role -> [row]
    for r in rows:
        fam[r["family_id"]][r["role"]].append(r)
    fams = sorted(f for f in fam if fam[f]["probe"] and (fam[f]["father"] or fam[f]["mother"]))
    gender = {f: fam[f]["probe"][0]["gender"] for f in fams}
    vec = lambda r: E[r["photo_file"]]

    def evidence(f, rung, banned):
        """Per-relative photo lists for family f at a ladder rung."""
        people = defaultdict(list)
        for role in ("father", "mother", "sibling"):
            for r in fam[f][role]:
                if r["childhood"] != "1" and r["source_photo"] not in banned:
                    people[(role, r["person_id"])].append(r)
        par = sorted(k for k in people if k[0] in ("father", "mother"))
        keep = par[:1] if rung == 0 else par if rung == 1 else list(people)
        return [people[k] if rung >= 3 else people[k][:1] for k in keep]

    # Verification: probe recent photo vs each relative photo; negatives = same role in other families
    ver = defaultdict(lambda: ([], []))
    for f in fams:
        probe = [r for r in fam[f]["probe"] if r["childhood"] != "1"]
        banned = {r["source_photo"] for r in fam[f]["probe"]}
        for role, key in (("father", "parent"), ("mother", "parent"), ("sibling", "sibling")):
            for g in fams:
                for r in fam[g][role]:
                    if r["childhood"] == "1" or (g == f and r["source_photo"] in banned):
                        continue
                    for p in probe:
                        ver[key][0].append(int(g == f)); ver[key][1].append(float(vec(p) @ vec(r)))
    res = {"families": len(fams), "faces_used": len(rows), "threshold_from_fiw": thr, "fusion_lr_coef_from_fiw": [c_kin, c_photo, c_avail],
           "verification": {}, "search": {}, "by_condition": {}, "probes_dropped_no_usable_evidence": [],
           # anything not read from the real volunteer folder is a pipeline test, never an RQ7 result
           "dry_run": args.root.resolve() != (ROOT / "data" / "egyptian").resolve()}
    for key, (y, s) in ver.items():
        y, s = np.array(y), np.array(s)
        if 0 < y.sum() < len(y):
            # negatives outnumber positives here; report balanced accuracy at the FIW threshold
            bal = ((s[y == 1] >= thr).mean() + (s[y == 0] < thr).mean()) / 2
            res["verification"][key] = {"positives": int(y.sum()), "negatives": int((1 - y).sum()),
                                        "auc": round(roc_auc_score(y, s), 4), "balanced_acc_fiw_threshold": round(float(bal), 4)}

    # Search ladder: every family's probe searches all families
    ranks, sizes, probe_fam = defaultdict(list), defaultdict(list), []
    for f in fams:
        probes = [r for r in fam[f]["probe"] if r["childhood"] != "1"]
        if not probes:
            continue
        banned = {r["source_photo"] for r in fam[f]["probe"]}
        if not evidence(f, 0, banned):  # as Phase 4 usable_probes: no usable family photo -> not evaluated
            res["probes_dropped_no_usable_evidence"].append(f)
            continue
        q = vec(probes[0])
        probe_fam.append(f)
        for rung in range(6):
            cand = [g for g in fams if rung < 4 or gender[g] == gender[f]]
            sc = {}
            for g in cand:
                ev = evidence(g, min(rung, 3), banned if g == f else set())
                kin = np.mean([np.mean([q @ vec(r) for r in photos]) for photos in ev]) if ev else -np.inf
                old = [r for r in fam[g]["probe"] if r["childhood"] == "1"]
                if rung == 5:
                    sc[g] = c_kin * kin + (c_photo * max(float(q @ vec(r)) for r in old) + c_avail if old else 0.0)
                else:
                    sc[g] = kin
            ranks[rung].append(1 + sum(v > sc[f] for v in sc.values()))
            sizes[rung].append(len(cand))
    for rung in range(6):
        res["search"][RUNGS[rung]] = summarise(np.array(ranks[rung]), np.array(sizes[rung]))

    # Sub-analyses: top-10 at rung 6 by condition tag present in the probe family's photos
    rk = np.array(ranks[5])
    tags = sorted({t for r in rows for t in r["conditions"].split(";") if t})
    for t in tags:
        has = np.array([any(t in r["conditions"].split(";") for role in fam[f] for r in fam[f][role]) for f in probe_fam])
        res["by_condition"][t] = {"families_with": int(has.sum()),
                                  "top10_with": round(float((rk[has] <= 10).mean()), 4) if has.any() else None,
                                  "top10_without": round(float((rk[~has] <= 10).mean()), 4) if (~has).any() else None}
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
