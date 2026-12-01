"""Phase 1 alignment check: what % of FIW faces give a usable 5-point aligned 112x112 crop?

FIW faces are already tight 224x224 crops, so each image is padded before detection
(detectors miss faces that touch the image border). A face counts as usable when the
detector finds one with score >= --min-score; the most central face is aligned with
insightface's ArcFace template (norm_crop). Crops are not saved here.

Usage:
    python scripts/check_alignment.py [--per-set 1000] [--seed 42] [--model buffalo_l]

Writes results/alignment_check.json (config + per-set rates).
"""
import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.utils.face_align import norm_crop

ROOT = Path(__file__).resolve().parents[1]
FIW = ROOT / "data" / "raw" / "fiw"
PAD = 64  # pixels of border added around each 224x224 crop


def central_face(app, img, min_score):
    """Return (most central face object or None, padded image, number of faces)."""
    padded = cv2.copyMakeBorder(img, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)
    faces = [f for f in app.get(padded) if f.det_score >= min_score]
    if not faces:
        return None, padded, 0
    centre = np.array(padded.shape[1::-1]) / 2
    return min(faces, key=lambda f: np.linalg.norm((f.bbox[:2] + f.bbox[2:]) / 2 - centre)), padded, len(faces)


def best_face(app, img, min_score):
    """Return (aligned 112x112 crop or None, number of faces, best score)."""
    f, padded, n = central_face(app, img, min_score)
    if f is None:
        return None, 0, 0.0
    return norm_crop(padded, f.kps, image_size=112), n, float(f.det_score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-set", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="buffalo_l")
    ap.add_argument("--min-score", type=float, default=0.5)
    args = ap.parse_args()

    split = json.loads((ROOT / "configs" / "fiw_splits.json").read_text())
    pool = sorted((FIW / "train-faces").glob("F*/MID*/*.jpg"))
    sets = {
        "train": [p for p in pool if p.parts[-3] in set(split["train"])],
        "val": [p for p in pool if p.parts[-3] in set(split["val"])],
        "test": sorted((FIW / "test-private-faces" / "test-private-faces").glob("*.jpg")),
    }

    app = FaceAnalysis(name=args.model, allowed_modules=["detection"], providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(352, 352))  # 224 + 2*64 = 352

    rng = random.Random(args.seed)
    out = {"config": vars(args) | {"pad": PAD, "det_size": 352}, "sets": {}}
    for name, paths in sets.items():
        sample = rng.sample(paths, min(args.per_set, len(paths)))
        ok = multi = unreadable = 0
        scores, failed = [], []
        t0 = time.time()
        for p in sample:
            img = cv2.imread(str(p))
            if img is None:
                unreadable += 1
                continue
            crop, n, score = best_face(app, img, args.min_score)
            if crop is None:
                failed.append(p.relative_to(FIW).as_posix())
                continue
            assert crop.shape == (112, 112, 3)
            ok += 1
            multi += n > 1
            scores.append(score)
        out["sets"][name] = {
            "available": len(paths), "sampled": len(sample), "aligned": ok, "unreadable": unreadable,
            "rate": round(ok / len(sample), 4), "multiple_faces": multi,
            "median_score": round(float(np.median(scores)), 3) if scores else None,
            "failed_examples": failed[:20], "seconds": round(time.time() - t0, 1),
        }
        print(name, {k: v for k, v in out["sets"][name].items() if k != "failed_examples"})

    (ROOT / "results" / "alignment_check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
