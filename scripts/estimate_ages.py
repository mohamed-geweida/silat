"""Estimate age and gender of every FIW pool face with insightface's genderage model (buffalo_l).

FIW has no age labels; these estimates are used in Phase 5 only to sort photos into "age-matched" or not
(they are noisy, roughly +-8 years). Same padding + most-central-face rule as embed_faces.py, so the
estimates line up with data/embeddings/<model>_pool.npz row by row.

Usage:
    python scripts/estimate_ages.py [--model buffalo_l]
Writes data/embeddings/<model>_pool_age.npz (git-ignored): paths, age (-1 if no face), gender (1 male, 0 female, -1).
"""
import argparse
import time

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from check_alignment import FIW, ROOT, central_face


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="buffalo_l")
    ap.add_argument("--min-score", type=float, default=0.5)
    args = ap.parse_args()
    emb = np.load(ROOT / "data" / "embeddings" / f"{args.model}_pool.npz")
    paths = emb["paths"]
    app = FaceAnalysis(name=args.model, allowed_modules=["detection", "genderage"], providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(352, 352))
    age = np.full(len(paths), -1, np.int16)
    gender = np.full(len(paths), -1, np.int8)
    t0 = time.time()
    for i, p in enumerate(paths):
        img = cv2.imread(str(FIW / p))
        f = central_face(app, img, args.min_score)[0] if img is not None else None
        if f is not None:
            age[i], gender[i] = int(f.age), int(f.gender)
        if i % 2000 == 0:
            print(f"{i}/{len(paths)} ({time.time() - t0:.0f}s)", flush=True)
    assert ((age >= 0) == emb["ok"]).mean() > 0.999, "age rows do not line up with embedding rows"
    np.savez(ROOT / "data" / "embeddings" / f"{args.model}_pool_age.npz", paths=paths, age=age, gender=gender)
    print(f"done: {(age >= 0).sum()}/{len(paths)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
