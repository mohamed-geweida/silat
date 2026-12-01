"""Align and embed every FIW face with a frozen insightface encoder; cache to data/embeddings/.

Sets: pool (data/raw/fiw/train-faces, train+val families) and test (official private test faces).
Alignment is identical to scripts/check_alignment.py (padding + most central face + norm_crop).

Writes data/embeddings/<model>_<set>.npz (git-ignored) with:
    paths  relative to data/raw/fiw      emb  L2-normalised float32 (N, 512), zeros where no face
    ok     bool, face found              det  detector score

Usage:
    python scripts/embed_faces.py [--model buffalo_l] [--sets pool test] [--force] [--flip]
    on Kaggle GPU: --fiw /kaggle/input/... --out-dir /kaggle/working --gpu  (see scripts/kaggle_embed.py)
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from check_alignment import FIW, ROOT, best_face

BATCH = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="buffalo_l")
    ap.add_argument("--sets", nargs="+", default=["pool", "test"])
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fiw", type=Path, default=FIW, help="folder holding train-faces/ and test-private-faces/")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "embeddings")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--flip", action="store_true", help="flip test-time augmentation: average crop + mirrored crop; "
                    "writes <model>_flip_<set>.npz")
    args = ap.parse_args()

    fiw = args.fiw
    real = lambda ps: sorted(p for p in ps if not p.name.startswith("._"))  # skip macOS junk
    globs = {"pool": real((fiw / "train-faces").glob("F*/MID*/*.jpg")),
             "test": real((fiw / "test-private-faces" / "test-private-faces").glob("*.jpg"))}
    print({k: len(v) for k, v in globs.items()}, flush=True)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.gpu:
        import onnxruntime
        getattr(onnxruntime, "preload_dlls", lambda: None)()  # CUDA/cuDNN from the nvidia-* wheels Kaggle ships
    app = FaceAnalysis(name=args.model, allowed_modules=["detection", "recognition"],
                       providers=["CUDAExecutionProvider" if args.gpu else "CPUExecutionProvider"])
    app.prepare(ctx_id=0 if args.gpu else -1, det_size=(352, 352))
    rec = app.models.pop("recognition")  # else app.get() embeds every face again, unbatched (was ~10x slower)
    if args.gpu:  # onnxruntime silently falls back to CPU when CUDA/cuDNN fail to load
        for m in (app.det_model, rec):
            assert m.session.get_providers()[0] == "CUDAExecutionProvider", m.session.get_providers()

    for name in args.sets:
        out = out_dir / f"{args.model}{'_flip' if args.flip else ''}_{name}.npz"
        if out.exists() and not args.force:
            print(f"{out.name} exists, skipping (use --force to redo)")
            continue
        paths = globs[name]
        emb = np.zeros((len(paths), 512), np.float32)
        ok = np.zeros(len(paths), bool)
        det = np.zeros(len(paths), np.float32)
        crops, idx = [], []
        t0 = time.time()

        def flush():
            if crops:
                f = rec.get_feat(crops + [c[:, ::-1].copy() for c in crops] if args.flip else crops)
                f = f / np.linalg.norm(f, axis=1, keepdims=True)
                if args.flip:  # average the crop and its mirror, then re-normalise
                    f = f[:len(crops)] + f[len(crops):]
                emb[idx] = f / np.linalg.norm(f, axis=1, keepdims=True)
                crops.clear(); idx.clear()

        for i, p in enumerate(paths):
            img = cv2.imread(str(p))
            crop, _, score = best_face(app, img, args.min_score) if img is not None else (None, 0, 0.0)
            if crop is not None:
                crops.append(crop); idx.append(i); ok[i] = True; det[i] = score
            if len(crops) == BATCH:
                flush()
            if i % 2000 == 0:
                print(f"{name}: {i}/{len(paths)} ({time.time() - t0:.0f}s)", flush=True)
        flush()

        assert np.allclose(np.linalg.norm(emb[ok], axis=1), 1, atol=1e-3)
        np.savez(out, paths=np.array([p.relative_to(fiw).as_posix() for p in paths]), emb=emb, ok=ok, det=det)
        print(f"{name}: {ok.sum()}/{len(paths)} embedded in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
