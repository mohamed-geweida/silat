"""Build the task file and a Kaggle GPU kernel that runs scripts/finetune_encoder.py (Phase 8 Stage B).

The task file (pair lists, family/member/photo ids; no images or embeddings) is embedded in the kernel source.

Usage:
    python scripts/kaggle_finetune.py OUT_DIR [--config configs/phase8_finetune.json] [--user USERNAME]
    kaggle kernels push -p OUT_DIR
    kaggle kernels output USERNAME/silat-finetune -p data/embeddings     (then move the .pt/.json to data/models, results)
Local smoke test: OUT_DIR/task.npz is also written there; see finetune_encoder.py --smoke.
"""
import argparse
import base64
import json
import random
from pathlib import Path

import numpy as np

from eval_baseline import RELATIONS, load, val_pairs
from make_splits import PUB_LISTS, ROOT, read_pairs

HERE = Path(__file__).resolve().parent
SLUG = "silat-finetune"

KERNEL = '''
import subprocess, sys, base64
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "insightface==0.7.3", "onnxruntime-gpu", "onnx2torch"], check=True)
import onnxruntime
assert "CUDAExecutionProvider" in onnxruntime.get_available_providers(), "no CUDA in onnxruntime"
getattr(onnxruntime, "preload_dlls", lambda: None)()

src = Path("/kaggle/working/src"); src.mkdir(exist_ok=True)
for name, code in FILES.items():
    (src / name).write_text(code)
(src / "task.npz").write_bytes(base64.b64decode(TASK_B64))
(src / "config.json").write_text(CONFIG)

import zipfile
comp = Path("/kaggle/input/competitions/recognizing-faces-in-the-wild")
fiw = Path("/kaggle/temp/fiw")
for stem in ("train-faces", "test-private-faces"):
    zipfile.ZipFile(comp / f"{stem}.zip").extractall(fiw / stem)
# insightface downloads buffalo_l (incl. w600k_r50.onnx) on first use
from insightface.app import FaceAnalysis
FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CPUExecutionProvider"])
import os
os.chdir(src)
subprocess.run([sys.executable, str(src / "finetune_encoder.py"), str(src / "config.json"), "--task", str(src / "task.npz"),
                "--fiw", str(fiw), "--out-dir", "/kaggle/working", "--gpu"], check=True)
'''


def build_task(path):
    pool = load("buffalo_l", "pool")
    d = np.load(ROOT / "data" / "embeddings" / "buffalo_l_pool.npz")
    paths = [str(p) for p in d["paths"]]
    split = json.loads((ROOT / "configs" / "fiw_splits.json").read_text())
    tr, va = set(split["train"]), set(split["val"])
    fam = np.array([p.split("/")[1] for p in paths])
    members = {m: k for k, m in enumerate(sorted({f"{p.split('/')[1]}/{p.split('/')[2]}" for p in paths}))}
    member = np.array([members[f"{p.split('/')[1]}/{p.split('/')[2]}"] for p in paths])
    photo_ids = {}
    photo = np.array([photo_ids.setdefault(p.split("/")[3].split("_")[0], len(photo_ids)) for p in paths])  # same photo id => same source photo
    spl = np.array([0 if f in tr else 1 if f in va else 2 for f in fam])
    tp = [(members[a.strip("/")], members[b.strip("/")]) for rel in RELATIONS for a, b in read_pairs(PUB_LISTS / f"{rel}.csv")
          if a.strip("/").split("/")[0] in tr and a.strip("/") in members and b.strip("/") in members]
    V = val_pairs(pool, va, 5, random.Random(42))  # identical to Phase 2 / train_kin.py
    pidx = {p: i for i, p in enumerate(paths)}
    vp = [(pidx[a], pidx[b], y) for r in RELATIONS for (a, b), y in zip(*V[r])]
    assert all(fam[a] in va and fam[b] in va for a, b, _ in vp)
    np.savez_compressed(path, paths=np.array(paths), fam=fam, member=member, photo=photo, split=spl,
                        train_pairs=np.array(tp), val_a=np.array([a for a, _, _ in vp]), val_b=np.array([b for _, b, _ in vp]),
                        val_y=np.array([y for _, _, y in vp]))
    print(f"task: {len(paths)} images, {len(tp)} train member pairs, {len(vp)} val pairs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "phase8_finetune.json")
    ap.add_argument("--user", default="geweida")
    ap.add_argument("--slug", default=SLUG, help="kernel slug (one per config so runs do not overwrite each other)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    build_task(args.out_dir / "task.npz")
    files = {n: (HERE / n).read_text() for n in ("check_alignment.py", "finetune_encoder.py")}
    b64 = base64.b64encode((args.out_dir / "task.npz").read_bytes()).decode()
    (args.out_dir / "finetune.py").write_text(
        f"FILES = {files!r}\nCONFIG = {args.config.read_text()!r}\nTASK_B64 = {b64!r}\n" + KERNEL)
    (args.out_dir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{args.slug}", "title": args.slug, "code_file": "finetune.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "competition_sources": ["recognizing-faces-in-the-wild"], "dataset_sources": [], "kernel_sources": []}, indent=1))
    print("kernel written to", args.out_dir)


if __name__ == "__main__":
    main()
