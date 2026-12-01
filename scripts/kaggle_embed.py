"""Build a Kaggle GPU kernel that runs scripts/embed_faces.py on the attached FIW competition data.

The kernel source embeds check_alignment.py and embed_faces.py verbatim, so Kaggle runs the exact same code.

Usage:
    python scripts/kaggle_embed.py OUT_DIR [--user USERNAME] [--flip]
    kaggle kernels push -p OUT_DIR
    kaggle kernels output USERNAME/silat-embed-faces -p data/embeddings
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLUG = "silat-embed-faces"

KERNEL = '''
import subprocess, sys
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "insightface==0.7.3", "onnxruntime-gpu"], check=True)

import onnxruntime
print("onnxruntime providers:", onnxruntime.get_available_providers(), flush=True)
assert "CUDAExecutionProvider" in onnxruntime.get_available_providers(), "no CUDA in onnxruntime"

src = Path("/kaggle/working/src"); src.mkdir(exist_ok=True)
for name, code in FILES.items():
    (src / name).write_text(code)

import zipfile
# the competition ships zips; extract each to fiw/<zip stem>/, the same layout as data/raw/fiw locally
comp = Path("/kaggle/input/competitions/recognizing-faces-in-the-wild")
fiw = Path("/kaggle/temp/fiw")
for stem in ("train-faces", "test-private-faces"):
    zipfile.ZipFile(comp / f"{stem}.zip").extractall(fiw / stem)
n_pool = sum(1 for p in (fiw / "train-faces").glob("F*/MID*/*.jpg") if not p.name.startswith("._"))
n_test = sum(1 for p in (fiw / "test-private-faces" / "test-private-faces").glob("*.jpg") if not p.name.startswith("._"))
print("FIW root:", fiw, "pool", n_pool, "test", n_test, flush=True)
assert (n_pool, n_test) == (20080, 4949), "layout differs from the local data/raw/fiw"
subprocess.run([sys.executable, str(src / "embed_faces.py"), "--fiw", str(fiw),
                "--out-dir", "/kaggle/working", "--gpu"] + FLAG, check=True)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--user", default="geweida")
    ap.add_argument("--flip", action="store_true", help="flip TTA embeddings (buffalo_l_flip_*.npz)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = {n: (HERE / n).read_text() for n in ("check_alignment.py", "embed_faces.py")}
    (args.out_dir / "embed.py").write_text(f"FILES = {files!r}\nFLAG = {['--flip'] * args.flip!r}\n" + KERNEL)
    (args.out_dir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{SLUG}", "title": SLUG, "code_file": "embed.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "competition_sources": ["recognizing-faces-in-the-wild"], "dataset_sources": [], "kernel_sources": []},
        indent=1))
    print("kernel written to", args.out_dir)


if __name__ == "__main__":
    main()
