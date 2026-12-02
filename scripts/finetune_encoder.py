"""Phase 8 Stage B: fine-tune the last ResNet stage + embedding layer of buffalo_l (w600k_r50) on FIW train families.

Runs on Kaggle GPU (scripts/kaggle_finetune.py builds the kernel). Steps:
  1. align every pool/test face to a 112x112 crop (same detector/alignment as embed_faces.py)
  2. fine-tune with a symmetric InfoNCE loss over positive kin pairs of TRAIN families (never the same source photo);
     in-batch negatives are other pairs of other families. Early stopping on val AUC (Phase 2 val pairs, cosine).
  3. embed pool + test (flip TTA) -> <out>/buffalo_l_ft_{pool,test}.npz (same format as embed_faces.py)
The task file (--task, npz) carries the pair lists so this script needs no FIW metadata.

Local smoke test (CPU, a few families): python scripts/finetune_encoder.py CONFIG --task TASK --fiw data/raw/fiw --smoke
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def build_model(onnx_path, trainable_from):
    import onnx
    import onnx2torch
    m = onnx2torch.convert(onnx.load(str(onnx_path)))
    for p in m.parameters():
        p.requires_grad = False
    for name, mod in m.named_children():
        tail = name.rsplit("_", 1)[-1]
        if tail.isdigit() and int(tail) >= trainable_from:
            for p in mod.parameters():
                p.requires_grad = True
    return m


def prep(crops_u8, dev):
    """(N,112,112,3) BGR uint8 -> normalised RGB float tensor, as insightface get_feat."""
    x = torch.from_numpy(crops_u8).to(dev).permute(0, 3, 1, 2).float()[:, [2, 1, 0]]
    return (x - 127.5) / 127.5


def augment(x, aug):
    n, d = x.shape[0], x.device
    if aug["flip"]:
        x = torch.where(torch.rand(n, 1, 1, 1, device=d) < 0.5, x.flip(3), x)
    c = 1 + (torch.rand(n, 1, 1, 1, device=d) * 2 - 1) * aug["jitter_contrast"]
    b = (torch.rand(n, 1, 1, 1, device=d) * 2 - 1) * aug["jitter_brightness"]
    x = x * c + b
    s = 1 + (torch.rand(n, device=d) * 2 - 1) * aug["scale"]
    t = (torch.rand(n, 2, device=d) * 2 - 1) * aug["shift"]
    theta = torch.zeros(n, 2, 3, device=d)
    theta[:, 0, 0] = s; theta[:, 1, 1] = s; theta[:, :, 2] = t
    return F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), padding_mode="border", align_corners=False)


@torch.no_grad()
def embed(model, crops, idx, dev, flip=True, bs=256):
    model.eval()
    out = np.zeros((len(idx), 512), np.float32)
    for s in range(0, len(idx), bs):
        x = prep(crops[idx[s:s + bs]], dev)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            f = F.normalize(model(x).float(), dim=1)
            if flip:
                f = f + F.normalize(model(x.flip(3)).float(), dim=1)
        out[s:s + bs] = F.normalize(f, dim=1).cpu().numpy()
    return out


def detect(app, paths, min_score):
    from check_alignment import best_face
    crops = np.zeros((len(paths), 112, 112, 3), np.uint8)
    ok = np.zeros(len(paths), bool)
    det = np.zeros(len(paths), np.float32)
    t0 = time.time()
    for i, p in enumerate(paths):
        img = cv2.imread(str(p))
        crop, _, score = best_face(app, img, min_score) if img is not None else (None, 0, 0.0)
        if crop is not None:
            crops[i], ok[i], det[i] = crop, True, score
        if i % 2000 == 0:
            print(f"detect {i}/{len(paths)} ({time.time() - t0:.0f}s)", flush=True)
    return crops, ok, det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--task", type=Path, required=True)
    ap.add_argument("--fiw", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("out"))
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="CPU smoke test: 12 train + 6 val families, 3 steps, no test set")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])
    dev = torch.device("cuda" if args.gpu else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    T = np.load(args.task, allow_pickle=False)
    paths_all = list(T["paths"])
    fam, mem, photo, split_of = T["fam"], T["member"], T["photo"], T["split"]  # per pool image; split 0 train 1 val 2 none
    keep = np.ones(len(paths_all), bool)
    if args.smoke:
        fams = sorted(set(fam[split_of == 0]))[:12] + sorted(set(fam[split_of == 1]))[:6]
        keep = np.isin(fam, fams)
    new = -np.ones(len(paths_all), int)
    new[keep] = np.arange(keep.sum())
    paths = [paths_all[i] for i in np.flatnonzero(keep)]
    fam, mem, photo, split_of = fam[keep], mem[keep], photo[keep], split_of[keep]

    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"],
                       providers=["CUDAExecutionProvider" if args.gpu else "CPUExecutionProvider"])
    app.prepare(ctx_id=0 if args.gpu else -1, det_size=(352, 352))
    crops, ok, det = detect(app, [args.fiw / p for p in paths], 0.5)
    onnx_path = Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"
    model = build_model(onnx_path, cfg["trainable_from_node"]).to(dev).eval()
    params = [p for p in model.parameters() if p.requires_grad]
    print("trainable params:", sum(p.numel() for p in params), flush=True)

    # ---- training data: member -> [(image idx, photo id)] for train families with a face
    imgs = defaultdict(list)
    for i in np.flatnonzero(ok & (split_of == 0)):
        imgs[int(mem[i])].append((int(i), int(photo[i])))
    pairs = [(int(a), int(b)) for a, b in T["train_pairs"] if imgs[int(a)] and imgs[int(b)]]
    assert not {fam[i] for v in imgs.values() for i, _ in v} & set(fam[split_of == 1]), "train/val families overlap"
    fam_code = {f: k for k, f in enumerate(sorted(set(fam)))}
    fam_int = np.array([fam_code[f] for f in fam])

    def sample_epoch():
        rows = []
        for m1, m2 in pairs:
            cand = [(a, b) for a, pa in imgs[m1] for b, pb in imgs[m2] if pa != pb]  # never the same source photo
            rows += rng.sample(cand, min(cfg["per_pair"], len(cand)))
        rng.shuffle(rows)
        return rows

    # ---- val (early stopping): Phase 2 val pairs, cosine of the current embedding
    va, vb, vy = T["val_a"], T["val_b"], T["val_y"]
    m_ = (new[va] >= 0) & (new[vb] >= 0)
    va, vb, vy = new[va][m_], new[vb][m_], vy[m_]
    vi = np.unique(np.concatenate([va, vb]))
    vpos = {int(i): k for k, i in enumerate(vi)}
    vok = ok[va] & ok[vb]

    def val_auc():
        e = embed(model, crops, vi, dev, flip=cfg["flip_tta_embed"])
        s = np.array([float(e[vpos[a]] @ e[vpos[b]]) for a, b in zip(va, vb)])
        s[~vok] = 0.0
        return float(roc_auc_score(vy, s))

    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(enabled=args.gpu)
    best = val_auc()
    bad = 0
    history = [{"epoch": -1, "val_auc": round(best, 4)}]
    print(history[-1], flush=True)
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(cfg["epochs"]):
        rows = sample_epoch()
        model.eval()  # BN statistics frozen; only weights of the unfrozen layers move
        tot, n, t0 = 0.0, 0, time.time()
        for s in range(0, len(rows) - cfg["batch"] + 1, cfg["batch"]):
            b = rows[s:s + cfg["batch"]]
            ia = np.array([a for a, _ in b]); ib = np.array([c for _, c in b])
            x = augment(torch.cat([prep(crops[ia], dev), prep(crops[ib], dev)]), cfg["aug"])
            with torch.autocast(dev.type, enabled=args.gpu):
                f = F.normalize(model(x).float(), dim=1)
            fa, fb = f[:len(b)], f[len(b):]
            logits = fa @ fb.T / cfg["temperature"]
            fm = torch.from_numpy(fam_int[ia]).to(dev)
            same = (fm[:, None] == fm[None, :]) & ~torch.eye(len(b), dtype=torch.bool, device=dev)
            logits = logits.masked_fill(same, -1e4)  # other pairs of the same family are not negatives
            tgt = torch.arange(len(b), device=dev)
            loss = (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt)) / 2
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(b); n += len(b)
            if args.smoke and n >= 3 * cfg["batch"]:
                break
        auc = val_auc()
        history.append({"epoch": epoch, "pairs": len(rows), "loss": round(tot / max(n, 1), 4), "val_auc": round(auc, 4),
                        "seconds": round(time.time() - t0)})
        print(history[-1], flush=True)
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif (bad := bad + 1) >= cfg["patience"]:
            break
        if args.smoke:
            break
    model.load_state_dict(best_state)
    torch.save({k: v.cpu() for k, v in best_state.items()}, args.out_dir / f"{cfg['name']}.pt")
    (args.out_dir / f"{cfg['name']}_train_log.json").write_text(json.dumps({"config": cfg, "history": history, "best_val_auc": best}, indent=1))

    # ---- embed pool (always) and test (not in smoke) with the best weights
    def dump(name, pth, cr, okm, dt):
        e = np.zeros((len(pth), 512), np.float32)
        idx = np.flatnonzero(okm)
        e[idx] = embed(model, cr, idx, dev, flip=cfg["flip_tta_embed"])
        np.savez(args.out_dir / f"buffalo_l_{cfg.get('tag', 'ft')}_{name}.npz", paths=np.array(pth), emb=e, ok=okm, det=dt)
        print(name, int(okm.sum()), "/", len(pth), "embedded", flush=True)

    dump("pool", paths, crops, ok, det)
    if not args.smoke:
        tp = sorted(p for p in (args.fiw / "test-private-faces" / "test-private-faces").glob("*.jpg") if not p.name.startswith("._"))
        tc, tok, tdet = detect(app, tp, 0.5)
        dump("test", [p.relative_to(args.fiw).as_posix() for p in tp], tc, tok, tdet)


if __name__ == "__main__":
    main()
