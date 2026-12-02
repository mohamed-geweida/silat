"""Real-scenario demo: upload a found person's photo and the photos of several families, get a ranked shortlist.

Unlike demo_app.py (a replay of the evaluation), nothing here is pre-chosen: you supply the found person and the
families (father / mother / sibling photos). Mark one family as "the true family" to test the system, and add random
decoy families (FIW validation families, never seen in training) to get a realistic gallery size.

Encoder: the Phase 8 fine-tuned buffalo_l (data/models/ft_r50_last_stage.pt, flip TTA); falls back to frozen buffalo_l.
Score: Phase 4 rule - mean over relatives of the mean similarity over their photos. Local only; uploads stay in memory
(Gradio's own upload cache is wiped every few minutes). Output is always "candidates to check", never a match.

Usage:  python scripts/demo_real.py        # http://127.0.0.1:7861 (or the next free port)
"""
import base64
import html
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
from insightface.app import FaceAnalysis

from check_alignment import FIW, best_face
from finetune_encoder import build_model, embed
from make_splits import ROOT
from search_eval import RUNGS, Families, load_roles

SEED = 42
MAX_FAMILIES = 5
GROUPS = ["Father", "Mother", "Siblings"]
DISCLAIMER = ("Research demo. Results are **candidate families to check**, ranked by facial family resemblance — never "
              "proof of kinship. Only DNA and the authorities can confirm a relationship.")
WEIGHTS = ROOT / "data" / "models" / "ft_r50_last_stage.pt"
ONNX = Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"
DEV = torch.device("cpu")


def load_encoder():
    """Fine-tuned encoder if its weights exist, else None (frozen insightface recognition is used instead)."""
    if not WEIGHTS.exists():
        return None, "frozen buffalo_l (fine-tuned weights not found)"
    m = build_model(ONNX, 112)
    m.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    return m.eval(), "fine-tuned buffalo_l (Phase 8)"


def load_decoys(emb_name):
    d = np.load(ROOT / "data" / "embeddings" / f"{emb_name}_pool.npz")
    split = json.loads((ROOT / "configs" / "fiw_splits.json").read_text())
    imgs = defaultdict(list)
    for i, (p, ok) in enumerate(zip(d["paths"], d["ok"])):
        if ok:
            _, fam, mid, name = p.split("/")
            imgs[f"{fam}/{mid}"].append((i, name.split("_")[0]))
    parents, sibs, gender = load_roles()
    F = Families(set(split["val"]), imgs, parents, sibs, gender, SEED)
    E, decoys, samples = d["emb"], {}, []
    for fam, child in sorted(F.declared.items()):
        p = F.parents[child]
        groups = {"Father": [i for i, _ in imgs[p["F"]]], "Mother": [i for i, _ in imgs[p["M"]]],
                  "Siblings": [i for s in F.sibs[child] for i, _ in imgs[s]]}
        decoys[fam] = {"gender": gender[child], "groups": groups, "thumb": str(FIW / d["paths"][groups["Father"][0]])}
        rel_photos = {ph for m in F.relatives(child, 2) for _, ph in imgs[m]}
        for i, ph in imgs[child]:
            if ph not in rel_photos:  # strict rule: the found photo never shares a source photo with the relatives
                samples.append((fam, str(FIW / d["paths"][i]), gender[child]))
    return d, E, decoys, samples


MODEL, ENC_NAME = load_encoder()
EMB_NAME = "buffalo_l_ft" if MODEL is not None else "buffalo_l"
D, E, DECOYS, SAMPLES = load_decoys(EMB_NAME)
APP = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"] + ([] if MODEL is not None else ["recognition"]),
                   providers=["CPUExecutionProvider"])
APP.prepare(ctx_id=-1, det_size=(352, 352))
REC = None if MODEL is not None else APP.models.pop("recognition")


def numbers():
    """Headline numbers from the results file (not hard-coded)."""
    try:
        r = json.loads((ROOT / "results" / "phase8_stageB.json").read_text())
        t = r["test_verification"]
        s = r["search_val_families"][f"buffalo_l_ft/cosine"][RUNGS[4]]
        return (f"Kinship verification on the official FIW test: **{t['acc']:.1%}** accuracy, AUC {t['auc']:.3f} "
                f"(frozen encoder: {t['phase2_acc']:.1%}). Family search on 85 validation families with all evidence: "
                f"top-1 {s['top1']:.0%}, top-10 {s['top10']:.0%}, mAP {s['mAP']:.3f}.")
    except (OSError, KeyError):
        return "Headline numbers: see results/phase8_stageB.json."


# ---------- helpers ----------
def uri(img_bgr, size):
    h, w = img_bgr.shape[:2]
    s = size / max(h, w)
    if s < 1:
        img_bgr = cv2.resize(img_bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()


def embed_crops(crops):
    """(N,112,112,3) BGR crops -> (N,512) unit embeddings with the active encoder (flip TTA)."""
    crops = np.asarray(crops)
    if MODEL is not None:
        return embed(MODEL, crops, np.arange(len(crops)), DEV)
    f = REC.get_feat(list(crops) + [c[:, ::-1].copy() for c in crops])
    f = f / np.linalg.norm(f, axis=1, keepdims=True)
    f = f[:len(crops)] + f[len(crops):]
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def face_embeddings(paths):
    """Embed uploaded photos. Returns (embeddings, crops, notes) - photos without a detectable face are reported."""
    crops, notes = [], []
    for p in paths or []:  # a path, or an RGB array (the found-person upload, kept in memory)
        img = cv2.cvtColor(p, cv2.COLOR_RGB2BGR) if isinstance(p, np.ndarray) else cv2.imread(str(p))
        crop = best_face(APP, img, 0.5)[0] if img is not None else None
        if crop is None:
            notes.append("no face found in " + ("the photo" if isinstance(p, np.ndarray) else Path(str(p)).name))
        else:
            crops.append(crop)
    return (embed_crops(crops) if crops else np.zeros((0, 512), np.float32)), crops, notes


def family_score(q, groups):
    """Mean over relatives(groups) of the mean cosine over their photos. groups: {name: (n,512) embeddings}."""
    per = {g: float(np.mean(x @ q)) for g, x in groups.items() if len(x)}
    return (float(np.mean(list(per.values()))) if per else None), per


# ---------- search ----------
def search(img, gender, n_decoys, true_slot, *slots):
    if img is None:
        return "<div class='sl-empty'>Upload the found person's photo first (step 1).</div>"
    q_e, q_crops, notes = face_embeddings([img])
    if not len(q_e):
        return "<div class='sl-empty'>No face found in the found person's photo. Try a clearer, front-facing photo.</div>"
    q = q_e[0]
    fams, warn = [], []
    for k in range(MAX_FAMILIES):
        name, fa, mo, sb = slots[4 * k:4 * k + 4]
        files = {"Father": fa, "Mother": mo, "Siblings": sb}
        if not any(files.values()):
            continue
        groups = {}
        for g, ps in files.items():
            x, _, nt = face_embeddings(ps)
            warn += [f"{name or f'Family {k + 1}'} / {g}: {m}" for m in nt]
            groups[g] = x
        s, per = family_score(q, groups)
        if s is None:
            warn.append(f"{name or f'Family {k + 1}'}: no usable face in any photo, skipped")
            continue
        fams.append({"name": name or f"Family {k + 1}", "score": s, "per": per, "yours": True, "slot": str(k + 1),
                     "thumb": None, "n": sum(len(x) for x in groups.values())})
    rng = random.Random()
    own = {f["name"] for f in fams}  # never also use a family the user supplied as its own decoy
    pool = [f for f, d in DECOYS.items() if f not in own and (gender == "unknown" or d["gender"] == gender[0].upper())]
    for f in rng.sample(pool, min(int(n_decoys), len(pool))):
        d = DECOYS[f]
        s, per = family_score(q, {g: E[ix] for g, ix in d["groups"].items()})
        fams.append({"name": f"{f} (decoy)", "score": s, "per": per, "yours": False, "slot": None, "thumb": d["thumb"],
                     "n": sum(len(ix) for ix in d["groups"].values())})
    if not fams:
        return "<div class='sl-empty'>Add at least one family with photos (step 2) or some decoy families.</div>"
    fams.sort(key=lambda f: -f["score"])
    n = len(fams)
    med = float(np.median([f["score"] for f in fams]))
    return render(fams, n, med, true_slot, uri(q_crops[0], 120), warn + notes)


def render(fams, n, med, true_slot, probe_uri, notes):
    ranked = [{**f, "rank": k + 1} for k, f in enumerate(fams)]
    top = ranked[:10]
    true = next((f for f in ranked if f["slot"] == true_slot), None)
    verdict = ""
    if true is not None:
        best_other = max((f["score"] for f in ranked if f is not true), default=None)
        margin = f" Margin over the best other family: {true['score'] - best_other:+.3f}." if best_other is not None else ""
        cls = "good" if true["rank"] == 1 else "ok" if true["rank"] <= 10 else "bad"
        txt = ("the <b>first candidate</b>" if true["rank"] == 1 else
               f"candidate <b>#{true['rank']}</b> of {n}" + (" — inside the top-10 shortlist" if true["rank"] <= 10 else " — outside the top-10 (a miss)"))
        verdict = f'<div class="sl-verdict {cls}">The family you marked as true ({html.escape(true["name"])}) is {txt}.{margin}</div>'
    if true is not None and true["rank"] > 10:
        top.append(true)
    rows = ""
    for f in top:
        per = " · ".join(f"{g} {s:.3f}" for g, s in f["per"].items())
        thumb = f'<img src="{uri(cv2.imread(f["thumb"]), 64)}" width="64">' if f["thumb"] and cv2.imread(f["thumb"]) is not None else "👤"
        mark = ' <span class="sl-chip true">marked true</span>' if f is true else ""
        kind = "your family" if f["yours"] else "decoy"
        rows += (f'<tr class="{"true" if f is true else ""}"><td>#{f["rank"]}</td><td>{thumb}</td>'
                 f'<td><b>{html.escape(f["name"])}</b>{mark}<br><span class="muted">{kind} · {f["n"]} photo(s)</span></td>'
                 f'<td>{f["score"]:.3f}</td><td class="muted">{per}</td></tr>')
    ctx = (f"Median score over all {n} families: {med:.3f}. Unrelated people typically score about 0.0–0.1; "
           "a high score is a reason to check the family, not a match.")
    warn = f'<div class="sl-sub muted">⚠️ {"; ".join(html.escape(w) for w in notes)}</div>' if notes else ""
    return (f'<div class="sl-card"><div class="sl-card-h">Candidates to check ({n} families searched)</div>'
            f'<div class="sl-row" style="align-items:center"><div><img src="{probe_uri}" style="border-radius:10px"><br>'
            f'<span class="muted sl-sub">face used for the found person</span></div>'
            f'<div style="flex:1;min-width:280px">{verdict}</div></div>'
            f'<div class="sl-table-wrap"><table class="sl-table"><tr><th>rank</th><th></th><th>family</th><th>score</th>'
            f'<th>per relative</th></tr>{rows}</table></div><div class="sl-sub">{ctx}</div>{warn}</div>')


# ---------- sample scenario ----------
def load_sample(n_decoys):
    """Fill the found person and family 1 with a random FIW validation family (a true-family test)."""
    fam, path, g = random.choice(SAMPLES)
    d = DECOYS[fam]
    pick = lambda g_: [str(FIW / D["paths"][i]) for i in d["groups"][g_]]
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return (img, {"M": "male", "F": "female"}.get(g, "unknown"), "1", fam, pick("Father"), pick("Mother"), pick("Siblings"))


# ---------- layout ----------
CSS = """
.gradio-container {max-width: 1180px !important; margin: 0 auto;}
.sl-card {border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 14px 16px; margin-bottom: 12px;}
.sl-card-h {font-weight: 600; margin-bottom: 10px;}
.sl-row {display: flex; flex-wrap: wrap; gap: 12px;}
.sl-sub {font-size: .85rem; margin-top: 8px;} .muted {color: var(--body-text-color-subdued);}
.sl-chip {font-size: .75rem; padding: 2px 8px; border-radius: 999px; background: var(--background-fill-secondary);}
.sl-chip.true {background: #0f766e; color: #fff;}
.sl-verdict {padding: 8px 12px; border-radius: 10px; background: var(--background-fill-secondary);}
.sl-verdict.good {border-left: 4px solid #0f766e;} .sl-verdict.ok {border-left: 4px solid #b45309;} .sl-verdict.bad {border-left: 4px solid #b91c1c;}
.sl-table {width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums;}
.sl-table th, .sl-table td {padding: 6px 8px; border-bottom: 1px solid var(--border-color-primary); text-align: left;}
.sl-table tr.true {background: rgba(15,118,110,.12);}
.sl-empty {padding: 28px; text-align: center; border: 1px dashed var(--border-color-primary); border-radius: 14px;}
"""

with gr.Blocks(title="Silat — real-scenario search") as demo:
    gr.HTML('<h1 style="margin:0">Silat — search with your own families</h1>'
            '<p class="muted">Upload a found person and the families to compare. Add decoys to test like the real thing.</p>')
    gr.Markdown(DISCLAIMER)
    gr.Markdown(f"Encoder in use: **{ENC_NAME}**. {numbers()}")
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1 · Found person")
            img = gr.Image(label="Found person photo", type="numpy", height=260)
            gender = gr.Radio(["unknown", "male", "female"], value="unknown", label="Gender (filters decoy families only)")
            sample_btn = gr.Button("Load a sample true-family test (FIW validation)")
        with gr.Column(scale=2):
            gr.Markdown("### 2 · Families to search")
            gr.Markdown("One photo per face works; several photos per person are averaged. Relatives only (parents, siblings).")
            n_vis = gr.State(1)
            slot_comps, groups_ui = [], []
            for k in range(MAX_FAMILIES):
                with gr.Group(visible=k == 0) as grp:
                    name = gr.Textbox(label=f"Family {k + 1} name", placeholder=f"Family {k + 1}")
                    with gr.Row():
                        fa = gr.File(label="Father photos", file_count="multiple", type="filepath", file_types=["image"])
                        mo = gr.File(label="Mother photos", file_count="multiple", type="filepath", file_types=["image"])
                        sb = gr.File(label="Sibling photos", file_count="multiple", type="filepath", file_types=["image"])
                groups_ui.append(grp)
                slot_comps += [name, fa, mo, sb]
            add_btn = gr.Button(f"Add another family (up to {MAX_FAMILIES})")
            n_decoys = gr.Slider(0, 80, value=20, step=1, label="Random decoy families (FIW validation, unseen in training)")
            true_slot = gr.Radio(["none", "1", "2", "3", "4", "5"], value="none", label="Which of your families is the TRUE one? (optional, for testing)")
    go = gr.Button("3 · Search — rank the families", variant="primary")
    out = gr.HTML("<div class='sl-empty'>Results appear here.</div>")

    def add_family(n):
        n = min(n + 1, MAX_FAMILIES)
        return [n] + [gr.update(visible=k < n) for k in range(MAX_FAMILIES)]

    add_btn.click(add_family, n_vis, [n_vis] + groups_ui)
    go.click(lambda i, g, nd, ts, *s: search(i, g, nd, None if ts == "none" else ts, *s),
             [img, gender, n_decoys, true_slot] + slot_comps, out)
    sample_btn.click(load_sample, n_decoys, [img, gender, true_slot, slot_comps[0], slot_comps[1], slot_comps[2], slot_comps[3]])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
                css=CSS, allowed_paths=[str(FIW)])
