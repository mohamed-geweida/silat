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
SHOW = 4  # faces shown per relative group in the results


def gal_paths(items):
    """Gallery value -> file paths (items are paths or (path, caption) pairs)."""
    return [i[0] if isinstance(i, (tuple, list)) else i for i in (items or [])]


def search(img, gender, n_decoys, true_slot, *slots):
    if img is None:
        return empty("Add the found person's photo first.")
    q_e, q_crops, notes = face_embeddings([img])
    if not len(q_e):
        return empty("No face found in the found person's photo. Use a clear, front-facing photo.")
    q = q_e[0]
    fams, warn = [], []
    for k in range(MAX_FAMILIES):
        name, *files = slots[4 * k:4 * k + 4]
        files = dict(zip(GROUPS, map(gal_paths, files)))
        if not any(files.values()):
            continue
        name = name or f"Family {k + 1}"
        groups, faces = {}, {}
        for g, ps in files.items():
            x, crops, nt = face_embeddings(ps)
            warn += [f"{name}, {g.lower()}: {m}" for m in nt]
            groups[g] = x
            faces[g] = [(float(s), c) for s, c in zip(x @ q, crops)]
        s, per = family_score(q, groups)
        if s is None:
            warn.append(f"{name}: no usable face in any photo, skipped")
            continue
        fams.append({"name": name, "score": s, "per": per, "faces": faces, "kind": "yours", "slot": str(k + 1)})
    own = {f["name"] for f in fams}  # never also use a family the user supplied as its own decoy
    pool = [f for f, d in DECOYS.items() if f not in own and (gender == "unknown" or d["gender"] == gender[0].upper())]
    for f in random.sample(pool, min(int(n_decoys), len(pool))):
        d = DECOYS[f]
        s, per = family_score(q, {g: E[ix] for g, ix in d["groups"].items()})
        faces = {g: [(float(E[i] @ q), str(FIW / D["paths"][i])) for i in ix] for g, ix in d["groups"].items()}
        fams.append({"name": f, "score": s, "per": per, "faces": faces, "kind": "decoy", "slot": None})
    if not fams:
        return empty("Add a family with photos, or some decoy families, then search again.")
    fams.sort(key=lambda f: -f["score"])
    return render(fams, true_slot, q_crops[0], warn + notes)


# ---------- results ----------
def empty(msg):
    return f'<div class="sl-empty">{html.escape(msg)}</div>'


def tile(sim, payload):
    img = payload if isinstance(payload, np.ndarray) else cv2.imread(payload)
    w = max(0.0, min(1.0, sim / 0.5)) * 100
    return (f'<figure class="sl-tile"><img src="{uri(img, 76)}" alt="" width="76" height="76">'
            f'<span class="sl-meter"><i style="width:{w:.0f}%"></i></span><figcaption>{sim:.2f}</figcaption></figure>')


def candidate(f, rank, is_true):
    cols = ""
    for g in GROUPS:
        faces = sorted(f["faces"].get(g, []), key=lambda t: -t[0])
        if not faces:
            cols += f'<section><h4>{g}</h4><p class="sl-none">No photo</p></section>'
            continue
        more = f'<span class="sl-more">+{len(faces) - SHOW} more</span>' if len(faces) > SHOW else ""
        cols += (f'<section><h4>{g}<span>{f["per"][g]:.2f}</span></h4>'
                 f'<div class="sl-faces">{"".join(tile(s, p) for s, p in faces[:SHOW])}{more}</div></section>')
    tag = {"yours": "your family", "decoy": "decoy"}[f["kind"]]
    mark = '<span class="sl-tag mark">marked as true</span>' if is_true else ""
    return (f'<article class="sl-cand{" is-true" if is_true else ""}"><header><span class="sl-rank">{rank}</span>'
            f'<div class="sl-name"><h3>{html.escape(f["name"])}</h3><span class="sl-tag">{tag}</span>{mark}</div>'
            f'<div class="sl-score"><b>{f["score"]:.3f}</b><small>similarity</small></div></header>'
            f'<div class="sl-rel">{cols}</div></article>')


def render(fams, true_slot, probe_crop, notes):
    n = len(fams)
    ranked = [(k + 1, f) for k, f in enumerate(fams)]
    true = next(((r, f) for r, f in ranked if f["slot"] == true_slot), None)
    shown = ranked[:10] + ([true] if true and true[0] > 10 else [])
    med = float(np.median([f["score"] for f in fams]))
    verdict = ""
    if true:
        r, f = true
        rest = [g["score"] for _, g in ranked if g is not f]
        margin = f" Its score is {f['score'] - max(rest):+.3f} against the strongest other family." if rest else ""
        say = ("the <b>first candidate</b>." if r == 1 else
               f"candidate <b>{r} of {n}</b>" + (", inside the top-10 shortlist." if r <= 10 else ", outside the top-10 shortlist (a miss)."))
        verdict = f'<p class="sl-verdict {"good" if r == 1 else "ok" if r <= 10 else "bad"}">The family you marked as true ({html.escape(f["name"])}) is {say}{margin}</p>'
    warn = f'<p class="sl-warn">{"; ".join(html.escape(w) for w in notes)}</p>' if notes else ""
    head = (f'<div class="sl-probe"><figure><img src="{uri(probe_crop, 112)}" alt="Found person, aligned face" width="112" height="112">'
            f'<figcaption>Found person</figcaption></figure><div><h2>{n} families compared</h2>'
            f'<p>Median similarity {med:.2f}. Unrelated people usually land between 0.00 and 0.10, so a high score is a '
            f'reason to look closer, not a match.</p>{verdict}{warn}</div></div>')
    return head + "".join(candidate(f, r, bool(true) and f is true[1]) for r, f in shown)


# ---------- sample scenario ----------
def load_sample():
    """Fill the found person and family 1 with a random FIW validation family (a true-family test)."""
    fam, path, g = random.choice(SAMPLES)
    d = DECOYS[fam]
    pick = lambda g_: [str(FIW / D["paths"][i]) for i in d["groups"][g_]]
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return (img, {"M": "male", "F": "female"}.get(g, "unknown"), "1", fam, pick("Father"), pick("Mother"), pick("Siblings"))


# ---------- layout ----------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');
:root {--ink:#172033; --muted:#5B6578; --fog:#EDF0F4; --paper:#fff; --line:#D9DEE6; --accent:#3446B8; --accent-soft:#E6E9FA;
       --serif:'Source Serif 4',Georgia,'Times New Roman',serif;}
footer {display:none !important;}
.gradio-container {max-width:1240px !important; background:var(--fog) !important; color:var(--ink);}
.gradio-container h1,.gradio-container h2,.gradio-container h3 {color:var(--ink);}

/* masthead */
.sl-brand {display:flex; justify-content:space-between; align-items:flex-end; gap:24px; flex-wrap:wrap; padding:8px 2px 18px;
           border-bottom:1px solid var(--line); margin-bottom:18px;}
.sl-brand h1 {font:600 2.4rem/1 var(--serif); letter-spacing:-.01em; margin:0 0 6px;}
.sl-brand p {margin:0; color:var(--muted); max-width:46ch;}
.sl-brand .sl-rule {max-width:44ch; font-size:.9rem; padding-left:14px; border-left:3px solid var(--accent); color:var(--ink);}
.sl-sec {font:600 1.15rem/1.2 var(--serif); margin:2px 0 4px; color:var(--ink);}
.sl-help {margin:0 0 8px; color:var(--muted); font-size:.9rem;}

/* left rail stays visible while reading results */
.sl-rail {position:sticky; top:14px; align-self:flex-start; gap:12px !important;}
.sl-panel {background:var(--paper) !important; border:1px solid var(--line) !important; border-radius:14px !important; padding:14px !important;}
.gradio-container button.primary {background:var(--accent) !important; border-color:var(--accent) !important; color:#fff !important; font-weight:600;}
.gradio-container button.primary:hover {filter:brightness(1.08);}
.gradio-container button:focus-visible, .gradio-container input:focus-visible {outline:3px solid var(--accent) !important; outline-offset:2px;}
.sl-go {font-size:1.05rem !important; padding:14px !important;}

/* results */
.sl-empty {padding:34px 20px; text-align:center; color:var(--muted); background:var(--paper); border:1px dashed var(--line); border-radius:14px;}
.sl-probe {display:flex; gap:18px; align-items:center; background:var(--paper); border:1px solid var(--line); border-radius:14px; padding:14px 16px; margin-bottom:12px;}
.sl-probe figure {margin:0; text-align:center; flex:none;}
.sl-probe img {border-radius:10px; display:block; outline:3px solid var(--accent); outline-offset:2px;}
.sl-probe figcaption {font-size:.8rem; color:var(--muted); margin-top:6px;}
.sl-probe h2 {font:600 1.4rem/1.2 var(--serif); margin:0 0 4px;}
.sl-probe p {margin:4px 0 0; color:var(--muted); max-width:62ch;}
.sl-probe .sl-verdict {color:var(--ink); padding:8px 12px; border-radius:10px; background:var(--fog); border-left:4px solid var(--accent);}
.sl-verdict.good {border-left-color:#1F7A4D;} .sl-verdict.ok {border-left-color:#B7791F;} .sl-verdict.bad {border-left-color:#B42318;}
.sl-warn {font-size:.85rem;}

.sl-cand {background:var(--paper); border:1px solid var(--line); border-radius:14px; padding:14px 16px; margin-bottom:12px;}
.sl-cand.is-true {border-color:var(--accent); box-shadow:0 0 0 2px var(--accent-soft);}
.sl-cand header {display:flex; align-items:center; gap:14px; margin-bottom:12px;}
.sl-rank {font:600 2rem/1 var(--serif); min-width:2.2ch; text-align:center; color:var(--accent); font-variant-numeric:lining-nums;}
.sl-name {flex:1; min-width:0; display:flex; align-items:center; gap:8px; flex-wrap:wrap;}
.sl-name h3 {font:600 1.1rem/1.2 var(--serif); margin:0; overflow-wrap:anywhere;}
.sl-tag {font-size:.75rem; padding:2px 9px; border-radius:999px; background:var(--fog); color:var(--muted);}
.sl-tag.mark {background:var(--accent); color:#fff;}
.sl-score {text-align:right;} .sl-score b {display:block; font:600 1.6rem/1 var(--serif); font-variant-numeric:lining-nums tabular-nums;}
.sl-score small {color:var(--muted); font-size:.75rem;}
.sl-rel {display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px;}
.sl-rel section {background:var(--fog); border-radius:10px; padding:10px;}
.sl-rel h4 {display:flex; justify-content:space-between; margin:0 0 8px; font-size:.85rem; font-weight:600;}
.sl-rel h4 span {color:var(--muted); font-weight:500; font-variant-numeric:tabular-nums;}
.sl-none {margin:0; color:var(--muted); font-size:.85rem;}
.sl-faces {display:flex; flex-wrap:wrap; gap:8px; align-items:flex-start;}
.sl-tile {margin:0; width:76px;} .sl-tile img {border-radius:8px; object-fit:cover; display:block; max-width:100%; height:auto;}
.sl-meter {display:block; height:4px; margin-top:5px; background:var(--line); border-radius:99px; overflow:hidden;}
.sl-meter i {display:block; height:100%; background:var(--accent); border-radius:99px; animation:sl-grow .6s ease-out both; transform-origin:left;}
.sl-tile figcaption {font-size:.75rem; color:var(--muted); margin-top:2px; font-variant-numeric:tabular-nums;}
.sl-more {align-self:center; font-size:.8rem; color:var(--muted);}
/* gradio's own prose/group styles win over the rules above unless these are more specific */
.gradio-container .sl-panel .styler, .gradio-container .sl-panel .block {background:transparent !important;}
.gradio-container .sl-cand .sl-rank {font:600 2rem/1 var(--serif); color:var(--accent);}
.gradio-container .sl-cand .sl-name h3 {font:600 1.15rem/1.2 var(--serif); margin:0;}
.gradio-container .sl-cand .sl-score b {font:600 1.7rem/1 var(--serif);}
.gradio-container .sl-cand .sl-tag {font-size:.75rem;}
.gradio-container .sl-probe h2 {font:600 1.4rem/1.2 var(--serif); margin:0 0 4px;}
.gradio-container .sl-sec {font:600 1.15rem/1.2 var(--serif); margin:2px 0 4px;}
@keyframes sl-grow {from {transform:scaleX(0);} to {transform:scaleX(1);}}
@media (prefers-reduced-motion: reduce) {.sl-meter i {animation:none;}}
@media (max-width: 760px) {.sl-rel {grid-template-columns:1fr;} .sl-probe {flex-direction:column; align-items:flex-start;} .sl-rail {position:static;}}
"""

THEME = gr.themes.Base(primary_hue="indigo", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Public Sans"), "system-ui", "sans-serif"]).set(
    body_background_fill="#EDF0F4", block_background_fill="#FFFFFF", block_radius="12px", button_large_radius="10px")

FORCE_LIGHT = """() => {const u = new URL(location.href); if (u.searchParams.get('__theme') !== 'light')
  {u.searchParams.set('__theme', 'light'); location.replace(u.toString());}}"""

ABOUT = f"""
**How the score works.** Each photo of a relative is compared with the found person's face. A relative's score is the
average over their photos, and a family's score is the average over its relatives (father, mother, siblings). The shortlist
is sorted by that score. Cosine similarity between faces of unrelated people sits near 0.00–0.10.

**What it can and cannot tell you.** {numbers()} Those results are on a public research dataset of mostly Western adult
faces; accuracy on Egyptian families has not been measured yet. A high score means "check this family", never "this is the family".

**Privacy.** Everything runs on this computer. Photos stay in memory while you search; the app's upload cache is wiped every few minutes.

Encoder: {ENC_NAME}. Decoy families are FIW validation families the encoder never trained on.
"""

with gr.Blocks(title="Silat — family search") as demo:
    gr.HTML('<header class="sl-brand"><div><h1>Silat</h1><p>Compare a found person with the photos of searching families '
            'and get a shortlist of families to check.</p></div>'
            '<p class="sl-rule">Candidates to check, never a match. Only DNA and the authorities can confirm a relationship.</p></header>')
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=300, elem_classes="sl-rail"):
            with gr.Group(elem_classes="sl-panel"):
                gr.HTML('<h2 class="sl-sec">Found person</h2><p class="sl-help">One clear, front-facing photo.</p>')
                img = gr.Image(show_label=False, type="numpy", height=280, sources=["upload", "clipboard"])
                gender = gr.Radio(["unknown", "male", "female"], value="unknown", label="Gender, if known (narrows decoy families)")
            with gr.Group(elem_classes="sl-panel"):
                gr.HTML('<h2 class="sl-sec">Test setup</h2><p class="sl-help">Add decoys so the shortlist is as crowded as a real case.</p>')
                n_decoys = gr.Slider(0, 80, value=20, step=1, label="Decoy families")
                true_slot = gr.Radio(["none", "1", "2", "3", "4", "5"], value="none", label="Which of your families is the true one?")
                sample_btn = gr.Button("Fill with a sample case", size="sm")
            go = gr.Button("Search families", variant="primary", size="lg", elem_classes="sl-go")
        with gr.Column(scale=8, min_width=420):
            gr.HTML('<h2 class="sl-sec">Families to search</h2><p class="sl-help">Add the photos you have for each family. '
                    'Several photos of the same person are averaged.</p>')
            n_vis = gr.State(1)
            slot_comps, group_ui = [], []
            for k in range(MAX_FAMILIES):
                with gr.Group(visible=k == 0, elem_classes="sl-panel") as grp:
                    name = gr.Textbox(show_label=False, placeholder=f"Family {k + 1} name")
                    with gr.Row():
                        gal = [gr.Gallery(label=g, interactive=True, columns=3, rows=2, height=190, object_fit="cover",
                                          type="filepath", show_label=True) for g in GROUPS]
                group_ui.append(grp)
                slot_comps += [name, *gal]
            add_btn = gr.Button(f"Add another family", size="sm")
            gr.HTML('<h2 class="sl-sec" style="margin-top:18px">Shortlist</h2>')
            out = gr.HTML(empty("Add the found person and at least one family, then choose Search families."))
            with gr.Accordion("How to read these scores", open=False):
                gr.Markdown(ABOUT)

    def add_family(n):
        n = min(n + 1, MAX_FAMILIES)
        return [n, *[gr.update(visible=k < n) for k in range(MAX_FAMILIES)]]

    add_btn.click(add_family, n_vis, [n_vis, *group_ui])
    go.click(lambda i, g, nd, ts, *s: search(i, g, nd, None if ts == "none" else ts, *s),
             [img, gender, n_decoys, true_slot, *slot_comps], out)
    sample_btn.click(load_sample, None, [img, gender, true_slot, *slot_comps[:4]])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", theme=THEME, css=CSS, js=FORCE_LIGHT, allowed_paths=[str(FIW)])
