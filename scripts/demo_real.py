"""Real-scenario demo: upload a found person's photo and the photos of several families, get a ranked shortlist.

Unlike demo_app.py (a replay of the evaluation), nothing here is pre-chosen: you supply the found person and the
families (father / mother / sibling photos). Mark one family as "the true family" to test the system, and add
random FIW validation families (never seen in training) with the buttons to test without your own photos.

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
MAX_FAMILIES = 8
GROUPS = ["Father", "Mother", "Siblings"]
GENDERS = ["unknown", "male", "female"]
SLOT = 5  # per family: name, gender, father, mother, siblings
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


def search(img, found_gender, true_slot, *slots):
    if img is None:
        return empty("Add the found person's photo first.")
    q_e, q_crops, notes = face_embeddings([img])
    if not len(q_e):
        return empty("No face found in the found person's photo. Use a clear, front-facing photo.")
    q = q_e[0]
    fams, warn, excluded = [], [], []
    for k in range(MAX_FAMILIES):
        name, fgender, *files = slots[SLOT * k:SLOT * k + SLOT]
        files = dict(zip(GROUPS, map(gal_paths, files)))
        if not any(files.values()):
            continue
        name = name or f"Family {k + 1}"
        if "unknown" not in (found_gender, fgender) and found_gender != fgender:  # gender filter: only when both are known
            excluded.append({"name": name, "slot": str(k + 1), "gender": fgender})
            continue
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
    if not fams and not excluded:
        return empty("Add at least one family with photos, then search again.")
    fams.sort(key=lambda f: -f["score"])
    return render(fams, true_slot, q_crops[0], warn + notes, excluded, found_gender)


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


def render(fams, true_slot, probe_crop, notes, excluded, found_gender):
    n = len(fams)
    ranked = [(k + 1, f) for k, f in enumerate(fams)]
    true = next(((r, f) for r, f in ranked if f["slot"] == true_slot), None)
    shown = ranked[:10] + ([true] if true and true[0] > 10 else [])
    med = float(np.median([f["score"] for f in fams])) if fams else 0.0
    verdict = ""
    if true:
        r, f = true
        rest = [g["score"] for _, g in ranked if g is not f]
        margin = f" Its score is {f['score'] - max(rest):+.3f} against the strongest other family." if rest else ""
        say = ("the <b>first candidate</b>." if r == 1 else
               f"candidate <b>{r} of {n}</b>" + (", inside the top-10 shortlist." if r <= 10 else ", outside the top-10 shortlist (a miss)."))
        verdict = f'<p class="sl-verdict {"good" if r == 1 else "ok" if r <= 10 else "bad"}">The family you marked as true ({html.escape(f["name"])}) is {say}{margin}</p>'
    gone = next((e for e in excluded if e["slot"] == true_slot), None)
    if gone:
        verdict = (f'<p class="sl-verdict bad">The family you marked as true ({html.escape(gone["name"])}) was removed by the gender filter: '
                   f'its missing child is {gone["gender"]}, the found person is {found_gender}. Check the gender fields.</p>')
    if excluded:
        names = ", ".join(html.escape(e["name"]) for e in excluded)
        notes = [*notes]
        verdict += f'<p class="sl-warn">Gender filter ({found_gender}) removed {len(excluded)} famil{"y" if len(excluded) == 1 else "ies"}: {names}.</p>'
    warn = f'<p class="sl-warn">{"; ".join(html.escape(w) for w in notes)}</p>' if notes else ""
    head = (f'<div class="sl-probe"><figure><img src="{uri(probe_crop, 112)}" alt="Found person, aligned face" width="112" height="112">'
            f'<figcaption>Found person</figcaption></figure><div><h2>{n} families compared</h2>'
            + (f'<p>Median similarity {med:.2f}. Unrelated people usually land between 0.00 and 0.10, so a high score is a '
               f'reason to look closer, not a match.</p>' if n else '<p>No family is left to compare.</p>')
            + f'{verdict}{warn}</div></div>')
    return head + "".join(candidate(f, r, bool(true) and f is true[1]) for r, f in shown)


# ---------- sample people and families ----------
def pick_faces(fam):
    d = DECOYS[fam]
    return [[str(FIW / D["paths"][i]) for i in d["groups"][g]] for g in GROUPS]


def group_vis(n):
    return [gr.update(visible=k < n) for k in range(MAX_FAMILIES)]


def put_family(n, slots, fam, label, mark):
    """Fill the first empty visible family slot (or reveal a new one) with FIW family `fam`."""
    k = next((k for k in range(n) if not any(gal_paths(g) for g in slots[SLOT * k + 2:SLOT * k + 5])), n)
    ups = [gr.update() for _ in slots]
    if k >= MAX_FAMILIES:
        gr.Warning(f"All {MAX_FAMILIES} family slots are in use. Clear one first.")
        return [n, *group_vis(n), *ups, gr.update()]
    ups[SLOT * k:SLOT * k + SLOT] = [f"{fam} ({label})", {"M": "male", "F": "female"}.get(DECOYS[fam]["gender"], "unknown"), *pick_faces(fam)]
    n = max(n, k + 1)
    return [n, *group_vis(n), *ups, str(k + 1) if mark else gr.update()]


def random_person():
    fam, path, g = random.choice(SAMPLES)
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB), {"M": "male", "F": "female"}.get(g, "unknown"), fam, "none"


def add_real(fam, n, *slots):
    if not fam:
        gr.Warning("Pick a random found person first. The real family is only known for sample people.")
        return [n, *group_vis(n), *[gr.update() for _ in slots], gr.update()]
    return put_family(n, slots, fam, "real", True)


def add_random(fam, n, *slots):
    used = " ".join(str(x) for x in slots[::SLOT])
    pool = [f for f in DECOYS if f != fam and f not in used]
    return put_family(n, slots, random.choice(pool), "random", False)


# ---------- layout ----------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');
.gradio-container {--ink:#172033; --muted:#5B6578; --fog:#EDF0F4; --paper:#FFFFFF; --line:#D9DEE6;
  --accent:#3446B8; --accent-strong:#3446B8; --accent-soft:#E6E9FA; --good:#1F7A4D; --warn:#B7791F; --bad:#B42318;
  --serif:'Source Serif 4',Georgia,'Times New Roman',serif;}
.dark .gradio-container {--ink:#E6EAF2; --muted:#9AA6BC; --fog:#0E1320; --paper:#161D2E; --line:#2A3550;
  --accent:#9DAAFF; --accent-strong:#5566E0; --accent-soft:#232C55; --good:#4CC38A; --warn:#E0A94A; --bad:#F2796D;}
/* point gradio's own components at the palette so light and dark both follow it */
.gradio-container {--body-background-fill:var(--fog); --background-fill-primary:var(--paper); --background-fill-secondary:var(--fog);
  --block-background-fill:var(--paper); --block-border-color:var(--line); --border-color-primary:var(--line);
  --body-text-color:var(--ink); --body-text-color-subdued:var(--muted); --input-background-fill:var(--fog);
  --input-border-color:var(--line); --block-label-background-fill:var(--paper); --block-label-text-color:var(--muted);
  --block-title-text-color:var(--muted); --button-secondary-background-fill:var(--fog); --button-secondary-text-color:var(--ink);
  --button-secondary-border-color:var(--line); --slider-color:var(--accent-strong); --color-accent:var(--accent-strong);
  --checkbox-label-background-fill:var(--fog); --checkbox-label-background-fill-hover:var(--line);
  --checkbox-label-text-color:var(--ink); --checkbox-background-color-selected:var(--accent-strong);
  --panel-background-fill:var(--paper); --table-even-background-fill:var(--paper);}
footer {display:none !important;}
.dark, .dark .gradio-container {color-scheme:dark;}
.gradio-container {max-width:1240px !important; margin-left:auto !important; margin-right:auto !important; width:100% !important; box-sizing:border-box; background:var(--fog) !important; color:var(--ink);}
body {background:var(--fog);}
.gradio-container h1,.gradio-container h2,.gradio-container h3 {color:var(--ink);}

/* masthead */
.sl-top {align-items:flex-start; flex-wrap:nowrap !important;} #sl-theme {margin-top:10px;}
.sl-brand {display:flex; justify-content:space-between; align-items:flex-end; gap:24px; flex-wrap:wrap; padding:8px 2px 18px;
           border-bottom:1px solid var(--line); margin-bottom:18px;}
.sl-brand h1 {font:600 2.4rem/1 var(--serif); letter-spacing:-.01em; margin:0 0 6px;}
.sl-brand p {margin:0; color:var(--muted); max-width:46ch;}
.sl-brand .sl-rule {max-width:44ch; font-size:.9rem; padding-left:14px; border-left:3px solid var(--accent); color:var(--ink);}
.sl-sec {font:600 1.15rem/1.2 var(--serif); margin:2px 0 4px; color:var(--ink);}
.sl-help {margin:0 0 8px; color:var(--muted); font-size:.9rem;}

/* left rail stays visible while reading results */
.sl-rail {flex-wrap:nowrap !important; position:sticky; top:14px; align-self:flex-start; gap:12px !important; max-height:calc(100vh - 28px); overflow-x:clip; overflow-y:auto;}
.sl-rail > * {min-width:0; max-width:100%;}
.sl-panel {background:var(--paper) !important; border:1px solid var(--line) !important; border-radius:14px !important; padding:14px !important;}
.gradio-container button.primary {background:var(--accent-strong) !important; border-color:var(--accent-strong) !important; color:#fff !important; font-weight:600;}
.gradio-container button.primary:hover {filter:brightness(1.08);}
.gradio-container button:focus-visible, .gradio-container input:focus-visible {outline:3px solid var(--accent) !important; outline-offset:2px;}
.gradio-container button.secondary {background:var(--paper) !important; border:1px solid var(--line) !important; color:var(--ink) !important;}
.gradio-container button.secondary:hover {border-color:var(--accent) !important;}
.sl-actions {gap:8px !important; flex-wrap:wrap;} .sl-actions > button {flex:1 1 140px;}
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
.sl-verdict.good {border-left-color:var(--good);} .sl-verdict.ok {border-left-color:var(--warn);} .sl-verdict.bad {border-left-color:var(--bad);}
.sl-warn {font-size:.85rem;}

.sl-cand {background:var(--paper); border:1px solid var(--line); border-radius:14px; padding:14px 16px; margin-bottom:12px;}
.sl-cand.is-true {border-color:var(--accent); box-shadow:0 0 0 2px var(--accent-soft);}
.sl-cand header {display:flex; align-items:center; gap:14px; margin-bottom:12px;}
.sl-rank {font:600 2rem/1 var(--serif); min-width:2.2ch; text-align:center; color:var(--accent); font-variant-numeric:lining-nums;}
.sl-name {flex:1; min-width:0; display:flex; align-items:center; gap:8px; flex-wrap:wrap;}
.sl-name h3 {font:600 1.1rem/1.2 var(--serif); margin:0; overflow-wrap:anywhere;}
.sl-tag {font-size:.75rem; padding:2px 9px; border-radius:999px; background:var(--fog); color:var(--muted);}
.sl-tag.mark {background:var(--accent-strong); color:#fff;}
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
    body_background_fill="#EDF0F4", body_background_fill_dark="#0E1320", block_background_fill="#FFFFFF", block_background_fill_dark="#161D2E", block_radius="12px", button_large_radius="10px")

# follow the saved choice, else the system setting; the header button flips it and remembers it
APPLY_THEME = """() => {const s = localStorage.getItem('sl-theme');
  document.body.classList.toggle('dark', s ? s === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches);}"""
TOGGLE_THEME = """() => {localStorage.setItem('sl-theme', document.body.classList.toggle('dark') ? 'dark' : 'light');}"""

ABOUT = f"""
**How the score works.** Each photo of a relative is compared with the found person's face. A relative's score is the
average over their photos, and a family's score is the average over its relatives (father, mother, siblings). The shortlist
is sorted by that score. Cosine similarity between faces of unrelated people sits near 0.00–0.10.

**What it can and cannot tell you.** {numbers()} Those results are on a public research dataset of mostly Western adult
faces; accuracy on Egyptian families has not been measured yet. A high score means "check this family", never "this is the family".

**Gender filter.** If the found person's gender and a family's missing-child gender are both set and differ, that family is left out of the shortlist (and listed). If either is unknown, nothing is filtered.

**Privacy.** Everything runs on this computer. Photos stay in memory while you search; the app's upload cache is wiped every few minutes.

Encoder: {ENC_NAME}. Sample and random families are FIW validation families the encoder never trained on.
"""

with gr.Blocks(title="Silat — family search") as demo:
    with gr.Row(elem_classes="sl-top"):
        gr.HTML('<header class="sl-brand"><div><h1>Silat</h1><p>Compare a found person with the photos of searching families '
                'and get a shortlist of families to check.</p></div>'
                '<p class="sl-rule">Candidates to check, never a match. Only DNA and the authorities can confirm a relationship.</p></header>')
        theme_btn = gr.Button("Dark / light", size="sm", elem_id="sl-theme", scale=0, min_width=110)
    theme_btn.click(None, js=TOGGLE_THEME)
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=300, elem_classes="sl-rail"):
            with gr.Group(elem_classes="sl-panel"):
                gr.HTML('<h2 class="sl-sec">Found person</h2><p class="sl-help">One clear, front-facing photo.</p>')
                img = gr.Image(show_label=False, type="numpy", height=230, sources=["upload", "clipboard"])
                found_gender = gr.Radio(GENDERS, value="unknown", label="Gender, if known (removes families whose missing child differs)")
                person_btn = gr.Button("Random found person", size="sm")
                found_fam = gr.State(None)
            true_slot = gr.Radio(["none", *map(str, range(1, MAX_FAMILIES + 1))], value="none", visible=False)  # set by "Add real family"
            go = gr.Button("Search families", variant="primary", size="lg", elem_classes="sl-go")
        with gr.Column(scale=8, min_width=420):
            gr.HTML('<h2 class="sl-sec">Families to search</h2><p class="sl-help">Add the photos you have for each family. '
                    'Several photos of the same person are averaged.</p>')
            n_vis = gr.State(1)
            with gr.Row(elem_classes="sl-actions"):
                real_btn = gr.Button("Add real family", size="sm")
                rand_btn = gr.Button("Add random family", size="sm")
                add_btn = gr.Button("Add empty family", size="sm")
            slot_comps, group_ui = [], []
            for k in range(MAX_FAMILIES):
                with gr.Group(visible=k == 0, elem_classes="sl-panel") as grp:
                    with gr.Row():
                        name = gr.Textbox(show_label=False, placeholder=f"Family {k + 1} name", scale=3)
                        fgender = gr.Radio(GENDERS, value="unknown", label="Missing child's gender", scale=4)
                    with gr.Row():
                        gal = [gr.Gallery(label=g, interactive=True, columns=3, rows=2, height=230, object_fit="cover",
                                          type="filepath", show_label=True) for g in GROUPS]
                group_ui.append(grp)
                slot_comps += [name, fgender, *gal]
            gr.HTML('<h2 class="sl-sec" style="margin-top:18px">Shortlist</h2>')
            out = gr.HTML(empty("Add the found person and at least one family, then choose Search families."))
            with gr.Accordion("How to read these scores", open=False):
                gr.Markdown(ABOUT)

    def add_family(n):
        n = min(n + 1, MAX_FAMILIES)
        return [n, *[gr.update(visible=k < n) for k in range(MAX_FAMILIES)]]

    add_btn.click(add_family, n_vis, [n_vis, *group_ui])
    fill = [n_vis, *group_ui, *slot_comps, true_slot]
    real_btn.click(add_real, [found_fam, n_vis, *slot_comps], fill)
    rand_btn.click(add_random, [found_fam, n_vis, *slot_comps], fill)
    person_btn.click(random_person, None, [img, found_gender, found_fam, true_slot])
    img.upload(lambda: None, None, found_fam)  # an uploaded photo has no known real family
    go.click(lambda i, fg, ts, *s: search(i, fg, None if ts == "none" else ts, *s), [img, found_gender, true_slot, *slot_comps], out)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", theme=THEME, css=CSS, js=APPLY_THEME, allowed_paths=[str(FIW)])
