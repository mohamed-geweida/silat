"""Phase 7/8 demo: kinship search over the 85 FIW val families, as candidates to CHECK (never a match).

Tabs
  Case simulator - a random evaluated case: a searching family's file (parents, siblings, maybe an old childhood photo)
                   and the found person's photo; Search reveals where the true family ranks on every evidence rung.
  Batch test     - run N random cases and get live top-1/5/10 and mAP; on all 220 cases it reproduces
                   results/phase4_search.json and the Phase 5 fusion row exactly (same functions, same seeds).
  Search         - upload any photo (or a random sample) and rank the families.
  About          - method, headline numbers, caveats.

Cases use the exact Phase 4/5 protocol: search_eval.search (strict photo rule, mean/mean aggregation) for rungs 1-5
and fusion_eval.probe_tables + the Phase 5 logistic-regression weights for rung 6, on cached embeddings.
Runs locally only; nothing is uploaded or stored.

Usage:
    python scripts/demo_app.py            # opens http://127.0.0.1:7860
"""
import base64
import html
import json
import random
from collections import defaultdict

import cv2
import torch  # must load before gradio on Windows (else c10.dll WinError 1114)
import gradio as gr
import numpy as np
from insightface.app import FaceAnalysis

from check_alignment import FIW, best_face
from fusion_eval import probe_tables
from make_splits import ROOT
from search_eval import RUNGS, Families, banned_photos, fam_of, load_roles, search, summarise, usable_probes

SEED = 42
DISCLAIMER = ("Research demo on a public dataset (FIW). Results are **candidate families to check**, ranked by facial "
              "family resemblance — never proof of kinship. Only DNA and the authorities can confirm a relationship.")
LADDER = ["One parent, one photo", "Both parents", "+ siblings", "+ all photos", "+ gender filter", "+ childhood photo"]


def build():
    d = np.load(ROOT / "data" / "embeddings" / "buffalo_l_pool.npz")
    age = np.load(ROOT / "data" / "embeddings" / "buffalo_l_pool_age.npz")["age"].astype(int)
    split = json.loads((ROOT / "configs" / "fiw_splits.json").read_text())
    imgs = defaultdict(list)
    for i, (p, ok) in enumerate(zip(d["paths"], d["ok"])):
        if ok:
            _, fam, mid, name = p.split("/")
            imgs[f"{fam}/{mid}"].append((i, name.split("_")[0]))
    parents, sibs, gender = load_roles()
    tune = Families(set(split["train"]), imgs, parents, sibs, gender, SEED)
    F = Families(set(split["val"]), imgs, parents, sibs, gender, SEED)
    # childhood-photo availability exactly as fusion_eval.main (rng consumed by train families first)
    arng = random.Random(SEED + 1)
    _ = {f: arng.random() < 0.5 for f in sorted(tune.declared)}
    avail = {f: arng.random() < 0.5 for f in sorted(F.declared)}
    gallery, samples = {}, []
    for f, child in sorted(F.declared.items()):
        rels = F.relatives(child, 2)  # parents + siblings
        rel_photos = {ph for m in rels for _, ph in imgs[m]}
        # try-it samples: the declared child's photos that share no source photo with its relatives (strict rule)
        samples += [(str(FIW / d["paths"][i]), f, gender[child]) for i, ph in imgs[child] if ph not in rel_photos]
        gallery[f] = {"child_gender": gender[child],
                      "relatives": [(m, [i for i, _ in imgs[m]]) for m in rels],
                      "thumb": str(FIW / d["paths"][imgs[parents[child]["F"]][0][0]])}
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"], providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(352, 352))
    rec = app.models.pop("recognition")
    return d, age, F, avail, gallery, samples, app, rec


D, AGE, F, AVAIL, GALLERY, SAMPLES, APP, REC = build()
EMB = D["emb"]
CASES = usable_probes(F, F.eligible, True)  # the 220 evaluated Phase 4 probes
LR_COEF = np.array(json.loads((ROOT / "results" / "phase5_fusion.json").read_text())["rq5_fusion"]["lr_coef [kin, photo, available]"])
P4 = json.loads((ROOT / "results" / "phase4_search.json").read_text())["search"]["cosine"]
P5 = json.loads((ROOT / "results" / "phase5_fusion.json").read_text())["rq5_fusion"]["all_probes"]["logistic regression"]
N_SAMPLES = 6


# ---------- small HTML helpers ----------
def path_of(i):
    return str(FIW / D["paths"][i])


def thumb(path, size=96):
    """Inline JPEG data URI (keeps every FIW file local; no static file serving needed)."""
    img = cv2.imread(path)
    if img is None:
        return ""
    h, w = img.shape[:2]
    s = size / max(h, w)
    img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()


def face(path, caption, size=96, cls=""):
    return (f'<figure class="sl-face {cls}"><img src="{thumb(path, size)}" alt="{html.escape(caption)}" '
            f'width="{size}" height="{size}"><figcaption>{html.escape(caption)}</figcaption></figure>')


def role_of(child, m):
    p = F.parents[child]
    return "Father" if m == p["F"] else "Mother" if m == p["M"] else "Sibling"


def parent_photo(child, banned):
    """First usable photo of the father (else mother), respecting the strict photo rule."""
    for g in "FM":
        if ix := F.images(F.parents[child][g], 3, banned):
            return path_of(ix[0])
    return ""


def rank_badge(r, n):
    cls = "good" if r == 1 else "ok" if r <= 10 else "bad"
    return f'<span class="sl-badge {cls}">#{r} <small>of {n}</small></span>'


# ---------- case simulator ----------
def run_case(c):
    """All numbers for one evaluated probe c, using the Phase 4/5 functions unchanged."""
    raw = search(F, EMB, [c], "mean", "mean", True)[1]
    ranks = [int(raw[r][0][0]) for r in range(5)]
    sizes = [int(raw[r][1][0]) for r in range(5)]
    t = probe_tables(F, EMB, AGE, [c], AVAIL)[0]
    fused = LR_COEF @ np.vstack([t["kin"], t["photo"] * t["avail"], t["avail"]])
    ranks.append(1 + int((fused > fused[t["true"]]).sum()))
    sizes.append(len(fused))
    fams = [f for f in F.declared if F.gender[F.declared[f] if f != fam_of(c) else c] == F.gender[c]]
    return ranks, sizes, fams, fused, t


def family_file(c):
    """What the searching family gave the volunteers: relatives' usable photos and maybe an old childhood photo."""
    banned = banned_photos(F, c, True)
    pi, pph = F.imgs[c][F.probe_photo[c]]
    s = EMB @ EMB[pi]
    people, per = [], []
    for m in F.relatives(c, 3):
        ix = F.images(m, 3, banned)
        if not ix:
            continue
        sc = float(np.mean(s[ix]))
        per.append((role_of(c, m), sc, len(ix)))
        people.append("".join(face(path_of(i), f"{role_of(c, m)}" if k == 0 else "", 84) for k, i in enumerate(ix[:3])))
    old = ""
    if AVAIL[fam_of(c)]:
        cand = [i for i, q in F.imgs[c] if q != pph and AGE[i] >= 0]
        if cand:
            y = min(cand, key=lambda i: AGE[i])
            old = face(path_of(y), f"Old photo (est. age {AGE[y]})", 96, "old")
    return people, per, old, pi


def new_case(state_seed=None):
    c = random.choice(CASES)
    people, _, old, pi = family_file(c)
    g = {"M": "boy", "F": "girl"}.get(F.gender[c], "unknown")
    fam_html = (f'<div class="sl-card"><div class="sl-card-h">Searching family <b>{fam_of(c)}</b>'
                f'<span class="sl-chip">missing child: {g}</span></div>'
                f'<div class="sl-row">{"".join(f"<div class=sl-person>{p}</div>" for p in people)}</div>'
                + (f'<div class="sl-sub">They also kept an old photo of the child</div><div class="sl-row">{old}</div>'
                   if old else '<div class="sl-sub muted">No old photo of the child in this family\'s file.</div>')
                + "</div>")
    found = (f'<div class="sl-card"><div class="sl-card-h">Found person</div>'
             f'<div class="sl-row">{face(path_of(pi), "photo given to volunteers", 160, "probe")}</div>'
             f'<div class="sl-sub muted">Relatives\' photos taken together with this person were removed (strict rule).</div></div>')
    hint = ('<div class="sl-empty">Press <b>Search all families</b> to rank all 85 families and see where '
            f'family <b>{fam_of(c)}</b> lands.</div>')
    return c, fam_html, found, hint, ""


def search_case(c):
    if c is None:
        return '<div class="sl-empty">Start with <b>New random case</b>.</div>', ""
    ranks, sizes, fams, fused, t = run_case(c)
    _, per, _, _ = family_file(c)
    own = fam_of(c)
    # evidence ladder: lower rank = better; bar length = share of families the true family beats
    rows = "".join(
        f'<div class="sl-step"><span class="sl-step-l">{LADDER[r]}</span>'
        f'<span class="sl-bar"><i style="width:{100 * (1 - (ranks[r] - 1) / max(sizes[r] - 1, 1)):.0f}%"></i></span>'
        f'{rank_badge(ranks[r], sizes[r])}</div>' for r in range(6))
    final = ranks[-1]
    verdict = ("The true family is the <b>first candidate</b>." if final == 1 else
               f"The true family is candidate <b>#{final}</b> — inside the top-10 shortlist." if final <= 10 else
               f"The true family is candidate <b>#{final}</b> — outside the top-10 shortlist (a miss).")
    ladder = (f'<div class="sl-card"><div class="sl-card-h">Where family {own} ranks as evidence is added</div>'
              f'{rows}<div class="sl-verdict">{verdict}</div></div>')
    order = np.argsort(-fused)[:5]
    hi, lo = float(fused.max()), float(fused.min())
    cards = ""
    for k, j in enumerate(order):
        f = fams[j]
        child = c if f == own else F.declared[f]
        ph = parent_photo(child, banned_photos(F, c, True) if f == own else set())
        w =100 * (float(fused[j]) - lo) / max(hi - lo, 1e-9)
        cards += (f'<div class="sl-cand {"true" if f == own else ""}"><div class="sl-cand-r">#{k + 1}</div>'
                  f'{face(ph, f, 72)}<span class="sl-bar sm"><i style="width:{w:.0f}%"></i></span>'
                  f'{"<span class=sl-chip true>true family</span>" if f == own else ""}</div>')
    why = "".join(f'<li><b>{r}</b> — mean similarity {s:.3f} over {n} photo{"s" if n > 1 else ""}</li>' for r, s, n in per)
    out = (f'<div class="sl-card"><div class="sl-card-h">Top-5 candidates to check (all evidence)</div>'
           f'<div class="sl-row">{cards}</div></div>'
           f'<div class="sl-card"><div class="sl-card-h">Which relatives drove family {own}\'s score</div><ul class="sl-why">{why}</ul>'
           f'<div class="sl-sub muted">Similarity is cosine between face embeddings; unrelated people average ≈ 0.0–0.1.</div></div>')
    return ladder, out


# ---------- batch test ----------
def batch(n, progress=gr.Progress()):
    picks = CASES if n == "all 220" else random.sample(CASES, int(n))
    ranks = defaultdict(list)
    sizes = defaultdict(list)
    for k, c in enumerate(picks):
        rk, sz, *_ = run_case(c)
        for r in range(6):
            ranks[r].append(rk[r]); sizes[r].append(sz[r])
        if (k + 1) % 10 == 0 or k + 1 == len(picks):
            progress((k + 1) / len(picks), desc=f"{k + 1}/{len(picks)} cases")
    M = [summarise(np.array(ranks[r]), np.array(sizes[r])) for r in range(6)]
    ref = [P4[RUNGS[r]] for r in range(5)] + [P5]
    head = "<tr><th>Evidence</th><th>top-1</th><th>top-5</th><th>top-10</th><th>mAP</th><th>chance top-10</th><th>paper (all 220) top-10 / mAP</th></tr>"
    body = "".join(
        f'<tr><td>{LADDER[r]}</td><td>{m["top1"]:.0%}</td><td>{m["top5"]:.0%}</td><td><b>{m["top10"]:.0%}</b></td>'
        f'<td>{m["mAP"]:.3f}</td><td class="muted">{m["chance"]["top10"]:.0%}</td>'
        f'<td class="muted">{ref[r]["top10"]:.0%} / {ref[r]["mAP"]:.3f}</td></tr>' for r, m in enumerate(M))
    note = (f"{len(picks)} cases. " + ("Same 220 cases as the report: these must equal the reported numbers." if n == "all 220"
            else "A random subset, so numbers vary around the reported ones (sampling noise)."))
    if n == "all 220":
        same = all(abs(M[r]["top10"] - ref[r]["top10"]) < 1e-3 and abs(M[r]["mAP"] - ref[r]["mAP"]) < 1e-3 for r in range(6))
        note += " ✅ Matches the results files." if same else " ⚠️ Does not match the results files — investigate."
    return (f'<div class="sl-card"><div class="sl-card-h">Batch result</div><div class="sl-table-wrap"><table class="sl-table">{head}{body}</table></div>'
            f'<div class="sl-sub">{note}</div></div>')


# ---------- free search (upload) ----------
def new_samples():
    """A fresh random set of try-it photos on every page load."""
    picks = random.sample(SAMPLES, N_SAMPLES)
    return [(p, f"try #{k + 1}") for k, (p, _, _) in enumerate(picks)], picks


def use_sample(picks, evt: gr.SelectData):
    path, fam, g = picks[evt.index]
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    note = (f"Sample loaded. Its true family is **{fam}** — click *Rank candidate families* and see where it lands. "
            "(Gender filter set from the metadata.)")
    return img, {"M": "male", "F": "female"}.get(g, "unknown"), note


def rank(image, gender_filter, top_k):
    if image is None:
        return "Upload a photo first, or pick a sample above.", None, [], []
    crop = best_face(APP, cv2.cvtColor(image, cv2.COLOR_RGB2BGR), 0.5)[0]
    if crop is None:
        return "No face found in the photo. Try a clearer, front-facing photo.", None, [], []
    q = REC.get_feat([crop])[0]
    q /= np.linalg.norm(q)
    rows = []
    for f, g in GALLERY.items():
        if gender_filter != "unknown" and g["child_gender"] != gender_filter[0].upper():
            continue
        per = [float(np.mean(EMB[ix] @ q)) for _, ix in g["relatives"]]
        rows.append((f, float(np.mean(per)), len(per), sum(len(ix) for _, ix in g["relatives"]), g["thumb"]))
    rows.sort(key=lambda r: -r[1])
    top = rows[:int(top_k)]
    table = [[k + 1, f, round(s, 3), n, m] for k, (f, s, n, m, _) in enumerate(top)]
    thumbs = [(t, f"#{k + 1} {f} (father)") for k, (f, _, _, _, t) in enumerate(top[:5])]
    msg = (f"{len(rows)} families searched. Showing the top {len(top)} **candidates to check** "
           "(score = mean family resemblance; higher = more similar).")
    return msg, cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), table, thumbs


# ---------- layout ----------
CSS = """
.gradio-container {max-width: 1180px !important; min-width: 0 !important; width: 100%; margin: 0 auto;}
.sl-card, .sl-row, .sl-face img {max-width: 100%;}
.sl-table-wrap {overflow-x: auto;}
.sl-hero h1 {font-size: 1.7rem; margin: 0 0 .25rem;}
.sl-hero p {color: var(--body-text-color-subdued); margin: 0;}
.sl-card {border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 14px 16px; margin-bottom: 12px;
          background: var(--background-fill-primary);}
.sl-card-h {font-weight: 600; margin-bottom: 10px; display: flex; gap: 8px; align-items: center; flex-wrap: wrap;}
.sl-row {display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-start;}
.sl-person {display: flex; gap: 4px; padding: 6px; border-radius: 10px; background: var(--background-fill-secondary);}
.sl-face {margin: 0; text-align: center;}
.sl-face img {border-radius: 10px; object-fit: cover; display: block;}
.sl-face figcaption {font-size: .75rem; color: var(--body-text-color-subdued); margin-top: 3px; min-height: 1em;}
.sl-face.probe img {outline: 3px solid var(--color-accent); outline-offset: 2px;}
.sl-face.old img {filter: sepia(.35);}
.sl-sub {font-size: .85rem; margin-top: 8px;}
.muted {color: var(--body-text-color-subdued);}
.sl-chip {font-size: .75rem; font-weight: 500; padding: 2px 8px; border-radius: 999px; background: var(--background-fill-secondary);}
.sl-chip.true {background: #0f766e; color: #fff;}
.sl-step {display: grid; grid-template-columns: 170px 1fr 96px; gap: 10px; align-items: center; margin: 6px 0;}
.sl-step-l {font-size: .9rem;}
.sl-bar {height: 10px; border-radius: 999px; background: var(--background-fill-secondary); overflow: hidden; display: block;}
.sl-bar i {display: block; height: 100%; background: linear-gradient(90deg, #14b8a6, #0f766e); border-radius: 999px;}
.sl-bar.sm {width: 72px; height: 6px; margin-top: 4px;}
.sl-badge {font-weight: 600; text-align: right; font-variant-numeric: tabular-nums;}
.sl-badge small {font-weight: 400; color: var(--body-text-color-subdued);}
.sl-badge.good {color: #0f766e;} .sl-badge.ok {color: #b45309;} .sl-badge.bad {color: #b91c1c;}
.sl-verdict {margin-top: 10px; padding: 8px 12px; border-radius: 10px; background: var(--background-fill-secondary);}
.sl-cand {position: relative; padding: 8px; border-radius: 12px; border: 1px solid var(--border-color-primary); text-align: center;}
.sl-cand.true {border: 2px solid #0f766e;}
.sl-cand-r {font-weight: 700; font-size: .8rem; margin-bottom: 4px;}
.sl-why {margin: 0; padding-left: 18px;} .sl-why li {margin: 3px 0;}
.sl-empty {padding: 28px; text-align: center; border: 1px dashed var(--border-color-primary); border-radius: 14px;
           color: var(--body-text-color-subdued);}
.sl-table {width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums;}
.sl-table th, .sl-table td {padding: 6px 8px; border-bottom: 1px solid var(--border-color-primary); text-align: right;}
.sl-table th:first-child, .sl-table td:first-child {text-align: left;}
@media (max-width: 640px) {.sl-step {grid-template-columns: 1fr 80px;} .sl-step .sl-bar {display: none;}
  .sl-table {font-size: .8rem;}}
"""

ABOUT = f"""
### How it works
1. Detect and align every face, embed it with a frozen ArcFace model (buffalo_l).
2. Compare the found person with each family's **current** relatives — parents and siblings — because their
   resemblance does not age away, unlike an old photo of the child.
3. Family score = mean over relatives of the mean similarity over their photos; optional gender filter.
4. If the family kept an old photo of the child, fuse it with a logistic regression learned on training families.

### Headline numbers (85 FIW validation families, our protocol)
| Evidence | top-1 | top-10 | mAP |
|---|---|---|---|
""" + "\n".join(f"| {LADDER[r]} | {v['top1']:.0%} | {v['top10']:.0%} | {v['mAP']:.3f} |"
                for r, v in enumerate([P4[k] for k in RUNGS] + [P5])) + """

Kinship verification on the official FIW test: 75.8% (frozen) → 76.4% (trained head); published state of the art ≈ 78–80%.

### Caveats
- FIW faces are mostly Western adults; performance on Egyptian families must be measured, not assumed.
- The "childhood photo" here is the youngest-looking other photo of the person (estimated age), so rung 6 is an upper bound.
- Never shown as a match: results are **candidates to check**. DNA confirms.
"""

with gr.Blocks(title="Silat — family search demo") as demo:
    gr.HTML('<div class="sl-hero"><h1>Silat — multi-evidence family search</h1>'
            '<p>Finding the families of missing children by facial resemblance to their relatives.</p></div>')
    gr.Markdown(DISCLAIMER)
    with gr.Tabs():
        with gr.Tab("Case simulator"):
            case = gr.State()
            with gr.Row():
                new_btn = gr.Button("New random case", variant="secondary")
                go_btn = gr.Button("Search all families", variant="primary")
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    fam_html = gr.HTML()
                with gr.Column(scale=2):
                    found_html = gr.HTML()
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    ladder_html = gr.HTML('<div class="sl-empty">Start with <b>New random case</b>.</div>')
                with gr.Column(scale=2):
                    result_html = gr.HTML()
            new_btn.click(new_case, None, [case, fam_html, found_html, ladder_html, result_html])
            go_btn.click(search_case, case, [ladder_html, result_html])
        with gr.Tab("Batch test"):
            gr.Markdown("Run many random cases at once and measure accuracy live — a real mini evaluation. "
                        "Choose **all 220** to reproduce the reported numbers exactly.")
            with gr.Row():
                n = gr.Radio(["20", "50", "100", "all 220"], value="50", label="Number of random cases")
                run = gr.Button("Run batch test", variant="primary")
            batch_html = gr.HTML('<div class="sl-empty">No batch run yet.</div>')
            run.click(batch, n, batch_html)
        with gr.Tab("Search"):
            with gr.Row():
                with gr.Column():
                    samples = gr.Gallery(label="Try a sample (FIW val children; new random set on every refresh)",
                                         columns=N_SAMPLES, height=150, allow_preview=False)
                    picks = gr.State()
                    sample_note = gr.Markdown()
                    img = gr.Image(label="Found person photo", type="numpy")
                    gen = gr.Radio(["unknown", "male", "female"], value="unknown", label="Gender of the missing child (metadata filter)")
                    k = gr.Slider(5, 30, value=10, step=1, label="Shortlist length")
                    go = gr.Button("Rank candidate families", variant="primary")
                with gr.Column():
                    msg = gr.Markdown()
                    crop = gr.Image(label="Aligned face used", height=140)
                    table = gr.Dataframe(headers=["rank", "family", "score", "relatives", "photos"], label="Candidates to check")
                    thumbs = gr.Gallery(label="Top-5 candidate families (one parent photo each)", columns=5, height=180)
            go.click(rank, [img, gen, k], [msg, crop, table, thumbs])
            samples.select(use_sample, picks, [img, gen, sample_note])
        with gr.Tab("About"):
            gr.Markdown(ABOUT)
    demo.load(new_samples, None, [samples, picks])
    demo.load(new_case, None, [case, fam_html, found_html, ladder_html, result_html])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"), css=CSS)
