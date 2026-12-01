"""Phase 7 demo: upload a "found person" photo, get a ranked shortlist of FIW val families to CHECK.

Gallery = the 85 FIW val families of Phase 4, each represented by the parents and siblings of its declared
missing child (all photos, cached embeddings). Score = Phase 4 family score (mean over relatives of mean cosine over
photos); optional gender filter. Output wording is always "candidates to check", never "match".
Runs locally only; nothing is uploaded or stored.

Usage:
    python scripts/demo_app.py            # opens http://127.0.0.1:7860
"""
import json
import random
from collections import defaultdict

import cv2
import gradio as gr
import numpy as np
from insightface.app import FaceAnalysis

from check_alignment import FIW, best_face
from make_splits import ROOT
from search_eval import Families, load_roles

DISCLAIMER = ("This is a research demo on a public dataset (FIW). The list shows **candidate families to check**, "
              "ranked by facial family resemblance. It is never proof of kinship: only DNA and the authorities can "
              "confirm a relationship.")


def build():
    d = np.load(ROOT / "data" / "embeddings" / "buffalo_l_pool.npz")
    split = json.loads((ROOT / "configs" / "fiw_splits.json").read_text())
    imgs = defaultdict(list)
    for i, (p, ok) in enumerate(zip(d["paths"], d["ok"])):
        if ok:
            _, fam, mid, name = p.split("/")
            imgs[f"{fam}/{mid}"].append((i, name.split("_")[0]))
    parents, sibs, gender = load_roles()
    F = Families(set(split["val"]), imgs, parents, sibs, gender, 42)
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
    return d["emb"], gallery, samples, app, rec


EMB, GALLERY, SAMPLES, APP, REC = build()
N_SAMPLES = 6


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
        return "Upload a photo first.", None, [], []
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
           f"(score = mean family resemblance; higher = more similar). {DISCLAIMER}")
    return msg, cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), table, thumbs


with gr.Blocks(title="Silat — family search demo") as demo:
    gr.Markdown("# Silat — multi-evidence family search (research demo)\n" + DISCLAIMER)
    with gr.Row():
        with gr.Column():
            samples = gr.Gallery(label="Try a sample (FIW val children; new random set on every refresh)",
                                 columns=N_SAMPLES, height=150, allow_preview=False)
            picks = gr.State()
            sample_note = gr.Markdown()
            img = gr.Image(label="Found person photo", type="numpy")
            gen = gr.Radio(["unknown", "male", "female"], value="unknown", label="Gender of the missing child (metadata filter)")
            k = gr.Slider(5, 30, value=10, step=1, label="Shortlist length")
            go = gr.Button("Rank candidate families")
        with gr.Column():
            msg = gr.Markdown()
            crop = gr.Image(label="Aligned face used", height=140)
            table = gr.Dataframe(headers=["rank", "family", "score", "relatives", "photos"], label="Candidates to check")
            thumbs = gr.Gallery(label="Top-5 candidate families (one parent photo each)", columns=5, height=180)
    go.click(rank, [img, gen, k], [msg, crop, table, thumbs])
    demo.load(new_samples, None, [samples, picks])
    samples.select(use_sample, picks, [img, gen, sample_note])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")
