"""Write the LaTeX tables of the report (docs/paper/tables/*.tex) straight from results/*.json and configs/*.json.

No number is typed by hand: every cell is read from a results file, so the report cannot drift from the experiments.

Usage:  python scripts/make_paper_tables.py
"""
import json

from eval_baseline import RELATIONS
from make_splits import ROOT

R, CFG, OUT = ROOT / "results", ROOT / "configs", ROOT / "docs" / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
load = lambda n: json.loads((R / n).read_text())
REL = {"fd": "father--daughter", "fs": "father--son", "md": "mother--daughter", "ms": "mother--son", "bb": "brother--brother",
       "ss": "sister--sister", "sibs": "brother--sister", "gfgd": "grandfather--granddaughter", "gfgs": "grandfather--grandson",
       "gmgd": "grandmother--granddaughter", "gmgs": "grandmother--grandson"}


def n(x, d=3, sign=False):
    s = f"{abs(x):.{d}f}"
    if x < 0:
        return "$-$" + s
    return ("+" if sign else "") + s


pct = lambda x, d=1: f"{100 * x:.{d}f}\\,\\%"
ci = lambda c, d=3: f"[{n(c[0], d, True)}, {n(c[1], d, True)}]"
cnt = lambda x: f"{x:,}".replace(",", "\\,")


def write(name, header, rows, align, note=None):
    body = "\n".join(" & ".join(map(str, r)) + r" \\" if r != "rule" else r"\midrule" for r in rows)
    (OUT / f"{name}.tex").write_text(
        f"\\begin{{tabular}}{{{align}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8")
    print("wrote", name)


def data_tables():
    d = load("data_stats.json")
    rows = [[s.capitalize(), cnt(d[s]["families"]), cnt(d[s]["members"]), cnt(d[s]["members_with_images"]), cnt(d[s]["images"]), cnt(d[s]["photos"])]
            for s in ("train", "val")]
    rows.append(["Test (official)", "anonymised", "---", "---", cnt(d["test"]["faces"]), "---"])
    write("splits", "Split & Families & Members & With images & Face images & Source photos", rows, "lrrrrr")
    rows = [[REL[r], cnt(d["train"]["positive_pairs_per_relation"][r]["listed"]), cnt(d["val"]["positive_pairs_per_relation"][r]["listed"]),
             cnt(d["test"]["pairs_per_relation"][r]["pairs"]), cnt(d["test"]["pairs_per_relation"][r]["positive"])] for r in RELATIONS]
    rows += ["rule", ["All", cnt(sum(d["train"]["positive_pairs_per_relation"][r]["listed"] for r in RELATIONS)),
                      cnt(sum(d["val"]["positive_pairs_per_relation"][r]["listed"] for r in RELATIONS)),
                      cnt(sum(d["test"]["pairs_per_relation"][r]["pairs"] for r in RELATIONS)),
                      cnt(sum(d["test"]["pairs_per_relation"][r]["positive"] for r in RELATIONS))]]
    write("relations", "Relation & Train positives & Val positives & Test pairs & of which kin", rows, "lrrrr")
    a = load("alignment_check.json")["sets"]
    rows = [[k.capitalize(), cnt(v["sampled"]), cnt(v["aligned"]), pct(v["rate"]), v["multiple_faces"], n(v["median_score"], 2)] for k, v in a.items()]
    write("alignment", "Set & Sampled & Aligned & Success & Several faces & Median detector score", rows, "lrrrrr")


def phase2():
    d = load("phase2_baseline.json")
    rows = [[REL[r], cnt(d["val"][r]["pairs"]), pct(d["val"][r]["acc"]), n(d["val"][r]["auc"]), cnt(d["test"][r]["pairs"]),
             pct(d["test"][r]["acc"]), n(d["test"][r]["auc"])] for r in RELATIONS]
    t = d["test"]["all"]
    rows += ["rule", ["All (test)", "", "", "", cnt(t["pairs"]), "\\textbf{" + pct(t["acc"]) + "}", "\\textbf{" + n(t["auc"]) + "}"]]
    write("phase2", "Relation & Val pairs & Val acc. & Val AUC & Test pairs & Test acc. & Test AUC", rows, "lrrrrrr")


def phase3():
    c = load("phase3_comparison.json")
    names = {"mlp": "MLP, from scratch", "mlp_rel": "MLP + relation input", "metric": "Metric projection, from scratch",
             "res_mlp_rel": "Residual MLP + relation", "res_mlp_rel_nosum": "Residual MLP + relation, no sum feature",
             "metric_id": "Identity-initialised projection"}
    b = c["baseline_cosine"]
    rows = [["Cosine (frozen, no head)", n(b["val_auc"]), "---", pct(b["test_acc"]), n(b["test_auc"])]]
    for k, v in c["runs"].items():
        label = names[k] + (" (chosen on val)" if k == c["chosen_on_val"] else "")
        rows.append([label, n(v["val_auc"]), ci(v["gain_95ci"]), pct(v["test_acc"]), n(v["test_auc"])])
    write("phase3", "Scorer & Val AUC & Val AUC gain, 95\\,\\% CI & Test acc. & Test AUC", rows, "lrrrr")


def phase4():
    d = load("phase4_search.json")
    rows = []
    for k, v in d["search"]["cosine"].items():
        rows.append([k, n(v["top1"]), n(v["top5"]), n(v["top10"]), n(v["mAP"]), n(v["search_auc"]), n(v["chance"]["top10"]), n(v["chance"]["mAP"]),
                     int(v["gallery_mean"])])
    write("phase4_ladder", "Evidence & Top-1 & Top-5 & Top-10 & mAP & AUC & Chance top-10 & Chance mAP & Gallery",
          rows, "lrrrrrrrr")
    bs = d["bootstrap_95ci"]
    pairs = [("2 both parents", "1 one parent"), ("3 + siblings", "2 both parents"), ("4 + all photos", "3 + siblings"),
             ("5 + gender filter", "4 + all photos")]
    rows = [[f"{a} vs {b}", ci(bs[f"mAP cosine | {a} - cosine | {b}"]), ci(bs[f"top10 cosine | {a} - cosine | {b}"])] for a, b in pairs]
    write("phase4_ci", "Step & mAP gain, 95\\,\\% CI & Top-10 gain, 95\\,\\% CI", rows, "lrr")
    ns = load("phase4_search_nonstrict.json")["search"]["cosine"]
    rows = [[k, n(d["search"]["cosine"][k]["top1"]), n(ns[k]["top1"]), n(d["search"]["cosine"][k]["top10"]), n(ns[k]["top10"]),
             n(d["search"]["cosine"][k]["mAP"]), n(ns[k]["mAP"])] for k in ns]
    head = (r"Evidence & \multicolumn{2}{c}{Top-1} & \multicolumn{2}{c}{Top-10} & \multicolumn{2}{c}{mAP} \\" "\n"
            " & strict & weaker & strict & weaker & strict & weaker")
    write("phase4_nonstrict", head, rows, "lrrrrrr")
    t = d["tri_subject"]
    rows = [["Cosine", cnt(t["cosine"]["triplets"]), n(t["cosine"]["auc_father_mother"]), n(t["cosine"]["auc_father_only"]),
             n(t["cosine"]["auc_mother_only"]), pct(t["cosine"]["acc"])],
            ["Identity-initialised projection", cnt(t["metric_id"]["triplets"]), n(t["metric_id"]["auc_father_mother"]),
             n(t["metric_id"]["auc_father_only"]), n(t["metric_id"]["auc_mother_only"]), "---"]]
    write("tri_subject", "Scorer & Triplets & AUC father+mother & AUC father only & AUC mother only & Accuracy", rows, "lrrrrr")
    f = d["face_level_retrieval"]
    rows = [["Cosine", cnt(f["cosine"]["probes"]), cnt(f["cosine"]["gallery_faces"]), n(f["cosine"]["mAP"])],
            ["Identity-initialised projection", cnt(f["metric_id"]["probes"]), cnt(f["metric_id"]["gallery_faces"]), n(f["metric_id"]["mAP"])]]
    write("face_level", "Scorer & Probes & Gallery faces & mAP", rows, "lrrr")


def phase5():
    d = load("phase5_fusion.json")
    cur = d["age_gap_curves"]
    rows = [[b, cnt(cur["kinship_child_parent"][b]["pairs"]), n(cur["kinship_child_parent"][b]["auc"]),
             cnt(cur["face_matching_same_person"][b]["pairs"]), n(cur["face_matching_same_person"][b]["auc"])] for b in cur["kinship_child_parent"]]
    write("age_gap", "Estimated age gap (years) & Kinship pairs & Kinship AUC & Same-person pairs & Same-person AUC", rows, "lrrrr")
    q = d["rq4_age_matched"]
    write("rq4", "Quantity & Value",
          [["Child--parent pairs (positives + negatives), families", f"{cnt(q['pairs'])}, {q['families']}"],
           ["AUC, parent photo of most similar estimated age", n(q["auc_age_matched"])],
           ["AUC, parent photo with the largest age gap", n(q["auc_age_mismatched"])],
           ["Gain, 95\\,\\% CI", ci(q["auc_gain_95ci"])],
           ["Median estimated age gap, matched / mismatched (years)", f"{q['median_est_age_gap_matched']:.1f} / {q['median_est_age_gap_mismatched']:.1f}"]], "lr")
    r5 = d["rq5_fusion"]
    rows = []
    for block, label in (("all_probes", "All probes"), ("probes_with_photo", "True family has an old photo"),
                         ("probes_without_photo", "True family has no old photo")):
        first = True
        for k, v in r5[block].items():
            rows.append([f"\\multirow{{4}}{{*}}{{{label}}}" if first else "", k, cnt(v["probes"]), n(v["top1"]), n(v["top10"]), n(v["mAP"])])
            first = False
        rows.append("rule")
    write("fusion", "Probes & Ranker & Count & Top-1 & Top-10 & mAP", rows[:-1], "llrrrr")
    g = r5["mAP_gain_over_kinship_95ci"]
    write("fusion_ci", "Ranker & mAP gain over kinship only, 95\\,\\% CI", [[k, ci(v)] for k, v in g.items()], "lr")
    cv = d["coverage"]["curve"]
    rows = [[f"{int(100 * c)}\\,\\%", n(cv["kinship only"]["top1"][i]), n(cv["kinship only"]["top10"][i]),
             n(cv["logistic regression"]["top1"][i]), n(cv["logistic regression"]["top10"][i])]
            for i, c in enumerate(cv["kinship only"]["coverage"])]
    write("coverage", "Coverage & Kinship top-1 & Kinship top-10 & Fusion top-1 & Fusion top-10", rows, "lrrrr")


def phase8():
    a, b = load("phase8_stageA.json"), load("phase8_stageB.json")
    dec = a["decisions"]
    rows = [["Flip test-time augmentation", f"AUC {n(dec['flip']['val_auc_base'], 4)} $\\to$ {n(dec['flip']['val_auc_flip'], 4)}",
             ci(dec["flip"]["gain_95ci"], 4), "kept"],
            ["Cohort s-norm ($k=" + str(dec["snorm_verification"]["k_chosen_on_val"]) + "$)",
             f"AUC {n(dec['snorm_verification']['val_auc_cosine'], 4)} $\\to$ {n(dec['snorm_verification']['val_auc_by_k'][str(dec['snorm_verification']['k_chosen_on_val'])], 4)}",
             ci(dec["snorm_verification"]["gain_95ci"], 4), "dropped"],
            ["Learned family score", "rung-5 mAP " + n(a["search_val_families"]["final_scorer_ladder"]["5 + gender filter"]["mAP"]) +
             " $\\to$ " + n(dec["learned_family_score"]["rung5"]["mAP"]),
             ci(dec["learned_family_score"]["rung5_mAP_gain_95ci_vs_buffalo_l_flip/cos"]), "kept"],
            ["Fine-tuned last stage", f"AUC {n(b['verification_val']['auc_stageA_flip'], 4)} $\\to$ {n(b['verification_val']['auc_finetuned'], 4)}",
             ci(b["verification_val"]["gain_95ci"], 4), "kept"]]
    write("p8steps", "Step & Validation result & Gain, 95\\,\\% CI & Decision", rows, "llrl")
    fa, ft = a["final_verification_test"], b["test_verification"]
    rows = [[REL[r], pct(fa["baseline_per_relation_acc"][r]), pct(fa["per_relation"][r]["acc"]), pct(ft["per_relation"][r]["acc"]),
             n(fa["per_relation"][r]["auc"]), n(ft["per_relation"][r]["auc"])] for r in RELATIONS]
    rows += ["rule", ["All", "\\textbf{" + pct(fa["baseline_test_acc"]) + "}", "\\textbf{" + pct(fa["test_acc"]) + "}",
                      "\\textbf{" + pct(ft["acc"]) + "}", n(fa["test_auc"]), "\\textbf{" + n(ft["auc"]) + "}"]]
    write("p8verif", "Relation & Frozen acc. & + flip acc. & Fine-tuned acc. & + flip AUC & Fine-tuned AUC", rows, "lrrrrr")
    s = b["search_val_families"]
    old, new = s["buffalo_l_flip/cosine"], s["buffalo_l_ft/cosine"]
    rows = [[k, n(old[k]["top1"]), n(old[k]["top10"]), n(old[k]["mAP"]), n(new[k]["top1"]), n(new[k]["top10"]), n(new[k]["mAP"])] for k in old]
    write("p8ladder", "Evidence & \\multicolumn{3}{c}{Frozen + flip, cosine} & \\multicolumn{3}{c}{Fine-tuned, cosine} \\\\\n"
          " & Top-1 & Top-10 & mAP & Top-1 & Top-10 & mAP", rows, "lrrrrrr")
    k5 = "5 + gender filter"
    rows = [["Frozen, cosine (Phase 4)", a["search_val_families"]["baseline_phase4_cosine"][k5]],
            ["Frozen + flip, cosine", s["buffalo_l_flip/cosine"][k5]],
            ["Frozen + flip, learned family score", s["buffalo_l_flip/learned_family_score"][k5]],
            ["Fine-tuned, cosine", s["buffalo_l_ft/cosine"][k5]],
            ["Fine-tuned, learned family score", s["buffalo_l_ft/learned_family_score"][k5]]]
    write("p8search5", "Scorer & Top-1 & Top-5 & Top-10 & mAP & AUC",
          [[l, n(v["top1"]), n(v["top5"]), n(v["top10"]), n(v["mAP"]), n(v["search_auc"])] for l, v in rows], "lrrrrr")
    g = b["search_rung5_gain_95ci"]
    rows = [["Fine-tuned cosine vs frozen + flip cosine", ci(g["mAP buffalo_l_ft/cosine - buffalo_l_flip/cosine"]), ci(g["top10 buffalo_l_ft/cosine - buffalo_l_flip/cosine"])],
            ["Fine-tuned learned score vs frozen + flip learned score", ci(g["mAP buffalo_l_ft/learned - buffalo_l_flip/learned"]), ci(g["top10 buffalo_l_ft/learned - buffalo_l_flip/learned"])]]
    write("p8search5_ci", "Comparison (rung 5) & mAP gain, 95\\,\\% CI & Top-10 gain, 95\\,\\% CI", rows, "lrr")
    runs = [("seed 42, lr $10^{-5}$ (first run)", "phase8_stageB.json", "buffalo_l_ft"), ("seed 7, lr $10^{-5}$", "phase8_stageB_ft_s7.json", "buffalo_l_ft_s7"),
            ("seed 42, lr $3\\cdot10^{-6}$", "phase8_stageB_ft_lr3e6.json", "buffalo_l_ft_lr3e6")]
    rows = []
    for lab, f, key in runs:
        d = load(f)
        best = max(d["log"]["history"], key=lambda e: e["val_auc"])
        c5 = d["search_val_families"][f"{key}/cosine"][k5]
        rows.append([lab, f"{n(best['val_auc'])} ({best['epoch']})", pct(d["test_verification"]["acc"], 2), n(d["test_verification"]["auc"]),
                     n(c5["top1"]), n(c5["top10"]), n(c5["mAP"])])
    write("p8robust", "Run & Best val AUC (epoch) & Test acc. & Test AUC & Top-1 & Top-10 & mAP", rows, "lrrrrrr")
    lf, lo = load("test_leakage_check.json"), load("phase8_stageB_leakage_ft.json")
    rows = [["Reference: nearest train face of a val face, 99.9th percentile", n(lf["val_to_train_nearest (disjoint reference)"]["p99.9"], 2), n(lo["val_to_train_nearest (disjoint reference)"]["p99.9"], 2)],
            ["Test faces flagged (closer to a pool face than the reference)", f"{lf['test_faces_flagged']} ({pct(lf['flagged_share'])})", f"{lo['test_faces_flagged']} ({pct(lo['flagged_share'])})"],
            ["Families the flagged faces are nearest to", lf["flagged_nearest_pool_families"], lo["flagged_nearest_pool_families"]],
            ["Expected by chance", n(lf["expected_by_chance"], 1), n(lo["expected_by_chance"], 1)]]
    write("leakage", "Quantity & Frozen encoder & Fine-tuned encoder", rows, "lrr")
    c = b["log"]["config"]
    rows = [["Trainable weights", "last ResNet stage and embedding layer (from node " + str(c["trainable_from_node"]) + ")"],
            ["Loss", f"symmetric InfoNCE, temperature {c['temperature']}"],
            ["Optimiser", f"AdamW, lr {c['lr']:g}, weight decay {c['weight_decay']}"],
            ["Batch / pairs per kin pair per epoch", f"{c['batch']} / {c['per_pair']}"],
            ["Epochs (max) / early-stopping patience", f"{c['epochs']} / {c['patience']}"],
            ["Augmentation", f"flip, brightness $\\pm${c['aug']['jitter_brightness']}, contrast $\\pm${c['aug']['jitter_contrast']}, "
                             f"shift {c['aug']['shift']}, scale {c['aug']['scale']}"],
            ["Embedding", "flip test-time augmentation"], ["Seed", c["seed"]]]
    write("p8hyper", "Setting & Value", rows, "ll")
    rows = []
    for nm, lab in (("phase3_mlp", "MLP"), ("phase3_mlp_rel", "MLP + relation"), ("phase3_metric", "Metric"), ("phase3_res_mlp_rel", "Residual MLP"),
                    ("phase3_res_mlp_rel_nosum", "Residual MLP, no sum"), ("phase3_metric_id", "Identity-initialised metric")):
        f = CFG / f"{nm}.json"
        if not f.exists():
            continue
        cfg = json.loads(f.read_text())
        rows.append([lab, cfg.get("hidden", "---"), cfg.get("dropout", "---"), f"{cfg['lr']:g}", f"{cfg['weight_decay']:g}", cfg["batch"],
                     cfg["epochs"], cfg["patience"], cfg["per_pair"], cfg["seed"]])
    write("p3hyper", "Head & Hidden & Dropout & lr & Weight decay & Batch & Epochs & Patience & Pairs/pair & Seed", rows, "lrrrrrrrrr")


def test_cases():
    d = load("test_cases_check.json")
    rows = [[c["case"].replace("_", "\_"), n(c["score"]), f"{c['gender_found']} / {c['gender_family']}",
             f"{c['rank_no_filter']} of {c['families_no_filter']}", f"{c['rank_gender_filter']} of {c['families_gender_filter']}"] for c in d["cases"]]
    write("testcases", "Case & Family score & Gender (found / family) & Rank, no filter & Rank, gender filter", rows, "lrcrr")


if __name__ == "__main__":
    data_tables(); phase2(); phase3(); phase4(); phase5(); phase8(); test_cases()
