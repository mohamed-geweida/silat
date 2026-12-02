"""Score every case in test_cases/ with the demo's own pipeline and write results/test_cases_check.json.

For each case: the uploaded family (found_person.jpg vs the files in family/) is ranked against the FIW validation families
exactly as the demo does with the dataset switch on (a dataset family that is a near-exact copy of the uploaded one is left
out; gender filter only when both genders are known, taken from metadata.txt). This is a smoke test on validation families,
not a held-out evaluation.

Usage:  python scripts/check_test_cases.py
"""
import glob
import json

import numpy as np

import demo_real as d
from make_splits import ROOT

CASES = ROOT / "test_cases"
KEYS = ("father", "mother", "sibling")


def main():
    out = {"threshold_duplicate_cosine": 0.99, "cases": []}
    for case in sorted(CASES.glob("case_*")):
        meta = dict(l.strip().split(": ") for l in (case / "metadata.txt").read_text().splitlines() if ": " in l)
        q = d.face_embeddings([str(case / "found_person.jpg")])[0][0]
        own = {g: d.face_embeddings(sorted(glob.glob(str(case / "family" / f"{k}_*.jpg"))))[0] for g, k in zip(d.GROUPS, KEYS)}
        s_own = d.family_score(q, own)[0]
        mine = np.concatenate(list(own.values()))
        rows = []
        for fam, dd in d.DECOYS.items():
            idx = [i for ix in dd["groups"].values() for i in ix]
            if float((d.E[idx] @ mine.T).max()) > 0.99:
                continue  # the dataset copy of the uploaded family
            rows.append((d.family_score(q, {g: d.E[ix] for g, ix in dd["groups"].items()})[0],
                         {"M": "male", "F": "female"}.get(dd["gender"], "unknown")))
        fg, qg = meta["family"], meta["found_person"]
        known = "unknown" not in (fg, qg)
        kept = [s for s, g in rows if not known or g == qg]
        out["cases"].append({"case": case.name, "score": round(s_own, 4), "gender_found": qg, "gender_family": fg,
                             "families_no_filter": len(rows) + 1, "rank_no_filter": 1 + sum(s > s_own for s, _ in rows),
                             "families_gender_filter": len(kept) + 1, "rank_gender_filter": 1 + sum(s > s_own for s in kept)})
        print(out["cases"][-1], flush=True)
    c = out["cases"]
    out["summary"] = {"cases": len(c), "first_no_filter": sum(x["rank_no_filter"] == 1 for x in c),
                      "top10_no_filter": sum(x["rank_no_filter"] <= 10 for x in c),
                      "first_gender_filter": sum(x["rank_gender_filter"] == 1 for x in c),
                      "top10_gender_filter": sum(x["rank_gender_filter"] <= 10 for x in c)}
    (ROOT / "results" / "test_cases_check.json").write_text(json.dumps(out, indent=1))
    print(out["summary"])


if __name__ == "__main__":
    main()
