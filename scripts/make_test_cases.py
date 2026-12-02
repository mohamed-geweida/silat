"""Build the test_cases/ folder: ready-to-drag-and-drop cases for the real-scenario demo (scripts/demo_real.py).

Each case holds one found person and that person's real family only (father / mother / sibling photos), taken from FIW
validation families the encoder never trained on. The tester adds the other families with the demo's
"Add random family" button, so nothing in the app or the folders says which family is the right one.
File names follow the demo's upload boxes: found_person.jpg, father_1.jpg, mother_1.jpg, sibling_1.jpg, ...

Usage:  python scripts/make_test_cases.py [--cases 6] [--seed 7]
Needs the FIW data and embeddings under data/ (git-ignored), so run it locally.
"""
import argparse
import random
import shutil
from pathlib import Path

import demo_real as d
from make_splits import ROOT

OUT = ROOT / "test_cases"
PER_GROUP = 2  # photos of each relative group (father / mother / siblings)
GENDER = {"M": "male", "F": "female"}

README = """# Test cases

Ready-made cases for the demo (`python scripts/demo_real.py`). Each `case_NN` folder holds one found person and that
person's real family. The other families come from the demo's **Add random family** button.

How to run a case:

1. Drag `found_person.jpg` into the *Found person* box.
2. In *Families to search*, drag `family/father_*.jpg` into *Father photos*, `family/mother_*.jpg` into *Mother photos*
   and `family/sibling_*.jpg` into *Sibling photos*.
3. Click **Add random family** a few times (up to 7) to add families that are not the right one.
4. Click **Search families** and see where the case's family lands.

`metadata.txt` lists the genders, if you want to try the gender filter (leave them as *unknown* to skip it).

The faces come from the FIW research dataset (validation families the encoder never trained on). Research use only.
Results are candidates to check, never a match.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    found = {}
    for fam, path, g in d.SAMPLES:
        found.setdefault(fam, []).append((Path(path), g))
    if OUT.exists():
        shutil.rmtree(OUT)
    for c, fam in enumerate(rng.sample(sorted(found), args.cases), 1):
        case = OUT / f"case_{c:02d}"
        (case / "family").mkdir(parents=True)
        photo, g = rng.choice(found[fam])
        shutil.copy(photo, case / "found_person.jpg")
        for group, name in zip(d.GROUPS, ("father", "mother", "sibling")):
            idx = d.DECOYS[fam]["groups"][group]
            for n, i in enumerate(rng.sample(idx, min(PER_GROUP, len(idx))), 1):
                shutil.copy(d.FIW / d.D["paths"][i], case / "family" / f"{name}_{n}.jpg")
        (case / "metadata.txt").write_text(
            f"found_person: {GENDER.get(g, 'unknown')}\nfamily: {GENDER.get(d.DECOYS[fam]['gender'], 'unknown')}\n", encoding="utf-8")
        print(f"case_{c:02d}: {len(list(case.rglob('*.jpg')))} photos", flush=True)
    (OUT / "README.md").write_text(README, encoding="utf-8")


if __name__ == "__main__":
    main()
