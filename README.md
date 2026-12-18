<p align="center"><img src="docs/images/banner.png" alt="Silat (صِلة)" width="100%"></p>

<p align="center"><b>Multi-evidence kinship search for missing children</b><br>
Rank searching families by how likely they are to be related to a found person, from the faces of parents, siblings and family photos.</p>

<p align="center">
  <a href="docs/paper/main.pdf"><b>Report (PDF)</b></a> &nbsp;·&nbsp;
  <a href="docs/Silat_Presentation.pptx"><b>Presentation</b></a> &nbsp;·&nbsp;
  <a href="#try-it-the-demo"><b>Demo</b></a> &nbsp;·&nbsp;
  <a href="docs/PLAN.md"><b>Project plan</b></a> &nbsp;·&nbsp;
  <a href="docs/ETHICS.md"><b>Ethics</b></a>
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&labelColor=0B3C49&logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ResNet--50-EE4C2C?style=for-the-badge&labelColor=0B3C49&logo=pytorch&logoColor=white">
  <img alt="InsightFace" src="https://img.shields.io/badge/Encoder-ArcFace-1F6F78?style=for-the-badge&labelColor=0B3C49&logo=onnx&logoColor=white">
  <img alt="Gradio demo" src="https://img.shields.io/badge/Demo-Gradio-F97316?style=for-the-badge&labelColor=0B3C49&logo=gradio&logoColor=white">
  <img alt="Dataset FIW" src="https://img.shields.io/badge/Data-FIW-3446B8?style=for-the-badge&labelColor=0B3C49">
  <img alt="Status" src="https://img.shields.io/badge/Status-research%20prototype-F2A541?style=for-the-badge&labelColor=0B3C49">
</p>

> **Silat** is Arabic for "bond" or "family tie". The system produces a **shortlist of families for human volunteers
> to check**. It never declares a match. DNA and the authorities confirm identity.

An academic computer vision project. All numbers below are on public research data (FIW); accuracy on Egyptian
families has not been measured yet.

## Contents

1. [Highlights](#highlights)
2. [Why this matters](#why-this-matters)
3. [How it works](#how-it-works)
4. [Evaluation rules](#evaluation-rules)
5. [Per-relation verification](#per-relation-verification-official-fiw-test)
6. [Try it: the demo](#try-it-the-demo)
7. [Quick start](#quick-start)
8. [Project status](#project-status) and [repository layout](#repository-layout)
9. [Ethics, limitations, team and citation](#ethics-and-privacy)

---

## Highlights

| | Result | Where |
|---|---|---|
| Kinship verification (official FIW test, 99,962 pairs) | **82.3 %** accuracy, AUC 0.905 | fine-tuned encoder, [Phase 8](docs/phases/phase-8-improvements.md) |
| Same, before fine-tuning | 75.8 % (frozen ArcFace) | [Phase 2](docs/phases/phase-2-baseline.md) |
| Family search, 85 families, all evidence | **top-10 = 97.7 %**, top-1 = 79.5 %, mAP 0.861 | [Phase 8](docs/phases/phase-8-improvements.md) |
| Random chance for the same search | top-10 = 23 % | [results/summary.md](results/summary.md) |

The gain from fine-tuning replicated across two seeds and two learning rates (82.1–82.3 %, AUC 0.905), and a
leakage check found no effect on the test score. Details and caveats are in [results/summary.md](results/summary.md).

## Why this matters

Egypt's largest missing-children effort is a volunteer initiative with millions of followers. Volunteers compare
faces by eye, and a child's old photo is often useless because the child was very young or many years have passed.
Face recognition degrades sharply on children across years, but **parents' faces barely change**. Silat uses the
resemblance between the found person and the family's *current* relatives, plus every other photo a family has,
to narrow the search.

## How it works

```mermaid
flowchart LR
    P["Found person<br/>1 photo"] --> D1["Detect + align<br/>112x112"]
    D1 --> E1["Face encoder<br/>fine-tuned ArcFace"]
    subgraph FAM["Each searching family"]
        direction TB
        F["Father photos"]
        M["Mother photos"]
        S["Sibling photos"]
    end
    FAM --> D2["Detect + align"] --> E2["Face encoder<br/>(same weights)"]
    E1 --> SIM["Cosine similarity<br/>per photo"]
    E2 --> SIM
    SIM --> AGG["Mean per relative,<br/>then mean over relatives"]
    AGG --> FLT["Optional gender filter"]
    FLT --> R["Ranked shortlist<br/>candidates to check"]
    R --> H["Volunteers review"] --> DNA["DNA confirms"]
```

**Family score.** Each photo of a relative is compared with the found person. A relative's score is the average over
their photos, and the family's score is the average over its relatives (father, mother, siblings). Families are ranked
by that score. An optional metadata filter drops families whose missing child has a different gender.

**Evidence ladder.** Each extra piece of evidence moves the true family up the list:

![Top-10 accuracy by evidence](results/figures/phase4_ladder.png)

*Frozen encoder, Phase 4 protocol: 85 validation families, 220 probes, strict photo rule. The fine-tuned encoder
raises rung 5 to top-10 = 97.7 %.*

## Evaluation rules

Every result follows the same rules, so numbers can be compared with published work and cannot leak.

```mermaid
flowchart TB
    FIW["FIW (Kaggle copy): 786 labelled families"] --> SPLIT{"Split by family ID<br/>never by image or pair"}
    SPLIT --> TR["Train families<br/>fit encoder, scorer weights"]
    SPLIT --> VA["Validation families<br/>all choices and thresholds"]
    SPLIT --> TE["Official test set<br/>scored once"]
    EG["Egyptian volunteer families"] --> ET["Test only<br/>never train or tune"]
```

- No family overlap between train, validation and test; no pair made from the same source photo.
- Balanced positive and negative pairs; per-relation accuracy reported.
- Nothing tuned on test. A step is kept only if its paired family-bootstrap 95 % CI excludes zero.
- A result far above ~80 % on FIW triggers a leakage check before it is reported.

## Per-relation verification (official FIW test)

| Relation | Frozen (Phase 2) | Fine-tuned (Phase 8) |
|---|---|---|
| father–daughter | 69.5 % | 80.2 % |
| father–son | 72.9 % | 81.6 % |
| mother–daughter | 75.9 % | 83.0 % |
| mother–son | 74.5 % | 83.4 % |
| brother–brother | 87.3 % | 87.3 % |
| sister–sister | 82.1 % | 85.9 % |
| brother–sister | 74.6 % | 79.4 % |
| grandparent pairs (4 types) | 58.7–66.9 % | 65.0–74.5 % |
| **All** | **75.8 %** (AUC 0.839) | **82.3 %** (AUC 0.905) |

## Try it: the demo

Two Gradio apps, both local only. Nothing is uploaded or stored.

| App | What it does |
|---|---|
| `python scripts/demo_real.py` | **Real scenario.** Upload a found person and families (father, mother and sibling photos), add random families, get a ranked shortlist with the actual faces and a similarity bar per photo. Optional gender filter, optional search over the 85 FIW validation families, light and dark theme. |
| `python scripts/demo_app.py` | **Evaluation replay.** Runs random cases from the evaluated protocol and reproduces the reported numbers. |

![Demo shortlist](docs/images/demo_shortlist.jpg)

### Test cases

[`test_cases/`](test_cases) holds six ready-made cases. Each has a found person and that person's real family; add the
other families with the **Add random family** button. The demo and the folders never say which family is right.

For a larger search, turn on **Also search the FIW validation families**. The found person is then ranked against the 85
validation families as well as the ones you upload (they were never seen in training). Dataset families are tagged
"dataset", the gender filter applies to them too, and a dataset family you also uploaded is left out so it is not
listed twice. The result shows the chance level, for example about 12 % for top-10 among 85 families.
See [test_cases/README.md](test_cases/README.md). Rebuild them with `python scripts/make_test_cases.py` (needs the FIW data).

## Quick start

```powershell
git clone https://github.com/mohamed-geweida/silat.git
cd silat
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

- **Data and Kaggle:** set up credentials with [docs/KAGGLE_SETUP.md](docs/KAGGLE_SETUP.md), then `python scripts/check_kaggle.py`.
  Data stays in `data/` (git-ignored). See [docs/DATA.md](docs/DATA.md).
- **Demo:** needs the cached embeddings in `data/embeddings/` and, for the fine-tuned encoder, `data/models/ft_r50_last_stage.pt`
  (both git-ignored; produced by the Phase 2 and Phase 8 scripts). Without the weights the demo falls back to the frozen encoder.
- **Heavy training** runs on Kaggle GPU notebooks: `scripts/kaggle_embed.py`, `scripts/kaggle_finetune.py`.

## Project status

| # | Phase | Status |
|---|---|---|
| 0 | Setup | Done |
| 1 | Data audit | Done except KinFaceW-I |
| 2 | Frozen-encoder baseline | Done |
| 3 | Kinship head | Trained |
| 4 | Tri-subject and family search | Done (own protocol) |
| 5 | Multi-evidence fusion | Done (FIW proxy) |
| 6 | Egyptian test set | Collection kit and eval script ready; collection pending |
| 7 | Report and demo | Drafts and demo done |
| 8 | Accuracy improvements | Flip TTA, learned family score, fine-tuned encoder done |

Full plan: [docs/PLAN.md](docs/PLAN.md). Full report (PDF): [docs/paper/main.pdf](docs/paper/main.pdf).

## Repository layout

```
silat/
├── docs/            plan, phase notes, data, ethics, report (paper/), presentation
├── configs/         experiment and split configs
├── scripts/         embedding, evaluation, fine-tuning, demos, test-case builder
├── results/         metrics (JSON), figures, summary.md
├── test_cases/      six ready-made demo cases
├── notebooks/       exploration and Kaggle notebooks
├── src/silat/       project package
└── data/            local data and embeddings (git-ignored)
```

## Ethics and privacy

Non-negotiable rules, in full in [docs/ETHICS.md](docs/ETHICS.md):

- Output is always worded as **candidates to check**, never "match found".
- Only public research datasets and consented volunteers. No scraping of real missing-children pages or social media.
- Egyptian volunteer photos stay in a git-ignored folder and are deleted after grading.
- Credentials and embeddings of real people are never committed.

## Limitations

- FIW is mostly Western adult faces; performance on Egyptian families is unmeasured.
- Search has no held-out set: the gallery is the validation families used to make choices. Phases 4-5 were not re-run on the fine-tuned encoder.
- The "childhood photo" evidence uses the youngest-looking other photo of a person (a proxy), so it is an upper bound.
- Fine-tuning gains plateau near 82 %; the limit looks like data (about 3,000 training identities), not the optimiser.

## Team

Course project, **Computer Vision**, Faculty of Computers & Artificial Intelligence, **Damietta University**.

| Role | Name |
|---|---|
| Authors | Mohamed Geweida, Fares Taha, Fares Elghopashy |
| Supervisor | Prof. Dr. Ahmed Elharby |

## Citation

If you use this work, please cite the report ([docs/paper/main.pdf](docs/paper/main.pdf)):

```bibtex
@techreport{silat2026,
  title       = {Silat: Multi-Evidence Kinship Search for Missing Children},
  author      = {Geweida, Mohamed and Taha, Fares and Elghopashy, Fares},
  institution = {Faculty of Computers \& Artificial Intelligence, Damietta University},
  year        = {2026},
  note        = {Supervisor: Prof. Dr. Ahmed Elharby}
}
```

## Credits

- **Families in the Wild (FIW)**, research dataset for kinship recognition.
- **InsightFace** `buffalo_l` (ArcFace) for detection, alignment and the pretrained encoder.
