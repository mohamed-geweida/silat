# Research background

Key facts and numbers behind Silat, with sources. Use these in the report's introduction and related work.

## The problem in Egypt

- The *Missing Children* (Atfal Mafkoda) Facebook initiative, founded by Rami el-Gebali, has 2M+ followers
  and the largest photo database of missing children in Egypt. Its founder started it because no official
  body coordinated the search.
  - Arab News (2018): https://arabnews.com/node/1382181
  - DEV / Apify article on the initiative: https://dev.to/apify/how-web-scraping-and-ai-are-helping-to-find-missing-children-4j0p
- A man was reunited with his mother 44 years after she thought he had died as an infant; the search began
  from old photos of his mother.
  - CBS News: https://www.cbsnews.com/news/long-lost-son-mother-reunited-egypt-missing-children-facebook-page
- Kidnapped children in Egypt are often used for labour or begging.
  - The New Arab: https://www.newarab.com/indepth/2016/11/2/Where-are-our-children-Egyptian-parents-Facebook-plea

## Why plain face matching struggles for children

- Child face verification accuracy drops to 87.24% after a 6-year gap and 71.32% after 8 years; the largest
  drop is for children aged 3–5.
  - https://par.nsf.gov/servlets/purl/10577455
- Longitudinal degradation is described as a fundamental limitation of child face recognition.
  - Hossain & Schuckers (2026): https://arxiv.org/pdf/2601.01689
- Children Longitudinal Face (CLF) study (Deb et al.): https://arxiv.org/abs/1711.03990
- Age-progressing deep features for missing children (Deb, Aggarwal, Jain): https://arxiv.org/pdf/1911.07538
- Young Face Aging (YFA) dataset: https://arxiv.org/pdf/2204.01760 and https://arxiv.org/pdf/2408.07225

## Kinship recognition: state of the art

- Families in the Wild (FIW): largest kinship dataset — 1,000 family trees, 418,060 pairs, 11 relation types.
  - Paper: https://arxiv.org/abs/1604.02182
- RFIW challenge (verification, tri-subject, search & retrieval):
  - 4th edition (2020): https://arxiv.org/pdf/2002.06303 — verification and tri-subject "approach 80%", search further behind
  - 5th edition (2021): https://arxiv.org/abs/2111.00598
- Survey of visual kinship (FIW SOTA ≈ verification 78%, tri-subject 79%, search mAP 18%):
  - https://ar5iv.arxiv.org/html/2006.16033
- Kinship search motivated explicitly by missing children found after many years:
  - https://arxiv.org/pdf/2005.11811
- Program-synthesis / ensemble entry to RFIW 2021 (builds on ArcFace, which won RFIW 2020):
  - https://arxiv.org/abs/2110.07020

## Dataset bias warning

- "From Same Photo: Cheating on Visual Kinship Challenges" — pairs cropped from the same photo inflate results:
  https://arxiv.org/pdf/1809.06200
- KinFaceW-II positive pairs come from the same photo: https://arxiv.org/pdf/2103.15108
- Small datasets report 94–95% (CornellKin, UB KinFace); not comparable with FIW.

## Expected performance (summary)

| Task | Published SOTA on FIW | Our realistic target |
|---|---|---|
| Verification (1 parent) | ≈ 78–80% | 70–78% |
| Tri-subject (2 parents) | ≈ 79% | 72–80% |
| Search (mAP) | ≈ 18% | modest; report top-k + chance |
| Top-10 with filtering + all evidence | not standard | headline experiment (90%+ possible, to be measured) |
