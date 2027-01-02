# Leakage, cross-site transfer and calibration in South Asian skin-disease classification

Final report on RQ1, RQ2, RQ3 and the two model proposals (Phase 8 and Phase 9).
Updated on 2027-01-02 with Phase 9. The RQ1 to RQ3 model
results come from one run (Kaggle, 2 x T4, code commit `82389fd`, 265 runs). The
Phase 8 results come from a later run (commit `c8d51d1`, 40 splits). The Phase 9
results come from a laptop run (commit `4540442`, no GPU). The confound probe comes from an earlier run (`a28a636`). Each result below is in a file in `results/tables/`, and the file
is named beside it.

## Summary

1. **Leakage can create most of a reported score.** On SkinDisNet, balanced
   accuracy falls from 0.832 to 0.415 (frozen DINOv2) and from 0.990 to 0.390
   (MobileNetV3) when no patient is in both training and test. On DermaCon-IN
   the gap is small: 0.008 (tied) and 0.059.
2. **Accuracy falls across sites, in both directions.** India to Bangladesh
   gives 0.440 against 0.562 for a model trained at the target site. Bangladesh
   to India gives 0.436 against 0.630. Twenty local images per class recover 48%
   and 24% of these gaps.
3. **Confidence is less reliable across sites, and five local images per class
   correct most of it.** Calibration error falls from 0.201 to 0.073 and from
   0.172 to 0.054. Referral of unsure cases helps only a little across sites.
4. **Body site did not repair the drop.** A pipeline that combines the image with
   body site and averages per patient did not pass its primary test in either
   direction. One part of it did help in every setting: averaging the predictions
   over the photos of a patient (+0.015 to +0.050).
5. **A dermatology encoder and more weight on local photos did improve it.** All
   six primary tests of Phase 9 passed. With ten local images per class, accuracy
   per patient rises from 0.471 to 0.581 (India to Bangladesh) and from 0.483 to
   0.669 (Bangladesh to India). The patients are the same as in earlier phases, so
   this still needs a test on new patients.

The drop is a **cross-site** effect. We cannot say that population causes it (see
Confounds).

## Data

Counts are measured from the downloaded files
([dataset_audit.md](dataset_audit.md), [gate_report.md](gate_report.md)).

| Dataset | Country | Images | Original images | Patients | Use |
| --- | --- | --- | --- | --- | --- |
| DermaCon-IN | India | 5,450 | 5,450 | 3,002 | RQ1, RQ2, RQ3 |
| SkinDisNet | Bangladesh | 13,680 | 1,710 | 416 | RQ1, RQ2, RQ3 |
| SkinDiseaseBD | Bangladesh | 3,421 | 197 | not given | leaky split only |

- **SkinDiseaseBD cannot support a patient-separated test.** It has no patient
  IDs, and its 197 original images have no diagnosis label. All of its labelled
  images are augmented copies.
- **Label map.** The project owner approved it. It is in
  `configs/label_map.yaml`. RQ2 uses the four classes with at least 30 patients
  in both DermaCon-IN and SkinDisNet: contact dermatitis, eczema, scabies and
  tinea corporis. Vitiligo passes the gate by count, but its Bangladesh images
  are all augmented copies from SkinDiseaseBD, so RQ2 does not use it.

## Methods

- **Split unit.** A group is a patient, merged with near-duplicate images
  (perceptual hash distance of 4 or less). A test checks that no group is in more
  than one of train, validation and test.
- **Splits for RQ1.** *Grouped*: 5 folds x 5 seeds, separated by group, with
  augmented copies in training only. *Leaky*: split by image, copies included.
  *Leaky, originals only*: split by image, copies removed. The third split
  separates patient leakage from copy leakage.
- **Models.** Logistic regression on frozen DINOv2 ViT-B/14 features (all RQs, 5
  seeds), and fine-tuned MobileNetV3-Large (RQ1 and same-site RQ3, 2 seeds).
- **RQ2.** Train on the source, test on target patients. Then add k = 5, 10 or 20
  original target images per class, from as many patients as possible. The
  *ceiling* is a model trained on target data only.
- **RQ3.** Expected calibration error (ECE, 15 bins), temperature scaling, and
  accuracy when the least confident cases are referred. Temperature is fitted on
  validation data or on the k target images, never on test data.
- **Phase 8.** Body-site labels are grouped into 11 regions
  (`configs/body_site_map.yaml`, approved by the project owner). The model counts
  how often each disease occurs in each region, in training data only. One weight,
  fitted on validation data of the training side, sets how much body site counts
  against the image. Predictions are then averaged over the photos of a patient.
- **Phase 9.** Three frozen encoders and two ways to weight the local images, in
  nested patient-grouped cross-validation. See the Phase 9 section.
- **Main metric.** Balanced accuracy. Values are mean ± standard deviation over
  runs. RQ1 uses a paired Wilcoxon test over folds. The 95% bootstrap interval of
  each run, over patients, is in `results/runs.jsonl`.

## RQ1: How much does leakage inflate the score?

`results/tables/rq1.csv`

| Dataset | Model | Grouped | Leaky | Gap | p | Fold pairs |
| --- | --- | --- | --- | --- | --- | --- |
| SkinDisNet (6 classes) | DINOv2 | 0.415 ± 0.059 | 0.832 ± 0.009 | **+0.417** | < 0.001 | 25 |
| SkinDisNet (6 classes) | MobileNetV3 | 0.390 ± 0.039 | 0.990 ± 0.003 | **+0.600** | 0.002 | 10 |
| DermaCon-IN (8 classes) | DINOv2 | 0.520 ± 0.038 | 0.527 ± 0.041 | +0.008 | 0.63 (tied) | 25 |
| DermaCon-IN (8 classes) | MobileNetV3 | 0.360 ± 0.024 | 0.419 ± 0.026 | +0.059 | 0.006 | 10 |
| SkinDiseaseBD | DINOv2 | not valid | 0.949 ± 0.015 | none | none | 0 |

![RQ1](../results/figures/rq1_leaky_vs_grouped.png)

- **Two leaks add up on SkinDisNet (DINOv2).** Shared patients account for
  +0.277 and augmented copies for +0.140.
- **The size of the gap depends on the dataset and the model.** DermaCon-IN has
  no augmented copies and fewer images per patient. The fine-tuned network has
  the larger gap on both datasets.
- **Leakage also hides bad calibration.** MobileNetV3 on SkinDisNet has an ECE of
  0.004 on the leaky split and 0.401 on the grouped split
  (`results/tables/rq3.csv`).

## RQ2: How far does accuracy fall across sites?

`results/tables/rq2.csv`. Four classes, so chance is 0.25. DINOv2, 5 seeds.

| Direction | k = 0 | k = 5 | k = 10 | k = 20 | Ceiling |
| --- | --- | --- | --- | --- | --- |
| India to Bangladesh | 0.440 ± 0.033 | 0.453 ± 0.031 | 0.474 ± 0.044 | 0.499 ± 0.032 | 0.562 ± 0.030 |
| Bangladesh to India | 0.436 ± 0.026 | 0.448 ± 0.021 | 0.457 ± 0.025 | 0.482 ± 0.019 | 0.630 ± 0.019 |

![RQ2](../results/figures/rq2_recovery.png)

- **The drop is 0.122 (India to Bangladesh) and 0.194 (Bangladesh to India).** It
  is present in all 5 seeds in both directions.
- **Twenty images per class recover 48% and 24% of the drop,** and help in all 5
  seeds in both directions. Five images per class add only 0.013.
- **No p-value is given.** With 5 seeds, a paired Wilcoxon test cannot go below
  0.0625.

**Correction.** Earlier reports gave a recovery of 27% for India to Bangladesh.
That value is not valid. The k images were almost all augmented copies of one or
two patients. This report replaces it.

## RQ3: Can the confidence be trusted?

`results/tables/rq3.csv`. DINOv2, 4 shared classes, 5 seeds.

| Test site | Trained at | ECE, raw | ECE, T from validation | ECE, T from 5 target images per class |
| --- | --- | --- | --- | --- |
| Bangladesh | Bangladesh | 0.165 | 0.069 | not applicable |
| Bangladesh | India | 0.201 | **0.238** | **0.073** |
| India | India | 0.086 | 0.054 | not applicable |
| India | Bangladesh | 0.172 | 0.138 | **0.054** |

- **Calibration on source data does not transfer.** It made India to Bangladesh
  worse. Five target images per class were enough to correct most of the error.
- **More images were not better here.** With 10 and 20 images per class, ECE was
  0.084 and 0.075 (Bangladesh), and 0.082 and 0.085 (India).

| Test site | Trained at | Accuracy, all cases | Accuracy, 80% kept | AURC (lower is better) |
| --- | --- | --- | --- | --- |
| Bangladesh | Bangladesh | 0.531 | 0.571 | 0.311 |
| Bangladesh | India | 0.403 | 0.419 | 0.506 |
| India | India | 0.667 | 0.722 | 0.177 |
| India | Bangladesh | 0.465 | 0.500 | 0.432 |

- **Referral is weak where it is most needed.** When 20% of cases are referred,
  accuracy rises by 0.016 and 0.035 across sites, against 0.041 and 0.056 at the
  same site.
- **Temperature scaling does not fix accuracy.** It corrects the stated
  confidence, not the predicted class.

![Reliability](../results/figures/reliability.png)
![Risk and coverage](../results/figures/risk_coverage.png)

## Phase 8: Does body site repair the drop?

`results/tables/site_fusion.csv` (scores) and
`results/tables/site_fusion_tests.csv` (differences). The method and the decision
rule were committed before the run ([phase8_protocol.md](phase8_protocol.md),
commit `c8d51d1`).

**No. The proposed pipeline did not pass its primary test in either direction.**
Averaging over the photos of a patient did help.

### The previous and the proposed pipeline

```mermaid
flowchart TB
  subgraph A[Previous]
    direction TB
    A1[One photo] --> A2[DINOv2 classifier] --> A3[Correct confidence<br/>source-site data] --> A4{Confident?<br/>per photo}
    A4 -->|yes| A5[Diagnosis]
    A4 -->|no| A6[Refer]
  end
  subgraph B[Proposed]
    direction TB
    B1[All photos of one patient] --> B2[DINOv2 classifier] --> B3[Correct confidence<br/>5 local images per class] --> B4[Combine with body site<br/>disease-by-site counts] --> B5[Average per patient] --> B6{Confident?<br/>per patient}
    B6 -->|yes| B7[Diagnosis]
    B6 -->|no| B8[Refer]
  end
```

| | Previous | Proposed | What the test showed |
| --- | --- | --- | --- |
| Input | one photo | all photos of a patient, and body site | see the next rows |
| Local images (5 per class) | added to training | used only to correct confidence | the previous use is a strong baseline |
| Body site | not used | combined with the image | little or no gain after averaging |
| Decision | per photo | per patient | averaging helps in every setting |

The proposed pipeline uses clinical metadata as well as the image. Do not compare
it with image-only results from other papers.

### Primary test

Balanced accuracy, 20 new splits (seeds 5 to 24). Both pipelines use the same
five local images per class. The interval is a paired bootstrap over patients.

| Direction | Previous | Proposed | Difference (97.5% interval) | Passed |
| --- | --- | --- | --- | --- |
| India to Bangladesh | 0.500 | 0.499 | -0.001 (-0.036 to +0.034) | no |
| Bangladesh to India | 0.427 | 0.449 | +0.021 (-0.0004 to +0.042) | no |

### Which part does the work?

All arms, with five local images per class:

| Direction | | Image | Body site | Image + site |
| --- | --- | --- | --- | --- |
| India to Bangladesh | per photo | 0.500 | 0.507 | 0.476 |
| | per patient | **0.531** | 0.518 | 0.499 |
| Bangladesh to India | per photo | 0.427 | 0.414 | 0.432 |
| | per patient | 0.442 | 0.444 | **0.449** |

![Phase 8](../results/figures/site_fusion.png)

Differences between arms, with 95% intervals. "No local images" is the source
model alone. "Trained at target" is a within-site model.

| Direction | Setting | Averaging alone (image) | Adding site to image | Adding image to site |
| --- | --- | --- | --- | --- |
| India to Bangladesh | no local images | **+0.025** (0.006 to 0.044) | +0.001 (-0.020 to 0.021) | -0.033 (-0.098 to 0.028) |
| | 5 per class | **+0.031** (0.015 to 0.047) | -0.032 (-0.066 to 0.002) | -0.019 (-0.078 to 0.034) |
| | trained at target | **+0.050** (0.036 to 0.062) | -0.006 (-0.016 to 0.004) | **+0.110** (0.042 to 0.178) |
| Bangladesh to India | no local images | **+0.016** (0.004 to 0.028) | **+0.013** (0.002 to 0.024) | -0.001 (-0.035 to 0.033) |
| | 5 per class | **+0.015** (0.002 to 0.026) | +0.007 (-0.012 to 0.026) | +0.005 (-0.021 to 0.032) |
| | trained at target | **+0.027** (0.016 to 0.039) | -0.000 (-0.010 to 0.009) | **+0.091** (0.064 to 0.119) |

Bold: the interval excludes zero. The last two columns compare per-patient scores.
These intervals are not corrected for the number of comparisons.

- **Averaging over a patient's photos helps in all six settings.**
- **Body site adds a gain in one of six settings** (+0.013).
- **Across sites, the image does not clearly add to body site.** Metadata alone
  reaches the score of the full pipeline. At the same site the image adds 0.09 to
  0.11.
- **A likely reason for the null result:** the proposed pipeline uses the local
  images only to correct confidence, while the baseline learns from them. This
  explanation was not tested.
- **Calibration and referral (secondary, no interval).** With five local images
  per class, ECE is 0.145 for the previous pipeline in both directions, and 0.102
  and 0.105 for the proposed one. Accuracy with 80% of photos kept is 0.505
  against 0.495 (India to Bangladesh) and 0.483 against 0.537 (Bangladesh to
  India).

### What we suggest instead (exploratory)

Add five local images per class to the training data, then average over the photos
of the patient. This needs no body site. It scores 0.531 and 0.442. The source
model with no local images and no averaging scores 0.460 and 0.414. This choice
was made **after** the results were seen, so it needs a test on new patients.
Phase 9 uses this method, with ten images per class, as its baseline.

## Phase 9: Do a dermatology encoder and local weighting repair the drop?

`results/tables/encoder_test.csv` (scores) and
`results/tables/encoder_test_tests.csv` (differences). The rules were committed
before the test was run ([phase9_protocol.md](phase9_protocol.md), commit
`84abd7d`). One amendment (`bfea2c1`) changed which DermFM-Zero feature is used. It
was made before any dermatology encoder was scored.

**Yes, on these patients. All six primary tests passed, and every gain is at least
0.03.**

### The baseline and the new pipeline

```mermaid
flowchart TB
  subgraph A[Baseline]
    direction TB
    A1[All photos of one patient] --> A2[DINOv2<br/>general encoder] --> A3[Classifier: source photos and 10 local photos per class<br/>in one pool] --> A4[Average per patient] --> A5[Diagnosis, or refer]
  end
  subgraph B[New]
    direction TB
    B1[All photos of one patient] --> B2[DermFM-Zero<br/>dermatology encoder] --> B3[Classifier: the same photos<br/>local photos hold half of the weight] --> B4[Average per patient] --> B5[Diagnosis, or refer]
  end
```

- **Encoders, all frozen.** DINOv2 is a general image model. DermLIP and
  DermFM-Zero were trained on skin images. Only a logistic regression is trained.
- **Local weighting.** A few local photos are outnumbered by many source photos.
  *Equal* puts them in one pool. *Half* gives the local photos half of the total
  training weight.
- **Nested cross-validation.** Outer: 5 patient-grouped folds on the target site,
  repeated 10 times. Inner: 5 patient-grouped folds on the source site choose the
  regularisation. Test patients are never used to choose anything.
- **Scoring.** One score per patient and diagnosis, averaged over all of the
  patient's original photos (383 in Bangladesh, 703 in India). Do not compare these
  scores directly with the RQ2 and Phase 8 tables, which use other splits and, in
  RQ2, score single photos.

### Primary tests

Balanced accuracy per patient, 10 local images per class. The interval is a paired
bootstrap over patient groups, at 99.17% (95% corrected for six tests).

| Test | India to Bangladesh | Bangladesh to India | Passed |
| --- | --- | --- | --- |
| DINOv2: half minus equal weight | +0.033 (0.014 to 0.053) | +0.072 (0.046 to 0.098) | both |
| DermLIP minus DINOv2, half weight | +0.060 (0.015 to 0.104) | +0.086 (0.055 to 0.117) | both |
| DermFM-Zero minus DINOv2, half weight | +0.078 (0.030 to 0.126) | +0.114 (0.083 to 0.147) | both |

### All scores

| Direction | Encoder | No local images | 10, equal | 10, half | All local, no source |
| --- | --- | --- | --- | --- | --- |
| India to Bangladesh | DINOv2 | 0.411 | 0.471 (baseline) | 0.504 | 0.598 |
| | DermLIP | 0.526 | 0.555 | 0.563 | 0.619 |
| | DermFM-Zero | 0.540 | 0.581 | **0.581** | 0.620 |
| Bangladesh to India | DINOv2 | 0.374 | 0.483 (baseline) | 0.555 | 0.676 |
| | DermLIP | 0.473 | 0.534 | 0.641 | 0.701 |
| | DermFM-Zero | 0.569 | 0.601 | **0.669** | 0.730 |

![Phase 9](../results/figures/encoder_test.png)

### What the secondary results show

These use 95% intervals, are not corrected for the number of comparisons, and carry
no claim of a pass.

- **The whole change, DermFM-Zero with half weight against the baseline:** +0.111
  (0.069 to 0.153) in Bangladesh and +0.186 (0.154 to 0.218) in India.
- **The encoder does most of the work.** DermFM-Zero with no local images scores
  0.540 and 0.569, above the baseline with ten images per class.
- **With DermFM-Zero, half weight helps in India only:** +0.068 (0.043 to 0.093),
  against +0.001 (-0.016 to 0.018) in Bangladesh.
- **The gain is also there with 5 and 20 local images per class.** Against the
  baseline with the same number of images, it is +0.124 and +0.200 with 5, and
  +0.103 and +0.147 with 20.
- **Patients that the pilot did not score** (107 and 229) show a similar gain:
  +0.133 (0.059 to 0.209) and +0.182 (0.131 to 0.235).
- **Contact dermatitis is still weak.** The new pipeline finds 0.304 of the cases in
  Bangladesh and 0.454 in India. Scabies recall is 0.732 and 0.866.
- **Calibration is about the same.** After temperature scaling, ECE is 0.054 and
  0.053, against 0.046 and 0.058 for the baseline. These values and the referral
  values below use 2 of the 10 repeats and have no interval.
- **Referral.** With the surest 80% of patients kept, accuracy is 0.601 and 0.752.
  With all patients it is 0.554 and 0.694. The baseline has 0.498 and 0.544 with 80%
  kept.
- **More local photos would still help.** A model trained on all local training
  photos and no source photos scores 0.620 and 0.730.

### Accuracy by skin tone (India only)

`results/tables/skin_tone.csv`. Bangladesh to India, 10 local images per class. Only
DermaCon-IN has skin-tone labels. This is a secondary analysis with 95% intervals.
The groups and the main comparison (Fitzpatrick 5-6 minus 3-4) were fixed before any
score by skin tone was seen. A patient gets the most common label of their photos.

| Fitzpatrick type | n | Baseline | New pipeline | New minus baseline |
| --- | --- | --- | --- | --- |
| 3 | 108 | 0.489 | 0.593 | +0.104 (0.008 to 0.202) |
| 4 | 333 | 0.516 | 0.676 | +0.160 (0.117 to 0.204) |
| 5 | 230 | 0.424 | 0.650 | +0.225 (0.168 to 0.283) |
| 6 | 32 | 0.365 (unreliable) | 0.739 (unreliable) | not given |
| **3-4 (lighter)** | 441 | 0.513 | 0.658 | +0.146 (0.105 to 0.186) |
| **5-6 (darker)** | 262 | 0.423 | 0.660 | +0.237 (0.182 to 0.293) |
| **Gap, darker minus lighter** | | **-0.090** (-0.154 to -0.024) | +0.002 (-0.048 to 0.052) | |

Balanced accuracy per patient. n counts each patient and diagnosis. Type 6 has one
contact dermatitis patient and two tinea corporis patients, so its scores mean little.

- **The baseline is less accurate on darker skin. The new pipeline shows no clear
  overall gap.** The gap shrinks by 0.092 (0.022 to 0.160). This last interval was
  added after the scores were seen.
- **An even average hides differences between diseases.** With the new pipeline,
  recall on darker skin is lower for tinea corporis (-0.126, -0.243 to -0.012) and
  higher for eczema (+0.108, 0.008 to 0.209). These were also added afterwards and
  are not corrected for the number of comparisons.
- **This does not prove equal accuracy.** The interval still allows a gap of about
  0.05 in either direction.
- **Mixed labels do not explain it.** For 90 of the 703 rows, the patient's photos
  have different labels. Without them the gaps are -0.104 and +0.005.
- Scores by Monk tone are in the same file. Its darkest groups (8 and 9) are too
  small to judge.

### What we suggest now

Use DermFM-Zero features, train on the source photos and ten local photos per class
with half of the weight on the local photos, and average over the photos of a
patient. This replaces the Phase 8 suggestion. DermFM-Zero scored higher than
DermLIP, but that difference was not tested.

## Confounds

`results/tables/confound_probe.csv`. A linear classifier can tell DermaCon-IN and
SkinDisNet apart with a balanced accuracy of 0.982 on the shared classes (chance
0.5). The image harmonisation steps did not remove this (0.976 to 0.983). The two
datasets differ in camera, clinic, framing and labelling as well as in population.
RQ2 and RQ3 therefore measure **cross-site** shift.

## Limitations

- RQ2 and cross-site RQ3 use the DINOv2 model only. EfficientNet-B0 was planned
  and not run. MobileNetV3 has 2 seeds, not 5.
- RQ1 folds from different seeds share patients, so the p-values are optimistic.
- Samples are small. SkinDisNet has 68 tinea corporis patients.
- A non-dermatologist made the label map and the body-site grouping. Four
  body-site labels could go in either of two regions (ankles, wrists, perianal
  area, and "Head" in SkinDisNet).
- Phase 8 uses new splits of the **same patients** as the pilot that shaped it.
  It shows that the result does not depend on a few splits. It does not show what
  happens with new patients.
- For the four shared classes, SkinDisNet has no photos of the groin, genitals or
  buttocks, where many scabies cases in DermaCon-IN are. This limits what body
  site can teach a model trained in Bangladesh.
- Phase 8 uses the DINOv2 model only.
- **Phase 9 has no new patients.** They were all used in earlier phases, and half
  weight was chosen after a pilot on part of them. It is internal validation.
- **The dermatology encoders may have seen some of our images.** Their published
  training sources do not name our datasets, but they include web-search and video
  images, so overlap cannot be ruled out.
- The Phase 9 intervals cover which patients are tested. They do not fully cover
  which local photos are drawn. Picking the best of three encoders from the same
  table makes its score optimistic.
- None of these pipelines is ready for clinical use.
- Accuracy by skin tone covers India and Phase 9 only. SkinDisNet has no skin-tone
  labels, so nothing is known about skin tone in Bangladesh. The labels come from
  the dataset authors, and such labels are noisy. There are no patients with types 1
  or 2 and very few with type 6.
- Duplicate detection used perceptual hashes only, not image features.
- Fold membership can change between machines: the Kaggle folds differ from the
  folds that the same code made on a laptop, probably because library versions
  differ. The saved prediction files hold the patient groups that were used, so
  the tables still reproduce.
- Statements about other work come from abstracts and dataset pages.
- The datasets are for non-commercial research. The SkinDisNet licence must still
  be read from its download page and recorded in `data/README.md`.

## Reproduction

From a fresh clone, with no data, GPU or training:

```bash
pip install -e ".[dev]"
python scripts/07_run_rq3.py            # RQ3 from the saved predictions
python scripts/12_run_site_fusion.py    # Phase 8 from the saved predictions
python scripts/13_run_encoder_test.py   # Phase 9 from the saved predictions
python scripts/09_make_tables_figures.py
```

This was checked on 2027-01-02: a fresh clone rebuilt the tables and figures with
no differences. `rq2.csv`, `confound_probe.csv` and `skin_tone.csv` are read as
saved, not recomputed. `scripts/14_skin_tone.py` makes the last one. It needs the
dataset labels, which are not in this repository. To repeat the full run, use `notebooks/kaggle.ipynb` with the private
dataset attached. It took 4.4 hours. To compute the Phase 9 features again, accept
the terms of the two dermatology models on Hugging Face, download the weights, and
follow the notes at the top of `scripts/04_extract_embeddings.py`. The weights are
for non-commercial research and are not in this repository.

## Datasets

- DermaCon-IN: Madarkar et al., arXiv, 2025. DOI 10.7910/DVN/W7OUZM.
- SkinDisNet: Sultana et al., *Data in Brief*, 2025. DOI 10.17632/yj3md44hxg.2.
- SkinDiseaseBD: Hossain et al., arXiv 2603.25229. DOI 10.17632/9ggd3shdr7.3.

## Encoders

- DINOv2: `facebook/dinov2-base` on Hugging Face.
- DermLIP: `redlessone/DermLIP_ViT-B-16` on Hugging Face.
- DermFM-Zero: `redlessone/DermFM-Zero` on Hugging Face (open weights).
