# Leakage, cross-site transfer and calibration in South Asian skin-disease classification

Final report on RQ1, RQ2 and RQ3. All model results come from one run (Kaggle,
2 x T4, code commit `82389fd`, 265 runs). The confound probe comes from an earlier
run (`a28a636`). Each result below is in a file in `results/tables/`, and the file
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
- A non-dermatologist made the label map.
- DermaCon-IN has skin-tone labels, but accuracy by skin tone is not reported
  yet. SkinDisNet has no skin-tone labels.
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
python scripts/09_make_tables_figures.py
```

This was checked on 2026-12-30: a fresh clone rebuilt the tables and figures with
no differences. `rq2.csv` and `confound_probe.csv` are read as saved, not
recomputed. To repeat the full run, use `notebooks/kaggle.ipynb` with the private
dataset attached. It took 4.4 hours.

## Datasets

- DermaCon-IN: Madarkar et al., arXiv, 2025. DOI 10.7910/DVN/W7OUZM.
- SkinDisNet: Sultana et al., *Data in Brief*, 2025. DOI 10.17632/yj3md44hxg.2.
- SkinDiseaseBD: Hossain et al., arXiv 2603.25229. DOI 10.17632/9ggd3shdr7.3.
