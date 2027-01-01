# Phase 9 protocol: local weighting and dermatology encoders

Written and committed **before** the test was run. Code:
`scripts/13_run_encoder_test.py`.

## The failure this repairs

`results/tables/rq2.csv`: accuracy falls across sites, and adding a few local
photos recovers little of it. `results/tables/site_fusion_tests.csv`: body site
did not repair it. Two possible causes are tested here:

1. A few local photos are outnumbered by many source photos in training.
2. DINOv2 was not trained for skin disease, so its features limit the score.

## What was already seen

An exploratory pilot on DINOv2 features (20 splits, seeds 0 to 19) compared
CORAL, mean shift, prototypes and local weighting. CORAL scored lower than the
baseline in every setting. Giving the local photos half of the training weight
scored higher. So local weighting was **chosen after seeing scores** on these
patients, and 0.5 is fixed from here on.

The pilot did not score 30% of the patient groups. Earlier phases did use them.
Results on that part are shown separately. **No patient here is new to the
project**, so this is internal validation, and the report must say so.

No score of a dermatology encoder on this data has been seen.

## Data

Four shared classes, original photos only (no augmented copies): DermaCon-IN and
SkinDisNet, in both directions. Split unit: `group_id`.

## Encoders (frozen, 224 px, each with its own preprocessing)

| Name | Model | Feature |
| --- | --- | --- |
| `dinov2` | `facebook/dinov2-base` | CLS token (existing cache) |
| `dermlip` | `redlessone/DermLIP_ViT-B-16` | image embedding |
| `dermfm` | `redlessone/DermFM-Zero` (open weights) | 1,024 numbers before the final head (see Amendment 1) |

The published training sources of the last two do not name our datasets. They
include web-search and video images, so overlap cannot be ruled out.

## Method

Logistic regression on L2-normalised features, every class weighted equally.

- `source`: source photos only.
- `equal`: source photos and k local photos per class, all in one pool.
- `half`: the same photos, but the local photos hold half of the total weight.
- `local_all`: all local training photos, no source photos. A reference line.

**Nested, patient-grouped cross-validation.** Outer: 5 folds on the target site,
so each patient is tested once per repeat. 10 repeats. The k photos per class
come from the other four folds, one per patient where possible. Inner: 5 grouped
folds on the **source** site choose C from {0.1, 1, 10, 100, 1000}, once per encoder
and source. No extra local label is used. Folds and local photos are the same
for every encoder.

**Patient score.** Mean probability over **all** photos of the patient. Each
(patient, diagnosis) pair counts once. 18 patients have two diagnoses: they get
one answer, scored against each.

## Primary tests

Balanced accuracy per patient, k = 10. Three comparisons x two directions = 6.

| Test | Comparison |
| --- | --- |
| P1 | `dinov2` half minus `dinov2` equal |
| P2 | `dermlip` half minus `dinov2` half |
| P3 | `dermfm` half minus `dinov2` half |

The interval is a paired bootstrap over target patient groups (10,000 resamples,
the same for both sides, hits averaged over the 10 repeats). Its level is
99.17%, which is 95% corrected for six tests.

- **Passed:** the whole interval is above zero.
- **Large enough to matter:** the difference is also at least 0.03.

The repeats are not independent evidence and are never counted as such.

## Secondary (95% intervals, no claim of a pass)

- k = 5 and k = 20; `half` minus `equal` for each encoder.
- New pipeline minus previous: each dermatology encoder with `half` minus
  `dinov2` with `equal`.
- The patients that the pilot did not score.
- Recall per class.
- Calibration error and accuracy with the surest 80% of patients kept, for the
  k = 10 arms in repeats 0 and 1. The temperature is fitted on out-of-fold
  predictions for the same k local photos.

## Limits fixed in advance

- The interval covers which patients are tested. It does not fully cover which
  local photos are drawn.
- If a best encoder is picked from this table, its score is optimistic.
- No arm, class, encoder or repeat is dropped after the run. If an encoder
  cannot be run, the report says so and the level stays at 99.17%.

## Amendment 1 (2027-01-01, before any dermatology encoder was scored)

- **`dermfm` feature.** The first version said "image embedding". The authors'
  code recommends the feature **before** the final head for linear classifiers,
  so that one is used. It was changed after reading their code, not a score.
- At this point the `dinov2` part had been run and seen (P1). P2 and P3 had not.
  Nothing else in the method or the decision rule changed.
