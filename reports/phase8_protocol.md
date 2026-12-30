# Phase 8 protocol: image + body site, per patient

Written and committed **before** the test was run. Code:
`scripts/12_run_site_fusion.py`. Grouping: `configs/body_site_map.yaml`
(approved by the user on 2026-12-30).

## The failure this repairs

`results/tables/rq2.csv`: the image model falls to 0.440 (India to Bangladesh)
and 0.436 (Bangladesh to India) balanced accuracy at the other site, against
0.562 and 0.630 for a model trained there. The confound probe shows that the
pictures themselves differ between the sites. Body site is not a pixel.

## What was already seen

A pilot on seeds 0 to 4 looked at test predictions, and the choice of steps
came from it. This test uses **new random splits (seeds 5 to 24) of the same
patients**. It checks that the result does not depend on five lucky splits. It
is not a confirmation on new patients, and the report must say so.

The pilot also had two faults that are corrected here:

- its full pipeline used 5 local images per class while its baseline used none;
- it averaged over `group_id`, which can join patients who share a duplicate
  photo. Here the average is over `patient_id`. Splits still use `group_id`.

## Fixed method

Four shared classes, frozen DINOv2 features, the RQ2 classifier and split code.

1. **Image**: `log p(class | photo)` after temperature T.
2. **Site**: `log p(region | class)`, counted on training originals, plus one
   to every cell. A photo with several regions uses their mean.
3. **Combine**: image + w x site, renormalised. w is one number in [0, 3] that
   minimises the log loss on **validation** originals of the training side.
4. **Patient**: mean probability over the patient's test photos.

T is fitted on the same validation originals, or on the 5 local images per
class where the table says so. Nothing is fitted on test photos.

## Settings, 20 seeds, both directions

| Setting | Image model | T fitted on |
| --- | --- | --- |
| `zero` | source only | source validation |
| `local5`, image-only arms | source + 5 local images per class | source validation |
| `local5`, combined arms | source only | the same 5 local images per class |
| `target` | target pool only (within-site) | target validation |

Six arms in each setting: {image, site, image + site} x {per photo, per patient}.
Every arm is scored on the same photos with balanced accuracy.

## Decisions

**Primary, one per direction, in `local5`:** image + site per patient, minus
image per photo. Both use the same 20 local labels.

A gain is claimed only if the interval of the difference excludes zero. The
interval is a paired bootstrap over target patient groups (2,000 resamples,
the same resample for both arms and all seeds), at 97.5% because there are two
primary tests.

**Controls (95% intervals), in every setting:**

- image + site minus image, both per patient: does the site add anything?
- image + site minus site, both per patient: does the image add anything? If
  not, the report says that metadata alone does the work.
- image per patient minus image per photo: the effect of averaging alone.

Wilcoxon p-values over the 20 seeds are reported but decide nothing: the splits
reuse the same patients, so they are not independent and p is too small.

**Secondary:** calibration error, and accuracy when the least confident 20% of
photos are referred.

A null or negative result is reported as such. No arm, seed or class is dropped
after the run.
