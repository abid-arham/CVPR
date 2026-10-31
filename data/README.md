# Datasets

**Nothing in this directory is committed** (`.gitignore` excludes `data/`).
Images are never redistributed. All three datasets are non-commercial-research
licences; see each entry below.

Status as of 2026-10-31: **no images downloaded yet; all three access routes
are resolved and none requires a login or a data-use agreement.** Every "verified" row
below is blank on purpose — it gets filled in by
`scripts/00_audit_datasets.py`, which writes `reports/dataset_audit.md`.

Expected layout after download:

```
data/raw/dermacon/       <- DermaCon-IN (India)
data/raw/skindisnet/     <- SkinDisNet (Bangladesh)
data/raw/skindiseasebd/  <- SkinDiseaseBD (Bangladesh)
```

Nested subdirectories are fine — discovery is recursive, and the audit prints
the directory histogram it found.

---

## 1. `skindiseasebd` — SkinDiseaseBD (Bangladesh, Faridpur)

- **Source:** https://data.mendeley.com/datasets/9ggd3shdr7 (v3, DOI `10.17632/9ggd3shdr7.3`)
- **Licence:** CC BY-NC 4.0 (per the Mendeley landing page — confirm in the download)
- **Access:** direct download, no login. Easiest of the three.
- **Claimed (papers/landing page, NOT yet verified):** 1,612 images at 512×512,
  5 classes (contact dermatitis, eczema, scabies, tinea/ringworm, vitiligo),
  no patient IDs, mostly augmented copies.
- **Known conflict to settle by measurement:** raw-image count is given as
  **197 on Mendeley** vs **250 in the paper**. We measure it ourselves —
  filename patterns in Phase 0, duplicate clustering in Phase 1.
- **Files in the record** (verified 2026-10-31 via the Mendeley public API):

  | file | size | what it is |
  | --- | --- | --- |
  | `Raw_Images.zip` | 965 MB | the original photographs — **this is what settles 197 vs 250** |
  | `Images_512x512_v2.zip` | 54 MB | the 1,612-image 512x512 set described in the paper (augmented) |
  | `Images_176x176_v1.zip` | 9 MB | 176x176 version |

  Use `Raw_Images.zip` as the source of truth for group counts; the 512x512 set
  is the augmented product and must never be split before deduplication.
- **Download date:** _not yet downloaded_
- **Verified counts:** see `reports/dataset_audit.md`

```bash
# After downloading from the Mendeley page (no login needed):
unzip ~/Downloads/Images_512x512_v2.zip -d data/raw/skindiseasebd/
unzip ~/Downloads/Raw_Images.zip        -d data/raw/skindiseasebd/
```

## 2. `skindisnet` — SkinDisNet (Bangladesh)

- **Source (resolved 2026-10-31):** https://data.mendeley.com/datasets/yj3md44hxg/2
  (v2, DOI `10.17632/yj3md44hxg.2`, published 2025-06-26). Paper: Sultana et al.,
  *Data in Brief* 2025, https://www.sciencedirect.com/science/article/pii/S2352340925009606
- **Licence:** not exposed by the API — read it off the Mendeley landing page and record it here.
- **Access:** direct download, no login.
- **Files in the record** (verified via the Mendeley public API):

  | file | size |
  | --- | --- |
  | `SkinDisNet.zip` | 1.40 GB |
  | `SkinDisNet_2.zip` | 1.38 GB |

- **Claimed (NOT yet verified):** 1,710 clinical smartphone images at 512x512 from
  **416 patients**, collected at Rangpur Medical College and Shahid Syed Nazrul Islam
  Medical College (Kishoreganj), Apr 2023 – Jun 2024; 6 classes (atopic dermatitis,
  contact dermatitis, eczema, scabies, seborrheic dermatitis, tinea corporis).
  The record is described as holding a **preprocessed folder (1,710 images)** and an
  **augmented folder (11,970 images)**.
- **Two things to check first:** (a) whether the shipped metadata really carries a
  usable per-image patient ID — 416 patients would give this dataset genuine
  patient-level grouping, unlike SkinDiseaseBD; (b) use the *preprocessed* folder
  only. The 11,970-image augmented folder must never reach a split.
- **Download date:** _not yet downloaded_
- **Verified counts:** see `reports/dataset_audit.md`

## 3. `dermacon` — DermaCon-IN (India, South India)

- **Source (resolved 2026-10-31):** the GitHub repo
  https://github.com/shan4035/DermaCon-IN-code holds **code and model checkpoints
  only**. The images live on **Harvard Dataverse**:
  https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/W7OUZM
  ("DermaCon-IN Dataset Release v1.0", DOI `10.7910/DVN/W7OUZM`).
- **Licence:** **CC BY-NC-SA 4.0** — note the *ShareAlike*, which the other two
  records do not carry. Ethics: IIT Hyderabad IEC protocol IITH/IEC/2025/01/05.
- **Access:** files are **not restricted** — direct download, no login or DUA
  (the record does also enable access requests).
- **Files in the record** (verified via the Dataverse API):

  | file | size | needed for |
  | --- | --- | --- |
  | `Skin_Metadata.tab` | 1.6 MB | **labels, patient IDs, Fitzpatrick/Monk — the whole gate decision** |
  | `Metadata_schema.md` | 5.9 kB | column semantics |
  | `train_split.tab` / `test_split.tab` | 1.9 MB / 0.45 MB | the authors' own split — see note below |
  | `DATASET_0.zip` | 1.26 GB | images |
  | `DATASET_1.zip` | 2.34 GB | images |
  | 4 x `*.pth` + training scripts | ~1.4 GB | the authors' models (we do not need these) |

- **The India side's labels and patient IDs are a 1.6 MB download.** Images
  (3.6 GB zipped) are not needed until Phase 2, so the gate can be decided first.
- **Worth checking for RQ1:** the authors publish `train_split.tab` /
  `test_split.tab`. If those split by image rather than by patient, the published
  baseline is itself leaky — which is a directly relevant, citable comparison
  point for RQ1 rather than a side note.
- **Claimed (NOT yet verified):** ~5,450 images, ~3,002 patients, 245 diagnoses,
  concept annotations, Fitzpatrick and Monk labels.
- **Why it matters:** this is the only India-side dataset, so RQ2 lives or dies
  with it. It is also the only dataset expected to carry real patient IDs.
- **Download date:** _not yet downloaded_
- **Verified counts:** see `reports/dataset_audit.md`

---

## Licence obligations

- Non-commercial research use only.
- Do not redistribute images, in this repo or anywhere else.
- Cite each dataset's paper in `reports/final_report.md`.
- Record here, per dataset: resolved URL, DOI, licence string, download date,
  and the SHA-256 of the archive you downloaded.

| dataset | resolved URL | DOI | licence | download date | archive sha256 |
| --- | --- | --- | --- | --- | --- |
| skindiseasebd | https://data.mendeley.com/datasets/9ggd3shdr7 (v3) | 10.17632/9ggd3shdr7.3 | CC BY-NC 4.0 (confirm in download) | | |
| skindisnet | https://data.mendeley.com/datasets/yj3md44hxg/2 | 10.17632/yj3md44hxg.2 | to be recorded | | |
| dermacon | https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/W7OUZM | 10.7910/DVN/W7OUZM | CC BY-NC-SA 4.0 | | |

Total download if all three are taken in full: **~6.0 GB zipped**. The archives
are mostly JPEGs, so they extract to roughly the same again: budget a ~12 GB peak
if you keep the zips, or ~6-7 GB with `PRUNE_ARCHIVES=1`.

These are staged on **Kaggle**, not on the laptop — see README.md. Whatever
Kaggle Dataset you create from them must stay **private**: all three licences are
non-commercial and none permits redistribution.
