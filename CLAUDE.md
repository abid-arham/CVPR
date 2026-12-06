# CLAUDE.md — Cross-population skin-disease benchmark (Bangladesh ↔ India)

You are helping a CSE undergraduate (AIUB, no CUDA laptop) implement a small, honest, reproducible research project. Read this whole file before writing code. Work **one phase at a time** and stop at each STOP marker.

## 0. Project in one paragraph

Train lightweight CNNs and a frozen-DINOv2 baseline on skin-disease clinical photos from one South Asian population, test on the other, with leakage-safe (group-aware) splits. Answer three research questions:

- **RQ1 — Leakage gap.** How much does accuracy drop when you replace a leaky image-level split with a group-aware split, inside each dataset?
- **RQ2 — Cross-population transfer.** How far does accuracy fall for Bangladesh → India and India → Bangladesh, and how many local images per class (0, 5, 10, 20) recover it?
- **RQ3 — Calibration and referral.** Are confidence scores calibrated under shift, and does selective referral (abstain when unsure) reduce error?

The contribution is **evaluation methodology and measured numbers**, and then **one
model proposal that the measurements justify** (Phase 8). The evaluation comes
first and stands on its own; the proposal must be a documented repair of a
failure the evaluation actually found, never an architecture invented in
advance. Do not overclaim.

## 1. Hard rules (never break these)

1. **No leakage.** Split by `group_id` (patient, or duplicate cluster when no patient ID). Augment only the training set, after splitting. A test asserts group disjointness (see §8).
2. **Test data are never used for tuning, early stopping or temperature fitting.** Use a validation split carved out of the training groups.
3. **No fabricated numbers.** Every number in a report comes from a file in `results/`. If a run fails, report the failure.
4. **Ask before assuming clinical label mappings.** Propose a mapping in `configs/label_map.yaml` with `status: proposed`; the user (not you) marks it `approved`. Do not run RQ2 on unapproved mappings.
5. **Do not commit data, checkpoints or embeddings.** `data/`, `checkpoints/` and `cache/` are gitignored.
6. **Respect licences.** Record each dataset's licence in `data/README.md`. Datasets are CC BY-NC style: non-commercial research only. Never redistribute images.
7. **Compute reality:** the user's laptop has no CUDA GPU. Everything in Phases 0–2 must run on CPU. Training (Phase 3+) targets Google Colab / Kaggle T4 GPUs: each run ≤ 60 minutes, checkpoint to disk, resumable. Auto-detect device (`cuda` → `mps` → `cpu`).
8. **Keep it small.** Prefer stdlib, `numpy`, `pandas`, `scikit-learn`, `torch`, `timm`. No frameworks (Lightning, Hydra, MLflow, W&B). Plain YAML configs and JSONL logs.
9. **Be honest in reports.** State limits: cross-site confounding, small samples, abstract-level claims.

## 2. Datasets

| Key | Dataset | Country | Notes |
| --- | --- | --- | --- |
| `dermacon` | DermaCon-IN (Madarkar et al., arXiv 2025) | India (South India) | ~5,450 images, ~3,002 patients, 245 diagnoses, concept annotations, Fitzpatrick/Monk labels reported by authors. Code repo: https://github.com/shan4035/DermaCon-IN-code.git — **the repo may contain code only; check its README for the image download or access request.** |
| `skindisnet` | SkinDisNet (Sultana et al., Data in Brief 2025) | Bangladesh | 1,710 smartphone images, 6 classes (atopic dermatitis, contact dermatitis, eczema, scabies, seborrheic dermatitis, tinea corporis). Download source unverified — find it from the paper's data availability section. Check for a patient-ID column. |
| `skindiseasebd` | SkinDiseaseBD (Hossain et al., arXiv 2603.25229) | Bangladesh (Faridpur) | https://data.mendeley.com/datasets/9ggd3shdr7 (v3, DOI 10.17632/9ggd3shdr7.3, CC BY-NC 4.0). 1,612 images, 512×512, 5 classes (contact dermatitis, eczema, scabies, tinea ringworm, vitiligo). **Mostly augmented copies. The authors' raw-image count conflicts (197 on Mendeley vs 250 in the paper): measure it yourself.** No patient IDs. |

Facts above come from abstracts and landing pages. **Verify everything against the downloaded files** and write the verified facts to `reports/dataset_audit.md`.

## 3. Repository layout

```
skin-xpop/
├── CLAUDE.md                  # this file
├── README.md                  # short: how to reproduce
├── pyproject.toml             # or requirements.txt
├── .gitignore                 # data/ checkpoints/ cache/ results/*.pt
├── configs/
│   ├── label_map.yaml         # raw label -> shared label, with status
│   ├── base.yaml              # seeds, image size, epochs, lr, batch size
│   └── experiments/           # rq1.yaml rq2.yaml rq3.yaml
├── data/                      # gitignored
│   ├── README.md              # sources, licences, download dates
│   ├── raw/{dermacon,skindisnet,skindiseasebd}/
│   └── processed/
│       ├── metadata.csv
│       └── splits/*.csv
├── cache/embeddings/*.npy     # gitignored
├── src/skinxpop/
│   ├── data/      (loaders.py, metadata.py, dedupe.py, splits.py, dataset.py)
│   ├── models/    (dino_probe.py, cnn.py)
│   ├── train.py   (fine-tune loop, resumable)
│   ├── eval/      (metrics.py, calibration.py, selective.py, probe.py)
│   └── utils/     (seed.py, device.py, io.py)
├── scripts/
│   ├── 00_audit_datasets.py
│   ├── 01_build_metadata.py
│   ├── 02_dedupe_and_groups.py
│   ├── 03_make_splits.py
│   ├── 04_extract_embeddings.py
│   ├── 05_run_rq1.py
│   ├── 06_run_rq2.py
│   ├── 07_run_rq3.py
│   ├── 08_confound_probe.py
│   └── 09_make_tables_figures.py
├── notebooks/colab_train.ipynb  # thin wrapper: mount Drive, pip install, call scripts
├── results/{runs.jsonl,tables,figures}/
├── reports/{dataset_audit.md,gate_report.md,final_report.md}
└── tests/{test_splits.py,test_metrics.py,test_dedupe.py}
```

## 4. Data contract: `data/processed/metadata.csv`

One row per image. Required columns:

| Column | Meaning |
| --- | --- |
| `image_id` | unique, stable (`{dataset}_{index}`) |
| `path` | path relative to `data/raw/` |
| `dataset` | `dermacon` / `skindisnet` / `skindiseasebd` |
| `country` | `IN` or `BD` |
| `patient_id` | original ID, empty if the dataset has none |
| `group_id` | patient ID, merged with duplicate-cluster ID (union-find). **This is the split unit.** |
| `label_raw` | original diagnosis string |
| `label_shared` | harmonized label, empty if no approved mapping |
| `fitzpatrick`, `monk` | if provided, else empty |
| `is_augmented_copy` | bool, from filename pattern or duplicate analysis |
| `phash` | 64-bit perceptual hash (hex) |
| `width`, `height` | pixels |

Validate with a schema check in `01_build_metadata.py` (no missing `image_id`, `path`, `dataset`, `label_raw`; all paths exist).

---

## 5. Phases

### Phase 0 — Dataset audit and the data gate  (CPU, ~1 week of calendar time)

**Goal:** decide whether RQ2 is feasible. Do not model anything yet.

Tasks:

1. Help the user download each dataset into `data/raw/<key>/`. Ask the user to run downloads that need a browser, login, request form or licence acceptance. Never bypass access controls.
2. `scripts/00_audit_datasets.py`: for each dataset print and save to `reports/dataset_audit.md`:
   - file count, image sizes, formats, corrupt files;
   - label list with counts;
   - presence and count of unique `patient_id`s;
   - Fitzpatrick/Monk coverage;
   - licence text found in the download.
3. `scripts/01_build_metadata.py`: build `metadata.csv` (without `group_id` and `label_shared` yet).
4. Draft `configs/label_map.yaml`. Propose shared classes by exact and fuzzy string matching of `label_raw`. Format:

   ```yaml
   status: proposed          # user changes to approved
   shared_classes:
     eczema:
       dermacon: ["<raw label(s)>"]
       skindisnet: ["Eczema"]
       skindiseasebd: ["Eczema"]
   ```

   List every unmatched label in a `unmapped:` section. Do not merge clinically different diseases to inflate overlap.
5. **STOP.** Ask the user to review and approve the label map.
6. After approval, produce `reports/gate_report.md`: a table of shared classes × dataset with `n_images`, `n_groups` (patients, or duplicate clusters when no patient IDs after Phase 1 dedupe), and PASS/FAIL per class.

**Gate rule (configurable in `configs/base.yaml`):**
- PASS if at least **4** shared classes have **≥ 30 groups in both** countries' datasets.
- If FAIL: write `mode: bd_only` in `configs/base.yaml` and skip RQ2. RQ1 and RQ3 run on Bangladesh data only. Tell the user plainly.

### Phase 1 — Deduplication and group IDs  (CPU)

1. `src/skinxpop/data/dedupe.py`:
   - compute pHash for every image (`imagehash`);
   - compute DINOv2 embeddings (see Phase 2) and cosine similarity within each dataset;
   - link pairs when `hamming(phash) <= H` **or** `cosine >= T`;
   - connected components via union-find → `dup_cluster_id`.
2. **Do not hard-code H and T.** Start at `H=6`, `T=0.95`. Save 30 random linked pairs and 30 random unlinked near-neighbours as a contact sheet (`reports/dedupe_review.png`). **STOP** and ask the user to eyeball it and confirm or adjust the thresholds.
3. `group_id` = union-find over (`patient_id`, `dup_cluster_id`) so two images share a group if they share a patient **or** are duplicates.
4. Report per dataset: raw images, unique groups, largest group size, number of `is_augmented_copy`. This resolves the 197-vs-250 question for SkinDiseaseBD.
5. `tests/test_dedupe.py`: a synthetic test with an image and its flipped/brightened copy lands in one group.

### Phase 2 — Splits and frozen-feature baseline  (CPU)

1. `src/skinxpop/data/splits.py`:
   - **Grouped split within a dataset:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)` on `group_id`, stratified by `label_shared`. Per fold: test = fold *i*; validation = one grouped 15% carve-out of the remaining groups; train = the rest.
   - **Leaky split (RQ1 control only):** plain `StratifiedKFold` on images, with augmentation allowed before splitting. Name files `leaky_*.csv` so they can never be mistaken for real splits.
   - **Cross-dataset split (RQ2):** source = all groups of dataset A (internally split into train/val by group); target = dataset B, split by group into **adaptation pool (50%)** and **test (50%)**, stratified by class, per seed. Restrict both to approved shared classes.
   - Save every split as a CSV: `image_id, split` plus a header comment with seed and mode.
2. `tests/test_splits.py` (must pass before any training):
   - no `group_id` appears in more than one of train/val/test for grouped splits;
   - cross-dataset: the adaptation pool and test groups are disjoint;
   - every class in test also exists in train (or the class is logged and dropped);
   - the leaky split **does** leak (sanity check the control).
3. `scripts/04_extract_embeddings.py`: DINOv2-B (`facebook/dinov2-base`, HF `transformers`) CLS embeddings at 224px, ImageNet normalization, batch-wise, resumable, saved to `cache/embeddings/<dataset>.npy` plus an `image_id` index. Works on CPU (slow but fine for ~7k images).
4. `src/skinxpop/models/dino_probe.py`: sklearn `LogisticRegression` (class_weight balanced) on embeddings; tune `C` over `[0.01, 0.1, 1, 10]` on validation only.

### Phase 3 — Fine-tuned CNNs  (GPU on Colab/Kaggle)

1. `src/skinxpop/models/cnn.py`: `timm` models `mobilenetv3_large_100` and `efficientnet_b0`, ImageNet-pretrained, new classifier head sized to the shared classes.
2. `src/skinxpop/train.py` defaults (override in YAML):
   - image size 224; AdamW, lr 3e-4 (head) and 1e-4 (backbone), weight decay 1e-2, cosine schedule, 15 epochs, batch size 32;
   - class-weighted cross-entropy;
   - train augmentation only: RandomResizedCrop(scale 0.7–1.0), horizontal flip, mild ColorJitter(0.2);
   - mixed precision on CUDA; early stopping on **validation macro-F1** (patience 4);
   - save `best.pt`, `last.pt`, per-epoch JSON log; **resumable** from `last.pt`;
   - at the end, save validation and test **logits** to `results/logits/<run_id>.npz` so all calibration and selective-referral analysis is done offline without retraining.
3. Every run appends one line to `results/runs.jsonl`: `run_id, rq, model, seed, source, target, k_shot, split_file, git_commit, config_hash, metrics{...}`.
4. `notebooks/colab_train.ipynb`: mount Drive, clone repo, `pip install -e .`, symlink data from Drive, run a script, copy `results/` back to Drive. Keep logic out of the notebook.
5. **STOP** after a smoke test (1 epoch, 1 seed, small subset) passes on Colab. Report time per epoch so the user can budget GPU hours.

### Phase 4 — RQ1: leakage gap

- For each dataset with enough groups and for each model (DINOv2+LogReg, MobileNetV3-L, EfficientNet-B0):
  - run 5 seeds × grouped 5-fold on the **grouped** split and the **leaky** split;
  - report accuracy, balanced accuracy, macro-F1 (mean ± std over folds×seeds, and 95% bootstrap CI over groups);
  - report `Δ = leaky − grouped` per metric.
- Deliverables: `results/tables/rq1.csv`, `results/figures/rq1_leaky_vs_grouped.png` (paired bars).
- Do not claim a model is "better" unless a paired test over folds (Wilcoxon) supports it; say "statistically tied" otherwise.

### Phase 5 — RQ2: cross-population transfer  (skip if `mode: bd_only`)

For each direction (BD→IN, IN→BD) and each model:

1. **Zero-shot (k=0):** train on source train, validate on source val, test on the target test groups (shared classes only).
2. **k-shot recovery:** for k ∈ {5, 10, 20}, sample k images **per class** from the target **adaptation pool** (if a class has fewer than k images, use all and log it). Fine-tune from the source model: (a) head only, (b) full network at 10× lower lr, 5 epochs. Test on the same target test groups. 5 seeds, new adaptation sample per seed.
3. **Reference lines:** (i) in-domain upper bound: train on the full target adaptation pool, test on the target test groups; (ii) source in-domain test accuracy.
4. Report accuracy, balanced accuracy, macro-F1 with 95% bootstrap CIs over test groups. Plot recovery curves (x = k, y = balanced accuracy, one line per model, with the reference lines).
5. **Confound probe** (`scripts/08_confound_probe.py`): train a logistic regression on frozen DINOv2 embeddings to predict *which dataset* an image came from, class-balanced, grouped split. Also report image statistics per dataset (resolution, mean brightness, JPEG quality if available). If the probe is easy (balanced accuracy ≫ 0.5), write in the report that the drop reflects **cross-site** shift (device, lighting, labelling protocol), not purely population. Never write "population shift" as the cause without this caveat.
6. If Fitzpatrick/Monk labels exist for a dataset, report accuracy by skin-tone group, with counts. If a group has fewer than 30 images, mark the number as unreliable.

### Phase 6 — RQ3: calibration and selective referral  (offline, from saved logits)

1. `src/skinxpop/eval/calibration.py`: implement ECE (15 equal-width bins), NLL, Brier score, reliability-diagram data, and temperature scaling (single scalar T fitted by minimizing NLL with LBFGS on **validation logits only**).
2. Evaluate, for in-domain test and cross-population test: (i) uncalibrated, (ii) T fitted on source validation, (iii) T fitted on the k-shot adaptation set (when k > 0).
3. `src/skinxpop/eval/selective.py`: confidence = max softmax probability. Build the risk–coverage curve (sort by confidence, error among accepted vs coverage). Report AURC, and accuracy at 100%, 90%, 80% coverage, in-domain vs cross-population.
4. Plots: reliability diagrams (before/after temperature scaling), risk–coverage curves. Put in `results/figures/`.
5. `tests/test_metrics.py`: ECE of a perfectly calibrated synthetic set ≈ 0; risk–coverage is monotone-sane on a toy set; temperature scaling reduces NLL on synthetic overconfident logits.

### Phase 7 — Tables, figures and the report

`scripts/09_make_tables_figures.py` reads **only** `results/` and writes all tables (CSV + Markdown) and figures. Then write `reports/final_report.md` with sections: Data (verified counts), Methods, RQ1, RQ2, RQ3, Confounds and limitations, Reproduction steps. Every number in the report must be traceable to a CSV in `results/tables/`.

Minimum limitations to state: abstract-level literature claims; cross-site confounding; small per-class samples; label mapping decisions by non-dermatologist; Fitzpatrick labels are noisy; datasets are non-commercial licence.

---

## 6. Config defaults (`configs/base.yaml`)

```yaml
seeds: [0, 1, 2, 3, 4]
img_size: 224
mode: full            # full | bd_only
gate: {min_shared_classes: 4, min_groups_per_class: 30}
dedupe: {phash_hamming: 6, cosine: 0.95}   # confirm after contact-sheet review
split: {n_folds: 5, val_frac: 0.15, adapt_frac: 0.5}
train: {epochs: 15, batch_size: 32, lr_head: 3.0e-4, lr_backbone: 1.0e-4, wd: 1.0e-2, patience: 4}
ft: {k_shots: [0, 5, 10, 20], epochs: 5, lr_scale: 0.1}
calib: {n_bins: 15}
```

## 7. Order of work for you (Claude Code)

1. Create the repo skeleton, `pyproject.toml`, `.gitignore`, `data/README.md`.
2. Phase 0 → STOP (label-map approval) → gate report → tell the user PASS or FAIL.
3. Phase 1 → STOP (dedupe thresholds).
4. Phase 2 → run `pytest`; show results.
5. Phase 3 smoke test → STOP (report GPU time per epoch).
6. Phases 4, 5, 6 in order; commit after each with a message naming the RQ.
7. Phase 7.

Commit often, small commits, no data files. After every phase print a 5-line status: what ran, what passed, what the numbers were, what is blocked, what you need from the user.

### Phase 8 — Model proposal (only after Phases 4-6 report real numbers)

**Rule: no architecture work starts until RQ1, RQ2 and RQ3 have measured numbers in `results/`.** The proposal must name the failure it repairs and cite the table that shows it.

**The proposal this data supports: use the body site together with the image.**

Both datasets record where the lesion is, for every row: DermaCon `Body_part` (5,450/5,450, 49 values) and SkinDisNet `Leision_location` (1,710/1,710, 40 values). The vocabularies differ, so they need a shared coarse taxonomy, but the disease-to-site pattern is consistent across both countries (scabies on hands and genitals, eczema on feet and lower legs, tinea corporis on trunk and forearms).

Why this and not something else:
- Body site is metadata, not pixels, so camera, lighting and compression cannot distort it. That is exactly the confound Method 2 quantifies.
- Site distributions per disease agree across the two countries, so the signal should survive transfer where pixel statistics do not.
- Several diseases are *defined* by site (tinea corporis vs cruris vs capitis), which is where the long tail lives.
- A clinician always knows the site, so using it is realistic for decision support.
- DermaCon's own authors put body-part concepts in a hard bottleneck and main-class accuracy **fell** from 70.41 to 68.38. That is a documented gap with a published number to improve on.

**Three controls are mandatory before any gain is claimed:**
1. image only (the Phase 3 baseline),
2. body site only, no image — if this alone is strong, the task is partly solved by metadata and must be reported that way,
3. image + site.

Report all three with group-level bootstrap CIs and a paired Wilcoxon over folds. If the fusion does not beat image-only, say so plainly; a negative result against a published positive claim is still a result.

**Honesty requirements:** this is image + routinely-available clinical metadata, not image-only classification. Never compare it against image-only numbers from other papers as though the inputs matched.

---

## 8. Definition of done

- `pytest` passes, including group-disjointness and leaky-control tests.
- `reports/gate_report.md`, `reports/dataset_audit.md`, `reports/final_report.md` exist.
- `results/tables/rq1.csv`, `rq2.csv`, `rq3.csv` and the five figures (leaky-vs-grouped, recovery curves, reliability diagram, risk–coverage, confound probe) exist and are produced by `scripts/09_make_tables_figures.py` from `results/` only.
- A fresh clone plus `README.md` steps reproduces the tables from saved logits without retraining.
- Every claim in the final report is backed by a number from `results/`, or is labelled as a limitation.

## 9. Things to tell the user honestly if they happen

- A dataset has no patient IDs → say splits use duplicate clusters, which is weaker than patient-level.
- Fewer than 4 shared classes pass the gate → RQ2 is dropped; the paper is Bangladesh-only.
- The cross-population drop is small, or the confound probe is easy → say so; do not overclaim.
- Colab limits are hit → propose fewer seeds (3) or only MobileNetV3 for RQ2, and say what that costs in statistical power.
