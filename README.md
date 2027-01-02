# skin-xpop — cross-population skin-disease benchmark (Bangladesh ↔ India)

Evaluation-methodology study: train lightweight CNNs and a frozen-DINOv2 probe
on clinical skin photos from one South Asian population, test on the other, with
leakage-safe (group-aware) splits.

- **RQ1** leakage gap: image-level split vs group-aware split, within a dataset.
- **RQ2** cross-population transfer: BD→IN and IN→BD, and k-shot recovery (k = 0, 5, 10, 20).
- **RQ3** calibration and selective referral under shift.

Project rules, phase plan and the data contract are in [CLAUDE.md](CLAUDE.md).

## Status

RQ1, RQ2, RQ3, the Phase 8 proposal (image + body site) and the Phase 9 proposal (dermatology encoder + local weighting) are measured. Read [reports/final_report.md](reports/final_report.md).

Rebuild its tables and figures from the saved predictions, with no data or GPU:

```bash
python scripts/07_run_rq3.py && python scripts/12_run_site_fusion.py && python scripts/13_run_encoder_test.py && python scripts/09_make_tables_figures.py
```

## Setup

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Torch is deliberately *not* in the base install — Phases 0–1 run without it:

```bash
pip install -e ".[torch]"     # needed from Phase 2 (DINOv2 embeddings) onward
```

## Where the data lives

The three archives are ~6 GB zipped, so **images are staged on Kaggle and the
image-dependent work runs in Kaggle Notebooks**; this laptop only ever holds
code, metadata and CSVs.

`notebooks/kaggle_setup.ipynb` is a one-time staging job: it downloads into
`/kaggle/working` (20 GB cap, 12 h CPU sessions), which you then save as a
**private** Kaggle Dataset. Later notebooks attach that read-only at
`/kaggle/input/...`, which does not count against the working quota — so the
6 GB is fetched once and the full 20 GB stays free for embeddings and
checkpoints. GPU work (Phase 3+) uses the 2xT4 runtime, 30 h/week.

Point the pipeline anywhere without editing the committed config:

```bash
export SKINXPOP_RAW_ROOT=/path/to/data/raw     # overrides paths.raw
export SKINXPOP_CACHE_ROOT=/path/to/embeddings # overrides paths.embeddings
```

## Get the data

All three records are public — no login, no data-use agreement:

| dataset | source | size |
| --- | --- | --- |
| DermaCon-IN (IN) | Harvard Dataverse `10.7910/DVN/W7OUZM` | 1.6 MB metadata + 3.6 GB images |
| SkinDisNet (BD) | Mendeley `10.17632/yj3md44hxg.2` | 1.4 GB |
| SkinDiseaseBD (BD) | Mendeley `10.17632/9ggd3shdr7.3` | 54 MB (512px) + 965 MB (raw) |

```bash
bash scripts/fetch_data.sh metadata   # ~60 MB: labels, patient IDs, skin tone
bash scripts/fetch_data.sh images     # ~5.9 GB

# On Kaggle, prune each archive as it extracts to stay well under the 20 GB cap:
DEST=/kaggle/working/data/raw PRUNE_ARCHIVES=1 bash scripts/fetch_data.sh images
```

Downloads are resumable and skip whatever is already present, so a dropped
session costs nothing. `PRUNE_ARCHIVES=1` records each archive's sha256 in
`_archives.sha256` before deleting it.

Licences and the full file inventory are in [data/README.md](data/README.md).
Non-commercial research only; images are never redistributed.

## Reproduce

```bash
# Phase 0 — audit and gate (CPU, no torch needed)
python scripts/00_audit_datasets.py                      # -> reports/dataset_audit.md
python scripts/01_build_metadata.py --propose-label-map   # -> data/processed/metadata.csv,
                                                          #    configs/label_map.yaml (DRAFT)
# STOP: review configs/label_map.yaml and set status: approved
python scripts/01_build_metadata.py --apply-label-map     # fills label_shared
python -m skinxpop.data.gate                              # -> reports/gate_report.md, sets mode
```

The gate needs `group_id`, which Phase 1 fills. Run it earlier and it reports its
counts as an upper bound and records no verdict, rather than guessing.

`notebooks/kaggle.ipynb` runs everything after that (splits, embeddings, RQ1–RQ3)
in one Kaggle session.

## Tests

```bash
pytest
```

## Layout

See CLAUDE.md §3. `data/`, `cache/`, and `checkpoints/` are gitignored; `results/logits/` is committed.
