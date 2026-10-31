# skin-xpop — cross-population skin-disease benchmark (Bangladesh ↔ India)

Evaluation-methodology study: train lightweight CNNs and a frozen-DINOv2 probe
on clinical skin photos from one South Asian population, test on the other, with
leakage-safe (group-aware) splits.

- **RQ1** leakage gap: image-level split vs group-aware split, within a dataset.
- **RQ2** cross-population transfer: BD→IN and IN→BD, and k-shot recovery (k = 0, 5, 10, 20).
- **RQ3** calibration and selective referral under shift.

Project rules, phase plan and the data contract are in [CLAUDE.md](CLAUDE.md).

## Status

Phase 0 (dataset audit and data gate) — **in progress, blocked on downloads.**
No dataset is on disk yet, so no numbers exist. See [data/README.md](data/README.md).

## Setup

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Torch is deliberately *not* in the base install — Phases 0–1 run without it:

```bash
pip install -e ".[torch]"     # needed from Phase 2 (DINOv2 embeddings) onward
```

## Reproduce

```bash
# Phase 0 — audit and gate (CPU)
python scripts/00_audit_datasets.py                      # -> reports/dataset_audit.md
python scripts/01_build_metadata.py --propose-label-map   # -> data/processed/metadata.csv,
                                                          #    configs/label_map.yaml (DRAFT)
# STOP: review configs/label_map.yaml and set status: approved
python scripts/01_build_metadata.py --apply-label-map     # fills label_shared
python -m skinxpop.data.gate                              # -> reports/gate_report.md, sets mode
```

Later phases (dedupe, splits, embeddings, RQ1–RQ3) are not implemented yet.

## Layout

See CLAUDE.md §3. `data/`, `cache/`, `checkpoints/` and saved logits are gitignored.
