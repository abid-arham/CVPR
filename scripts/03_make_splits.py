#!/usr/bin/env python3
"""Phase 2: write every split CSV to data/processed/splits/.

    python scripts/03_make_splits.py

Grouped and leaky splits use each dataset's own label (`label_native`).
Cross-dataset splits use `label_shared`, restricted to the approved primary
classes. Every file carries a provenance header.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.data.splits import (  # noqa: E402
    cross_dataset_split, grouped_split, leaky_split, write_split,
)
from skinxpop.utils.io import config_hash, git_commit, load_config, load_yaml, repo_root  # noqa: E402


def leaky_originals_split(sub, label_col, n_folds, val_frac, seed, fold):
    """An image-level split over ORIGINAL images only.

    The full leaky split mixes two different leaks, and one number cannot say
    which caused what. This separates them:

        grouped -> leaky_originals   the PATIENT leak: different photographs
                                     of one patient land on both sides.
        leaky_originals -> leaky     the COPY leak: augmented copies of ONE
                                     photograph land on both sides.

    SkinDisNet is 87 percent augmented copies, so without this split its
    42-point gap has two possible causes and no way to tell them apart.
    """
    return leaky_split(sub[sub["is_augmented_copy"] != "True"],
                       label_col, n_folds, val_frac, seed, fold)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = repo_root()
    df = pd.read_csv(root / cfg["paths"]["metadata"], dtype=str).fillna("")
    out_dir = root / cfg["paths"]["splits"]
    lm = load_yaml(root / "configs" / "label_map.yaml")
    primary = list(lm.get("primary_classes") or [])

    if not cfg["dedupe"].get("thresholds_confirmed"):
        print("REFUSING: configs/base.yaml dedupe.thresholds_confirmed is false.")
        return 1

    seeds = cfg["seeds"]
    n_folds, val_frac = cfg["split"]["n_folds"], cfg["split"]["val_frac"]
    adapt_frac = cfg["split"]["adapt_frac"]
    base_header = {"git_commit": git_commit(), "config_hash": config_hash(cfg),
                   "phash_hamming": cfg["dedupe"]["phash_hamming"]}
    summary = []

    for ds, sub in df.groupby("dataset"):
        n_orig = int((sub["is_augmented_copy"] != "True").sum())
        n_groups = sub["group_id"].nunique()
        # A grouped split is only meaningful if groups are coarser than images.
        ratio = n_groups / max(len(sub), 1)
        warn = None
        if ratio > 0.9:
            warn = (f"{n_groups} groups for {len(sub)} images: grouping is "
                    "near-perfect-identity, so this grouped split is in effect "
                    "an image-level split and is NOT leakage-safe")
        for seed in seeds:
            for fold in range(n_folds):
                for mode, fn in (("grouped", grouped_split),
                                 ("leaky", leaky_split),
                                 ("leaky_originals", leaky_originals_split)):
                    assign, notes = fn(sub, "label_native", n_folds, val_frac, seed, fold)
                    if warn and mode == "grouped":
                        notes = [*notes, warn]
                    name = (f"{'leaky_' if mode.startswith('leaky') else ''}"
                            f"{ds}_{mode}_seed{seed}_fold{fold}.csv")
                    write_split(assign, out_dir / name,
                                {**base_header, "dataset": ds, "mode": mode,
                                 "label_col": "label_native", "seed": seed,
                                 "fold": fold, "n_images": len(assign),
                                 "n_groups": n_groups, "n_originals": n_orig},
                                notes)
                    if seed == seeds[0] and fold == 0:
                        summary.append({
                            "dataset": ds, "mode": mode, "groups": n_groups,
                            **{p: int((assign.split == p).sum())
                               for p in ("train", "val", "test")},
                            # Any leaky_* mode is a CONTROL, never a valid
                            # split. leaky_originals removes the copy leak but
                            # keeps the patient leak, so it is still leaky.
                            "valid": "NO - see note" if (warn and mode == "grouped")
                                     else ("control" if mode.startswith("leaky")
                                           else "yes"),
                        })

    pairs = [("skindisnet", "dermacon"), ("dermacon", "skindisnet")]
    for source, target in pairs:
        for seed in seeds:
            assign, notes = cross_dataset_split(df, source, target, primary,
                                                val_frac, adapt_frac, seed)
            write_split(assign, out_dir / f"cross_{source}_to_{target}_seed{seed}.csv",
                        {**base_header, "mode": "cross", "source": source,
                         "target": target, "label_col": "label_shared",
                         "classes": ",".join(primary), "seed": seed}, notes)
            if seed == seeds[0]:
                summary.append({"dataset": f"{source}->{target}", "mode": "cross",
                                "groups": "-",
                                **{p: int((assign.split == p).sum())
                                   for p in ("train", "val", "test")},
                                "valid": "yes"})

    print(pd.DataFrame(summary).to_string(index=False))
    n = len(list(out_dir.glob("*.csv")))
    print(f"\nwrote {n} split files to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
