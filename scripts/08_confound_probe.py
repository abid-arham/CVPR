#!/usr/bin/env python3
"""Run the dataset-identity probe over every harmonisation variant.

    python scripts/08_confound_probe.py --variants h0 h1 h2 h3

Thin runner. The reasoning and the estimators live in
`src/skinxpop/eval/probe.py`; this file only loops, logs and tabulates.

The headline number is `excess_over_chance` per variant. Method 2 exists
to strip the camera signature, so h0 -> h3 is the measurement of how much
of it each harmonisation step actually removes. If h3 still separates the
datasets, harmonisation failed and the report must say so.

Writes results/tables/confound_probe.csv and confound_imagestats.csv.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import yaml

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.eval.metrics import aggregate_runs  # noqa: E402
from skinxpop.eval.probe import (  # noqa: E402
    LABEL_COL, MIN_PER_SIDE, image_stats_table, run_scope, scopes,
)
from skinxpop.models.dino_probe import load_embeddings  # noqa: E402
from skinxpop.utils.io import append_jsonl, config_hash, git_commit, load_config, repo_root  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=["h0"])
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--pairs", nargs="*", default=None,
                    help="e.g. dermacon,skindisnet . Default: every pair plus all.")
    ap.add_argument("--skip-image-stats", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = repo_root()
    with open(root / "configs" / "label_map.yaml") as fh:
        label_map = yaml.safe_load(fh)
    primary = list(label_map.get("primary_classes") or [])

    meta = pd.read_csv(root / cfg["paths"]["metadata"], dtype=str).fillna("")
    meta = meta[meta["is_augmented_copy"].astype(str) != "True"]
    meta = meta[meta["corrupt"].astype(str) != "True"]
    meta_idx = meta.set_index("image_id", drop=False)
    seeds = args.seeds or cfg["seeds"]
    n_folds, val_frac = cfg["split"]["n_folds"], cfg["split"]["val_frac"]
    commit, chash = git_commit(), config_hash(cfg)
    tables = root / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    all_ds = sorted(meta.dataset.unique())
    if args.pairs:
        combos = [tuple(p.split(",")) for p in args.pairs]
    else:
        combos = [tuple(c) for c in itertools.combinations(all_ds, 2)]
        if len(all_ds) > 2:
            combos.append(tuple(all_ds))

    rows, skipped = [], []
    for variant in args.variants:
        emb, emb_ids = load_embeddings(root / cfg["paths"]["embeddings"],
                                       variant, all_ds)
        if len(emb) == 0:
            skipped.append(f"{variant}: no embeddings")
            continue
        have = set(emb_ids)
        print(f"\n##### variant {variant}: {len(emb)} embeddings")
        for combo in combos:
            base = meta[meta.dataset.isin(combo)]
            base = base[base.image_id.isin(have)]
            pair = "+".join(combo)
            for scope, frame in scopes(base, primary):
                counts = frame.dataset.value_counts().to_dict()
                if len(counts) < 2:
                    skipped.append(f"{variant} {pair} {scope}: one dataset only")
                    continue
                recs = run_scope(frame, emb, emb_ids, seeds, n_folds, val_frac,
                                 meta_idx)
                if not recs:
                    skipped.append(f"{variant} {pair} {scope}: no fold was scorable")
                    continue
                for r in recs:
                    append_jsonl({"run_id": f"confound_{variant}_{pair}_{scope}"
                                            f"_s{r['seed']}_f{r['fold']}",
                                  "rq": "confound", "model": "dino_probe",
                                  "variant": variant, "pair": pair, "scope": scope,
                                  "git_commit": commit, "config_hash": chash, **r},
                                 root / "results" / "runs.jsonl")
                agg = {m: aggregate_runs(recs, m)
                       for m in ("accuracy", "balanced_accuracy", "macro_f1")}
                chance = 1.0 / len(counts)
                row = {"variant": variant, "pair": pair, "scope": scope,
                       "n_images": len(frame),
                       "n_per_dataset": ";".join(f"{k}:{v}" for k, v in
                                                 sorted(counts.items())),
                       "chance_balanced_accuracy": chance,
                       "n_runs": agg["balanced_accuracy"]["n"],
                       "reliable": bool(min(counts.values()) >= MIN_PER_SIDE)}
                for m, a in agg.items():
                    row[f"{m}_mean"], row[f"{m}_std"] = a["mean"], a["std"]
                row["ci_low_mean"] = float(np.nanmean([r["ci_low"] for r in recs]))
                row["ci_high_mean"] = float(np.nanmean([r["ci_high"] for r in recs]))
                row["excess_over_chance"] = row["balanced_accuracy_mean"] - chance
                rows.append(row)
                flag = "" if row["reliable"] else "  (UNRELIABLE: <30 one side)"
                print(f"  {pair:28s} {scope:26s} bal_acc="
                      f"{row['balanced_accuracy_mean']:.3f}"
                      f"±{row['balanced_accuracy_std']:.3f} "
                      f"(chance {chance:.2f}){flag}")

    if not rows:
        print("\nNo probe ran.")
        for s in skipped[:10]:
            print(f"  ! {s}")
        return 1

    out = pd.DataFrame(rows)
    out.to_csv(tables / "confound_probe.csv", index=False)
    print(f"\nwrote {tables / 'confound_probe.csv'}")

    if not args.skip_image_stats:
        stats = image_stats_table(cfg, meta, root, args.variants[0])
        stats.to_csv(tables / "confound_imagestats.csv", index=False)
        print(f"wrote {tables / 'confound_imagestats.csv'}")
        print(stats[["dataset", "country", "n_originals", "width_median",
                     "luma_mean", "bytes_per_pixel",
                     "jpeg_quality_median"]].to_string(index=False))

    if skipped:
        print(f"\nskipped {len(skipped)}; first few:")
        for s in skipped[:6]:
            print(f"  ! {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
