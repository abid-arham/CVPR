#!/usr/bin/env python3
"""RQ1: how much accuracy does a leaky split invent? (CLAUDE.md Phase 4)

    python scripts/05_run_rq1.py --model dino_probe --variant h0

For every dataset, split mode, seed and fold: fit the probe on train, choose C
on validation, score the test fold, and write the test logits so RQ3 can run
offline. Then aggregate into results/tables/rq1.csv with
delta = leaky - grouped.

A dataset whose grouped split is not leakage-safe is still run, but every one
of its rows is marked `grouped_valid=False`, because a delta near zero there
means 'the leakage cannot be detected', not 'there is none'.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.data.splits import read_split  # noqa: E402
from skinxpop.eval.metrics import aggregate_runs, bootstrap_ci_over_groups, compute_metrics  # noqa: E402
from skinxpop.models.dino_probe import DinoProbe, build_matrix, load_embeddings  # noqa: E402
from skinxpop.utils.io import append_jsonl, config_hash, git_commit, load_config, repo_root  # noqa: E402
from skinxpop.utils.seed import set_seed  # noqa: E402

LABEL_COL = "label_native"
GROUPED_INVALID_RATIO = 0.9


def parts(split_df, meta, emb, emb_ids):
    """Return {split_name: (X, y, groups, image_ids)} for one split file."""
    out = {}
    for name in ("train", "val", "test"):
        ids = list(split_df.loc[split_df.split == name, "image_id"])
        if not ids:
            out[name] = (np.zeros((0, emb.shape[1])), np.array([]), np.array([]), [])
            continue
        X, found = build_matrix(emb, emb_ids, ids)
        kept = list(np.asarray(ids)[found])
        sub = meta.loc[kept]
        out[name] = (X, sub[LABEL_COL].to_numpy(), sub["group_id"].to_numpy(), kept)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="h0")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = repo_root()
    meta = pd.read_csv(root / cfg["paths"]["metadata"], dtype=str).fillna("")
    meta = meta.set_index("image_id", drop=False)
    splits_dir = root / cfg["paths"]["splits"]
    logits_dir = root / "results" / "logits"
    logits_dir.mkdir(parents=True, exist_ok=True)
    runs_path = root / "results" / "runs.jsonl"

    datasets = args.datasets or sorted(meta.dataset.unique())
    seeds = args.seeds or cfg["seeds"]
    n_folds = cfg["split"]["n_folds"]
    commit, chash = git_commit(), config_hash(cfg)

    records, skipped = [], []
    for ds in datasets:
        emb, emb_ids = load_embeddings(root / cfg["paths"]["embeddings"], args.variant, [ds])
        if len(emb) == 0:
            skipped.append(f"{ds}: no embeddings for variant {args.variant}")
            continue
        sub = meta[meta.dataset == ds]
        grouped_valid = (sub.group_id.nunique() / max(len(sub), 1)) <= GROUPED_INVALID_RATIO
        print(f"\n=== {ds} === {len(emb)} embeddings | grouped_valid={grouped_valid}")

        for mode in ("grouped", "leaky", "leaky_originals"):
            for seed in seeds:
                for fold in range(n_folds):
                    prefix = "leaky_" if mode.startswith("leaky") else ""
                    f = splits_dir / f"{prefix}{ds}_{mode}_seed{seed}_fold{fold}.csv"
                    if not f.exists():
                        skipped.append(f"missing split {f.name}")
                        continue
                    P = parts(read_split(f), meta, emb, emb_ids)
                    (Xtr, ytr, _, _), (Xva, yva, _, _), (Xte, yte, gte, idte) = (
                        P["train"], P["val"], P["test"])
                    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2 or len(Xte) == 0:
                        skipped.append(f"{f.name}: train/test has <2 classes "
                                       f"(train={len(np.unique(ytr))}, test={len(np.unique(yte))})")
                        continue

                    set_seed(seed)
                    probe = DinoProbe(seed=seed).fit(Xtr, ytr, Xva, yva)
                    pred = probe.predict(Xte)
                    m = compute_metrics(yte, pred)
                    pt, lo, hi = bootstrap_ci_over_groups(yte, pred, gte, seed=seed)

                    run_id = f"rq1_{ds}_{mode}_{args.variant}_s{seed}_f{fold}"
                    np.savez_compressed(
                        logits_dir / f"{run_id}.npz",
                        logits=probe.decision_logits(Xte), y_true=yte,
                        groups=gte, image_ids=np.array(idte),
                        classes=probe.classes_,
                        val_logits=probe.decision_logits(Xva), val_y=yva)

                    rec = {"run_id": run_id, "rq": "rq1", "model": "dino_probe",
                           "variant": args.variant, "dataset": ds, "mode": mode,
                           "seed": seed, "fold": fold, "best_C": probe.best_C_,
                           "n_train": len(Xtr), "n_test": len(Xte),
                           "n_test_groups": int(len(np.unique(gte))),
                           "grouped_valid": bool(grouped_valid),
                           "split_file": f.name, "git_commit": commit,
                           "config_hash": chash,
                           "ci_low": lo, "ci_high": hi, **m}
                    append_jsonl(rec, runs_path)
                    records.append(rec)
                    print(f"  {mode:7s} s{seed} f{fold}  bal_acc={m['balanced_accuracy']:.3f} "
                          f"[{lo:.3f},{hi:.3f}]  C={probe.best_C_}")

    if not records:
        print("\nNo runs completed.")
        for s in skipped[:10]:
            print(f"  ! {s}")
        return 1

    df = pd.DataFrame(records)
    rows = []
    for (ds, valid), g in df.groupby(["dataset", "grouped_valid"]):
        row = {"dataset": ds, "model": "dino_probe", "variant": args.variant,
               "grouped_valid": valid}
        for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
            for mode in ("grouped", "leaky", "leaky_originals"):
                a = aggregate_runs(g[g["mode"] == mode].to_dict("records"), metric)
                row[f"{mode}_{metric}_mean"] = a["mean"]
                row[f"{mode}_{metric}_std"] = a["std"]
                row[f"{mode}_n_runs"] = a["n"]
            row[f"delta_{metric}"] = (row[f"leaky_{metric}_mean"]
                                      - row[f"grouped_{metric}_mean"])
        rows.append(row)
    out = pd.DataFrame(rows)
    tables = root / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    out.to_csv(tables / "rq1.csv", index=False)

    print("\n=== RQ1: delta = leaky - grouped (balanced accuracy) ===")
    show = out[["dataset", "grouped_valid", "grouped_balanced_accuracy_mean",
                "leaky_balanced_accuracy_mean", "delta_balanced_accuracy",
                "grouped_n_runs"]]
    print(show.to_string(index=False))
    if skipped:
        print(f"\nskipped {len(skipped)} runs; first few:")
        for s in skipped[:6]:
            print(f"  ! {s}")
    print(f"\nwrote {tables / 'rq1.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
