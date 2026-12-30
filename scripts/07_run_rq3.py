#!/usr/bin/env python3
"""RQ3: calibration and selective referral, offline (CLAUDE.md Phase 6).

    python scripts/07_run_rq3.py

Reads `results/logits/*.npz` and nothing else. No model is loaded and nothing
is retrained, which is the point: every CNN run saved its validation and test
logits, so this phase costs seconds and reproduces from a fresh clone.

Each run is scored these ways:

* **uncalibrated** - the raw logits.
* **temperature on validation** - a single T fitted on that run's own
  validation logits, then applied to its test logits. Never fitted on test.
* **temperature on k target images** - zero-shot transfer runs only. T is
  fitted on the k-shot sample from the adaptation pool, never on test.
* **selective referral** - abstain below a confidence threshold, and report
  the error among the cases kept, at 100, 90 and 80 percent coverage.

A model can be accurate and still untrustworthy. ECE says whether its stated
confidence matches its hit rate, and AURC says whether that confidence at
least ORDERS the errors well enough for referral to help.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.eval.calibration import (  # noqa: E402
    apply_temperature, calibration_report, fit_temperature,
)
from skinxpop.eval.selective import selective_report  # noqa: E402
from skinxpop.utils.io import (  # noqa: E402
    dedupe_runs, load_config, load_logits, read_jsonl, repo_root,
)


def run_meta(runs: list[dict]) -> dict[str, dict]:
    """run_id -> the provenance line it wrote, so filenames are never parsed."""
    keep = ("rq", "model", "dataset", "mode", "variant", "seed", "fold",
            "source", "target", "k_shot")
    out = {}
    for r in runs:
        if not r.get("run_id"):
            continue
        m = {k: r.get(k) for k in keep}
        m["scope"] = "in_domain"
        if m["rq"] == "rq2":
            # An RQ2 row has no dataset or mode of its own. Left empty, both
            # directions, every k and the ceiling average into one table row.
            m["dataset"], m["mode"] = m["target"], r.get("arm")
            if m["source"] != m["target"]:
                m["scope"] = "cross_site"
        out[r["run_id"]] = m
    return out


def timing_runs(runs: list[dict]) -> set[str]:
    """Run ids whose LATEST row is a timing run, so whose logits file is one.

    An early `--limit` test shares its run_id with the real fold. The real run
    overwrote the logits, so an older row must not disqualify them.
    """
    return {r["run_id"] for r in dedupe_runs(runs)
            if r.get("run_id") and (r.get("limit") or r.get("smoke"))}


def temperature_sets(z: dict) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(name, logits, labels) for each set a temperature may be fitted on.

    `validation` is the model's own held-out split, so the source's for a
    transfer run. `kshot<k>` is k target images per class. Never test data.
    """
    sets = [("validation", z["val_logits"], z["val_y"])]
    ks = sorted(int(key[5:-2]) for key in z if re.fullmatch(r"kshot\d+_y", key))
    return sets + [(f"kshot{k}", z[f"kshot{k}_logits"], z[f"kshot{k}_y"])
                   for k in ks]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-bins", type=int, default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = repo_root()
    n_bins = args.n_bins or cfg["calib"]["n_bins"]
    logits_dir = root / "results" / "logits"
    files = sorted(logits_dir.glob("*.npz"))
    if not files:
        print(f"no logits in {logits_dir} -- run scripts/05_run_rq1.py or "
              "scripts/11_train_cnn.py first")
        return 1

    all_runs = read_jsonl(root / "results" / "runs.jsonl")
    meta = run_meta(all_runs)
    smoke = timing_runs(all_runs)
    rows, skipped = [], []
    for f in files:
        if f.stem in smoke:
            skipped.append(f"{f.name}: a timing run, not a result")
            continue
        z = load_logits(f)
        need = {"logits", "y_true", "val_logits", "val_y"}
        if not need <= set(z):
            skipped.append(f"{f.name}: missing {sorted(need - set(z))}")
            continue
        test_logits, test_y = z["logits"], z["y_true"]
        if len(test_y) == 0 or len(np.unique(test_y)) < 2:
            skipped.append(f"{f.name}: fewer than two classes in test")
            continue

        for t_source, fit_logits, fit_y in temperature_sets(z):
            T = fit_temperature(fit_logits, fit_y)
            row = {"run_id": f.stem, **meta.get(f.stem, {}),
                   "temperature_source": t_source,
                   "n_test": int(len(test_y)),
                   "n_classes": int(test_logits.shape[1])}
            for tag, temp in (("raw", 1.0), ("tscaled", T)):
                r = calibration_report(test_logits, test_y, n_bins=n_bins, T=temp)
                for k, v in r.items():
                    row[f"{tag}_{k}" if k != "temperature" else "temperature"] = v
            from skinxpop.eval.calibration import softmax
            for tag, temp in (("raw", 1.0), ("tscaled", T)):
                s = selective_report(softmax(apply_temperature(test_logits, temp)),
                                     test_y)
                for k, v in s.items():
                    row[f"{tag}_{k}"] = v
            rows.append(row)
            print(f"  {f.stem:52s} {t_source:10s} T={T:5.2f}  ece {row['raw_ece']:.4f} -> "
                  f"{row['tscaled_ece']:.4f}  aurc {row['raw_aurc']:.4f}  "
                  f"acc@80 {row['raw_acc@80']:.4f}")

    if not rows:
        print("\nNo run was scorable.")
        for s in skipped[:10]:
            print(f"  ! {s}")
        return 1

    df = pd.DataFrame(rows)
    tables = root / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / "rq3_per_run.csv", index=False)

    keys = [k for k in ("scope", "model", "source", "dataset", "mode", "k_shot",
                        "temperature_source", "variant") if k in df]
    agg = (df.groupby(keys, dropna=False)
           .agg(n_runs=("run_id", "count"),
                temperature=("temperature", "mean"),
                ece_raw=("raw_ece", "mean"), ece_tscaled=("tscaled_ece", "mean"),
                nll_raw=("raw_nll", "mean"), nll_tscaled=("tscaled_nll", "mean"),
                brier_raw=("raw_brier", "mean"),
                aurc=("raw_aurc", "mean"),
                acc_100=("raw_acc@100", "mean"),
                acc_90=("raw_acc@90", "mean"),
                acc_80=("raw_acc@80", "mean"))
           .reset_index())
    agg.to_csv(tables / "rq3.csv", index=False)

    print("\n=== RQ3: calibration and referral ===")
    print(agg.to_string(index=False))
    worse = agg[agg.ece_tscaled > agg.ece_raw]
    if len(worse):
        print(f"\nNote: temperature scaling did not lower ECE for "
              f"{len(worse)} of {len(agg)} groups. That is a real finding, "
              "not a bug: it means the miscalibration is not a simple "
              "sharpness problem.")
    if skipped:
        print(f"\nskipped {len(skipped)}; first few:")
        for s in skipped[:6]:
            print(f"  ! {s}")
    print(f"\nwrote {tables / 'rq3.csv'} and rq3_per_run.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
