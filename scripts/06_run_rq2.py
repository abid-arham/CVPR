#!/usr/bin/env python3
"""RQ2: cross-population transfer and k-shot recovery (CLAUDE.md Phase 5).

    python scripts/06_run_rq2.py --variant h0

The frozen-DINOv2 arm, which costs seconds per fit and so affords the full
five seeds. The fine-tuned-CNN arm is a separate, GPU-bound job: it needs a
source checkpoint to adapt from, which Phase H produces.

What the numbers mean:

* **k = 0** is zero-shot. Train on the source, choose C on the source
  validation split, test on the target test groups. Shared classes only.
* **k > 0** adds k target images per class to the source training set and
  refits. For a linear probe that is the honest analogue of fine-tuning: no
  schedule, no early stopping, nothing that could quietly use the test set.
* **The upper bound** fits on the target adaptation pool, less one fifth of its
  patients held out to choose C and fit RQ3's temperature. It says what the
  target data alone can do, so a recovery curve has a ceiling to approach.

**The k images are originals, spread over patients.** Five photographs of one
patient are not five examples of a disease.

Writes results/tables/rq2.csv.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.data.splits import read_split  # noqa: E402
from skinxpop.eval.metrics import aggregate_runs, bootstrap_ci_over_groups, compute_metrics  # noqa: E402
from skinxpop.models.dino_probe import DinoProbe, build_matrix, load_embeddings  # noqa: E402
from skinxpop.utils.io import append_jsonl, config_hash, git_commit, load_config, repo_root  # noqa: E402
from skinxpop.utils.seed import set_seed  # noqa: E402

LABEL_COL = "label_shared"
CROSS_RE = re.compile(r"^cross_(?P<src>\w+?)_to_(?P<tgt>\w+?)_seed(?P<seed>\d+)\.csv$")


def sample_k_by_group(frame: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    """Up to k ORIGINAL images per class, from as many patients as possible.

    One image per patient first, and a second from the same patient only once
    every patient has given one. Augmented copies are never drawn: SkinDisNet's
    pool is 87 percent copies, and taking patients whole made "20 images per
    class" mean copies of one or two people.

    Samples are nested, so the k=5 set is inside the k=10 set for one seed. A
    class with fewer than k originals gives all of them; the caller logs it.
    """
    orig = frame[frame["is_augmented_copy"] != "True"]
    rng = np.random.default_rng(seed)
    picked = []
    for _, sub in orig.groupby(LABEL_COL):
        sub = sub.iloc[rng.permutation(len(sub))]
        turn = sub.groupby("group_id").cumcount().to_numpy()
        picked.append(sub.iloc[np.argsort(turn, kind="stable")].head(k))
    return pd.concat(picked, ignore_index=True) if picked else orig


def hold_out_groups(frame: pd.DataFrame, seed: int):
    """Split a pool into (fit, validation) with no patient on both sides."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fit, val = next(cv.split(frame, frame[LABEL_COL], frame["group_id"]))
    val = frame.iloc[val]
    # A copy is not a new observation, so it cannot serve as evidence.
    return frame.iloc[fit], val[val["is_augmented_copy"] != "True"]


def xy(frame, emb, emb_ids):
    ids = list(frame["image_id"])
    if not ids:
        return np.zeros((0, emb.shape[1])), np.array([]), np.array([])
    X, found = build_matrix(emb, emb_ids, ids)
    kept = frame.iloc[np.flatnonzero(found)]
    return X, kept[LABEL_COL].to_numpy(), kept["group_id"].to_numpy()


def score(probe, Xte, yte, gte, seed):
    pred = probe.predict(Xte)
    m = compute_metrics(yte, pred)
    _, lo, hi = bootstrap_ci_over_groups(yte, pred, gte, seed=seed)
    return m, lo, hi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="h0")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--k-shots", nargs="*", type=int, default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if cfg.get("mode") == "bd_only":
        print("configs/base.yaml says mode: bd_only -- the gate failed, so RQ2 "
              "is skipped by design (CLAUDE.md Phase 5).")
        return 0

    root = repo_root()
    meta = pd.read_csv(root / cfg["paths"]["metadata"], dtype=str).fillna("")
    meta_idx = meta.set_index("image_id", drop=False)
    splits_dir = root / cfg["paths"]["splits"]
    ks = args.k_shots if args.k_shots is not None else cfg["ft"]["k_shots"]
    seeds = args.seeds or cfg["seeds"]
    commit, chash = git_commit(), config_hash(cfg)
    runs_path = root / "results" / "runs.jsonl"
    logits_dir = root / "results" / "logits"
    logits_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(f for f in splits_dir.glob("cross_*.csv") if CROSS_RE.match(f.name))
    if not files:
        print(f"no cross_*.csv in {splits_dir} -- run scripts/03_make_splits.py")
        return 1

    records, skipped = [], []
    cache = {}
    for f in files:
        g = CROSS_RE.match(f.name).groupdict()
        src, tgt, seed = g["src"], g["tgt"], int(g["seed"])
        if seed not in seeds:
            continue
        key = (src, tgt)
        if key not in cache:
            emb, ids = load_embeddings(root / cfg["paths"]["embeddings"],
                                       args.variant, [src, tgt])
            cache[key] = (emb, ids)
        emb, emb_ids = cache[key]
        if len(emb) == 0:
            skipped.append(f"{f.name}: no embeddings for {src}/{tgt}")
            continue

        assign = read_split(f)
        parts = {}
        for name in ("train", "val", "adapt", "test"):
            ids = [i for i in assign.loc[assign.split == name, "image_id"]
                   if i in meta_idx.index]
            parts[name] = meta_idx.loc[ids] if ids else meta_idx.iloc[:0]

        Xtr, ytr, _ = xy(parts["train"], emb, emb_ids)
        Xva, yva, _ = xy(parts["val"], emb, emb_ids)
        Xte, yte, gte = xy(parts["test"], emb, emb_ids)
        if min(len(np.unique(ytr)), len(np.unique(yte))) < 2 or len(Xva) == 0:
            skipped.append(f"{f.name}: fewer than two classes on one side")
            continue

        print(f"\n=== {src} -> {tgt}  seed {seed} === "
              f"source train {len(Xtr)} | target test {len(Xte)} "
              f"({len(np.unique(gte))} groups)")

        for k in ks:
            set_seed(seed)
            if k == 0:
                Xk, yk, n_short = Xtr, ytr, {}
            else:
                shot = sample_k_by_group(parts["adapt"], k, seed)
                Xs, ys, _ = xy(shot, emb, emb_ids)
                n_short = {c: int(n) for c, n in
                           shot[LABEL_COL].value_counts().items() if n < k}
                Xk = np.concatenate([Xtr, Xs]) if len(Xs) else Xtr
                yk = np.concatenate([ytr, ys]) if len(Xs) else ytr
            probe = DinoProbe(seed=seed).fit(Xk, yk, Xva, yva)
            m, lo, hi = score(probe, Xte, yte, gte, seed)
            run_id = f"rq2_{src}_to_{tgt}_{args.variant}_s{seed}_k{k}"
            # RQ3 reads these. The zero-shot model also scores each k-shot
            # sample, so a temperature can be fitted on target images. Only
            # the zero-shot model may do that: the k > 0 models trained on
            # them, and in-sample confidence says nothing about calibration.
            extra = {}
            if k == 0:
                for j in (j for j in ks if j > 0):
                    Xj, yj, _ = xy(sample_k_by_group(parts["adapt"], j, seed),
                                   emb, emb_ids)
                    extra[f"kshot{j}_logits"] = probe.decision_logits(Xj)
                    extra[f"kshot{j}_y"] = yj
            np.savez_compressed(
                logits_dir / f"{run_id}.npz",
                logits=probe.decision_logits(Xte), y_true=yte, groups=gte,
                classes=probe.classes_,
                val_logits=probe.decision_logits(Xva), val_y=yva, **extra)
            rec = {"run_id": run_id,
                   "rq": "rq2", "model": "dino_probe", "variant": args.variant,
                   "source": src, "target": tgt, "seed": seed, "k_shot": k,
                   "arm": "source_plus_k", "n_train": int(len(Xk)),
                   "n_test": int(len(Xte)),
                   "n_test_groups": int(len(np.unique(gte))),
                   "best_C": probe.best_C_, "short_classes": str(n_short),
                   "split_file": f.name, "git_commit": commit,
                   "config_hash": chash, "ci_low": lo, "ci_high": hi, **m}
            append_jsonl(rec, runs_path)
            records.append(rec)
            short = f"  short:{n_short}" if n_short else ""
            print(f"  k={k:<3} bal_acc={m['balanced_accuracy']:.3f} "
                  f"[{lo:.3f},{hi:.3f}]  n_train={len(Xk)}{short}")

        # The ceiling: target data alone, no source at all.
        fit_part, val_part = hold_out_groups(parts["adapt"], seed)
        Xa, ya, _ = xy(fit_part, emb, emb_ids)
        Xav, yav, _ = xy(val_part, emb, emb_ids)
        if len(np.unique(ya)) >= 2 and len(Xav):
            set_seed(seed)
            probe = DinoProbe(seed=seed).fit(Xa, ya, Xav, yav)
            m, lo, hi = score(probe, Xte, yte, gte, seed)
            run_id = f"rq2_upper_{tgt}_{args.variant}_s{seed}"
            # The ceiling is the WITHIN-country comparison RQ3 needs: the same
            # target test set, scored by a model that never crossed a border.
            np.savez_compressed(
                logits_dir / f"{run_id}.npz",
                logits=probe.decision_logits(Xte), y_true=yte, groups=gte,
                classes=probe.classes_,
                val_logits=probe.decision_logits(Xav), val_y=yav)
            rec = {"run_id": run_id,
                   "rq": "rq2", "model": "dino_probe", "variant": args.variant,
                   "source": tgt, "target": tgt, "seed": seed, "k_shot": -1,
                   "arm": "target_upper_bound", "n_train": int(len(Xa)),
                   "n_test": int(len(Xte)),
                   "n_test_groups": int(len(np.unique(gte))),
                   "best_C": probe.best_C_, "short_classes": "{}",
                   "split_file": f.name, "git_commit": commit,
                   "config_hash": chash, "ci_low": lo, "ci_high": hi, **m}
            append_jsonl(rec, runs_path)
            records.append(rec)
            print(f"  upper bound (target pool only) "
                  f"bal_acc={m['balanced_accuracy']:.3f} [{lo:.3f},{hi:.3f}]")

    if not records:
        print("\nNo RQ2 run completed.")
        for s in skipped[:10]:
            print(f"  ! {s}")
        return 1

    df = pd.DataFrame(records)
    rows = []
    for (src, tgt, arm, k), g in df.groupby(["source", "target", "arm", "k_shot"]):
        row = {"source": src, "target": tgt, "arm": arm, "k_shot": k,
               "model": "dino_probe", "variant": args.variant,
               "n_seeds": g.seed.nunique(),
               "n_test_groups": int(g.n_test_groups.max())}
        for m in ("accuracy", "balanced_accuracy", "macro_f1"):
            a = aggregate_runs(g.to_dict("records"), m)
            row[f"{m}_mean"], row[f"{m}_std"] = a["mean"], a["std"]
        row["ci_low_mean"] = float(np.nanmean(g.ci_low))
        row["ci_high_mean"] = float(np.nanmean(g.ci_high))
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["source", "target", "arm", "k_shot"])
    tables = root / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    out.to_csv(tables / "rq2.csv", index=False)

    print("\n=== RQ2 recovery, balanced accuracy ===")
    print(out[["source", "target", "arm", "k_shot", "balanced_accuracy_mean",
               "balanced_accuracy_std", "n_seeds"]].to_string(index=False))
    print("\nThe drop is cross-SITE until the confound probe says otherwise "
          "(results/tables/confound_probe.csv).")
    if skipped:
        print(f"\nskipped {len(skipped)}; first few:")
        for s in skipped[:6]:
            print(f"  ! {s}")
    print(f"\nwrote {tables / 'rq2.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
