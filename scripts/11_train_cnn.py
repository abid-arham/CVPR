#!/usr/bin/env python3
"""Fine-tune one CNN on one fold (CLAUDE.md Phase 3).

    python scripts/11_train_cnn.py --model mobilenetv3_large_100 \
        --dataset dermacon --mode grouped --seed 0 --fold 0
    python scripts/11_train_cnn.py ... --epochs 1 --limit 64   # smoke test

Thin wrapper. The loop lives in `src/skinxpop/train.py`, so a Kaggle notebook
holds no logic (CLAUDE.md Phase 3.4).

Resumable by construction: the checkpoint directory is keyed by run_id, so
re-running the same command after a disconnect continues from `last.pt`
instead of starting again.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.data.dataset import build_loaders  # noqa: E402
from skinxpop.data.splits import read_split  # noqa: E402
from skinxpop.eval.metrics import bootstrap_ci_over_groups  # noqa: E402
from skinxpop.data.dataset import AUG_STRENGTHS  # noqa: E402
from skinxpop.models.cnn import (  # noqa: E402
    MODELS, build_model, count_parameters, recipe_tag,
)
from skinxpop.train import TrainConfig, fit, save_logits  # noqa: E402
from skinxpop.utils.io import (  # noqa: E402
    append_jsonl, config_hash, git_commit, load_config, repo_root,
)
from skinxpop.utils.seed import set_seed  # noqa: E402


def trim(split_df: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Cap each split at `limit` rows, for a smoke test only.

    GroupBy.head() rather than groupby().apply(): newer pandas excludes the
    grouping column from the frame handed to apply(), so the result came back
    without its `split` column and every later lookup failed.
    """
    return (split_df.groupby("split", group_keys=False)
            .head(limit).reset_index(drop=True))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mobilenetv3_large_100", choices=MODELS)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--mode", default="grouped", choices=["grouped", "leaky"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--variant", default="h0")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="smoke test only")
    ap.add_argument("--drop-rate", type=float, default=None,
                    help="dropout before the classifier. Changes the recipe, "
                         "so the run_id gets a suffix and the result lands in "
                         "its own file.")
    ap.add_argument("--aug", choices=AUG_STRENGTHS, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="a timing run. Suffixes the run_id so it cannot "
                         "collide with a real fold, and marks the record so "
                         "no table can read it as a result.")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = repo_root()
    tr = cfg["train"]
    epochs = args.epochs or tr["epochs"]
    batch = args.batch_size or tr["batch_size"]
    drop_rate = (tr.get("drop_rate", 0.0) if args.drop_rate is None
                 else args.drop_rate)
    aug = args.aug or tr.get("aug", "mild")
    tag = recipe_tag(drop_rate, aug)

    cache_root = root / "cache" / "images" / args.variant
    if not cache_root.is_dir():
        print(f"{cache_root} missing - run scripts/03b_build_resize_cache.py")
        return 1

    prefix = "leaky_" if args.mode == "leaky" else ""
    split_file = (root / cfg["paths"]["splits"] /
                  f"{prefix}{args.dataset}_{args.mode}_seed{args.seed}"
                  f"_fold{args.fold}.csv")
    if not split_file.exists():
        print(f"missing split {split_file.name} - run scripts/03_make_splits.py")
        return 1

    meta = pd.read_csv(root / cfg["paths"]["metadata"], dtype=str).fillna("")
    split_df = read_split(split_file)
    if args.limit:
        split_df = trim(split_df, args.limit)

    # The tag is empty for the baseline recipe, so every run_id already on
    # disk keeps its name and Phase H still recognises it as done.
    # A timing run trains for one epoch on a real fold, so its score is
    # meaningless. Without a distinct run_id it would write to the real
    # fold's logits file, Phase H would then skip that fold as "done", and a
    # one-epoch model would enter rq1.csv as a finished result.
    run_id = (f"{args.model}_{args.dataset}_{args.mode}_{args.variant}"
              f"_s{args.seed}_f{args.fold}{tag}{'_smoke' if args.smoke else ''}")
    set_seed(args.seed)

    loaders, space, notes = build_loaders(
        split_df, meta, cache_root, img_size=cfg["img_size"],
        batch_size=batch, num_workers=args.num_workers, seed=args.seed,
        aug=aug)
    frames = {k: v[1] for k, v in loaders.items()}
    for n in notes:
        print(f"  note: {n}")
    print(f"=== {run_id} ===")
    print(f"  classes {len(space)}: {space.classes}")
    print(f"  train {len(frames['train'])}  val {len(frames['val'])}  "
          f"test {len(frames['test'])}  "
          f"test groups {frames['test']['group_id'].nunique()}")

    model = build_model(args.model, len(space),
                        pretrained=not args.no_pretrained, drop_rate=drop_rate)
    print(f"  params {count_parameters(model)}")
    print(f"  recipe drop_rate={drop_rate} aug={aug}"
          f"{'  (baseline)' if not tag else f'  tag={tag}'}")

    tc = TrainConfig(epochs=epochs, lr_head=tr["lr_head"],
                     lr_backbone=tr["lr_backbone"], wd=tr["wd"],
                     patience=tr["patience"])
    result = fit(model, loaders, frames, space, tc, run_id,
                 ckpt_dir=root / "checkpoints" / run_id,
                 log_path=root / "results" / "train_logs" / f"{run_id}.jsonl",
                 resume=not args.no_resume)

    save_logits(result, root / "results" / "logits" / f"{run_id}.npz")
    L = result["logits"]
    _, lo, hi = bootstrap_ci_over_groups(L["y_true"], L["logits"].argmax(1),
                                         L["groups"], seed=args.seed)

    rec = {k: v for k, v in result.items() if k not in ("logits", "history")}
    rec.update({"rq": "rq1", "model": args.model, "dataset": args.dataset,
                "mode": args.mode, "variant": args.variant, "seed": args.seed,
                "fold": args.fold, "split_file": split_file.name,
                "git_commit": git_commit(), "config_hash": config_hash(cfg),
                "ci_low": lo, "ci_high": hi, "epochs_cfg": epochs,
                "limit": args.limit, "smoke": bool(args.smoke),
                "drop_rate": drop_rate, "aug": aug,
                "recipe": tag or "baseline"})
    append_jsonl(rec, root / "results" / "runs.jsonl")

    print(f"  TEST balanced_accuracy={result['balanced_accuracy']:.4f} "
          f"[{lo:.4f},{hi:.4f}]  macro_f1={result['macro_f1']:.4f}")
    print(f"  wrote results/logits/{run_id}.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
