"""Train/val/test splits (CLAUDE.md Phase 2).

Three kinds, and the difference between the first two is the entire point of
RQ1:

  * `grouped`  - partitions by `group_id`, so no patient and no duplicate ever
    straddles the train/test boundary. This is the only honest protocol.
  * `leaky`    - partitions by image, augmented copies included, so a test
    image's siblings sit in training. This is the CONTROL. Its files are named
    `leaky_*` so they can never be mistaken for a real split.
  * `cross`    - source dataset trains, target dataset is halved into an
    adaptation pool and a test set, by group. This is RQ2.

Two rules are enforced everywhere:

1. Augmented copies appear in TRAIN ONLY. They share their source's group, so
   they cannot leak, but counting generated images as test evidence would
   inflate the test set with material that is not new observation.
2. A class absent from train is dropped from test and logged, never silently
   scored as zero.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

AUG_TRUE = "True"


def _usable(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    out = df[(df[label_col].astype(str) != "") & (df["group_id"].astype(str) != "")]
    return out.reset_index(drop=True)


def _is_aug(df: pd.DataFrame) -> np.ndarray:
    return (df["is_augmented_copy"].astype(str) == AUG_TRUE).to_numpy()


def _drop_unseen_classes(assign: pd.DataFrame, label_by_id: dict,
                         notes: list[str]) -> pd.DataFrame:
    """Remove val/test rows whose class never appears in train.

    Labels are looked up by image_id, not by position: `assign` has already
    had rows removed by the augmentation rule, so its index no longer lines up
    with the frame the labels came from.
    """
    labels = assign["image_id"].map(label_by_id)
    train_classes = set(labels[assign["split"] == "train"])
    for part in ("val", "test"):
        mask = (assign["split"] == part) & (~labels.isin(train_classes))
        if mask.any():
            lost = sorted(set(labels[mask].dropna()))
            notes.append(f"dropped {int(mask.sum())} {part} rows: classes absent "
                         f"from train {lost}")
            assign = assign[~mask]
            labels = labels[~mask]
    return assign


def grouped_split(df: pd.DataFrame, label_col: str, n_folds: int, val_frac: float,
                  seed: int, fold: int) -> tuple[pd.DataFrame, list[str]]:
    """Group-disjoint train/val/test for one fold. Returns (assignment, notes)."""
    d = _usable(df, label_col)
    notes: list[str] = []
    y, g = d[label_col].to_numpy(), d["group_id"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    train_val_idx, test_idx = list(sgkf.split(d, y, g))[fold]

    # Carve validation out of the remaining GROUPS, never the remaining rows.
    inner_n = max(2, int(round(1.0 / val_frac)))
    sub = d.iloc[train_val_idx]
    inner = StratifiedGroupKFold(n_splits=inner_n, shuffle=True, random_state=seed)
    tr_rel, va_rel = next(iter(inner.split(sub, sub[label_col], sub["group_id"])))
    train_idx = train_val_idx[tr_rel]
    val_idx = train_val_idx[va_rel]

    split = np.empty(len(d), dtype=object)
    split[train_idx], split[val_idx], split[test_idx] = "train", "val", "test"
    assign = pd.DataFrame({"image_id": d["image_id"], "split": split})

    # Rule 1: generated copies are training material only.
    aug = _is_aug(d)
    n_dropped = int((aug & (assign["split"] != "train")).sum())
    if n_dropped:
        notes.append(f"dropped {n_dropped} augmented copies from val/test "
                     "(generated images are not test evidence)")
    assign = assign[~(aug & (assign["split"] != "train"))]

    assign = _drop_unseen_classes(assign, dict(zip(d["image_id"], d[label_col])), notes)
    return assign.reset_index(drop=True), notes


def leaky_split(df: pd.DataFrame, label_col: str, n_folds: int, val_frac: float,
                seed: int, fold: int) -> tuple[pd.DataFrame, list[str]]:
    """RQ1 CONTROL. Splits by image, keeps augmented copies everywhere.

    This is deliberately unsound. It exists only to measure how much optimism
    the unsound protocol buys.
    """
    d = _usable(df, label_col)
    notes = ["CONTROL SPLIT - leaks by construction. Never report as a result."]
    y = d[label_col].to_numpy()

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    train_val_idx, test_idx = list(skf.split(d, y))[fold]
    sub = d.iloc[train_val_idx]
    inner_n = max(2, int(round(1.0 / val_frac)))
    inner = StratifiedKFold(n_splits=inner_n, shuffle=True, random_state=seed)
    tr_rel, va_rel = next(iter(inner.split(sub, sub[label_col])))

    split = np.empty(len(d), dtype=object)
    split[train_val_idx[tr_rel]] = "train"
    split[train_val_idx[va_rel]] = "val"
    split[test_idx] = "test"
    assign = pd.DataFrame({"image_id": d["image_id"], "split": split})
    assign = _drop_unseen_classes(assign, dict(zip(d["image_id"], d[label_col])), notes)
    return assign.reset_index(drop=True), notes


def cross_dataset_split(df: pd.DataFrame, source: str, target: str, classes,
                        val_frac: float, adapt_frac: float,
                        seed: int) -> tuple[pd.DataFrame, list[str]]:
    """RQ2. Source trains; target is halved by group into adaptation and test."""
    notes: list[str] = []
    d = _usable(df[df["label_shared"].isin(list(classes))], "label_shared")

    src = d[d["dataset"] == source]
    tgt = d[d["dataset"] == target]
    if src.empty or tgt.empty:
        raise ValueError(f"empty side: source={len(src)} target={len(tgt)}")

    inner_n = max(2, int(round(1.0 / val_frac)))
    inner = StratifiedGroupKFold(n_splits=inner_n, shuffle=True, random_state=seed)
    tr_rel, va_rel = next(iter(inner.split(src, src["label_shared"], src["group_id"])))
    split_src = np.empty(len(src), dtype=object)
    split_src[tr_rel], split_src[va_rel] = "train", "val"

    # Halve the TARGET by group, stratified by class.
    n_half = max(2, int(round(1.0 / adapt_frac)))
    halver = StratifiedGroupKFold(n_splits=n_half, shuffle=True, random_state=seed)
    adapt_rel, test_rel = next(iter(halver.split(tgt, tgt["label_shared"],
                                                 tgt["group_id"])))
    split_tgt = np.empty(len(tgt), dtype=object)
    split_tgt[adapt_rel], split_tgt[test_rel] = "adapt", "test"

    assign = pd.concat([
        pd.DataFrame({"image_id": src["image_id"].to_numpy(), "split": split_src}),
        pd.DataFrame({"image_id": tgt["image_id"].to_numpy(), "split": split_tgt}),
    ], ignore_index=True)

    # Generated copies are training/adaptation material only.
    aug_map = dict(zip(d["image_id"], _is_aug(d)))
    is_aug = assign["image_id"].map(aug_map).fillna(False).to_numpy()
    n_dropped = int((is_aug & (assign["split"] == "test")).sum())
    if n_dropped:
        notes.append(f"dropped {n_dropped} augmented copies from the target test set")
    assign = assign[~(is_aug & (assign["split"] == "test"))]

    lab = dict(zip(d["image_id"], d["label_shared"]))
    labels = assign["image_id"].map(lab)
    train_classes = set(labels[assign["split"] == "train"])
    missing = set(labels[assign["split"] == "test"]) - train_classes
    if missing:
        notes.append(f"dropped test classes absent from source train: {sorted(missing)}")
        assign = assign[~labels.isin(missing) | (assign["split"] != "test")]
    return assign.reset_index(drop=True), notes


def write_split(assign: pd.DataFrame, path, header: dict, notes) -> None:
    """Write a split CSV with a provenance header of `# key: value` comments."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for k, v in header.items():
            fh.write(f"# {k}: {v}\n")
        for n in notes:
            fh.write(f"# note: {n}\n")
        assign.to_csv(fh, index=False)


def read_split(path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")
