"""CLAUDE.md §8 gate: these must pass before any training runs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skinxpop.data.splits import (
    cross_dataset_split, grouped_split, leaky_split, read_split, write_split,
)

N_FOLDS, VAL_FRAC, ADAPT_FRAC = 5, 0.15, 0.5


def _frame(n_groups=60, per_group=3, n_classes=4, dataset="ds", aug_per=2, seed=0):
    """Synthetic metadata: every group has one class and several images."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        cls = f"c{g % n_classes}"
        for k in range(per_group):
            rows.append({"image_id": f"{dataset}_{g:03d}_{k}", "dataset": dataset,
                         "group_id": f"{dataset}_g{g:03d}", "label_native": cls,
                         "label_shared": cls, "is_augmented_copy": "False",
                         "patient_id": f"P{g:03d}"})
            for a in range(aug_per):
                rows.append({"image_id": f"{dataset}_{g:03d}_{k}_a{a}",
                             "dataset": dataset, "group_id": f"{dataset}_g{g:03d}",
                             "label_native": cls, "label_shared": cls,
                             "is_augmented_copy": "True", "patient_id": f"P{g:03d}"})
    rng.shuffle(rows)
    return pd.DataFrame(rows)


def _groups_of(df, assign, part):
    ids = set(assign.loc[assign.split == part, "image_id"])
    return set(df.loc[df.image_id.isin(ids), "group_id"])


# --- the four assertions CLAUDE.md §8 requires ------------------------------

@pytest.mark.parametrize("fold", range(N_FOLDS))
def test_grouped_split_is_group_disjoint(fold):
    df = _frame()
    assign, _ = grouped_split(df, "label_native", N_FOLDS, VAL_FRAC, seed=0, fold=fold)
    tr, va, te = (_groups_of(df, assign, p) for p in ("train", "val", "test"))
    assert tr & va == set(), "a group appears in both train and val"
    assert tr & te == set(), "a group appears in both train and test"
    assert va & te == set(), "a group appears in both val and test"
    assert tr and va and te, "a split part is empty"


def test_every_test_class_exists_in_train():
    df = _frame()
    for fold in range(N_FOLDS):
        assign, _ = grouped_split(df, "label_native", N_FOLDS, VAL_FRAC, 0, fold)
        lab = dict(zip(df.image_id, df.label_native))
        tr = {lab[i] for i in assign.loc[assign.split == "train", "image_id"]}
        te = {lab[i] for i in assign.loc[assign.split == "test", "image_id"]}
        assert te <= tr, f"fold {fold}: test classes {te - tr} are not in train"


def test_leaky_control_really_does_leak():
    """Sanity check on the control. If it stops leaking, RQ1 measures nothing."""
    df = _frame()
    assign, notes = leaky_split(df, "label_native", N_FOLDS, VAL_FRAC, 0, fold=0)
    tr, te = (_groups_of(df, assign, p) for p in ("train", "test"))
    assert tr & te, "the leaky control must leak groups across train/test"
    assert any("CONTROL" in n for n in notes)


def test_cross_dataset_pool_and_test_are_disjoint():
    df = pd.concat([_frame(dataset="src", n_groups=60, seed=1),
                    _frame(dataset="tgt", n_groups=60, seed=2)], ignore_index=True)
    assign, _ = cross_dataset_split(df, "src", "tgt", ["c0", "c1", "c2", "c3"],
                                    VAL_FRAC, ADAPT_FRAC, seed=0)
    adapt, test = (_groups_of(df, assign, p) for p in ("adapt", "test"))
    assert adapt and test
    assert adapt & test == set(), "adaptation pool and test share a group"
    src_tr = _groups_of(df, assign, "train")
    assert src_tr & test == set(), "source train and target test share a group"


# --- the augmentation rule --------------------------------------------------

def test_augmented_copies_are_training_material_only():
    df = _frame()
    assign, _ = grouped_split(df, "label_native", N_FOLDS, VAL_FRAC, 0, fold=0)
    aug = set(df.loc[df.is_augmented_copy == "True", "image_id"])
    for part in ("val", "test"):
        held = set(assign.loc[assign.split == part, "image_id"]) & aug
        assert not held, f"{len(held)} augmented copies leaked into {part}"
    assert set(assign.loc[assign.split == "train", "image_id"]) & aug


def test_cross_dataset_test_has_no_augmented_copies():
    df = pd.concat([_frame(dataset="src", seed=1), _frame(dataset="tgt", seed=2)],
                   ignore_index=True)
    assign, _ = cross_dataset_split(df, "src", "tgt", ["c0", "c1", "c2", "c3"],
                                    VAL_FRAC, ADAPT_FRAC, seed=0)
    aug = set(df.loc[df.is_augmented_copy == "True", "image_id"])
    assert not set(assign.loc[assign.split == "test", "image_id"]) & aug


# --- determinism and provenance --------------------------------------------

def test_same_seed_same_split_different_seed_differs():
    df = _frame()
    a, _ = grouped_split(df, "label_native", N_FOLDS, VAL_FRAC, 0, 0)
    b, _ = grouped_split(df, "label_native", N_FOLDS, VAL_FRAC, 0, 0)
    c, _ = grouped_split(df, "label_native", N_FOLDS, VAL_FRAC, 7, 0)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c), "different seeds must give different splits"


def test_folds_cover_every_group_exactly_once():
    df = _frame()
    seen = []
    for fold in range(N_FOLDS):
        assign, _ = grouped_split(df, "label_native", N_FOLDS, VAL_FRAC, 0, fold)
        seen.extend(_groups_of(df, assign, "test"))
    assert len(seen) == len(set(seen)), "a group is tested in more than one fold"
    assert set(seen) == set(df.group_id), "some group is never tested"


def test_split_file_roundtrip_keeps_header_out_of_the_data(tmp_path):
    df = _frame()
    assign, notes = grouped_split(df, "label_native", N_FOLDS, VAL_FRAC, 0, 0)
    p = tmp_path / "grouped_seed0_fold0.csv"
    write_split(assign, p, {"seed": 0, "fold": 0, "mode": "grouped"}, notes)
    back = read_split(p)
    assert list(back.columns) == ["image_id", "split"]
    assert len(back) == len(assign)
    assert p.read_text().startswith("# seed: 0")
