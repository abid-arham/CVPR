"""RQ2 sampling and the RQ3 rows built from it."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name[:2], ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rq2, rq3 = _script("06_run_rq2.py"), _script("07_run_rq3.py")


@pytest.fixture
def pool():
    """12 patients per class: 3 originals and 21 augmented copies each."""
    return pd.DataFrame([
        {"image_id": f"{c}{p}_{i}", "group_id": f"{c}{p}", "label_shared": c,
         "is_augmented_copy": str(i >= 3)}
        for c in "ab" for p in range(12) for i in range(24)])


@pytest.mark.parametrize("k", [5, 10, 20])
def test_k_shot_draws_originals_from_as_many_patients_as_possible(pool, k):
    """Whole-patient sampling once made 20 images mean copies of one person."""
    s = rq2.sample_k_by_group(pool, k, seed=0)
    assert (s.is_augmented_copy == "False").all()
    assert (s.groupby("label_shared").size() == k).all()
    assert (s.groupby("label_shared").group_id.nunique() == min(k, 12)).all()
    assert s.image_id.is_unique


def test_k_shot_samples_are_nested_and_a_short_class_gives_all_it_has(pool):
    small, big = (set(rq2.sample_k_by_group(pool, k, 3).image_id) for k in (5, 20))
    assert small < big
    assert len(rq2.sample_k_by_group(pool, 999, 0)) == 2 * 12 * 3


def test_ceiling_validation_shares_no_patient_and_holds_no_copy(pool):
    fit, val = rq2.hold_out_groups(pool, seed=0)
    assert not set(fit.group_id) & set(val.group_id)
    assert len(val) and (val.is_augmented_copy == "False").all()


def test_transfer_rows_keep_their_direction_and_scope():
    base = {"rq": "rq2", "k_shot": 0}
    m = rq3.run_meta([
        {**base, "run_id": "x", "source": "s", "target": "t", "arm": "source_plus_k"},
        {**base, "run_id": "u", "source": "t", "target": "t", "arm": "target_upper_bound"},
        {"run_id": "r", "rq": "rq1", "dataset": "t", "mode": "grouped"}])
    assert (m["x"]["scope"], m["x"]["dataset"], m["x"]["mode"]) == \
        ("cross_site", "t", "source_plus_k")
    assert m["u"]["scope"] == m["r"]["scope"] == "in_domain"


def test_k_shot_temperature_uses_target_images_and_never_the_test_set(tmp_path):
    from skinxpop.utils.io import load_logits
    f = tmp_path / "z.npz"
    np.savez(f, logits=np.zeros((3, 2)), y_true=np.array(["a", "b", "a"]),
             classes=np.array(["a", "b"]),
             val_logits=np.ones((2, 2)), val_y=np.array(["a", "b"]),
             kshot10_logits=np.full((2, 2), 10.), kshot10_y=np.array(["b", "a"]),
             kshot5_logits=np.full((1, 2), 5.), kshot5_y=np.array(["b"]))
    sets = rq3.temperature_sets(load_logits(f))
    assert [s[0] for s in sets] == ["validation", "kshot5", "kshot10"]
    assert sets[2][1][0, 0] == 10 and sets[2][2].tolist() == [1, 0]


def test_a_real_run_is_not_dropped_for_an_older_timing_run_of_the_same_name():
    assert rq3.timing_runs([
        {"run_id": "real", "limit": 24}, {"run_id": "real", "limit": None},
        {"run_id": "t", "limit": 16}, {"run_id": "s", "smoke": True}]) == {"t", "s"}
