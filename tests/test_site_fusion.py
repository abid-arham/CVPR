"""Phase 8: the body-site method and the statistics that judge it."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sf", ROOT / "scripts/12_run_site_fusion.py")
sf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sf)

CFG = sf.load_yaml(ROOT / "configs/body_site_map.yaml")


def test_an_unapproved_grouping_is_refused():
    with pytest.raises(SystemExit):
        sf.region_lookup({**CFG, "status": "proposed"})


def test_labels_a_pattern_match_once_got_wrong():
    """"Forearm" contains "ear", and a pilot filed it under the head."""
    look = sf.region_lookup(CFG)
    for (ds, lab), regions in look.items():
        if "forearm" in lab.lower():
            assert "arm" in regions and "head_face" not in regions
    with pytest.raises(KeyError):
        sf.regions_of("dermacon", "No Such Place", look)


def test_site_table_is_a_distribution_per_class_and_splits_shared_photos():
    t = np.exp(sf.site_table([["a"], ["a", "b"]], [0, 0], ["a", "b"]))
    assert np.allclose(t.sum(axis=0), 1)
    assert np.allclose(t[:, 0], [2.5 / 4, 1.5 / 4])     # 1+1+0.5 and 1+0.5
    assert np.allclose(t[:, 1], 0.5)                    # unseen class: flat


def test_weight_follows_the_evidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    flat = np.zeros((400, 4))
    good = np.eye(4)[y] + rng.normal(0, 0.5, (400, 4))
    noise = rng.normal(0, 1, (400, 4))
    assert sf.fit_weight(flat, 1.0, good, y) > 1
    assert sf.fit_weight(good * 3, 1.0, noise, y) < 0.3
    assert np.allclose(sf.fuse(good, 2.0, noise, 0.0), sf.softmax(good / 2.0))


def test_patient_average_shares_one_answer_and_keeps_order():
    p = np.array([[1.0, 0], [0, 1.0], [0.2, 0.8]])
    out = sf.per_patient(p, ["x", "y", "x"])
    assert np.allclose(out, [[0.6, 0.4], [0, 1], [0.6, 0.4]])


def test_bootstrap_with_equal_weights_is_the_plain_score():
    rng = np.random.default_rng(1)
    y = np.tile(np.arange(4), 30)
    files = [{"y": y, "groups": np.repeat(np.arange(40), 3).astype(str),
              "zero__image": rng.random((120, 4))} for _ in range(3)]
    groups = sorted(set(files[0]["groups"]))
    hit, tot = sf.boot_counts(files, "zero", "image", groups)
    want = np.mean([sf.compute_metrics(y, f["zero__image"].argmax(1))["balanced_accuracy"]
                    for f in files])
    assert np.isclose(sf.boot_bal_acc(hit, tot, np.ones((1, 40)))[0], want)
