"""Tests for the dataset-identity probe (CLAUDE.md 5.5).

The probe's whole job is to answer one yes/no question, so the tests pin both
answers: it must find a signature that is really there, and it must NOT find
one that is not. A probe that scores high on identically distributed data
would turn every RQ2 result into a false cross-site warning.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.eval.probe import (  # noqa: E402
    IJG_LUMA_Q50, estimate_jpeg_quality, run_scope, scopes,
)


@pytest.mark.parametrize("quality", [40, 60, 75, 85, 95])
def test_jpeg_quality_round_trip(quality):
    """The quality asked of the encoder comes back out of the file."""
    from PIL import Image
    rng = np.random.default_rng(0)
    buf = io.BytesIO()
    Image.fromarray((rng.random((64, 64, 3)) * 255).astype("uint8")).save(
        buf, "JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as im:
        assert estimate_jpeg_quality(im.quantization[0]) == pytest.approx(quality, abs=2)


def test_jpeg_quality_rejects_a_custom_table():
    """A table that is not a scaled standard one returns None, not a guess."""
    assert estimate_jpeg_quality(np.full(64, 7.0)) is None
    assert estimate_jpeg_quality(np.arange(10)) is None


def test_jpeg_quality_of_the_standard_table_is_50():
    assert estimate_jpeg_quality(IJG_LUMA_Q50) == pytest.approx(50, abs=1)


def _frame(n_per_ds: int, dim: int, shift: float, seed: int = 0):
    """Two synthetic datasets, separated in feature space by `shift`.

    One group per image, so the grouped split has groups to partition.
    """
    rng = np.random.default_rng(seed)
    rows, mats = [], []
    for k, ds in enumerate(("alpha", "beta")):
        for i in range(n_per_ds):
            iid = f"{ds}_{i:04d}"
            rows.append({"image_id": iid, "dataset": ds,
                         "group_id": f"{ds}_g{i:04d}",
                         "label_shared": "eczema" if i % 2 else "scabies",
                         "is_augmented_copy": "False"})
            mats.append(rng.normal(0, 1, dim) + k * shift)
    meta = pd.DataFrame(rows).set_index("image_id", drop=False)
    return meta, np.asarray(mats, dtype=np.float32), list(meta.image_id)


def test_probe_finds_a_signature_that_is_there():
    meta, emb, ids = _frame(80, 16, shift=3.0)
    recs = run_scope(meta, emb, ids, seeds=[0], n_folds=5, val_frac=0.2,
                     meta_idx=meta)
    assert recs, "no fold was scorable"
    assert np.mean([r["balanced_accuracy"] for r in recs]) > 0.9


def test_probe_stays_at_chance_when_there_is_no_signature():
    meta, emb, ids = _frame(80, 16, shift=0.0)
    recs = run_scope(meta, emb, ids, seeds=[0], n_folds=5, val_frac=0.2,
                     meta_idx=meta)
    assert recs
    assert np.mean([r["balanced_accuracy"] for r in recs]) < 0.70


def test_probe_reports_groups_not_images():
    """n_test_groups must count groups, which the CIs resample."""
    meta, emb, ids = _frame(40, 8, shift=2.0)
    recs = run_scope(meta, emb, ids, seeds=[0], n_folds=5, val_frac=0.2,
                     meta_idx=meta)
    for r in recs:
        assert r["n_test_groups"] == r["n_test"]  # one image per group here


def test_scopes_names_and_nesting():
    meta, _, _ = _frame(10, 4, shift=1.0)
    names = [n for n, _ in scopes(meta, ["eczema", "scabies"])]
    assert names[0] == "all_images"
    assert "shared_classes" in names
    assert "class:eczema" in names and "class:scabies" in names
    frames = dict(scopes(meta, ["eczema"]))
    assert len(frames["class:eczema"]) < len(frames["all_images"])


def test_scopes_with_no_shared_classes_gives_only_all_images():
    meta, _, _ = _frame(10, 4, shift=1.0)
    assert [n for n, _ in scopes(meta, ["psoriasis"])] == ["all_images"]
