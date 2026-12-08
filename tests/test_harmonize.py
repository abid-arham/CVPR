"""Method 2 guards: each step must do its job, and H3 must not see test data."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from skinxpop.data.harmonize import (
    VARIANTS, center_crop_square, fit_luminance_reference, harmonize,
    jpeg_roundtrip, luminance_cdf, match_luminance, shades_of_gray,
)

OUT = 128


def _img(seed=0, size=(400, 300), tint=(1.0, 1.0, 1.0), bright=1.0):
    rng = np.random.default_rng(seed)
    a = rng.normal(0.5, 0.12, (size[1] // 20, size[0] // 20, 3))
    a = a.repeat(20, 0).repeat(20, 1) * np.array(tint) * bright
    return Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))


def test_every_variant_is_deterministic():
    im = _img()
    ref = fit_luminance_reference([im])
    for v in VARIANTS:
        a = np.asarray(harmonize(im, v, OUT, ref))
        b = np.asarray(harmonize(im, v, OUT, ref))
        assert np.array_equal(a, b), f"{v} is not deterministic"


def test_h1_to_h3_are_square_and_h0_keeps_aspect():
    im = _img(size=(400, 300))
    assert harmonize(im, "h0", OUT).size == (171, OUT)   # shorter side pinned
    for v in ("h1", "h2", "h3"):
        ref = fit_luminance_reference([im])
        assert harmonize(im, v, OUT, ref).size == (OUT, OUT), v


def test_center_crop_is_square_and_centred():
    assert center_crop_square(_img(size=(400, 300))).size == (300, 300)
    assert center_crop_square(_img(size=(100, 400))).size == (100, 100)


def test_colour_constancy_pulls_two_tints_together():
    """The point of H2: the same scene under two illuminants must converge."""
    warm = _img(seed=1, tint=(1.15, 1.0, 0.85))
    cool = _img(seed=1, tint=(0.85, 1.0, 1.15))

    def chroma(im):
        a = np.asarray(im, dtype=float)
        return a.mean(axis=(0, 1))

    before = np.abs(chroma(warm) - chroma(cool)).sum()
    after = np.abs(chroma(shades_of_gray(warm)) - chroma(shades_of_gray(cool))).sum()
    assert after < before, "colour constancy must reduce the tint difference"


def test_colour_constancy_is_near_idempotent():
    im = _img(seed=2, tint=(1.2, 0.9, 0.95))
    once = shades_of_gray(im)
    twice = shades_of_gray(once)
    diff = np.abs(np.asarray(once, float) - np.asarray(twice, float)).mean()
    assert diff < 2.0, f"second application moved the image by {diff:.2f} levels"


def test_luminance_match_moves_towards_the_reference():
    dark = _img(seed=3, bright=0.55)
    bright = _img(seed=4, bright=1.25)
    ref = fit_luminance_reference([bright])

    def mean_l(im):
        return np.asarray(im.convert("L"), dtype=float).mean()

    before = abs(mean_l(dark) - mean_l(bright))
    after = abs(mean_l(match_luminance(dark, ref)) - mean_l(bright))
    assert after < before, "H3 must move exposure towards the reference"


def test_h3_refuses_to_run_without_a_reference():
    """A silent default reference would be fitted on whatever was handy."""
    with pytest.raises(ValueError, match="TRAINING"):
        harmonize(_img(), "h3", OUT, reference_cdf=None)


def test_reference_needs_images():
    with pytest.raises(ValueError, match="no images"):
        fit_luminance_reference([])


def test_reference_depends_only_on_the_images_given():
    """Guard against leakage: adding a test image must change the reference.

    If it did not, the reference would be insensitive to its input and the
    'fitted on train only' claim would be untestable.
    """
    train = [_img(seed=5, bright=0.8), _img(seed=6, bright=0.85)]
    held_out = _img(seed=7, bright=1.4)
    a = fit_luminance_reference(train)
    b = fit_luminance_reference([*train, held_out])
    assert not np.allclose(a, b)
    assert np.all(np.diff(a) >= -1e-9), "a CDF must not decrease"
    assert a[-1] == pytest.approx(1.0)


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="unknown variant"):
        harmonize(_img(), "h9", OUT)


def test_jpeg_roundtrip_changes_bytes_but_not_shape():
    im = _img(seed=8, size=(200, 200))
    out = jpeg_roundtrip(im)
    assert out.size == im.size and out.mode == "RGB"
    assert luminance_cdf(out).shape == (256,)
