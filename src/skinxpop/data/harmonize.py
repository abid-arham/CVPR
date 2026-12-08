"""Acquisition harmonisation (Method 2, plan section "Method 2").

DermaCon is raw multi-device clinical photography at up to 3877 px. SkinDisNet
was cropped square, resized to 512 and re-encoded by its authors. Any
Bangladesh/India accuracy drop is therefore confounded with camera, framing
and compression, and no amount of careful splitting removes that.

These four steps make the two sets progressively more alike. Measuring the
confound probe and the transfer accuracy after each one says *which part* of
the acquisition difference carries the drop, rather than only that one exists.

    H0  native     resize only                     - baseline
    H1  geometry   square crop, 512 round-trip     - framing, aspect, resolution, compression
    H2  colour     H1 + Shades-of-Gray constancy   - illuminant, white balance
    H3  luminance  H2 + histogram match            - exposure, tone curve

H1 and H2 are strictly per-image, so they cannot leak. H3 needs a reference
histogram; `fit_luminance_reference` must be given source TRAINING images
only, and the result frozen before any test image is touched.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

VARIANTS = ("h0", "h1", "h2", "h3")
MID_SIZE = 512          # the size SkinDisNet's authors standardised on
MID_QUALITY = 92        # re-encode quality, applied to both datasets alike
N_BINS = 256


def center_crop_square(im: Image.Image) -> Image.Image:
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return im.crop((left, top, left + s, top + s))


def jpeg_roundtrip(im: Image.Image, quality: int = MID_QUALITY) -> Image.Image:
    """Re-encode through JPEG so both datasets carry the same compression history."""
    import io
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def shades_of_gray(im: Image.Image, p: int = 6) -> Image.Image:
    """Per-image colour constancy (Finlayson & Trezzi).

    Estimates the illuminant as the Minkowski p-norm of each channel and
    divides it out, so two photographs of the same lesion under different
    lighting land on the same colours. p=6 is the standard choice; p=1 is
    grey-world and p=inf is max-RGB.
    """
    a = np.asarray(im.convert("RGB"), dtype=np.float64)
    illum = np.power(np.power(a, p).mean(axis=(0, 1)), 1.0 / p)
    illum[illum == 0] = 1.0
    # Preserve overall brightness: scale so the illuminant has unit mean.
    a = a * (illum.mean() / illum)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def luminance_cdf(im: Image.Image) -> np.ndarray:
    hist = np.bincount(np.asarray(im.convert("L")).ravel(), minlength=N_BINS)
    total = hist.sum()
    return np.cumsum(hist) / total if total else np.zeros(N_BINS)


def fit_luminance_reference(images) -> np.ndarray:
    """Average luminance CDF over a set of images. TRAINING IMAGES ONLY."""
    acc = np.zeros(N_BINS, dtype=np.float64)
    n = 0
    for im in images:
        acc += luminance_cdf(im)
        n += 1
    if n == 0:
        raise ValueError("no images given: a luminance reference cannot be fitted")
    return acc / n


def match_luminance(im: Image.Image, reference_cdf: np.ndarray) -> Image.Image:
    """Map this image's luminance onto the reference CDF, keeping hue.

    Works on the L channel of LAB so colour is not re-tinted; only exposure
    and the tone curve move.
    """
    lab = im.convert("RGB").convert("LAB")
    chans = list(lab.split())
    src = np.asarray(chans[0])
    src_cdf = luminance_cdf(Image.fromarray(src, mode="L"))
    lut = np.interp(src_cdf, reference_cdf, np.arange(N_BINS))
    mapped = np.clip(lut, 0, N_BINS - 1).astype(np.uint8)[src]
    chans[0] = Image.fromarray(mapped, mode="L")
    return Image.merge("LAB", chans).convert("RGB")


def harmonize(im: Image.Image, variant: str, out_size: int,
              reference_cdf: np.ndarray | None = None) -> Image.Image:
    """Apply one harmonisation step and resize to the cache size."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    im = im.convert("RGB")

    if variant == "h0":
        # Shorter side to out_size, aspect kept: the plain cache.
        w, h = im.size
        scale = out_size / min(w, h)
        return im.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                         Image.LANCZOS)

    im = center_crop_square(im).resize((MID_SIZE, MID_SIZE), Image.LANCZOS)
    im = jpeg_roundtrip(im)
    if variant in ("h2", "h3"):
        im = shades_of_gray(im)
    if variant == "h3":
        if reference_cdf is None:
            raise ValueError("h3 needs a luminance reference fitted on source "
                             "TRAINING images only")
        im = match_luminance(im, reference_cdf)
    return im.resize((out_size, out_size), Image.LANCZOS)
