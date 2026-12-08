"""The dataset-identity probe and the image statistics beside it.

CLAUDE.md 5.5 asks a question that decides how RQ2 may be worded: if a linear
probe on frozen DINOv2 features can name which dataset an image came from,
then the India-Bangladesh drop is a cross-SITE result (camera, lighting,
compression, labelling protocol) and not a population result.

The probe is deliberately the same estimator used for the diagnosis task, on
the same grouped splits. Only the label changes. Anything else would make the
two numbers incomparable.

`estimate_jpeg_quality` reads the encoder's quality setting back out of a
file's quantisation table. That is the cleanest single acquisition fingerprint
available without pixel statistics, and it needs no decoding.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.splits import grouped_split
from ..models.dino_probe import DinoProbe, build_matrix
from ..utils.io import image_path
from ..utils.seed import set_seed
from .metrics import bootstrap_ci_over_groups, compute_metrics

LABEL_COL = "dataset"
STATS_SAMPLE = 400          # raw files opened per dataset for compression stats
MIN_PER_SIDE = 30           # below this a scope is reported but marked unreliable

# Annex K luminance table of the JPEG standard, at quality 50.
IJG_LUMA_Q50 = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
], dtype=float)


def estimate_jpeg_quality(table) -> float | None:
    """Recover the quality setting that produced a luminance quant table.

    The encoder scales the standard table by a factor fixed by the quality
    number, so the scale can be read back off. Returns None when the table is
    not a scaled standard one (a custom encoder, or not a JPEG).
    """
    t = np.asarray(table, dtype=float)
    if t.size != 64:
        return None
    best, best_err = None, np.inf
    for q in range(1, 101):
        scale = 5000.0 / q if q < 50 else 200.0 - 2 * q
        ref = np.clip(np.floor((IJG_LUMA_Q50 * scale + 50) / 100), 1, 255)
        err = float(np.abs(ref - t).mean())
        if err < best_err:
            best, best_err = q, err
    return float(best) if best_err < 2.0 else None


def luminance_stats(cache_root: Path, sub: pd.DataFrame) -> dict:
    """Mean and spread of image luminance, read from the resize cache.

    The cache is used because it is small and already on disk. Resizing
    changes resolution, not average brightness, so the number is still a fact
    about how the photograph was lit and exposed.
    """
    from PIL import Image
    vals = []
    for p in sub["path"]:
        f = cache_root / p
        if not f.exists():
            continue
        with Image.open(f) as im:
            vals.append(float(np.asarray(im.convert("L"), dtype=np.float32).mean()))
    if not vals:
        return {"n_luma": 0, "luma_mean": np.nan, "luma_sd": np.nan}
    v = np.array(vals)
    return {"n_luma": len(v), "luma_mean": float(v.mean()),
            "luma_sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}


def compression_stats(cfg, sub: pd.DataFrame, seed: int = 0) -> dict:
    """Bytes per pixel, format and recovered JPEG quality, on a sample.

    Opening a header does not decode the image, so this stays cheap even on
    the 3,800 x 3,300 DermaCon originals.
    """
    from PIL import Image
    rng = np.random.default_rng(seed)
    take = sub if len(sub) <= STATS_SAMPLE else sub.iloc[
        rng.choice(len(sub), STATS_SAMPLE, replace=False)]
    bpp, qual, fmts = [], [], {}
    for p in take["path"]:
        f = image_path(cfg, p)
        if not f.exists():
            continue
        try:
            with Image.open(f) as im:
                fmts[im.format] = fmts.get(im.format, 0) + 1
                npx = max(im.width * im.height, 1)
                bpp.append(f.stat().st_size / npx)
                tables = getattr(im, "quantization", None) or {}
                if 0 in tables:
                    q = estimate_jpeg_quality(tables[0])
                    if q is not None:
                        qual.append(q)
        except Exception:
            continue
    return {"n_sampled": len(bpp),
            "bytes_per_pixel": float(np.mean(bpp)) if bpp else np.nan,
            "jpeg_quality_median": float(np.median(qual)) if qual else np.nan,
            "n_quality_read": len(qual),
            "formats": ";".join(f"{k}:{v}" for k, v in sorted(fmts.items()))}


def image_stats_table(cfg, meta: pd.DataFrame, root: Path, variant: str) -> pd.DataFrame:
    cache_root = root / "cache" / "images" / variant
    rows = []
    for ds, sub in meta.groupby("dataset"):
        w = pd.to_numeric(sub["width"], errors="coerce").dropna()
        h = pd.to_numeric(sub["height"], errors="coerce").dropna()
        row = {"dataset": ds, "country": sub["country"].iloc[0], "n_originals": len(sub),
               "width_median": float(w.median()) if len(w) else np.nan,
               "height_median": float(h.median()) if len(h) else np.nan,
               "width_min": float(w.min()) if len(w) else np.nan,
               "width_max": float(w.max()) if len(w) else np.nan,
               "n_distinct_sizes": int(len(set(zip(w, h))))}
        row.update(luminance_stats(cache_root, sub))
        row.update(compression_stats(cfg, sub))
        rows.append(row)
    return pd.DataFrame(rows)


def scopes(meta: pd.DataFrame, primary) -> list[tuple[str, pd.DataFrame]]:
    """(name, frame) pairs: all images, the shared classes, then each class."""
    out = [("all_images", meta)]
    shared = meta[meta["label_shared"].isin(primary)]
    if len(shared):
        out.append(("shared_classes", shared))
        for cls in sorted(set(shared["label_shared"])):
            out.append((f"class:{cls}", shared[shared["label_shared"] == cls]))
    return out


def run_scope(frame, emb, emb_ids, seeds, n_folds, val_frac, meta_idx):
    """Fit the probe on every seed and fold of one scope. Returns records."""
    recs = []
    for seed in seeds:
        for fold in range(n_folds):
            assign, _ = grouped_split(frame, LABEL_COL, n_folds, val_frac, seed, fold)
            part = {}
            for name in ("train", "val", "test"):
                ids = list(assign.loc[assign.split == name, "image_id"])
                X, found = build_matrix(emb, emb_ids, ids)
                kept = list(np.asarray(ids)[found]) if ids else []
                sub = meta_idx.loc[kept] if kept else meta_idx.iloc[:0]
                part[name] = (X, sub[LABEL_COL].to_numpy(), sub["group_id"].to_numpy())
            (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, gte) = (
                part["train"], part["val"], part["test"])
            if min(len(np.unique(ytr)), len(np.unique(yte))) < 2 or len(Xva) == 0:
                continue
            set_seed(seed)
            probe = DinoProbe(seed=seed).fit(Xtr, ytr, Xva, yva)
            pred = probe.predict(Xte)
            m = compute_metrics(yte, pred)
            _, lo, hi = bootstrap_ci_over_groups(yte, pred, gte, seed=seed)
            recs.append({"seed": seed, "fold": fold, "best_C": probe.best_C_,
                         "n_train": len(Xtr), "n_test": len(Xte),
                         "n_test_groups": int(len(np.unique(gte))),
                         "ci_low": lo, "ci_high": hi, **m})
    return recs
