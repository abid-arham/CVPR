"""Build and validate data/processed/metadata.csv (contract in CLAUDE.md §4)."""
from __future__ import annotations

from pathlib import Path

from .loaders import ScanResult, probe_image

COLUMNS = [
    "image_id", "path", "dataset", "country", "patient_id", "group_id",
    "label_raw", "label_shared", "label_native", "body_site",
    "fitzpatrick", "monk",
    "is_augmented_copy", "phash", "width", "height",
]

# Columns that must never be empty (CLAUDE.md §4).
REQUIRED_NONNULL = ["image_id", "path", "dataset", "label_raw"]


def compute_phash(path: Path) -> str:
    """64-bit perceptual hash as hex, or '' if unavailable/unreadable."""
    try:
        import imagehash
        from PIL import Image
    except ImportError:
        return ""
    try:
        with Image.open(path) as im:
            return str(imagehash.phash(im.convert("RGB")))
    except Exception:
        return ""


def _default_resolver(raw_root: Path):
    return lambda rel: Path(raw_root) / rel


def _phash_for(rel: str, abs_path: Path, with_phash: bool, info: dict,
               cache: dict[str, str]) -> str:
    if not with_phash or info["corrupt"]:
        return ""
    cached = cache.get(rel)
    return cached if cached else compute_phash(abs_path)


def build_metadata(scans: list[ScanResult], countries: dict[str, str],
                   raw_root: Path, with_phash: bool = True, progress=None,
                   resolver=None, phash_cache: dict[str, str] | None = None):
    """Assemble the metadata DataFrame. group_id/label_shared stay empty here:
    group_id is filled in Phase 1 (dedupe), label_shared after label-map approval.

    `resolver` maps a row's `path` to a file on this machine. It is required
    whenever a dataset's root is not `<raw_root>/<dataset>`; without it every
    image reads as missing and `phash`, `width` and `height` come out empty.

    `phash_cache` maps `path` to an already-computed hash. Hashing 22,551
    images takes about twenty minutes, and the hash depends only on the file,
    so a rebuild that only adds columns should not repeat it.
    """
    import pandas as pd

    resolve_path = resolver or _default_resolver(raw_root)
    cache = phash_cache or {}
    n_reused = 0
    rows = []
    for scan in scans:
        for idx, rec in enumerate(scan.records):
            abs_path = resolve_path(rec.path)
            info = probe_image(abs_path)
            rows.append({
                "image_id": f"{scan.dataset}_{idx:05d}",
                "path": rec.path,
                "dataset": scan.dataset,
                "country": countries.get(scan.dataset, ""),
                "patient_id": rec.patient_id,
                "group_id": "",
                "label_raw": rec.label_raw,
                "label_shared": "",
                "label_native": rec.label_native,
                "body_site": rec.body_site,
                "fitzpatrick": rec.fitzpatrick,
                "monk": rec.monk,
                "is_augmented_copy": bool(rec.is_augmented_copy),
                "phash": _phash_for(rec.path, abs_path, with_phash, info, cache),
                "width": info["width"],
                "height": info["height"],
                "corrupt": info["corrupt"],
            })
            if progress and len(rows) % 200 == 0:
                progress(len(rows))
    df = pd.DataFrame(rows, columns=COLUMNS + ["corrupt"])
    return df


def validate_metadata(df, raw_root: Path, check_paths: bool = True,
                      resolver=None) -> list[str]:
    """Return a list of schema violations. Empty list = valid.

    `resolver` must match the one given to `build_metadata`, or the path
    existence check reports every row as missing.
    """
    problems: list[str] = []

    missing_cols = [c for c in COLUMNS if c not in df.columns]
    if missing_cols:
        problems.append(f"missing columns: {missing_cols}")
        return problems

    if df.empty:
        problems.append("metadata is empty (0 rows)")
        return problems

    for col in REQUIRED_NONNULL:
        n_bad = int(df[col].isna().sum() + (df[col].astype(str).str.strip() == "").sum())
        if n_bad:
            problems.append(f"{n_bad} rows have empty/NaN '{col}'")

    dup_ids = df["image_id"].duplicated().sum()
    if dup_ids:
        problems.append(f"{dup_ids} duplicated image_id values")

    dup_paths = df["path"].duplicated().sum()
    if dup_paths:
        problems.append(f"{dup_paths} duplicated path values")

    bad_country = sorted(set(df["country"]) - {"IN", "BD"})
    if bad_country:
        problems.append(f"unexpected country codes: {bad_country}")

    if check_paths:
        resolve_path = resolver or _default_resolver(raw_root)
        missing = [p for p in df["path"] if not resolve_path(p).exists()]
        if missing:
            problems.append(f"{len(missing)} paths do not exist, e.g. {missing[:3]}")

    if "corrupt" in df.columns:
        n_corrupt = int(df["corrupt"].sum())
        if n_corrupt:
            problems.append(f"{n_corrupt} unreadable/corrupt images (excluded from counts)")

    return problems
