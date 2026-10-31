"""Discovery of raw dataset files.

We do not know each dataset's on-disk layout before download, so discovery is
deliberately generic and self-describing:

  * images are found by recursive glob over known extensions;
  * if the dataset ships a sidecar table (CSV/TSV/XLSX/JSON) whose rows can be
    matched to filenames, labels / patient IDs / skin-tone columns are read
    from it;
  * otherwise `label_raw` falls back to the directory name holding the image.

Whatever is used is recorded, so `reports/dataset_audit.md` always states the
provenance of every column rather than implying it was authoritative.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
TABLE_EXTS = {".csv", ".tsv", ".xlsx", ".xls", ".json"}

# Filename markers that mean "this is a generated copy, not a fresh photograph".
AUG_PATTERNS = [
    r"_aug(?:ment(?:ed)?)?(?:[_\-]?\d+)?$",
    r"^aug(?:ment(?:ed)?)?[_\-]",
    r"_(?:rot|rotate[d]?|rotation)[_\-]?\d*$",
    r"_(?:flip(?:ped)?|mirror(?:ed)?|hflip|vflip)\d*$",
    r"_(?:bright(?:ness)?|contrast|sharp(?:en)?|blur|noise|zoom|shift|shear|crop)[_\-]?\d*$",
    r"_copy\d*$",
    r"[_\-\s]\(\d+\)$",
]
_AUG_RE = [re.compile(p, re.IGNORECASE) for p in AUG_PATTERNS]

_PATIENT_COL_RE = re.compile(r"(patient|subject|case|person)[_\s-]*(id|no|num)?", re.I)
_LABEL_COL_RE = re.compile(r"(label|diagnos|disease|class|condition|category)", re.I)
_FILE_COL_RE = re.compile(r"(file|image|img|path|name)", re.I)
_FITZ_COL_RE = re.compile(r"fitz", re.I)
_MONK_COL_RE = re.compile(r"monk", re.I)


@dataclass
class ImageRecord:
    path: str                  # relative to data/raw/
    dataset: str
    label_raw: str
    patient_id: str = ""
    fitzpatrick: str = ""
    monk: str = ""
    is_augmented_copy: bool = False


@dataclass
class ScanResult:
    dataset: str
    root: Path
    records: list[ImageRecord] = field(default_factory=list)
    tables_found: list[str] = field(default_factory=list)
    label_source: str = "unknown"
    patient_source: str = "none"
    tone_source: str = "none"
    dir_structure: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def is_augmented_name(stem: str) -> bool:
    return any(rx.search(stem) for rx in _AUG_RE)


def find_images(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def find_tables(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in TABLE_EXTS
    )


def _read_table(path: Path):
    """Return a DataFrame or None. Never raises on a malformed sidecar."""
    import pandas as pd
    try:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix == ".tsv":
            return pd.read_csv(path, sep="\t")
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(path)
        if suffix == ".json":
            with open(path) as fh:
                obj = json.load(fh)
            return pd.json_normalize(obj if isinstance(obj, list) else [obj])
    except Exception:
        return None
    return None


def _pick_col(cols, rx) -> str | None:
    hits = [c for c in cols if rx.search(str(c))]
    return hits[0] if hits else None


def _basename_key(value: str) -> str:
    return Path(str(value).strip()).name.lower()


def scan_dataset(dataset: str, raw_root: Path) -> ScanResult:
    """Discover images and any metadata the dataset ships with."""
    root = Path(raw_root) / dataset
    res = ScanResult(dataset=dataset, root=root)
    if not root.exists():
        res.notes.append(f"{root} does not exist - dataset not downloaded yet")
        return res

    images = find_images(root)
    if not images:
        res.notes.append(f"no image files under {root}")

    tables = find_tables(root)
    res.tables_found = [str(p.relative_to(root)) for p in tables]

    # Directory histogram: shows the layout in the audit report.
    for p in images:
        rel_dir = str(p.parent.relative_to(root)) or "."
        res.dir_structure[rel_dir] = res.dir_structure.get(rel_dir, 0) + 1

    # Try each sidecar table, largest first, for a filename->row mapping.
    lookup: dict[str, dict] = {}
    for tbl in sorted(tables, key=lambda p: p.stat().st_size, reverse=True):
        df = _read_table(tbl)
        if df is None or df.empty:
            continue
        file_col = _pick_col(df.columns, _FILE_COL_RE)
        if file_col is None:
            continue
        label_col = _pick_col(df.columns, _LABEL_COL_RE)
        pat_col = _pick_col(df.columns, _PATIENT_COL_RE)
        fitz_col = _pick_col(df.columns, _FITZ_COL_RE)
        monk_col = _pick_col(df.columns, _MONK_COL_RE)

        candidate = {}
        for _, row in df.iterrows():
            key = _basename_key(row[file_col])
            if not key:
                continue
            candidate[key] = {
                "label_raw": str(row[label_col]).strip() if label_col else "",
                "patient_id": str(row[pat_col]).strip() if pat_col else "",
                "fitzpatrick": str(row[fitz_col]).strip() if fitz_col else "",
                "monk": str(row[monk_col]).strip() if monk_col else "",
            }
        matched = sum(1 for p in images if p.name.lower() in candidate)
        coverage = matched / max(len(images), 1)
        res.notes.append(
            f"sidecar '{tbl.relative_to(root)}': {len(df)} rows, "
            f"file_col={file_col!r}, label_col={label_col!r}, patient_col={pat_col!r}, "
            f"matches {matched}/{len(images)} images ({coverage:.1%})"
        )
        if coverage >= 0.5 and not lookup:
            lookup = candidate
            res.label_source = (
                f"sidecar {tbl.relative_to(root)}::{label_col}" if label_col else "directory name"
            )
            res.patient_source = (
                f"sidecar {tbl.relative_to(root)}::{pat_col}" if pat_col else "none"
            )
            tone_cols = [c for c in (fitz_col, monk_col) if c]
            res.tone_source = (
                f"sidecar {tbl.relative_to(root)}::{'+'.join(tone_cols)}" if tone_cols else "none"
            )

    if not lookup:
        res.label_source = "directory name (no usable sidecar table)"

    using_sidecar = bool(lookup)
    n_unmatched = 0
    for p in images:
        rel = str(p.relative_to(Path(raw_root)))
        meta = lookup.get(p.name.lower(), {})
        label = meta.get("label_raw") or ""
        if not label and not using_sidecar:
            # No authoritative table: fall back to the directory holding the image.
            parent = p.parent.name
            label = parent if parent != dataset else ""
        elif not label:
            # A sidecar IS authoritative and this file is absent from it. Leaving
            # label_raw empty makes the schema check surface it instead of
            # inventing a diagnosis from the folder name.
            n_unmatched += 1
        res.records.append(
            ImageRecord(
                path=rel,
                dataset=dataset,
                label_raw=label,
                patient_id=meta.get("patient_id", ""),
                fitzpatrick=meta.get("fitzpatrick", ""),
                monk=meta.get("monk", ""),
                is_augmented_copy=is_augmented_name(p.stem),
            )
        )
    if n_unmatched:
        res.notes.append(
            f"{n_unmatched} image(s) are not in the sidecar table - label_raw left "
            f"empty (the schema check will flag them for you to drop or map)"
        )
    return res


def probe_image(path: Path) -> dict:
    """Open an image and report size/format, or the error if it is corrupt."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            w, h = im.size
            fmt = im.format or ""
            mode = im.mode
        with Image.open(path) as im:   # second pass: verify() invalidates the object
            im.verify()
        return {"width": w, "height": h, "format": fmt, "mode": mode, "corrupt": False, "error": ""}
    except Exception as exc:
        return {"width": 0, "height": 0, "format": "", "mode": "",
                "corrupt": True, "error": f"{type(exc).__name__}: {exc}"}
