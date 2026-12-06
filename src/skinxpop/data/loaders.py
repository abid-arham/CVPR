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

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
# `.tab` is how Harvard Dataverse serves DermaCon's metadata. Its delimiter is
# sniffed, not assumed: the DermaCon `.tab` files are in fact comma-separated.
TABLE_EXTS = {".csv", ".tsv", ".tab", ".xlsx", ".xls", ".json"}
_DELIMITED_EXTS = {".csv", ".tsv", ".tab"}

# Filename markers that mean "this is a generated copy, not a fresh photograph".
# NB: a trailing " (n)" is deliberately NOT listed. SkinDisNet names its
# *originals* "AD (1).jpg", so treating that as an augmentation marker would
# flag 1,710 real photographs as generated copies.
AUG_PATTERNS = [
    r"_aug(?:ment(?:ed)?)?(?:[_\-]?\d+)?$",
    r"^aug(?:ment(?:ed)?)?[_\-]",
    r"_(?:rot|rotate[d]?|rotation)[_\-]?\d*$",
    r"_(?:flip(?:ped)?|mirror(?:ed)?|hflip|vflip)\d*$",
    r"_(?:bright(?:ness)?|contrast|sharp(?:en)?|blur|noise|zoom|shift|shear|crop)[_\-]?\d*$",
    r"_copy\d*$",
]
_AUG_RE = [re.compile(p, re.IGNORECASE) for p in AUG_PATTERNS]


@dataclass(frozen=True)
class DatasetRules:
    """Per-dataset filename conventions, measured from the actual download.

    Generic regexes cannot tell SkinDisNet's original "AD (1).jpg" from its
    augmented "AD (1)_03.jpg", nor recover which original an augmented file
    came from. Where the layout has been audited we state it explicitly; only
    unaudited datasets fall back to the generic patterns.
    """
    # Strips an augmentation suffix to recover the source image's stem.
    aug_suffix_re: re.Pattern | None = None
    # Marks a file as augmented with no recoverable source.
    aug_prefix_re: re.Pattern | None = None
    # True once the two rules above fully describe the dataset.
    audited: bool = False
    # Sidecar column holding where on the body the lesion is. Named explicitly
    # rather than matched by regex, because a wrong guess here is silent.
    site_col: str | None = None
    # Sidecar column holding the dataset's own coarse label, used for the
    # well-powered within-dataset task. DermaCon's 245 Disease_label values are
    # too long-tailed to train on directly; its 8 Main_class values are not.
    native_label_col: str | None = None


DATASET_RULES: dict[str, DatasetRules] = {
    # Preprocessed/"AD (1).jpg" -> Augmented/"AD (1)_01.jpg" ... "_07.jpg".
    "skindisnet": DatasetRules(aug_suffix_re=re.compile(r"_0[1-7]$"), audited=True,
                               site_col="Leision_location",   # sic, misspelled upstream
                               native_label_col="Diagnosis"),
    # Every labelled file is "aug_<class>_<random>.jpeg"; no original survives,
    # so the source image is not recoverable from the filename.
    "skindiseasebd": DatasetRules(aug_prefix_re=re.compile(r"^aug_"), audited=True),
    # Raw clinical photographs only; the download ships no augmented copies.
    "dermacon": DatasetRules(audited=True, site_col="Body_part",
                             native_label_col="Main_class"),
}


def source_stem(dataset: str, stem: str) -> str:
    """Stem of the original image this file came from (itself, if it is one)."""
    rules = DATASET_RULES.get(dataset)
    if rules and rules.aug_suffix_re:
        return rules.aug_suffix_re.sub("", stem)
    return stem


def is_augmented(dataset: str, stem: str) -> bool:
    """Whether this file is a generated copy, using audited per-dataset rules."""
    rules = DATASET_RULES.get(dataset)
    if rules and rules.audited:
        if rules.aug_suffix_re and rules.aug_suffix_re.search(stem):
            return True
        if rules.aug_prefix_re and rules.aug_prefix_re.search(stem):
            return True
        return False
    return is_augmented_name(stem)

_PATIENT_COL_RE = re.compile(r"(patient|subject|case|person)[_\s-]*(id|no|num)?", re.I)
_LABEL_COL_RE = re.compile(r"(label|diagnos|disease|class|condition|category)", re.I)
_FILE_COL_RE = re.compile(r"(file|image|img|path|name)", re.I)
_FITZ_COL_RE = re.compile(r"fitz", re.I)
_MONK_COL_RE = re.compile(r"monk", re.I)


@dataclass
class ImageRecord:
    path: str                  # "<dataset>/<path within the dataset root>"
    dataset: str
    label_raw: str
    patient_id: str = ""
    fitzpatrick: str = ""
    monk: str = ""
    body_site: str = ""
    label_native: str = ""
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


def _sniff_delimiter(path: Path, default: str) -> str:
    """Detect a delimited file's separator rather than trusting its extension.

    DermaCon's Dataverse download is named `.tab` but is comma-separated; read
    with the extension's implied tab separator it yields a single fused column
    and every metadata field is silently lost.
    """
    try:
        with open(path, newline="", errors="replace") as fh:
            sample = fh.read(8192)
        return csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
    except Exception:
        return default


def _read_table(path: Path):
    """Return a DataFrame or None. Never raises on a malformed sidecar."""
    import pandas as pd
    try:
        suffix = path.suffix.lower()
        if suffix in _DELIMITED_EXTS:
            default = "\t" if suffix in {".tsv", ".tab"} else ","
            return pd.read_csv(path, sep=_sniff_delimiter(path, default))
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


def _row_keys(value: str) -> set[str]:
    """Keys a sidecar row can be found under: its filename and its stem.

    Datasets disagree on whether the id column carries an extension. DermaCon
    stores "IMG_0002.jpg" (matches the filename); SkinDisNet stores "AD (1)"
    for the file "AD (1).jpg" (matches only the stem). Indexing both means
    neither convention silently joins zero rows.
    """
    p = Path(str(value).strip())
    return {k for k in (p.name.lower(), p.stem.lower()) if k}


def _lookup(index: dict[str, dict], dataset: str, path: Path) -> dict:
    """Find an image's sidecar row, or an empty dict.

    Tries the filename, then the stem, then the stem of the original this file
    was generated from. The last step is what gives SkinDisNet's 11,970
    augmented copies the patient id of their source photograph; without it they
    would look like 11,970 unknown patients and the group split would be a lie.
    """
    for key in (path.name.lower(), path.stem.lower(),
                source_stem(dataset, path.stem).lower()):
        row = index.get(key)
        if row:
            return row
    return {}


def scan_dataset(dataset: str, raw_root: Path, root: Path | None = None) -> ScanResult:
    """Discover images and any metadata the dataset ships with.

    `root` overrides the default `<raw_root>/<dataset>` location, for machines
    where the download cannot live under `data/raw/` (the project volume is
    exFAT and supports no symlinks). `ImageRecord.path` stays
    `<dataset>/<path within the dataset root>` either way, so `metadata.csv`
    is identical on a laptop and on Kaggle.
    """
    root = Path(root) if root is not None else Path(raw_root) / dataset
    rules = DATASET_RULES.get(dataset)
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

    # Try every sidecar table and every plausible id column, and keep the
    # combination that actually joins the most images. Choosing by file size or
    # by column order silently picks the wrong one: DermaCon's train split is a
    # bigger file than its full metadata (80.7% vs 100% coverage), and
    # SkinDisNet's "Folder_name" matches the id-column regex before "Image_id"
    # does, which joins 0 of 13,680 images and throws away all 416 patient ids.
    lookup: dict[str, dict] = {}
    best: tuple | None = None
    for tbl in sorted(tables):
        df = _read_table(tbl)
        if df is None or df.empty:
            continue
        file_cols = [c for c in df.columns if _FILE_COL_RE.search(str(c))]
        if not file_cols:
            continue
        label_col = _pick_col(df.columns, _LABEL_COL_RE)
        pat_col = _pick_col(df.columns, _PATIENT_COL_RE)
        fitz_col = _pick_col(df.columns, _FITZ_COL_RE)
        monk_col = _pick_col(df.columns, _MONK_COL_RE)

        for file_col in file_cols:
            candidate: dict[str, dict] = {}
            for _, row in df.iterrows():
                meta = {
                    "label_raw": str(row[label_col]).strip() if label_col else "",
                    "patient_id": str(row[pat_col]).strip() if pat_col else "",
                    "fitzpatrick": str(row[fitz_col]).strip() if fitz_col else "",
                    "monk": str(row[monk_col]).strip() if monk_col else "",
                    "body_site": (str(row[rules.site_col]).strip()
                                  if rules and rules.site_col in df.columns else ""),
                    "label_native": (str(row[rules.native_label_col]).strip()
                                     if rules and rules.native_label_col in df.columns else ""),
                }
                for key in _row_keys(row[file_col]):
                    candidate[key] = meta
            matched = sum(1 for p in images if _lookup(candidate, dataset, p))
            coverage = matched / max(len(images), 1)
            res.notes.append(
                f"sidecar '{tbl.relative_to(root)}' via {file_col!r}: {len(df)} rows, "
                f"label_col={label_col!r}, patient_col={pat_col!r}, "
                f"matches {matched}/{len(images)} images ({coverage:.1%})"
            )
            if best is None or coverage > best[0]:
                best = (coverage, tbl, file_col, label_col, pat_col,
                        fitz_col, monk_col, candidate)

    if best is not None and best[0] >= 0.5:
        coverage, tbl, file_col, label_col, pat_col, fitz_col, monk_col, candidate = best
        lookup = candidate
        src = f"sidecar {tbl.relative_to(root)}"
        res.label_source = f"{src}::{label_col}" if label_col else "directory name"
        res.patient_source = f"{src}::{pat_col}" if pat_col else "none"
        tone_cols = [c for c in (fitz_col, monk_col) if c]
        res.tone_source = f"{src}::{'+'.join(tone_cols)}" if tone_cols else "none"
        res.notes.append(f"chose {src} via {file_col!r} ({coverage:.1%} coverage)")

    if not lookup:
        res.label_source = "directory name (no usable sidecar table)"

    using_sidecar = bool(lookup)
    n_unmatched = 0
    for p in images:
        rel = f"{dataset}/{p.relative_to(root).as_posix()}"
        meta = _lookup(lookup, dataset, p)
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
                body_site=meta.get("body_site", ""),
                # No sidecar: the folder name is the dataset's own label too.
                label_native=meta.get("label_native", "") or label,
                is_augmented_copy=is_augmented(dataset, p.stem),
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
