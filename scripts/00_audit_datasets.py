#!/usr/bin/env python3
"""Phase 0, task 2: audit each downloaded dataset.

Prints a summary and writes reports/dataset_audit.md. Reports only what it can
measure from the files on disk; anything absent is recorded as absent, never
filled in from the papers.

    python scripts/00_audit_datasets.py
    python scripts/00_audit_datasets.py --datasets skindiseasebd
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.data.loaders import find_tables, probe_image, scan_dataset  # noqa: E402
from skinxpop.utils.io import dataset_root, image_path, load_config, repo_root  # noqa: E402

LICENCE_FILE_RE = re.compile(r"(licen[cs]e|copying|terms|readme)", re.I)

# What each dataset's paper or landing page claims, and how to check it against
# the download. CLAUDE.md requires the measured value to win and the
# disagreement to be stated, so each check returns (claim, measured, verdict).
PAPER_CLAIMS: dict[str, list[tuple[str, str, str]]] = {
    "dermacon": [
        ("images", "5,450", "arXiv 2506.06099"),
        ("patients", "3,002", "arXiv 2506.06099"),
        ("distinct diagnoses", "245", "arXiv 2506.06099"),
    ],
    "skindisnet": [
        ("original images", "1,710", "Data in Brief 63 (2025) 112239"),
        ("augmented images", "11,970", "Data in Brief 63 (2025) 112239"),
        ("patients", "416", "Data in Brief 63 (2025) 112239"),
        ("classes", "6", "Data in Brief 63 (2025) 112239"),
    ],
    "skindiseasebd": [
        ("labelled images per variant", "1,612", "Mendeley 9ggd3shdr7 v3"),
        ("raw images", "197 (Mendeley) vs 250 (paper)", "conflicting sources"),
        ("classes", "5", "Mendeley 9ggd3shdr7 v3"),
    ],
}


def measured_facts(a: dict) -> list[tuple[str, str]]:
    """Measurements that correspond to the claims above."""
    n_aug = a["aug"]
    n_orig = a["n_images"] - n_aug

    # Some downloads ship the labelled images more than once, as separate
    # top-level variants. Count each variant so a per-variant claim can be
    # checked instead of being compared against the inflated total.
    per_variant: Counter = Counter()
    for d, n in a["scan"].dir_structure.items():
        per_variant[d.split("/")[0]] += n
    aug_variants = sorted(v for k, v in per_variant.items() if v and v != n_orig)
    variant_size = (f"{aug_variants[0]:,}"
                    if aug_variants and len(set(aug_variants)) == 1
                    else "(variants differ, see layout)")

    return [
        ("images", f"{a['n_images']:,}"),
        ("original images", f"{n_orig:,}"),
        ("raw images", f"{n_orig:,}"),
        ("augmented images", f"{n_aug:,}"),
        ("labelled images per variant", variant_size),
        ("patients", f"{len(a['patients']):,}" if a["patients"] else "none in download"),
        ("distinct diagnoses", f"{len(a['labels']):,}"),
        ("classes", f"{len(a['labels']):,}"),
    ]



def licence_text(root: Path, max_chars: int = 600) -> str:
    """Return licence text shipped with the download, or a clear 'not found'."""
    if not root.exists():
        return "(dataset directory missing)"
    hits = [p for p in root.rglob("*")
            if p.is_file() and LICENCE_FILE_RE.search(p.name) and p.suffix.lower() in
            {"", ".txt", ".md", ".rst", ".html"}]
    if not hits:
        return "NOT FOUND in download - record the licence from the landing page in data/README.md"
    out = []
    for p in sorted(hits)[:3]:
        try:
            text = p.read_text(errors="replace").strip()
        except Exception as exc:
            text = f"(unreadable: {exc})"
        out.append(f"`{p.relative_to(root)}`:\n\n```\n{text[:max_chars]}\n```")
    return "\n\n".join(out)


def audit_one(dataset: str, raw_root: Path, cfg: dict) -> dict:
    scan = scan_dataset(dataset, raw_root, root=dataset_root(cfg, dataset))
    n_images = len(scan.records)
    print(f"\n=== {dataset} ===")
    print(f"root: {scan.root}")
    if not n_images:
        for note in scan.notes:
            print(f"  ! {note}")
        return {"dataset": dataset, "scan": scan, "n_images": 0, "probes": [],
                "labels": Counter(), "sizes": Counter(), "formats": Counter(),
                "corrupt": [], "patients": set(), "fitz": 0, "monk": 0, "aug": 0}

    probes, corrupt = [], []
    sizes, formats = Counter(), Counter()
    for i, rec in enumerate(scan.records, 1):
        info = probe_image(image_path(cfg, rec.path))
        probes.append(info)
        if info["corrupt"]:
            corrupt.append((rec.path, info["error"]))
        else:
            sizes[(info["width"], info["height"])] += 1
            formats[info["format"]] += 1
        if i % 250 == 0 or i == n_images:
            print(f"  probed {i}/{n_images} images", end="\r", flush=True)
    print()

    labels = Counter(r.label_raw or "(empty)" for r in scan.records)
    patients = {r.patient_id for r in scan.records if r.patient_id}
    fitz = sum(1 for r in scan.records if r.fitzpatrick)
    monk = sum(1 for r in scan.records if r.monk)
    aug = sum(1 for r in scan.records if r.is_augmented_copy)

    print(f"  images: {n_images}  corrupt: {len(corrupt)}")
    print(f"  labels: {len(labels)} distinct; top 5: {labels.most_common(5)}")
    print(f"  unique patient_id: {len(patients)} ({scan.patient_source})")
    print(f"  fitzpatrick present: {fitz}  monk present: {monk}")
    print(f"  filename-flagged augmented copies: {aug}")
    print(f"  distinct (w,h): {len(sizes)}; most common: {sizes.most_common(3)}")

    return {"dataset": dataset, "scan": scan, "n_images": n_images, "probes": probes,
            "labels": labels, "sizes": sizes, "formats": formats, "corrupt": corrupt,
            "patients": patients, "fitz": fitz, "monk": monk, "aug": aug}


def _rel(path: Path) -> str:
    """Repo-relative when possible; dataset roots may sit outside the repo."""
    try:
        return str(path.relative_to(repo_root()))
    except ValueError:
        return str(path)


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_report(audits: list[dict], raw_root: Path, out_path: Path) -> None:
    today = dt.date.today().isoformat()
    L = [
        "# Dataset audit",
        "",
        f"Generated by `scripts/00_audit_datasets.py` on {today}.",
        "",
        "Every number below is measured from the files in `data/raw/`. Claims from",
        "the papers are **not** reproduced here; where the download disagrees with a",
        "paper, the measured value is authoritative and the discrepancy is noted.",
        "",
        "## Summary",
        "",
        md_table(
            ["dataset", "images", "corrupt", "distinct labels", "unique patient_id",
             "fitzpatrick", "monk", "aug-flagged"],
            [[a["dataset"], a["n_images"], len(a["corrupt"]), len(a["labels"]),
              len(a["patients"]) or "none", a["fitz"], a["monk"], a["aug"]]
             for a in audits],
        ),
        "",
    ]

    for a in audits:
        ds, scan = a["dataset"], a["scan"]
        L += [f"## {ds}", "", f"- root: `{_rel(scan.root)}`",
              f"- images found: **{a['n_images']}**",
              f"- label source: {scan.label_source}",
              f"- patient_id source: {scan.patient_source}",
              f"- skin-tone source: {scan.tone_source}",
              f"- sidecar tables found: {scan.tables_found or 'none'}", ""]
        if not a["n_images"]:
            L += ["**Not audited - no images on disk.**", ""]
            for note in scan.notes:
                L.append(f"- {note}")
            L.append("")
            continue

        L += ["### Labels", "",
              md_table(["label_raw", "n_images"],
                       [[k, v] for k, v in a["labels"].most_common()]), ""]

        widths = [p["width"] for p in a["probes"] if not p["corrupt"]]
        heights = [p["height"] for p in a["probes"] if not p["corrupt"]]
        L += ["### Image properties", ""]
        if widths:
            L += [f"- width:  min {min(widths)}, median {sorted(widths)[len(widths)//2]}, max {max(widths)}",
                  f"- height: min {min(heights)}, median {sorted(heights)[len(heights)//2]}, max {max(heights)}",
                  f"- distinct (w,h) pairs: {len(a['sizes'])}", "",
                  md_table(["w x h", "n_images"],
                           [[f"{w} x {h}", n] for (w, h), n in a["sizes"].most_common(10)]), "",
                  md_table(["format", "n_images"],
                           [[k or "(unknown)", v] for k, v in a["formats"].most_common()]), ""]
        L += ["### Directory layout (images per directory)", "",
              md_table(["directory", "n_images"],
                       [[d, n] for d, n in sorted(a["scan"].dir_structure.items(),
                                                  key=lambda kv: -kv[1])[:25]]), ""]
        L += ["### Patient IDs", ""]
        if a["patients"]:
            per_patient = Counter(r.patient_id for r in scan.records if r.patient_id)
            counts = sorted(per_patient.values())
            L += [f"- unique patient_id: **{len(a['patients'])}**",
                  f"- images per patient: min {counts[0]}, median {counts[len(counts)//2]}, max {counts[-1]}",
                  f"- images with no patient_id: {a['n_images'] - sum(per_patient.values())}", ""]
        else:
            L += ["- **No patient IDs in this download.** Splits for this dataset must",
                  "  use duplicate clusters as the group unit, which is weaker than",
                  "  patient-level grouping (CLAUDE.md §9).", ""]

        L += ["### Augmented copies", "",
              f"- filenames matching augmentation patterns: **{a['aug']}**",
              f"- apparent unique originals by filename: {a['n_images'] - a['aug']}",
              "- Note: filename patterns are a lower bound. The authoritative count comes",
              "  from Phase 1 duplicate clustering (`reports/` after `02_dedupe_and_groups.py`).",
              ""]

        if a["corrupt"]:
            L += ["### Corrupt / unreadable files", "",
                  md_table(["path", "error"], [[p, e] for p, e in a["corrupt"][:25]]), ""]
        else:
            L += ["### Corrupt / unreadable files", "", "None.", ""]

        L += ["### Claimed vs measured", "",
              "The paper's claim is on the left; what the files actually contain is",
              "on the right. Where they disagree, the measured value is authoritative.",
              ""]
        facts = dict(measured_facts(a))
        rows = []
        for name, claim, src in PAPER_CLAIMS.get(ds, []):
            got = facts.get(name, "(not measured)")
            claim_n = "".join(ch for ch in claim if ch.isdigit())
            got_n = "".join(ch for ch in got if ch.isdigit())
            if claim_n and got_n and claim_n == got_n:
                verdict = "agrees"
            elif claim_n and got_n:
                verdict = "**DISAGREES**"
            else:
                verdict = "see note"
            rows.append([name, claim, got, verdict, src])
        L += [md_table(["quantity", "claimed", "measured", "verdict", "source"], rows), ""]
        if ds == "skindiseasebd":
            L += ["The 197-vs-250 raw-image conflict is settled: the download holds",
                  f"**{a['n_images'] - a['aug']} raw images** in one flat, unlabelled folder.",
                  "They carry no class label, and no file links an augmented image back",
                  "to a raw one, so this dataset cannot support a leakage-safe labelled",
                  "split. It is used for RQ1 only.", "",
                  "The class count reads 6 against a claimed 5 because the unlabelled",
                  "raw folder contributes its own directory name, `ResearchImage`, as a",
                  "label. That is a folder name and not a diagnosis. It stays in",
                  "`unmapped:` and those rows carry no usable label.", ""]
        if ds == "skindisnet":
            L += ["The download ships the same images twice, as `SkinDisNet/` and",
                  "`SkinDisNet_2/`, renamed. Only `SkinDisNet_2/` carries the metadata",
                  "CSV with patient ids, so the config points at that copy alone;",
                  "scanning both would double the dataset with exact duplicates.", ""]
        if ds == "dermacon":
            L += ["`Skin_Metadata.tab` is named for a tab-separated file but is in fact",
                  "comma-separated. The loader sniffs the delimiter rather than trusting",
                  "the extension; read as TSV the file yields one fused column and every",
                  "patient id, label and skin-tone value is silently lost.", ""]

        L += ["### Licence found in download", "", licence_text(scan.root), ""]
        if scan.notes:
            L += ["### Scan notes", ""] + [f"- {n}" for n in scan.notes] + [""]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(L))
    print(f"\nwrote {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = repo_root()
    raw_root = root / cfg["paths"]["raw"]
    datasets = args.datasets or list(cfg["datasets"].keys())

    audits = [audit_one(ds, raw_root, cfg) for ds in datasets]
    write_report(audits, raw_root, root / "reports" / "dataset_audit.md")

    empty = [a["dataset"] for a in audits if not a["n_images"]]
    if empty:
        print(f"\nNOT DOWNLOADED (0 images): {', '.join(empty)}")
        print("See data/README.md for how to obtain each one.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
