#!/usr/bin/env python3
"""Bundle the derived caches for a PRIVATE Kaggle dataset.

    python scripts/10_package_for_kaggle.py --username <your-kaggle-user>
    python scripts/10_package_for_kaggle.py --username x --dry-run

Phase G has to train on a T4, so the images must reach Kaggle whatever else
happens. What goes up is the 224 px harmonisation cache, about 1.2 GB, not the
9.4 GB of raw photographs: DINOv2 and both CNNs read at 224 px, so the 3877 x
3339 DermaCon originals are dead weight once Phase E has run.

Three things this script exists to get right.

**The dataset must stay private.** The three sources are CC BY-NC and forbid
redistribution (CLAUDE.md rule 6). A private Kaggle dataset is storage; a
public one is publication, and it breaks the licence. `dataset-metadata.json`
is written without a public flag, and the printed commands never pass
`--public`.

**Provenance has to travel with the bytes.** A Kaggle run that starts from
this cache does not start from raw images, so MANIFEST.json records the git
commit, the config hash, per-variant file counts and a SHA-256 for every
archive. Without that, "a fresh clone reproduces the tables" (CLAUDE.md 8) is
a claim nobody can check.

**Many small files are the wrong shape for Kaggle.** 63,744 cached JPEGs
mounted one by one make a notebook crawl. Each variant becomes one `.tar`,
extracted to /kaggle/working in about a minute. The tars are stored, not
compressed: JPEG does not compress twice. The bundle root stays flat, with no
subdirectory for the CLI's `--dir-mode` to have to handle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.data.harmonize import VARIANTS  # noqa: E402
from skinxpop.utils.io import config_hash, git_commit, load_config, repo_root  # noqa: E402

SLUG = "skinxpop-cache"
TITLE = "skinxpop cache (private, CC BY-NC sources, do not make public)"
SOURCES = {
    "dermacon": "DermaCon-IN, Madarkar et al. - Dataverse",
    "skindisnet": "SkinDisNet, Sultana et al., Data in Brief 2025 - Mendeley",
    "skindiseasebd": "SkinDiseaseBD, Hossain et al. - Mendeley "
                     "doi:10.17632/9ggd3shdr7.3, CC BY-NC 4.0",
}


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def count_files(d: Path) -> int:
    return sum(1 for p in d.rglob("*") if p.is_file())


def tar_variant(src: Path, dest: Path) -> None:
    """One stored tar per variant, paths relative to the variant directory.

    `-C src .` keeps the archive rooted at <dataset>/<relpath>, so unpacking
    into cache/images/<variant> rebuilds exactly what Phase E produced.
    """
    subprocess.run(["tar", "-cf", str(dest), "-C", str(src), "."], check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--username", required=True, help="your Kaggle username")
    ap.add_argument("--out", default="dist/kaggle")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-checksums", action="store_true",
                    help="skip SHA-256 (faster, but provenance is weaker)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = repo_root()
    out = root / args.out
    present = [(v, root / "cache" / "images" / v) for v in args.variants]
    present = [(v, d) for v, d in present if d.is_dir() and count_files(d)]
    if not present:
        print("No cache/images/<variant> directory holds files. "
              "Run scripts/03b_build_resize_cache.py first.")
        return 1

    plan = [(v, d, count_files(d),
             sum(p.stat().st_size for p in d.rglob("*") if p.is_file()))
            for v, d in present]
    total = sum(b for *_, b in plan)
    print(f"bundle -> {out}")
    for v, _, n, b in plan:
        print(f"  {v}: {n:6d} files  {b/1e6:7.1f} MB  -> images_{v}.tar")
    meta_csv = root / cfg["paths"]["metadata"]
    splits_dir = root / cfg["paths"]["splits"]
    n_splits = len(list(splits_dir.glob("*.csv"))) if splits_dir.is_dir() else 0
    print(f"  metadata.csv + {n_splits} split files")
    print(f"  total payload ~{total/1e6:.0f} MB")
    if args.dry_run:
        print("\n(dry run: nothing written)")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    stage = out / "_processed_stage"
    shutil.rmtree(stage, ignore_errors=True)
    (stage / "splits").mkdir(parents=True)
    shutil.copy2(meta_csv, stage / "metadata.csv")
    for f in sorted(splits_dir.glob("*.csv")):
        shutil.copy2(f, stage / "splits" / f.name)
    tar_variant(stage, out / "processed.tar")
    shutil.rmtree(stage)

    archives = {}
    for v, d, n, b in plan:
        tar = out / f"images_{v}.tar"
        print(f"  taring {v} ...", flush=True)
        tar_variant(d, tar)
        archives[v] = {"file": tar.name, "n_images": n, "source_bytes": b,
                       "tar_bytes": tar.stat().st_size,
                       "sha256": None if args.no_checksums else sha256(tar)}

    manifest = {
        "created": date.today().isoformat(),
        "git_commit": git_commit(),
        "config_hash": config_hash(cfg),
        "img_size_in_cache": 256,
        "model_input_size": cfg["img_size"],
        "variants": archives,
        "metadata_sha256": None if args.no_checksums else sha256(meta_csv),
        "n_split_files": n_splits,
        "processed_tar_sha256": (None if args.no_checksums
                                 else sha256(out / "processed.tar")),
        "licence": "Sources are CC BY-NC. KEEP THIS KAGGLE DATASET PRIVATE. "
                   "Non-commercial research only. Never redistribute images.",
        "sources": SOURCES,
        "note": "Derived 256 px cache built by scripts/03b_build_resize_cache.py "
                "from the raw downloads. h1-h3 cover the RQ2 subset only, so "
                "SkinDiseaseBD appears in h0 alone.",
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")

    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": TITLE,
        "id": f"{args.username}/{SLUG}",
        "licenses": [{"name": "other"}],
    }, indent=2) + "\n")

    (out / "README.md").write_text(f"""# skinxpop cache

PRIVATE. The source datasets are CC BY-NC and forbid redistribution.
Do not make this Kaggle dataset public.

Built from commit `{manifest['git_commit']}`, config hash
`{manifest['config_hash']}`. See MANIFEST.json for counts and checksums.

In a Kaggle notebook, rebuild the cache tree before any script runs:

```bash
IN=/kaggle/input/{SLUG}
for v in {' '.join(v for v, *_ in plan)}; do
  mkdir -p /kaggle/working/cache/images/$v
  tar -xf $IN/images_$v.tar -C /kaggle/working/cache/images/$v
done
mkdir -p /kaggle/working/data/processed
tar -xf $IN/processed.tar -C /kaggle/working/data/processed
```

Then, from the repo checkout, point the config at it and run:

```bash
export SKINXPOP_CACHE_ROOT=/kaggle/working/cache/embeddings
python scripts/04_extract_embeddings.py --variant h0 --batch-size 64
```
""")

    print(f"\nwrote {out}")
    for p in sorted(out.iterdir()):
        size = p.stat().st_size if p.is_file() else 0
        print(f"  {p.name:28s} {size/1e6:8.1f} MB" if size else f"  {p.name}/")
    print(f"""
Upload it yourself; this script never touches your account.

  pip install kaggle          # then put your token at ~/.kaggle/kaggle.json
  kaggle datasets create -p {out}

`kaggle datasets create` is PRIVATE by default. Do not add --public.
Later updates: kaggle datasets version -p {out} -m "<what changed>"
""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
