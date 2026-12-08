#!/usr/bin/env python3
"""Phase E: build the image cache, including the Method 2 harmonisation steps.

    python scripts/03b_build_resize_cache.py --variant h0            # all images
    python scripts/03b_build_resize_cache.py --variant h1 --subset rq2

Why a cache at all: DermaCon's originals average 0.87 MB and reach 3877 px, so
JPEG decoding, not the GPU, is the training bottleneck. The cache also turns
22 GB into something that can be uploaded to Kaggle.

h0 is needed for every image. h1-h3 are only needed for the RQ2 subset (the
approved shared classes of DermaCon and SkinDisNet), because Method 2 only
concerns the cross-population comparison.

Resumable: a file that already exists is skipped.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.data.harmonize import (  # noqa: E402
    VARIANTS, fit_luminance_reference, harmonize,
)
from skinxpop.utils.io import image_path, load_config, load_yaml, repo_root  # noqa: E402

# The H3 reference is fitted on SkinDiseaseBD's raw photographs. They are real
# photographs, they carry no label, and that dataset enters no RQ2 split in
# either direction, so using them as the common tone target cannot leak a
# training, validation or test image of either side into the other.
REFERENCE_DATASET = "skindiseasebd"


def reference_images(df, cfg, limit: int = 197):
    sub = df[(df.dataset == REFERENCE_DATASET) & (df.is_augmented_copy != "True")]
    for rel in list(sub["path"])[:limit]:
        try:
            with Image.open(image_path(cfg, rel)) as im:
                yield im.convert("RGB")
        except Exception:
            continue


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--subset", choices=["all", "rq2"], default=None,
                    help="default: all for h0, rq2 for h1-h3")
    ap.add_argument("--limit", type=int, default=None, help="for timing a sample")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = repo_root()
    df = pd.read_csv(root / cfg["paths"]["metadata"], dtype=str).fillna("")
    subset = args.subset or ("all" if args.variant == "h0" else "rq2")

    if subset == "rq2":
        primary = list((load_yaml(root / "configs" / "label_map.yaml")
                        ).get("primary_classes") or [])
        df = df[df.label_shared.isin(primary) & df.dataset.isin(["dermacon", "skindisnet"])]
    if args.limit:
        df = df.head(args.limit)

    out_root = root / "cache" / "images" / args.variant
    ref = None
    if args.variant == "h3":
        full = pd.read_csv(root / cfg["paths"]["metadata"], dtype=str).fillna("")
        ref = fit_luminance_reference(reference_images(full, cfg))
        print(f"fitted H3 luminance reference on {REFERENCE_DATASET} raw photographs")

    n_done = n_skip = n_fail = 0
    t0 = time.time()
    total = len(df)
    for i, rel in enumerate(df["path"], 1):
        dest = out_root / rel
        if dest.exists():
            n_skip += 1
            continue
        try:
            with Image.open(image_path(cfg, rel)) as im:
                out = harmonize(im, args.variant, args.size, ref)
            dest.parent.mkdir(parents=True, exist_ok=True)
            out.save(dest, format="JPEG", quality=92)
            n_done += 1
        except Exception as exc:
            n_fail += 1
            if n_fail <= 5:
                print(f"  ! {rel}: {type(exc).__name__}: {exc}")
        if i % 500 == 0:
            rate = i / max(time.time() - t0, 1e-9)
            print(f"  {i}/{total}  {rate:.0f} img/s  eta {(total-i)/max(rate,1e-9)/60:.1f} min",
                  end="\r", flush=True)
    print()

    size_mb = sum(p.stat().st_size for p in out_root.rglob("*.jpg")) / 1e6 if out_root.exists() else 0
    print(f"variant={args.variant} subset={subset} size={args.size}")
    print(f"  written={n_done} skipped={n_skip} failed={n_fail}")
    print(f"  cache now {size_mb:.0f} MB at {out_root}")
    print(f"  elapsed {time.time()-t0:.0f}s")
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
