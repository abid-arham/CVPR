#!/usr/bin/env python3
"""Phase 1: cluster near-duplicates and assign group_id.

    python scripts/02_dedupe_and_groups.py                 # pHash only
    python scripts/02_dedupe_and_groups.py --with-embeddings
    python scripts/02_dedupe_and_groups.py --contact-sheet  # write the review image

group_id is the unit every split is made on. Thresholds come from
configs/base.yaml and must be confirmed against reports/dedupe_review.png
before any split is trusted (CLAUDE.md Phase 1 step 2).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.data.dedupe import (  # noqa: E402
    assign_group_ids, cluster_dataset, phash_to_uint64,
)
from skinxpop.utils.io import load_config, repo_root  # noqa: E402


def load_embeddings(cache_dir: Path, dataset: str, image_ids):
    """Return embeddings aligned to image_ids, or None if not cached yet."""
    emb_path = cache_dir / f"{dataset}.npy"
    idx_path = cache_dir / f"{dataset}_image_ids.txt"
    if not (emb_path.exists() and idx_path.exists()):
        return None
    emb = np.load(emb_path)
    cached_ids = idx_path.read_text().split()
    pos = {iid: i for i, iid in enumerate(cached_ids)}
    if not all(i in pos for i in image_ids):
        print(f"  ! {dataset}: embedding cache does not cover every image - skipping cosine")
        return None
    return emb[[pos[i] for i in image_ids]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--with-embeddings", action="store_true",
                    help="also link by DINOv2 cosine (needs cache/embeddings)")
    ap.add_argument("--contact-sheet", action="store_true")
    ap.add_argument("--phash-hamming", type=int, default=None)
    ap.add_argument("--cosine", type=float, default=None)
    ap.add_argument("--link-augmented", action="store_true",
                    help="also allow augmented copies to form links (off by "
                         "default: their hashes are degenerate and their group "
                         "is already known from the filename)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = repo_root()
    meta_path = root / cfg["paths"]["metadata"]
    if not meta_path.exists():
        print(f"{meta_path} missing - run scripts/01_build_metadata.py first.")
        return 1

    H = args.phash_hamming if args.phash_hamming is not None else cfg["dedupe"]["phash_hamming"]
    T = args.cosine if args.cosine is not None else cfg["dedupe"]["cosine"]
    cache_dir = root / cfg["paths"]["embeddings"]

    df = pd.read_csv(meta_path, dtype=str).fillna("")
    print(f"loaded {len(df)} rows | phash_hamming={H} cosine={T}\n")

    cluster_col, all_stats = {}, []
    for ds, sub in df.groupby("dataset"):
        ids = list(sub["image_id"])
        codes = phash_to_uint64(list(sub["phash"]))
        emb = load_embeddings(cache_dir, ds, ids) if args.with_embeddings else None
        linkable = (np.ones(len(sub), dtype=bool) if args.link_augmented
                    else (sub["is_augmented_copy"] != "True").to_numpy())
        cmap, stats = cluster_dataset(ids, codes, emb, max_hamming=H, cosine=T,
                                      linkable=linkable)
        cluster_col.update(cmap)
        stats["dataset"] = ds
        stats["cosine_used"] = emb is not None
        all_stats.append(stats)
        print(f"{ds:14s} images={stats['images']:6d} clusters={stats['clusters']:6d} "
              f"largest={stats['largest_cluster']:5d} phash_links={stats['phash_links']:7d} "
              f"cosine_links={stats['cosine_links']:7d}")

    df["dup_cluster_id"] = df["image_id"].map(cluster_col)
    df["group_id"] = assign_group_ids(df)

    print("\n=== groups per dataset ===")
    rows = []
    for ds, sub in df.groupby("dataset"):
        n_pat = sub.loc[sub.patient_id != "", "patient_id"].nunique()
        sizes = sub.groupby("group_id").size()
        rows.append({
            "dataset": ds, "images": len(sub), "groups": sub.group_id.nunique(),
            "patients": n_pat or "none", "largest_group": int(sizes.max()),
            "augmented": int((sub.is_augmented_copy == "True").sum()),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    df.to_csv(meta_path, index=False)
    print(f"\nwrote {meta_path} with dup_cluster_id and group_id")

    if args.contact_sheet:
        from skinxpop.data.review import write_contact_sheet
        out = root / "reports" / "dedupe_review.png"
        write_contact_sheet(df, cfg, out, max_hamming=H, n_pairs=30)
        print(f"wrote {out}")
        print("STOP: review the contact sheet and confirm the thresholds "
              "(configs/base.yaml dedupe.thresholds_confirmed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
