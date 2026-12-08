#!/usr/bin/env python3
"""Phase E: frozen DINOv2 CLS embeddings.

    python scripts/04_extract_embeddings.py --variant h0
    python scripts/04_extract_embeddings.py --variant h0 --datasets dermacon

Writes cache/embeddings/<variant>/<dataset>.npy plus a matching
<dataset>_image_ids.txt, so a row can always be traced back to an image.

Resumable: an existing cache is loaded and only the missing image_ids are
computed, then the two are merged. Works on CPU; a T4 is roughly 20x faster.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.utils.device import get_device  # noqa: E402
from skinxpop.utils.io import load_config, repo_root  # noqa: E402
from skinxpop.utils.seed import set_seed  # noqa: E402

MODEL_NAME = "facebook/dinov2-base"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_cached(emb_path: Path, idx_path: Path):
    if emb_path.exists() and idx_path.exists():
        return np.load(emb_path), idx_path.read_text().split()
    return None, []


def build_model(device):
    import torch
    from transformers import AutoModel
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    torch.set_grad_enabled(False)
    return model


def make_transform(img_size: int):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(img_size, antialias=True),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class ImageList:
    """Minimal Dataset: a cache path per row, no labels needed."""

    def __init__(self, paths, cache_root: Path, transform):
        self.paths, self.root, self.t = list(paths), cache_root, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(self.root / self.paths[i]) as im:
            return self.t(im.convert("RGB"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="h0")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader

    cfg = load_config(args.config)
    set_seed(cfg["seeds"][0])
    root = repo_root()
    df = pd.read_csv(root / cfg["paths"]["metadata"], dtype=str).fillna("")
    cache_root = root / "cache" / "images" / args.variant
    if not cache_root.exists():
        print(f"{cache_root} missing - run scripts/03b_build_resize_cache.py first.")
        return 1

    out_dir = root / cfg["paths"]["embeddings"] / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"device={device} model={MODEL_NAME} variant={args.variant}")
    model = build_model(device)
    transform = make_transform(cfg["img_size"])

    for ds in (args.datasets or sorted(df.dataset.unique())):
        sub = df[df.dataset == ds]
        # Only images that exist in this cache variant (h1-h3 cover a subset).
        sub = sub[[(cache_root / p).exists() for p in sub["path"]]]
        if args.limit:
            sub = sub.head(args.limit)
        if sub.empty:
            print(f"{ds}: no cached images for variant {args.variant} - skipped")
            continue

        emb_path, idx_path = out_dir / f"{ds}.npy", out_dir / f"{ds}_image_ids.txt"
        cached, cached_ids = load_cached(emb_path, idx_path)
        have = set(cached_ids)
        todo = sub[~sub.image_id.isin(have)]
        print(f"{ds}: {len(sub)} images, {len(have)} cached, {len(todo)} to compute")
        if todo.empty:
            continue

        loader = DataLoader(ImageList(todo["path"], cache_root, transform),
                            batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)
        chunks, t0, seen = [], time.time(), 0
        for batch in loader:
            out = model(pixel_values=batch.to(device))
            chunks.append(out.last_hidden_state[:, 0].float().cpu().numpy())
            seen += len(batch)
            rate = seen / max(time.time() - t0, 1e-9)
            print(f"  {seen}/{len(todo)}  {rate:.1f} img/s  "
                  f"eta {(len(todo)-seen)/max(rate,1e-9)/60:.1f} min", end="\r", flush=True)
        print()

        new = np.concatenate(chunks, axis=0)
        new_ids = list(todo["image_id"])
        if cached is not None and len(cached):
            new = np.concatenate([cached, new], axis=0)
            new_ids = cached_ids + new_ids
        np.save(emb_path, new.astype(np.float32))
        idx_path.write_text("\n".join(new_ids))
        print(f"  wrote {emb_path}  shape={new.shape}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
