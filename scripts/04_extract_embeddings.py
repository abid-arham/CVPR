#!/usr/bin/env python3
"""Phase E: frozen DINOv2 CLS embeddings.

    python scripts/04_extract_embeddings.py --variant h0
    python scripts/04_extract_embeddings.py --variant h0 --datasets dermacon

Phase 9 dermatology encoders (weights are gated: accept the terms on Hugging
Face and download them yourself), written to cache/embeddings/<encoder>_h0/:

    python scripts/04_extract_embeddings.py --encoder dermlip --shared-originals \\
        --datasets dermacon skindisnet --weights open_clip_model.safetensors

Writes cache/embeddings/<variant>/<dataset>.npy plus a matching
<dataset>_image_ids.txt, so a row can always be traced back to an image.

Resumable: an existing cache is loaded and only the missing image_ids are
computed, then the two are merged. Works on CPU; a T4 is roughly 20x faster.

The cache is flushed to disk every CHECKPOINT_EVERY images, not only at the
end. A CPU pass over DermaCon takes about half an hour; a kill at minute 29
used to throw all of it away.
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
CHECKPOINT_EVERY = 512
PROGRESS_EVERY = 1024   # only when stdout is not a terminal
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Each encoder keeps its own preprocessing, from its published config.
CLIP_NORM = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
HALF_NORM = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


def load_cached(emb_path: Path, idx_path: Path):
    if emb_path.exists() and idx_path.exists():
        return np.load(emb_path), idx_path.read_text().split()
    return None, []


def save_cache(emb_path: Path, idx_path: Path, mat, ids) -> None:
    """Write embeddings and their index atomically.

    A kill between the two writes would leave an index that does not describe
    the matrix beside it, and the next run would resume from a lie. Writing to
    temporary names and renaming keeps the pair consistent.
    """
    tmp_emb = emb_path.with_suffix(".npy.tmp")
    tmp_idx = idx_path.with_suffix(".txt.tmp")
    # np.save() appends ".npy" to a name that lacks it, so write the handle.
    with open(tmp_emb, "wb") as fh:
        np.save(fh, np.asarray(mat, dtype=np.float32))
    tmp_idx.write_text("\n".join(ids))
    tmp_emb.replace(emb_path)
    tmp_idx.replace(idx_path)


def build_model(device):
    import torch
    from transformers import AutoModel
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    torch.set_grad_enabled(False)
    return model


def build_derm_model(encoder: str, weights: Path, device):
    """Image tower of a dermatology encoder. Every weight must match."""
    import torch
    if encoder == "dermlip":
        import open_clip
        from safetensors.torch import load_file
        visual = open_clip.create_model("ViT-B-16", pretrained=None).visual
        sd = load_file(weights)
    else:
        # Needs the authors' code: github.com/SiyuanYan1/DermFM-Zero, commit
        # c9f3d6a, folder src/ in cache/DermFM-Zero/.
        sys.path.insert(0, str(repo_root() / "cache/DermFM-Zero/src"))
        from open_clip.utils import PanDermVisualWrapper, call_PanDerm_large_visual
        # The authors recommend the feature before the head for linear probes.
        visual = PanDermVisualWrapper(call_PanDerm_large_visual(None, False, False), 224,
                                      use_prehead_features=True)
        sd = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        sd = sd.get("state_dict", sd)
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    visual.load_state_dict({k.removeprefix("visual."): v for k, v in sd.items()
                            if k.startswith("visual.")}, strict=True)
    visual.eval().to(device)
    torch.set_grad_enabled(False)
    return visual


def make_transform(img_size: int, encoder: str = "dinov2"):
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    mean, std = {"dinov2": (IMAGENET_MEAN, IMAGENET_STD), "dermlip": CLIP_NORM,
                 "dermfm": HALF_NORM}[encoder]
    how = InterpolationMode.BILINEAR if encoder == "dinov2" else InterpolationMode.BICUBIC
    return transforms.Compose([
        transforms.Resize(img_size, interpolation=how, antialias=True),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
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
    ap.add_argument("--encoder", default="dinov2", choices=["dinov2", "dermlip", "dermfm"])
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--shared-originals", action="store_true",
                    help="only original photos of the four Phase 9 classes")
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader

    cfg = load_config(args.config)
    set_seed(cfg["seeds"][0])
    root = repo_root()
    df = pd.read_csv(root / cfg["paths"]["metadata"], dtype=str).fillna("")
    if args.shared_originals:
        df = df[(df.is_augmented_copy != "True") & df.label_shared.isin(
            ["contact_dermatitis", "eczema", "scabies", "tinea_corporis"])]
    cache_root = root / "cache" / "images" / args.variant
    if not cache_root.exists():
        print(f"{cache_root} missing - run scripts/03b_build_resize_cache.py first.")
        return 1

    derm = args.encoder != "dinov2"
    out_dir = root / cfg["paths"]["embeddings"] / (
        f"{args.encoder}_{args.variant}" if derm else args.variant)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"device={device} model={args.encoder if derm else MODEL_NAME} variant={args.variant}")
    model = (build_derm_model(args.encoder, args.weights, device) if derm
             else build_model(device))
    transform = make_transform(cfg["img_size"], args.encoder)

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
        todo_ids = list(todo["image_id"])
        have_mat = ([cached] if cached is not None and len(cached) else [])
        have_ids = list(cached_ids)
        chunks, t0, seen, flushed = [], time.time(), 0, 0
        for batch in loader:
            if derm:
                out = model(batch.to(device))
                out = out[0] if isinstance(out, tuple) else out
            else:
                out = model(pixel_values=batch.to(device)).last_hidden_state[:, 0]
            chunks.append(out.float().cpu().numpy())
            seen += len(batch)
            if seen - flushed >= CHECKPOINT_EVERY:
                save_cache(emb_path, idx_path,
                           np.concatenate(have_mat + chunks, axis=0),
                           have_ids + todo_ids[:seen])
                flushed = seen
            rate = seen / max(time.time() - t0, 1e-9)
            # A carriage return redraws one line on a terminal, but Jupyter and
            # a log file keep every redraw, which turns the progress into one
            # unreadable line thousands of characters long. So: overwrite on a
            # terminal, and report every PROGRESS_EVERY images anywhere else.
            if sys.stdout.isatty():
                print(f"  {seen}/{len(todo)}  {rate:.1f} img/s  "
                      f"eta {(len(todo)-seen)/max(rate,1e-9)/60:.1f} min",
                      end="\r", flush=True)
            elif seen % PROGRESS_EVERY < args.batch_size or seen == len(todo):
                print(f"  {seen}/{len(todo)}  {rate:.1f} img/s  "
                      f"eta {(len(todo)-seen)/max(rate,1e-9)/60:.1f} min",
                      flush=True)
        if sys.stdout.isatty():
            print()

        mat = np.concatenate(have_mat + chunks, axis=0)
        ids = have_ids + todo_ids[:seen]
        save_cache(emb_path, idx_path, mat, ids)
        print(f"  wrote {emb_path}  shape={mat.shape}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
