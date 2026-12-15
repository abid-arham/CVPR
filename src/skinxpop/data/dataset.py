"""Torch Dataset over the harmonisation cache (CLAUDE.md Phase 3).

Three decisions in this file protect the measurements, and all three are the
kind of mistake that leaves no trace in the output.

**The class order is fixed once, by the TRAIN split.** `splits.py` already
drops a val or test row whose class never appears in train. What remains is
the order of the columns in the saved logits. If each split built its own
encoder, fold 2 could order the classes differently from fold 1, and Phase J
would read the wrong column while every number still looked plausible.

**Train and evaluation transforms are two named functions, not one function
with a flag.** A flag can be passed wrong. Augmentation of a validation set
leaks no data, but it does change what the number means, and nothing in the
output would show it.

**The sample carries its row index, not its group string.** The caller maps
the index back to `group_id` and `image_id`. Group-level bootstrapping needs
an exact mapping, and an index cannot be reordered by a collate function.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LABEL_COL = "label_native"
SPLIT_NAMES = ("train", "val", "test")


AUG_STRENGTHS = ("mild", "strong")


def train_transform(img_size: int, strength: str = "mild"):
    """Training augmentation. "mild" is CLAUDE.md Phase 3.2, unchanged.

    "strong" exists because the CNNs overfit. Across 47 completed runs the
    training loss fell by a median of 41x while validation macro-F1 stopped
    improving near 0.41, and on DermaCon the fine-tuned MobileNetV3 scored
    0.339 where the FROZEN probe scored 0.518. A network that loses to a
    linear probe on its own features is memorising.

    Two deliberate limits on how far "strong" goes.

    **No rotation.** A rotated photograph needs padded corners, and this
    project already learned what padding does: SkinDisNet's sheared copies
    pad about 12 percent of the frame with black, which collapsed their
    perceptual hashes and merged 416 patients into 64 groups. A vertical flip
    gives the same orientation invariance -- a lesion photograph has no
    canonical up -- and pads nothing.

    **Hue is barely touched.** Erythema is diagnostic in dermatology, so a
    large hue shift would destroy signal rather than regularise. Brightness,
    contrast and saturation are raised instead.
    """
    from torchvision import transforms
    if strength not in AUG_STRENGTHS:
        raise ValueError(f"unknown strength {strength!r}; expected {AUG_STRENGTHS}")
    strong = strength == "strong"
    ops = [
        transforms.RandomResizedCrop(img_size, antialias=True,
                                     scale=(0.5, 1.0) if strong else (0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
    ]
    if strong:
        ops.append(transforms.RandomVerticalFlip())
        ops.append(transforms.ColorJitter(0.3, 0.3, 0.3, 0.02))
    else:
        ops.append(transforms.ColorJitter(0.2, 0.2, 0.2))
    ops += [transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)


def eval_transform(img_size: int):
    """Deterministic. The same image must always give the same tensor."""
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(img_size, antialias=True),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class LabelSpace:
    """An immutable class order, shared by every split of one run."""

    def __init__(self, classes):
        self.classes = [str(c) for c in classes]
        self._index = {c: i for i, c in enumerate(self.classes)}

    @classmethod
    def from_train(cls, labels) -> "LabelSpace":
        return cls(sorted({str(x) for x in labels}))

    def __len__(self) -> int:
        return len(self.classes)

    def known(self, labels) -> np.ndarray:
        return np.array([str(x) in self._index for x in labels], dtype=bool)

    def encode(self, labels) -> np.ndarray:
        missing = sorted({str(x) for x in labels} - set(self._index))
        if missing:
            raise KeyError(f"classes absent from the train split: {missing}")
        return np.array([self._index[str(x)] for x in labels], dtype=np.int64)


class SkinDataset(Dataset):
    """One cached image per row. Returns (tensor, label, row index)."""

    def __init__(self, frame: pd.DataFrame, cache_root: Path, transform,
                 space: LabelSpace):
        self.paths = [str(p) for p in frame["path"]]
        self.labels = space.encode(frame[LABEL_COL])
        self.root, self.t = Path(cache_root), transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(self.root / self.paths[i]) as im:
            return self.t(im.convert("RGB")), int(self.labels[i]), i


def class_weights(frame: pd.DataFrame, space: LabelSpace) -> np.ndarray:
    """Inverse-frequency weights, from the rows the loader will really see.

    Not from `metadata.csv`. The leaky split puts augmented copies into train,
    which changes every class count; weights taken from the metadata would
    then be wrong for exactly the split RQ1 compares against.

    A class with no rows gets weight 0 rather than infinity.
    """
    y = space.encode(frame[LABEL_COL])
    counts = np.bincount(y, minlength=len(space)).astype(float)
    w = np.zeros(len(space), dtype=np.float32)
    seen = counts > 0
    w[seen] = counts[seen].sum() / (seen.sum() * counts[seen])
    return w


def _attach(split_df: pd.DataFrame, meta: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Join a split file to the metadata, one frame per split name."""
    idx = meta.set_index("image_id", drop=False)
    out = {}
    for name in SPLIT_NAMES:
        ids = [i for i in split_df.loc[split_df.split == name, "image_id"]
               if i in idx.index]
        out[name] = idx.loc[ids].reset_index(drop=True) if ids else idx.iloc[:0]
    return out


def build_loaders(split_df: pd.DataFrame, meta: pd.DataFrame, cache_root: Path,
                  img_size: int = 224, batch_size: int = 32,
                  num_workers: int = 2, seed: int = 0, aug: str = "mild",
                  ) -> tuple[dict, LabelSpace, list[str]]:
    """Loaders for train, val and test, plus the fixed class order.

    Returns ({name: (loader, frame)}, space, notes). The frame is handed back
    so the caller can recover `group_id` and `image_id` from a row index.
    """
    import torch

    frames = _attach(split_df, meta)
    notes: list[str] = []
    if frames["train"].empty:
        raise ValueError("the train split is empty")

    space = LabelSpace.from_train(frames["train"][LABEL_COL])
    for name in ("val", "test"):
        f = frames[name]
        if f.empty:
            continue
        keep = space.known(f[LABEL_COL])
        if not keep.all():
            lost = sorted(set(f.loc[~keep, LABEL_COL]))
            notes.append(f"dropped {int((~keep).sum())} {name} rows, classes "
                         f"absent from train {lost}")
            frames[name] = f[keep].reset_index(drop=True)

    out = {}
    for name in SPLIT_NAMES:
        f = frames[name]
        is_train = name == "train"
        tf = (train_transform(img_size, aug) if is_train
              else eval_transform(img_size))
        ds = SkinDataset(f, cache_root, tf, space)
        gen = torch.Generator().manual_seed(seed) if is_train else None
        out[name] = (DataLoader(ds, batch_size=batch_size, shuffle=is_train,
                                num_workers=num_workers, drop_last=False,
                                generator=gen), f)
    return out, space, notes
