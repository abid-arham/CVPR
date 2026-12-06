"""Contact sheet for human confirmation of the dedupe thresholds.

A threshold chosen from summary statistics alone is a guess. This renders the
decisions the threshold actually made, so they can be judged by eye:

  * pairs it LINKED - if any of these are different lesions, the threshold is
    too loose and unrelated patients are being merged into one group;
  * pairs it did NOT link but which are near misses - if any of these are the
    same lesion, the threshold is too tight and real duplicates are leaking
    across the train/test boundary.

Linked pairs that cross a patient id are shown first, because those are the
only links that can change a group, and so the only ones that can do harm.
"""
from __future__ import annotations

import numpy as np

from ..utils.io import image_path
from .dedupe import phash_pairs, phash_to_uint64

THUMB = 128


def _thumb(cfg, rel_path: str):
    from PIL import Image
    try:
        with Image.open(image_path(cfg, rel_path)) as im:
            return np.asarray(im.convert("RGB").resize((THUMB, THUMB)))
    except Exception:
        return np.full((THUMB, THUMB, 3), 200, dtype=np.uint8)


def _hamming(a: np.uint64, b: np.uint64) -> int:
    return int(np.bitwise_count(np.bitwise_xor(a, b)))


def _collect(df, cfg, max_hamming: int, near_window: int, n_pairs: int):
    """Return (linked, near_miss) lists of (row_i, row_j, distance)."""
    linked, near = [], []
    for ds, sub in df.groupby("dataset"):
        sub = sub[sub["is_augmented_copy"] != "True"].reset_index(drop=True)
        if len(sub) < 2:
            continue
        codes = phash_to_uint64(list(sub["phash"]))
        pat = np.array(sub["patient_id"])
        for i, j in phash_pairs(codes, max_hamming + near_window):
            d = _hamming(codes[i], codes[j])
            rec = (sub.iloc[i], sub.iloc[j], d)
            if d <= max_hamming:
                # Cross-patient links are the consequential ones: they merge
                # two groups that the dataset says are different people.
                linked.append((pat[i] != pat[j] and pat[i] != "" , rec))
            else:
                near.append(rec)
    linked.sort(key=lambda t: not t[0])          # risky links first
    return [r for _, r in linked[:n_pairs]], near[:n_pairs]


def write_contact_sheet(df, cfg, out_path, max_hamming: int = 4,
                        near_window: int = 6, n_pairs: int = 30):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    linked, near = _collect(df, cfg, max_hamming, near_window, n_pairs)
    sections = [(f"LINKED  (Hamming <= {max_hamming})  - merged into one group", linked),
                (f"NOT linked  ({max_hamming} < Hamming <= {max_hamming + near_window})"
                 f"  - kept apart", near)]

    ncol = 5
    rows_per = max(1, -(-max(len(linked), len(near), 1) // ncol))
    fig, axes = plt.subplots(rows_per * 2, ncol,
                             figsize=(ncol * 3.1, rows_per * 2 * 1.95))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")

    for sec, (title, pairs) in enumerate(sections):
        base = sec * rows_per
        for k, (a, b, d) in enumerate(pairs):
            ax = axes[base + k // ncol, k % ncol]
            ax.imshow(np.hstack([_thumb(cfg, a["path"]), _thumb(cfg, b["path"])]))
            pa, pb = a["patient_id"] or "-", b["patient_id"] or "-"
            flag = "  CROSS-PATIENT" if (pa != pb and pa != "-") else ""
            ax.set_title(f"d={d}  {a['dataset']}\n{pa} | {pb}{flag}",
                         fontsize=6.5,
                         color="crimson" if flag else "black")
            ax.axis("off")
        if pairs:
            axes[base, 0].text(0, -0.28, title, transform=axes[base, 0].transAxes,
                               fontsize=11, fontweight="bold", va="bottom")

    fig.suptitle(
        "Dedupe review - confirm or change the threshold.\n"
        "TOP: pairs merged into one group. Any different lesion here = too loose.\n"
        "BOTTOM: near misses kept apart. Any same lesion here = too tight.",
        fontsize=11, y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return {"linked_shown": len(linked), "near_miss_shown": len(near)}
