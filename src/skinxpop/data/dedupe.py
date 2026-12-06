"""Near-duplicate detection and group assignment (CLAUDE.md Phase 1).

`group_id` is the unit every split is made on, so it decides whether the whole
leakage-safety claim holds. Two images share a group when they share a patient
**or** when they are near-duplicates of each other.

Two independent link rules are used, because each catches what the other
misses. A perceptual hash catches resize, re-encode and small crops but is
defeated by rotation and strong colour shifts. Cosine similarity on frozen
DINOv2 features catches those, and also catches two photographs of the same
lesion taken moments apart, which no hash will ever match.
"""
from __future__ import annotations

import numpy as np


class UnionFind:
    """Disjoint-set over arbitrary hashable keys, with path compression."""

    def __init__(self) -> None:
        self.parent: dict = {}
        self.rank: dict = {}

    def add(self, x) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x):
        self.add(x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:          # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def groups(self) -> dict:
        """key -> sorted list of members of its component."""
        out: dict = {}
        for x in self.parent:
            out.setdefault(self.find(x), []).append(x)
        return {k: sorted(v, key=str) for k, v in out.items()}


def phash_to_uint64(hexes) -> np.ndarray:
    """Hex pHash strings -> uint64, so Hamming distance is a popcount."""
    out = np.zeros(len(hexes), dtype=np.uint64)
    for i, h in enumerate(hexes):
        try:
            out[i] = np.uint64(int(str(h), 16))
        except (ValueError, TypeError):
            out[i] = np.uint64(0)
    return out


def phash_pairs(codes: np.ndarray, max_hamming: int, chunk: int = 512):
    """Yield (i, j) with i < j whose hashes differ by <= max_hamming bits.

    Chunked so the full n x n matrix is never held in memory: SkinDisNet alone
    would need 187 M comparisons.
    """
    n = len(codes)
    valid = codes != np.uint64(0)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        block = codes[start:stop, None]
        dist = np.bitwise_count(np.bitwise_xor(block, codes[None, :]))
        hits = dist <= max_hamming
        hits &= valid[start:stop, None] & valid[None, :]
        rows, cols = np.nonzero(hits)
        rows = rows + start
        keep = rows < cols
        yield from zip(rows[keep].tolist(), cols[keep].tolist())


def cosine_pairs(emb: np.ndarray, threshold: float, chunk: int = 512):
    """Yield (i, j) with i < j whose embeddings have cosine >= threshold."""
    if emb is None or len(emb) == 0:
        return
    x = emb.astype(np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    x = x / norms
    n = len(x)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        sims = x[start:stop] @ x.T
        rows, cols = np.nonzero(sims >= threshold)
        rows = rows + start
        keep = rows < cols
        yield from zip(rows[keep].tolist(), cols[keep].tolist())


def cluster_dataset(image_ids, codes, emb=None, max_hamming=6, cosine=0.95,
                    linkable=None):
    """Cluster one dataset's images. Returns (image_id -> cluster_id, stats).

    `linkable` is an optional boolean mask selecting which images may form
    links. Restricting it to non-augmented images matters: SkinDisNet's shear
    augmentation (`_07`) pads about 12% of each frame with black, which
    dominates the DCT and makes the hash degenerate. Those 1,710 sheared files
    produce only 1,664 distinct hashes, against 1,710 distinct for the 1,710
    originals, and the collisions chain unrelated patients together. At
    Hamming 6 that collapsed 416 patients into 64 groups, one holding 12,336
    of 13,680 images. An augmented copy's group is already known exactly from
    its filename, so hashing it adds no information and only adds error.
    """
    uf = UnionFind()
    for iid in image_ids:
        uf.add(iid)

    if linkable is None:
        linkable = np.ones(len(image_ids), dtype=bool)
    linkable = np.asarray(linkable, dtype=bool)
    codes = np.where(linkable, codes, np.uint64(0))   # 0 is skipped as invalid

    n_phash = n_cos = 0
    for i, j in phash_pairs(codes, max_hamming):
        uf.union(image_ids[i], image_ids[j])
        n_phash += 1
    if emb is not None:
        for i, j in cosine_pairs(emb, cosine):
            if not (linkable[i] and linkable[j]):
                continue
            uf.union(image_ids[i], image_ids[j])
            n_cos += 1

    comps = uf.groups()
    cluster_of = {}
    for idx, (_, members) in enumerate(sorted(comps.items(), key=lambda kv: str(kv[0]))):
        for m in members:
            cluster_of[m] = idx
    sizes = [len(v) for v in comps.values()]
    stats = {
        "images": len(image_ids),
        "clusters": len(comps),
        "largest_cluster": max(sizes) if sizes else 0,
        "phash_links": n_phash,
        "cosine_links": n_cos,
        "singletons": sum(1 for s in sizes if s == 1),
        "linkable": int(linkable.sum()),
    }
    return cluster_of, stats


def assign_group_ids(df, cluster_col="dup_cluster_id", patient_col="patient_id",
                     dataset_col="dataset"):
    """group_id = union-find over (patient_id, dup_cluster_id), per dataset.

    Two images share a group if they share a patient OR sit in one duplicate
    cluster. Grouping is never done across datasets: an image in one country
    can only leak into a split through its own dataset.
    """
    uf = UnionFind()
    for row in df.itertuples(index=False):
        iid = getattr(row, "image_id")
        ds = getattr(row, dataset_col)
        uf.add(iid)
        patient = str(getattr(row, patient_col) or "")
        if patient:
            uf.union(iid, ("patient", ds, patient))
        cluster = getattr(row, cluster_col)
        if cluster != "" and cluster is not None and not _isnan(cluster):
            uf.union(iid, ("cluster", ds, int(cluster)))

    roots: dict = {}
    out = []
    for row in df.itertuples(index=False):
        iid = getattr(row, "image_id")
        ds = getattr(row, dataset_col)
        root = uf.find(iid)
        if root not in roots:
            roots[root] = f"{ds}_g{len(roots):05d}"
        out.append(roots[root])
    return out


def _isnan(x) -> bool:
    try:
        return bool(np.isnan(float(x)))
    except (TypeError, ValueError):
        return False
