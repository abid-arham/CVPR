"""Phase 1 guard: duplicates must land in one group, or every split is a lie."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skinxpop.data.dedupe import (
    UnionFind, assign_group_ids, cluster_dataset, cosine_pairs,
    phash_pairs, phash_to_uint64,
)


def _phash(img) -> str:
    import imagehash
    return str(imagehash.phash(img))


@pytest.fixture
def synthetic_images():
    """A photograph, a brightened copy, a flipped copy, and an unrelated image."""
    from PIL import Image, ImageEnhance
    rng = np.random.default_rng(0)
    # Smooth low-frequency content, so pHash sees real structure, not noise.
    base = rng.normal(0, 1, (16, 16, 3)).repeat(16, 0).repeat(16, 1)
    base = ((base - base.min()) / (np.ptp(base) + 1e-9) * 255).astype(np.uint8)
    original = Image.fromarray(base)

    brightened = ImageEnhance.Brightness(original).enhance(1.25)
    flipped = original.transpose(Image.FLIP_LEFT_RIGHT)

    other = rng.normal(0, 1, (16, 16, 3)).repeat(16, 0).repeat(16, 1)
    other = ((other - other.min()) / (np.ptp(other) + 1e-9) * 255).astype(np.uint8)
    unrelated = Image.fromarray(other)
    return original, brightened, flipped, unrelated


def test_brightened_copy_is_linked_by_phash(synthetic_images):
    original, brightened, _, unrelated = synthetic_images
    codes = phash_to_uint64([_phash(original), _phash(brightened), _phash(unrelated)])
    pairs = set(phash_pairs(codes, max_hamming=6))
    assert (0, 1) in pairs, "a brightened copy must link to its original"
    assert (0, 2) not in pairs and (1, 2) not in pairs, "unrelated images must not link"


def test_flipped_copy_is_linked_by_embedding_not_phash(synthetic_images):
    """pHash is not flip-invariant. That is why a second link rule exists."""
    original, _, flipped, _ = synthetic_images
    codes = phash_to_uint64([_phash(original), _phash(flipped)])
    phash_linked = (0, 1) in set(phash_pairs(codes, max_hamming=6))

    # A feature extractor that is near-invariant to a horizontal flip.
    emb = np.array([[1.0, 0.0, 0.0], [0.999, 0.01, 0.0]], dtype=np.float32)
    cosine_linked = (0, 1) in set(cosine_pairs(emb, threshold=0.95))

    assert cosine_linked, "cosine must catch what the hash misses"
    assert phash_linked or cosine_linked, "the two rules together must catch the flip"


def test_all_copies_land_in_one_group(synthetic_images):
    original, brightened, flipped, unrelated = synthetic_images
    ids = ["img_orig", "img_bright", "img_flip", "img_other"]
    codes = phash_to_uint64([_phash(i) for i in
                             (original, brightened, flipped, unrelated)])
    emb = np.array([[1.0, 0.0], [1.0, 0.01], [0.999, 0.0], [0.0, 1.0]],
                   dtype=np.float32)
    cluster_of, stats = cluster_dataset(ids, codes, emb, max_hamming=6, cosine=0.95)

    assert cluster_of["img_orig"] == cluster_of["img_bright"] == cluster_of["img_flip"]
    assert cluster_of["img_other"] != cluster_of["img_orig"]
    assert stats["clusters"] == 2


def test_group_id_unions_patient_and_cluster():
    """Two images share a group if they share a patient OR a duplicate cluster."""
    df = pd.DataFrame([
        # Same patient, different clusters -> one group.
        {"image_id": "a", "dataset": "d", "patient_id": "P1", "dup_cluster_id": 0},
        {"image_id": "b", "dataset": "d", "patient_id": "P1", "dup_cluster_id": 1},
        # No patient id, but duplicates of each other -> one group.
        {"image_id": "c", "dataset": "d", "patient_id": "",   "dup_cluster_id": 2},
        {"image_id": "e", "dataset": "d", "patient_id": "",   "dup_cluster_id": 2},
        # Unrelated.
        {"image_id": "f", "dataset": "d", "patient_id": "P9", "dup_cluster_id": 3},
    ])
    g = assign_group_ids(df)
    df["group_id"] = g
    gid = dict(zip(df.image_id, df.group_id))
    assert gid["a"] == gid["b"]
    assert gid["c"] == gid["e"]
    assert len({gid["a"], gid["c"], gid["f"]}) == 3


def test_a_cluster_spanning_patients_merges_them():
    """If two patients' images are duplicates, both patients become one group.

    This is the case that matters: the same photograph filed under two patient
    ids would otherwise be split across train and test.
    """
    df = pd.DataFrame([
        {"image_id": "a", "dataset": "d", "patient_id": "P1", "dup_cluster_id": 0},
        {"image_id": "b", "dataset": "d", "patient_id": "P2", "dup_cluster_id": 0},
        {"image_id": "c", "dataset": "d", "patient_id": "P3", "dup_cluster_id": 1},
    ])
    gid = dict(zip(df.image_id, assign_group_ids(df)))
    assert gid["a"] == gid["b"], "a shared duplicate must merge the two patients"
    assert gid["c"] != gid["a"]


def test_groups_never_span_datasets():
    """Identical cluster ids in different datasets must not merge."""
    df = pd.DataFrame([
        {"image_id": "a", "dataset": "d1", "patient_id": "", "dup_cluster_id": 0},
        {"image_id": "b", "dataset": "d2", "patient_id": "", "dup_cluster_id": 0},
    ])
    gid = dict(zip(df.image_id, assign_group_ids(df)))
    assert gid["a"] != gid["b"]


def test_union_find_is_transitive():
    uf = UnionFind()
    uf.union(1, 2); uf.union(2, 3); uf.union(4, 5)
    assert uf.find(1) == uf.find(3)
    assert uf.find(1) != uf.find(4)
    assert len(uf.groups()) == 2
