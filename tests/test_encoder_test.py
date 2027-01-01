"""Phase 9: weighting, patient averaging, folds and the statistics."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("et", ROOT / "scripts/13_run_encoder_test.py")
et = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(et)


def test_half_gives_local_photos_half_the_weight_and_every_class_the_same():
    ys, yk = np.repeat([0, 1, 2, 3], [50, 10, 30, 10]), np.repeat([0, 1, 2, 3], 5)
    w = et.domain_weights(ys, yk, "half")
    assert np.isclose(w[len(ys):].sum(), w.sum() / 2)
    assert np.isclose(w.mean(), 1)
    for part, y in ((w[:len(ys)], ys), (w[len(ys):], yk)):
        assert np.allclose(np.bincount(y, part), part.sum() / 4)
    e = et.domain_weights(ys, yk, "equal")
    assert np.isclose(e.mean(), 1) and e[len(ys):].sum() < e.sum() / 4


def test_folds_test_every_photo_once_and_never_split_a_patient():
    g = np.repeat(np.arange(60), 3).astype(str)
    y = np.repeat(np.arange(60) % 4, 3)
    seen = np.zeros(len(y))
    for a, b in et.folds(g, y, 0):
        assert not set(g[a]) & set(g[b])
        seen[b] += 1
    assert (seen == 1).all()


def test_sampled_photos_keep_their_own_row():
    """The pilot looked photos up by index, which sampling resets."""
    f = pd.DataFrame({"label_shared": np.repeat(list("abcd"), 10), "is_augmented_copy": "False",
                      "group_id": np.arange(40).astype(str), "pos": np.arange(500, 540)})
    s = et.rq2.sample_k_by_group(f, 3, 0)
    assert list(s.index) == list(range(12))
    assert (f.set_index("pos").group_id[s.pos].to_numpy() == s.group_id.to_numpy()).all()


def test_patient_average_gives_one_answer():
    out = et.per_patient(np.array([[1.0, 0], [0, 1.0], [0.2, 0.8]]), ["x", "y", "x"])
    assert np.allclose(out, [[0.6, 0.4], [0, 1], [0.6, 0.4]])


def test_bootstrap_with_equal_weights_is_mean_recall_over_repeats():
    rng = np.random.default_rng(1)
    y, groups = np.tile(np.arange(4), 30), np.repeat(np.arange(40), 3).astype(str)
    p = rng.random((3, 120, 4))
    names = sorted(set(groups))
    hit, tot = et.group_hits(p, y, groups, names)
    want = np.mean([et.balanced_accuracy_score(y, x.argmax(1)) for x in p])
    assert np.isclose(et.boot(hit, tot, np.ones((1, len(names))))[0], want)


def test_there_are_exactly_the_primary_tests_that_the_protocol_names():
    got = [c[:2] for c in et.comparisons(et.ENCODERS) if c[3]]
    assert got == [(("dinov2", "half"), ("dinov2", "equal")),
                   (("dermlip", "half"), ("dinov2", "half")),
                   (("dermfm", "half"), ("dinov2", "half"))]
    assert et.N_PRIMARY == 2 * len(got)
