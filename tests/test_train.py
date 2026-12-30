"""Tests for the CNN arm (CLAUDE.md Phase 3).

These exist because of arithmetic. A fold on a T4 costs minutes; the full RQ1
matrix costs hours. Every fault these tests catch would otherwise be found
after the GPU budget was spent, and two of them would not be found at all,
because the run completes and reports a healthy curve.

The two silent ones:

* A resume that restores weights but not the scheduler and the patience
  counter. The cosine schedule restarts, early stopping forgets, and the
  result is wrong with no symptom.
* A per-split label encoder. Each fold would then order the logit columns its
  own way, and Phase J would read the wrong column for every class.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from skinxpop.data.dataset import (  # noqa: E402
    LabelSpace, build_loaders, class_weights, eval_transform, train_transform,
)
from skinxpop.models.cnn import MODELS, build_model, param_groups  # noqa: E402
from skinxpop.train import TrainConfig, fit, predict_logits, save_logits  # noqa: E402

IMG = 64
CLASSES = ("alpha", "beta", "gamma")


def make_corpus(tmp: Path, per_class: int = 8):
    """A cache tree, a metadata frame and a group-disjoint split."""
    from PIL import Image
    cache = tmp / "cache" / "images" / "h0"
    rng = np.random.default_rng(0)
    rows = []
    for ci, cname in enumerate(CLASSES):
        for i in range(per_class):
            rel = f"fake/{cname}/{i:03d}.jpg"
            f = cache / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            # A per-class colour bias, so the loop has a signal to find.
            base = np.full((IMG, IMG, 3), 40 * ci + 20, dtype=np.uint8)
            noise = rng.integers(0, 40, (IMG, IMG, 3), dtype=np.uint8)
            Image.fromarray((base + noise).astype(np.uint8)).save(f, "JPEG")
            rows.append({"image_id": f"{cname}_{i:03d}", "path": rel,
                         "dataset": "fake", "label_native": cname,
                         "group_id": f"g_{cname}_{i:03d}",
                         "is_augmented_copy": "False"})
    meta = pd.DataFrame(rows)

    # 4 train, 2 val, 2 test per class. Groups are unique per image here, so
    # splitting by row also splits by group.
    parts = []
    for cname in CLASSES:
        sub = meta[meta.label_native == cname]
        for name, rows_ in (("train", sub.iloc[:4]), ("val", sub.iloc[4:6]),
                            ("test", sub.iloc[6:8])):
            parts.append(pd.DataFrame({"image_id": rows_.image_id,
                                       "split": name}))
    return cache, meta, pd.concat(parts, ignore_index=True)


@pytest.fixture
def corpus(tmp_path):
    return make_corpus(tmp_path)


# --- transforms ----------------------------------------------------------

def test_eval_transform_is_deterministic_and_train_is_not(corpus):
    from PIL import Image
    cache, meta, _ = corpus
    im = Image.open(cache / meta.path.iloc[0]).convert("RGB")
    ev = eval_transform(IMG)
    assert torch.allclose(ev(im), ev(im)), "evaluation must not be random"
    tr = train_transform(IMG)
    assert not all(torch.allclose(tr(im), tr(im)) for _ in range(5)), \
        "train transform produced identical output five times; "\
        "augmentation is not applied"


# --- label space ---------------------------------------------------------

def test_label_space_order_is_sorted_and_stable():
    a = LabelSpace.from_train(["beta", "alpha", "beta"])
    b = LabelSpace.from_train(["alpha", "beta"])
    assert a.classes == b.classes == ["alpha", "beta"]
    assert list(a.encode(["alpha", "beta"])) == [0, 1]


def test_label_space_refuses_an_unknown_class():
    s = LabelSpace.from_train(["alpha"])
    with pytest.raises(KeyError):
        s.encode(["beta"])


# --- loaders -------------------------------------------------------------

def test_no_group_appears_in_two_loaders(corpus):
    cache, meta, split = corpus
    loaders, _, _ = build_loaders(split, meta, cache, img_size=IMG,
                                  batch_size=4, num_workers=0)
    seen = {k: set(v[1]["group_id"]) for k, v in loaders.items()}
    assert not seen["train"] & seen["val"]
    assert not seen["train"] & seen["test"]
    assert not seen["val"] & seen["test"]


def test_class_weights_come_from_the_train_frame(corpus):
    cache, meta, split = corpus
    _, space, _ = build_loaders(split, meta, cache, img_size=IMG,
                                batch_size=4, num_workers=0)
    frame = pd.concat([meta[meta.label_native == "alpha"].iloc[:4],
                       meta[meta.label_native == "beta"].iloc[:8],
                       meta[meta.label_native == "gamma"].iloc[:3]])
    w = class_weights(frame, space)
    counts = np.array([4.0, 8.0, 3.0])
    expected = counts.sum() / (3 * counts)
    assert np.allclose(w, expected)
    # A rarer class must get the larger weight.
    assert w[2] > w[0] > w[1]


def test_class_weights_give_an_absent_class_zero_not_infinity(corpus):
    cache, meta, split = corpus
    _, space, _ = build_loaders(split, meta, cache, img_size=IMG,
                                batch_size=4, num_workers=0)
    frame = meta[meta.label_native != "gamma"]
    w = class_weights(frame, space)
    assert np.isfinite(w).all()
    assert w[space.classes.index("gamma")] == 0.0


# --- models --------------------------------------------------------------

@pytest.mark.parametrize("name", MODELS)
def test_param_groups_cover_every_trainable_tensor(name):
    m = build_model(name, 3, pretrained=False)
    groups = param_groups(m, 3e-4, 1e-4)
    covered = sum(len(g["params"]) for g in groups)
    assert covered == sum(1 for p in m.parameters() if p.requires_grad)
    assert [g["name"] for g in groups] == ["head", "backbone"]
    assert groups[0]["lr"] > groups[1]["lr"]


# --- logits placement ----------------------------------------------------

def test_predict_logits_places_rows_by_index_not_batch_order(corpus):
    cache, meta, split = corpus
    loaders, space, _ = build_loaders(split, meta, cache, img_size=IMG,
                                      batch_size=4, num_workers=0)
    model = build_model("mobilenetv3_large_100", len(space), pretrained=False)
    frame = loaders["test"][1]
    ordered, y = predict_logits(model, loaders["test"][0], len(frame),
                                len(space), "cpu")
    # The same loader wrapped in a shuffling loader must give the same rows.
    from torch.utils.data import DataLoader
    shuffled = DataLoader(loaders["test"][0].dataset, batch_size=3,
                          shuffle=True, num_workers=0)
    again, y2 = predict_logits(model, shuffled, len(frame), len(space), "cpu")
    assert np.allclose(ordered, again, atol=1e-5)
    assert np.array_equal(y, y2)


# --- the loop ------------------------------------------------------------

def _run(corpus, tmp_path, epochs, resume=True, run_id="t"):
    cache, meta, split = corpus
    loaders, space, _ = build_loaders(split, meta, cache, img_size=IMG,
                                      batch_size=4, num_workers=0, seed=0)
    frames = {k: v[1] for k, v in loaders.items()}
    model = build_model("mobilenetv3_large_100", len(space), pretrained=False)
    cfg = TrainConfig(epochs=epochs, patience=99, amp=False)
    return fit(model, loaders, frames, space, cfg, run_id,
               ckpt_dir=tmp_path / "ck" / run_id,
               log_path=tmp_path / "log.jsonl", device="cpu",
               resume=resume), space, frames


def test_one_epoch_runs_and_reports_metrics(corpus, tmp_path):
    res, space, frames = _run(corpus, tmp_path, epochs=1)
    assert res["epochs_run"] == 1
    for m in ("accuracy", "balanced_accuracy", "macro_f1"):
        assert 0.0 <= res[m] <= 1.0
    assert res["n_test_groups"] == len(frames["test"])


def test_checkpoints_are_written(corpus, tmp_path):
    _run(corpus, tmp_path, epochs=1)
    assert (tmp_path / "ck" / "t" / "last.pt").exists()
    assert (tmp_path / "ck" / "t" / "best.pt").exists()


def test_a_resume_continues_and_does_not_restart(corpus, tmp_path):
    """The silent bug: a resume that forgets the epoch and the schedule."""
    first, _, _ = _run(corpus, tmp_path, epochs=1, run_id="r")
    assert [h["epoch"] for h in first["history"]] == [0]
    second, _, _ = _run(corpus, tmp_path, epochs=3, run_id="r")
    assert [h["epoch"] for h in second["history"]] == [1, 2], \
        "a resume repeated epoch 0; the schedule and patience would reset"
    assert second["epochs_run"] == 2


def test_a_resume_into_a_different_class_order_raises(corpus, tmp_path):
    cache, meta, split = corpus
    _run(corpus, tmp_path, epochs=1, run_id="x")
    # Same checkpoint, a two-class problem: the logit columns would not match.
    two = meta[meta.label_native != "gamma"]
    sub = split[split.image_id.isin(two.image_id)]
    loaders, space, _ = build_loaders(sub, two, cache, img_size=IMG,
                                      batch_size=4, num_workers=0)
    frames = {k: v[1] for k, v in loaders.items()}
    model = build_model("mobilenetv3_large_100", len(space), pretrained=False)
    with pytest.raises(RuntimeError, match="different class order"):
        fit(model, loaders, frames, space,
            TrainConfig(epochs=1, amp=False), "x",
            ckpt_dir=tmp_path / "ck" / "x", device="cpu", resume=True)


def test_early_stopping_fires_on_validation_not_test(corpus, tmp_path):
    cache, meta, split = corpus
    loaders, space, _ = build_loaders(split, meta, cache, img_size=IMG,
                                      batch_size=4, num_workers=0)
    frames = {k: v[1] for k, v in loaders.items()}
    model = build_model("mobilenetv3_large_100", len(space), pretrained=False)
    cfg = TrainConfig(epochs=12, patience=1, amp=False)
    res = fit(model, loaders, frames, space, cfg, "es",
              ckpt_dir=tmp_path / "ck" / "es", device="cpu")
    assert res["epochs_run"] < 12, "patience=1 never stopped the run"
    for h in res["history"]:
        assert "val_macro_f1" in h
        assert not any(k.startswith("test") for k in h), \
            "the per-epoch log mentions test data"


def test_saved_logits_match_the_rq1_schema(corpus, tmp_path):
    res, space, frames = _run(corpus, tmp_path, epochs=1, run_id="s")
    out = tmp_path / "logits" / "s.npz"
    save_logits(res, out)
    z = np.load(out, allow_pickle=False)
    needed = {"logits", "y_true", "groups", "image_ids", "classes",
              "val_logits", "val_y"}
    assert needed <= set(z.files)
    assert z["logits"].shape == (len(frames["test"]), len(space))
    assert list(z["classes"]) == list(space.classes)
    assert len(z["image_ids"]) == len(frames["test"])
    assert set(z["y_true"]) <= set(range(len(space)))


# --- the regularised recipe ---------------------------------------------

def test_dropout_is_off_by_default_and_on_when_asked():
    """The 47 runs already on disk used drop_rate 0.0; the default must match."""
    import torch.nn as nn
    base = build_model("mobilenetv3_large_100", 3, pretrained=False)
    assert base.drop_rate == 0.0
    assert not [m for m in base.modules()
                if isinstance(m, nn.Dropout) and m.p > 0]
    reg = build_model("mobilenetv3_large_100", 3, pretrained=False, drop_rate=0.3)
    assert reg.drop_rate == 0.3


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5])
def test_build_model_rejects_an_impossible_drop_rate(bad):
    with pytest.raises(ValueError):
        build_model("mobilenetv3_large_100", 3, pretrained=False, drop_rate=bad)


def test_recipe_tag_is_empty_for_the_baseline_only():
    """An empty tag keeps every run_id on disk valid; anything else must differ."""
    from skinxpop.models.cnn import recipe_tag
    assert recipe_tag() == ""
    assert recipe_tag(0.0, "mild") == ""
    tags = {recipe_tag(0.3, "strong"), recipe_tag(0.3, "mild"),
            recipe_tag(0.5, "strong"), recipe_tag(0.0, "strong")}
    assert "" not in tags
    assert len(tags) == 4, "two different recipes share a tag and would collide"


def test_strong_augmentation_is_stronger_but_still_deterministic_at_eval(corpus):
    """Stronger training augmentation must not leak into evaluation."""
    from PIL import Image
    from skinxpop.data.dataset import train_transform
    cache, meta, _ = corpus
    im = Image.open(cache / meta.path.iloc[0]).convert("RGB")
    mild, strong = train_transform(IMG, "mild"), train_transform(IMG, "strong")
    # 12 unseeded draws were too few: mild won by chance about 1 time in 7.
    torch.manual_seed(0)
    spread = lambda t: float(np.std([t(im).std().item() for _ in range(200)]))
    assert spread(strong) > spread(mild), "strong augmentation varies no more"
    ev = eval_transform(IMG)
    assert torch.allclose(ev(im), ev(im))


def test_unknown_augmentation_strength_raises():
    from skinxpop.data.dataset import train_transform
    with pytest.raises(ValueError, match="unknown strength"):
        train_transform(64, "extreme")


def test_strong_augmentation_adds_no_padding(corpus):
    """No rotation, so no black corners.

    SkinDisNet's sheared copies pad about 12 percent of the frame with black,
    which collapsed their perceptual hashes and merged 416 patients into 64
    groups. An augmentation that reintroduces padding would repeat that.
    """
    from PIL import Image
    from skinxpop.data.dataset import train_transform
    cache, meta, _ = corpus
    im = Image.open(cache / meta.path.iloc[0]).convert("RGB")
    t = train_transform(IMG, "strong")
    for _ in range(12):
        x = t(im)
        corners = [x[:, 0, 0], x[:, 0, -1], x[:, -1, 0], x[:, -1, -1]]
        assert not any(float(c.abs().sum()) == 0.0 for c in corners), \
            "a corner is exactly zero; the transform padded the frame"


def test_loaders_accept_the_strength_and_keep_eval_clean(corpus):
    cache, meta, split = corpus
    loaders, _, _ = build_loaders(split, meta, cache, img_size=IMG,
                                  batch_size=4, num_workers=0, aug="strong")
    names = [type(o).__name__ for o in loaders["train"][0].dataset.t.transforms]
    assert "RandomVerticalFlip" in names
    ev = [type(o).__name__ for o in loaders["test"][0].dataset.t.transforms]
    assert not any(n.startswith("Random") for n in ev), \
        "an evaluation loader is applying random augmentation"
