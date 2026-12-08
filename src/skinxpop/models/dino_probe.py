"""Logistic-regression probe on frozen DINOv2 features (CLAUDE.md Phase 2.4).

This is the cheap arm of the whole project. It trains in seconds on cached
embeddings, so it can afford the full 5 seeds x 5 folds that the fine-tuned
CNNs cannot, and it answers RQ1, RQ2 and RQ3 before a single GPU hour is spent.

Two deliberate choices:

**Features are L2-normalised per sample, not standardised.** A StandardScaler
fitted on the source would be carried onto the target, which is a quiet form
of domain adaptation: RQ2 would then measure transfer plus that adaptation,
and the two could not be separated. Per-sample normalisation fits nothing.

**C is tuned on validation only.** CLAUDE.md rule 2: test data never touches
tuning.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

C_GRID = (0.01, 0.1, 1.0, 10.0)


def load_embeddings(cache_root: Path, variant: str, datasets) -> tuple[np.ndarray, list[str]]:
    """Concatenate cached embeddings for `datasets`, with their image_ids."""
    mats, ids = [], []
    for ds in datasets:
        emb = Path(cache_root) / variant / f"{ds}.npy"
        idx = Path(cache_root) / variant / f"{ds}_image_ids.txt"
        if not (emb.exists() and idx.exists()):
            continue
        mats.append(np.load(emb))
        ids.extend(idx.read_text().split())
    if not mats:
        return np.zeros((0, 0), dtype=np.float32), []
    return np.concatenate(mats, axis=0), ids


def build_matrix(emb: np.ndarray, emb_ids: list[str], wanted_ids) -> tuple[np.ndarray, np.ndarray]:
    """Rows of `emb` for `wanted_ids`, plus a mask of which ones were found."""
    pos = {iid: i for i, iid in enumerate(emb_ids)}
    found = np.array([i in pos for i in wanted_ids], dtype=bool)
    rows = [pos[i] for i in np.asarray(wanted_ids)[found]]
    return emb[rows], found


def _make(C: float, seed: int) -> Pipeline:
    return Pipeline([
        ("norm", Normalizer(norm="l2")),
        ("clf", LogisticRegression(
            C=C, class_weight="balanced", max_iter=3000,
            random_state=seed)),
    ])


class DinoProbe:
    """Linear probe with C selected on a held-out validation split."""

    def __init__(self, C_grid=C_GRID, seed: int = 0, metric: str = "balanced_accuracy"):
        self.C_grid, self.seed, self.metric = tuple(C_grid), seed, metric
        self.best_C_: float | None = None
        self.val_scores_: dict[float, float] = {}
        self.model_: Pipeline | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, X_train, y_train, X_val, y_val) -> "DinoProbe":
        from ..eval.metrics import compute_metrics
        best_score = -np.inf
        for C in self.C_grid:
            m = _make(C, self.seed).fit(X_train, y_train)
            score = compute_metrics(y_val, m.predict(X_val))[self.metric]
            self.val_scores_[C] = float(score)
            if score > best_score:
                best_score, self.best_C_, self.model_ = score, C, m
        # Refit on train only: validation stays untouched evidence, and the
        # fitted C must not be rewarded with the data that chose it.
        self.model_ = _make(self.best_C_, self.seed).fit(X_train, y_train)
        self.classes_ = self.model_.named_steps["clf"].classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def decision_logits(self, X) -> np.ndarray:
        """Pre-softmax scores, saved so RQ3 runs offline without refitting.

        sklearn gives a single column for two classes; RQ3's calibration code
        expects one column per class, so the binary case is widened here.
        """
        d = self.model_.decision_function(X)
        if d.ndim == 1:
            d = np.column_stack([-d, d])
        return d
