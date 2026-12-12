"""Classification metrics with group-level uncertainty (CLAUDE.md Phase 4).

Two choices here matter more than the metric definitions.

**Error bars resample GROUPS, not images.** A patient with 13 photographs is
one independent observation, not 13. Bootstrapping over images would treat
correlated photographs as independent evidence and report confidence
intervals several times narrower than the data supports.

**Balanced accuracy and macro-F1 carry the headline.** DermaCon's eight main
classes run from 2,227 images to 37; plain accuracy on that is close to a
report of the majority class's share.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
)

METRICS = ("accuracy", "balanced_accuracy", "macro_f1")


_SINGLE = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "macro_f1": lambda a, b: f1_score(a, b, average="macro", zero_division=0),
}


def one_metric(y_true, y_pred, metric: str) -> float:
    """Just the metric asked for.

    The bootstrap runs 1,000 resamples per interval and the confound probe
    asks for hundreds of intervals, so this is the hottest loop in the
    project. `compute_metrics` costs about 3.4x as much here because it also
    computes the two metrics the caller then discards.
    """
    try:
        fn = _SINGLE[metric]
    except KeyError:
        raise KeyError(f"unknown metric {metric!r}; expected one of {METRICS}")
    return float(fn(y_true, y_pred))


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        return {m: float("nan") for m in METRICS}
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def bootstrap_ci_over_groups(y_true, y_pred, groups, metric: str = "balanced_accuracy",
                             n_boot: int = 1000, alpha: float = 0.05,
                             seed: int = 0) -> tuple[float, float, float]:
    """(point estimate, low, high) resampling GROUPS with replacement.

    Returns NaN bounds when there are too few groups to resample meaningfully,
    rather than inventing a tight interval from almost no evidence.
    """
    y_true, y_pred, groups = (np.asarray(y_true), np.asarray(y_pred),
                              np.asarray(groups))
    point = one_metric(y_true, y_pred, metric) if len(y_true) else float("nan")
    uniq = np.unique(groups)
    if len(uniq) < 2 or len(y_true) == 0:
        return point, float("nan"), float("nan")

    index_of = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    stats = []
    # A resample can hold a class the predictions never name. sklearn warns on
    # each one; over 1000 resamples x many runs that buries the real output.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        stats = _bootstrap_loop(rng, uniq, index_of, y_true, y_pred, metric,
                                n_boot)
    if len(stats) < 20:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def _bootstrap_loop(rng, uniq, index_of, y_true, y_pred, metric, n_boot):
    stats = []
    for _ in range(n_boot):
        picked = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([index_of[g] for g in picked])
        # A resample holding one class cannot be scored; skip it rather than
        # letting a zero-division fill it in as if it were a real value.
        if len(np.unique(y_true[idx])) < 2:
            continue
        stats.append(one_metric(y_true[idx], y_pred[idx], metric))
    return stats


def aggregate_runs(records, metric: str) -> dict[str, float]:
    """Mean and standard deviation of one metric over folds x seeds."""
    vals = np.array([r[metric] for r in records
                     if r.get(metric) is not None and not np.isnan(r[metric])],
                    dtype=float)
    if len(vals) == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {"mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "n": int(len(vals))}


def paired_wilcoxon(a, b) -> dict[str, float]:
    """Paired Wilcoxon signed-rank over matched folds.

    CLAUDE.md forbids calling one model better without this. Returns NaN when
    there are too few pairs or every difference is zero, so the caller must
    say 'statistically tied' rather than read a p-value that does not exist.
    """
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError(f"unpaired inputs: {len(a)} vs {len(b)}")
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    diff = a - b
    if len(a) < 5 or np.allclose(diff, 0):
        return {"statistic": float("nan"), "p_value": float("nan"),
                "n_pairs": int(len(a)), "median_diff": float(np.median(diff))
                if len(a) else float("nan")}
    stat, p = wilcoxon(a, b)
    return {"statistic": float(stat), "p_value": float(p),
            "n_pairs": int(len(a)), "median_diff": float(np.median(diff))}


def verdict(p_value: float, alpha: float = 0.05) -> str:
    if np.isnan(p_value):
        return "statistically tied (too few pairs to test)"
    return "different" if p_value < alpha else "statistically tied"
