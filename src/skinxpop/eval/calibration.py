"""Calibration: ECE, NLL, Brier and temperature scaling (CLAUDE.md Phase 6.1).

Everything here reads saved logits, so RQ3 never retrains anything.

One rule carries the whole phase: **the temperature is fitted on validation
logits only.** A T fitted on test logits would make any model look calibrated
and the number would mean nothing. `fit_temperature` therefore takes exactly
one pair of arrays and has no access to a test split.

Scipy's L-BFGS-B does the fit, as CLAUDE.md asks, on log T rather than T so
the search cannot step to a negative temperature.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def softmax(logits) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def apply_temperature(logits, T: float) -> np.ndarray:
    if T <= 0:
        raise ValueError(f"temperature must be positive, got {T}")
    return np.asarray(logits, dtype=np.float64) / float(T)


def nll(probs, y) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    y = np.asarray(y, dtype=int)
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def brier(probs, y) -> float:
    """Multiclass Brier score: mean squared error against the one-hot truth."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((p - onehot) ** 2).sum(axis=1).mean())


def reliability(probs, y, n_bins: int = 15) -> dict:
    """Per-bin confidence, accuracy and count, on 15 equal-width bins."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # The first bin owns its left edge so a confidence of exactly 0 is counted.
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    out = {"edges": edges, "bin_conf": np.zeros(n_bins),
           "bin_acc": np.zeros(n_bins), "bin_count": np.zeros(n_bins, dtype=int)}
    for b in range(n_bins):
        m = idx == b
        out["bin_count"][b] = int(m.sum())
        if m.any():
            out["bin_conf"][b] = conf[m].mean()
            out["bin_acc"][b] = correct[m].mean()
    return out


def ece(probs, y, n_bins: int = 15) -> float:
    """Expected calibration error, equal-width bins, weighted by bin count."""
    r = reliability(probs, y, n_bins)
    n = r["bin_count"].sum()
    if n == 0:
        return float("nan")
    gap = np.abs(r["bin_acc"] - r["bin_conf"]) * r["bin_count"]
    return float(gap.sum() / n)


def fit_temperature(val_logits, val_y, max_iter: int = 200) -> float:
    """The single scalar T that minimises NLL on VALIDATION logits.

    Returns 1.0 (a no-op) when there is nothing to fit, rather than a value
    derived from one or two points.
    """
    from scipy.optimize import minimize
    z = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_y, dtype=int)
    if len(y) < 2 or len(np.unique(y)) < 2:
        return 1.0

    def objective(log_t):
        return nll(softmax(z / np.exp(log_t[0])), y)

    res = minimize(objective, x0=np.array([0.0]), method="L-BFGS-B",
                   bounds=[(np.log(0.05), np.log(20.0))],
                   options={"maxiter": max_iter})
    return float(np.exp(res.x[0]))


def calibration_report(logits, y, n_bins: int = 15, T: float = 1.0) -> dict:
    p = softmax(apply_temperature(logits, T))
    return {"temperature": float(T), "ece": ece(p, y, n_bins),
            "nll": nll(p, y), "brier": brier(p, y),
            "accuracy": float((p.argmax(1) == np.asarray(y, int)).mean()),
            "n": int(len(y))}
