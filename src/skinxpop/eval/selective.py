"""Selective prediction: risk, coverage and AURC (CLAUDE.md Phase 6.3).

The clinically meaningful form of RQ3. The model abstains below a confidence
threshold, and the question is whether the cases it keeps are safer than the
cases it refuses. Confidence is the maximum softmax probability, which is the
baseline every selective-prediction paper reports first.

Risk is error among the ACCEPTED cases. It is not error over everything, so a
model that abstains on its hard cases shows a falling risk as coverage falls.
If risk does not fall, the confidence score carries no useful ordering, and
referral would not help a clinician.
"""
from __future__ import annotations

import numpy as np


def risk_coverage(probs, y) -> dict:
    """Risk among accepted cases, at every coverage from 1/n to 1.

    Ties in confidence are broken by position. With real logits exact ties are
    rare, and a tie-aware curve would differ only in the last decimal.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    if len(y) == 0:
        return {"coverage": np.array([]), "risk": np.array([]),
                "threshold": np.array([])}
    conf = p.max(axis=1)
    wrong = (p.argmax(axis=1) != y).astype(float)
    order = np.argsort(-conf, kind="stable")          # most confident first
    k = np.arange(1, len(y) + 1)
    return {"coverage": k / len(y),
            "risk": np.cumsum(wrong[order]) / k,
            "threshold": conf[order]}


def aurc(probs, y) -> float:
    """Area under the risk-coverage curve. Lower is better."""
    rc = risk_coverage(probs, y)
    if len(rc["coverage"]) < 2:
        return float("nan")
    return float(np.trapezoid(rc["risk"], rc["coverage"]))


def accuracy_at_coverage(probs, y, coverage: float) -> dict:
    """Accuracy among the most confident `coverage` share of cases."""
    if not 0.0 < coverage <= 1.0:
        raise ValueError(f"coverage must be in (0, 1], got {coverage}")
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    n = max(int(round(coverage * len(y))), 1) if len(y) else 0
    if n == 0:
        return {"coverage": coverage, "n_accepted": 0,
                "accuracy": float("nan"), "risk": float("nan")}
    keep = np.argsort(-p.max(axis=1), kind="stable")[:n]
    acc = float((p[keep].argmax(axis=1) == y[keep]).mean())
    return {"coverage": coverage, "n_accepted": n, "accuracy": acc,
            "risk": 1.0 - acc}


def selective_report(probs, y, coverages=(1.0, 0.9, 0.8)) -> dict:
    out = {"aurc": aurc(probs, y)}
    for c in coverages:
        r = accuracy_at_coverage(probs, y, c)
        out[f"acc@{int(c * 100)}"] = r["accuracy"]
        out[f"n@{int(c * 100)}"] = r["n_accepted"]
    return out
