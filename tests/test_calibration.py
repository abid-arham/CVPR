"""Tests for calibration and selective prediction (CLAUDE.md Phase 6.5).

The three CLAUDE.md names explicitly are here: ECE near zero on a calibrated
synthetic set, a sane risk-coverage curve on a toy set, and temperature
scaling that lowers NLL on overconfident logits.

The fourth test matters as much and is easy to forget: the temperature must be
fitted on validation logits alone. A T fitted on test logits flatters every
model, and the resulting ECE would be meaningless.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.eval.calibration import (  # noqa: E402
    apply_temperature, brier, calibration_report, ece, fit_temperature, nll,
    reliability, softmax,
)
from skinxpop.eval.selective import (  # noqa: E402
    accuracy_at_coverage, aurc, risk_coverage, selective_report,
)


def calibrated_set(n=40000, k=4, seed=0):
    """Probabilities, and labels drawn FROM them. Calibrated by construction."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 1.5, (n, k))
    p = softmax(logits)
    y = np.array([rng.choice(k, p=row) for row in p])
    return logits, p, y


# --- the three CLAUDE.md asks -------------------------------------------

def test_ece_of_a_calibrated_set_is_near_zero():
    _, p, y = calibrated_set()
    assert ece(p, y, n_bins=15) < 0.02


def test_ece_of_an_overconfident_set_is_large():
    logits, _, y = calibrated_set()
    sharp = softmax(logits * 5.0)          # same ordering, false certainty
    assert ece(sharp, y) > 0.2


def test_temperature_scaling_lowers_nll_on_overconfident_logits():
    logits, _, y = calibrated_set(n=8000)
    over = logits * 4.0
    half = len(y) // 2
    T = fit_temperature(over[:half], y[:half])
    before = nll(softmax(over[half:]), y[half:])
    after = nll(softmax(apply_temperature(over[half:], T)), y[half:])
    assert T > 1.5, f"a temperature of {T:.2f} did not soften the logits"
    assert after < before


def test_risk_falls_as_coverage_falls_on_a_toy_set():
    # Confidence that genuinely orders the errors: the wrong ones are unsure.
    probs = np.array([[0.99, 0.01], [0.95, 0.05], [0.9, 0.1],
                      [0.55, 0.45], [0.51, 0.49]])
    y = np.array([0, 0, 0, 1, 1])          # only the unsure ones are wrong
    rc = risk_coverage(probs, y)
    assert rc["coverage"][0] == pytest.approx(0.2)
    assert rc["coverage"][-1] == pytest.approx(1.0)
    assert rc["risk"][0] == 0.0            # the most confident case is right
    assert rc["risk"][-1] == pytest.approx(0.4)
    assert np.all(np.diff(rc["threshold"]) <= 0), "not sorted by confidence"


# --- the rule that protects the phase -----------------------------------

def test_fit_temperature_cannot_see_a_test_split():
    """It takes one pair of arrays. There is no argument to pass test data to."""
    import inspect
    params = set(inspect.signature(fit_temperature).parameters)
    assert params == {"val_logits", "val_y", "max_iter"}
    assert not any("test" in p for p in params)


def test_fit_temperature_is_about_one_when_already_calibrated():
    logits, _, y = calibrated_set(n=8000)
    assert 0.8 < fit_temperature(logits, y) < 1.25


def test_fit_temperature_degenerate_input_returns_one():
    assert fit_temperature(np.zeros((1, 3)), np.array([0])) == 1.0
    assert fit_temperature(np.zeros((9, 3)), np.zeros(9, int)) == 1.0


# --- the rest ------------------------------------------------------------

def test_softmax_rows_sum_to_one_and_survive_large_logits():
    p = softmax(np.array([[1000.0, 999.0], [-1000.0, -1001.0]]))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.isfinite(p).all()


def test_apply_temperature_rejects_a_non_positive_value():
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError):
            apply_temperature(np.zeros((2, 2)), bad)


def test_brier_is_zero_for_perfect_confident_predictions():
    p = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert brier(p, np.array([0, 1])) == pytest.approx(0.0)
    assert brier(p, np.array([1, 0])) == pytest.approx(2.0)


def test_reliability_bins_account_for_every_sample():
    _, p, y = calibrated_set(n=5000)
    r = reliability(p, y, n_bins=15)
    assert r["bin_count"].sum() == len(y)
    assert len(r["edges"]) == 16


def test_aurc_is_lower_for_a_confidence_that_orders_errors():
    rng = np.random.default_rng(1)
    n = 2000
    y = rng.integers(0, 2, n)
    wrong = rng.random(n) < 0.3
    pred = np.where(wrong, 1 - y, y)
    # good: the wrong ones are unsure. bad: confidence unrelated to error.
    good_conf = np.where(wrong, 0.55, 0.95)
    bad_conf = rng.uniform(0.5, 1.0, n)
    def as_probs(pred, conf):
        p = np.zeros((n, 2)); p[np.arange(n), pred] = conf
        p[np.arange(n), 1 - pred] = 1 - conf
        return p
    assert aurc(as_probs(pred, good_conf)[0:], y) < aurc(as_probs(pred, bad_conf), y)


def test_accuracy_at_lower_coverage_is_at_least_as_good():
    _, p, y = calibrated_set(n=6000)
    full = accuracy_at_coverage(p, y, 1.0)["accuracy"]
    eighty = accuracy_at_coverage(p, y, 0.8)["accuracy"]
    assert eighty >= full
    rep = selective_report(p, y)
    assert rep["n@100"] == len(y) and rep["n@80"] == int(round(0.8 * len(y)))


def test_accuracy_at_coverage_rejects_an_out_of_range_value():
    _, p, y = calibrated_set(n=100)
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            accuracy_at_coverage(p, y, bad)


def test_calibration_report_has_every_field_rq3_needs():
    logits, _, y = calibrated_set(n=3000)
    r = calibration_report(logits, y, T=1.0)
    assert set(r) == {"temperature", "ece", "nll", "brier", "accuracy", "n"}
    assert r["n"] == len(y)
