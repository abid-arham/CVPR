"""Guards on the numbers RQ1-RQ3 are reported with."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skinxpop.eval.metrics import (
    aggregate_runs, bootstrap_ci_over_groups, compute_metrics, paired_wilcoxon,
    verdict,
)


def test_perfect_and_chance_predictions():
    y = np.array([0, 0, 1, 1, 2, 2])
    perfect = compute_metrics(y, y)
    assert perfect == pytest.approx({"accuracy": 1.0, "balanced_accuracy": 1.0,
                                     "macro_f1": 1.0})
    allone = compute_metrics(y, np.zeros_like(y))
    assert allone["balanced_accuracy"] == pytest.approx(1 / 3)


def test_balanced_accuracy_punishes_majority_guessing():
    """Plain accuracy flatters an imbalanced set; balanced accuracy does not."""
    y = np.array([0] * 95 + [1] * 5)
    pred = np.zeros_like(y)
    m = compute_metrics(y, pred)
    assert m["accuracy"] == pytest.approx(0.95)
    assert m["balanced_accuracy"] == pytest.approx(0.5)


def test_empty_input_is_nan_not_zero():
    m = compute_metrics([], [])
    assert all(np.isnan(v) for v in m.values()), "an absent score must not read as 0.0"


def test_bootstrap_resamples_groups_not_images():
    """13 photographs of one patient are one observation, not 13.

    Duplicating every image inside its group must not shrink the interval;
    duplicating the number of independent groups must.
    """
    rng = np.random.default_rng(0)
    n_groups = 40
    g = np.repeat(np.arange(n_groups), 2)
    y = rng.integers(0, 2, n_groups).repeat(2)
    pred = y.copy()
    flip = rng.choice(len(y), size=len(y) // 5, replace=False)
    pred[flip] = 1 - pred[flip]

    _, lo_a, hi_a = bootstrap_ci_over_groups(y, pred, g, seed=0)
    # Same groups, each image repeated five times instead of two.
    idx = np.repeat(np.arange(len(y)), 5)
    _, lo_b, hi_b = bootstrap_ci_over_groups(y[idx], pred[idx], g[idx], seed=0)
    width_a, width_b = hi_a - lo_a, hi_b - lo_b
    assert abs(width_a - width_b) < 0.08, (
        f"duplicating images inside groups changed the interval "
        f"{width_a:.3f} -> {width_b:.3f}; the bootstrap is resampling images")


def test_more_groups_narrows_the_interval():
    rng = np.random.default_rng(1)
    widths = []
    for n in (20, 400):
        g = np.arange(n)
        y = rng.integers(0, 2, n)
        pred = y.copy()
        flip = rng.choice(n, size=n // 5, replace=False)
        pred[flip] = 1 - pred[flip]
        _, lo, hi = bootstrap_ci_over_groups(y, pred, g, seed=0)
        widths.append(hi - lo)
    assert widths[1] < widths[0], "more independent groups must give a tighter interval"


def test_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(2)
    g = np.arange(100)
    y = rng.integers(0, 3, 100)
    pred = rng.integers(0, 3, 100)
    pt, lo, hi = bootstrap_ci_over_groups(y, pred, g, seed=0)
    assert lo <= pt <= hi


def test_too_few_groups_gives_nan_not_a_fake_interval():
    pt, lo, hi = bootstrap_ci_over_groups([0, 1], [0, 1], ["g", "g"], seed=0)
    assert np.isnan(lo) and np.isnan(hi), "one group cannot support an interval"
    assert not np.isnan(pt)


def test_aggregate_ignores_nan_runs():
    recs = [{"m": 0.8}, {"m": 0.6}, {"m": float("nan")}]
    a = aggregate_runs(recs, "m")
    assert a["n"] == 2 and a["mean"] == pytest.approx(0.7)
    assert aggregate_runs([], "m")["n"] == 0


def test_wilcoxon_needs_enough_pairs_before_claiming_a_difference():
    """CLAUDE.md forbids 'better' without a paired test."""
    a = [0.70, 0.72, 0.69]
    b = [0.60, 0.61, 0.59]
    r = paired_wilcoxon(a, b)
    assert np.isnan(r["p_value"]), "3 pairs must not yield a p-value"
    assert verdict(r["p_value"]).startswith("statistically tied")


def test_wilcoxon_detects_a_consistent_difference():
    a = [0.80, 0.82, 0.79, 0.81, 0.83, 0.80, 0.82]
    b = [0.60, 0.62, 0.59, 0.61, 0.63, 0.60, 0.62]
    r = paired_wilcoxon(a, b)
    assert r["n_pairs"] == 7
    assert r["p_value"] < 0.05 and verdict(r["p_value"]) == "different"
    assert r["median_diff"] == pytest.approx(0.20, abs=0.01)


def test_identical_models_are_tied_not_different():
    a = [0.7] * 8
    r = paired_wilcoxon(a, list(a))
    assert np.isnan(r["p_value"])
    assert verdict(r["p_value"]).startswith("statistically tied")


def test_unpaired_inputs_are_rejected():
    with pytest.raises(ValueError, match="unpaired"):
        paired_wilcoxon([0.1, 0.2], [0.1])


def test_dedupe_runs_keeps_the_last_record_per_run_id():
    """A re-run appends the same fold again; a paired test must not count it twice."""
    from skinxpop.utils.io import dedupe_runs
    recs = [{"run_id": "a", "v": 1}, {"run_id": "b", "v": 2},
            {"run_id": "a", "v": 3}, {"run_id": "c", "v": 4}]
    out = dedupe_runs(recs)
    assert [r["run_id"] for r in out] == ["a", "b", "c"], "order must be first-seen"
    assert out[0]["v"] == 3, "the later record must win"


def test_dedupe_runs_keeps_records_that_have_no_key():
    """Dropping an unkeyed record would lose evidence."""
    from skinxpop.utils.io import dedupe_runs
    recs = [{"x": 1}, {"run_id": "a"}, {"x": 2}, {"run_id": "a"}]
    assert len(dedupe_runs(recs)) == 3


def test_dedupe_runs_changes_the_mean_not_at_all_but_the_pair_count_yes():
    """The exact failure seen on Kaggle: means unaffected, n inflated."""
    import numpy as np
    from skinxpop.utils.io import dedupe_runs
    folds = [{"run_id": f"f{i}", "balanced_accuracy": 0.3 + 0.01 * i}
             for i in range(10)]
    doubled = folds + folds
    mean = lambda rs: float(np.mean([r["balanced_accuracy"] for r in rs]))
    assert mean(doubled) == pytest.approx(mean(folds))
    assert len(doubled) == 20 and len(dedupe_runs(doubled)) == 10


def _load_table_builder():
    """Import table_rq1 out of the figures script, which is not a package."""
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "scripts" / "09_make_tables_figures.py"
    spec = importlib.util.spec_from_file_location("mk", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fold(run_id, mode, seed, fold, acc, **extra):
    return {"run_id": run_id, "rq": "rq1", "dataset": "d", "model": "m",
            "mode": mode, "variant": "h0", "seed": seed, "fold": fold,
            "accuracy": acc, "balanced_accuracy": acc, "macro_f1": acc,
            **extra}


def test_a_timing_run_never_reaches_the_rq1_table(tmp_path):
    """A timing run is `--limit` (a subset) or `--smoke` (one epoch).

    The `--smoke` case is the dangerous one. It trains one epoch on a REAL
    fold, so without its own run_id it would overwrite that fold's logits,
    Phase H would skip the fold as finished, and a one-epoch model would be
    reported as a result with nothing to show that it was.
    """
    import json
    mod = _load_table_builder()
    runs = tmp_path / "results" / "runs.jsonl"
    runs.parent.mkdir(parents=True)
    rows = []
    for i in range(5):
        rows.append(_fold(f"g{i}", "grouped", 0, i, 0.40))
        rows.append(_fold(f"l{i}", "leaky", 0, i, 0.60))
    rows.append(_fold("sub", "grouped", 0, 9, 0.01, limit=24))
    rows.append(_fold("g0_smoke", "grouped", 0, 0, 0.02, smoke=True))
    runs.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    tables = tmp_path / "results" / "tables"
    tables.mkdir()
    mod.DONE.clear(); mod.SKIP.clear()
    mod.table_rq1(tmp_path, tables)

    out = pd.read_csv(tables / "rq1.csv")
    assert len(out) == 1
    assert out.grouped_n_runs.iloc[0] == 5, "a timing run was counted"
    assert out.grouped_balanced_accuracy_mean.iloc[0] == pytest.approx(0.40)


def test_two_recipes_do_not_merge_into_one_row(tmp_path):
    """A regularised arm is a separate comparison, not extra folds."""
    import json
    mod = _load_table_builder()
    runs = tmp_path / "results" / "runs.jsonl"
    runs.parent.mkdir(parents=True)
    rows = []
    for i in range(5):
        rows.append(_fold(f"bg{i}", "grouped", 0, i, 0.40, recipe="baseline"))
        rows.append(_fold(f"bl{i}", "leaky", 0, i, 0.60, recipe="baseline"))
        rows.append(_fold(f"rg{i}", "grouped", 0, i, 0.50, recipe="_d30s"))
        rows.append(_fold(f"rl{i}", "leaky", 0, i, 0.55, recipe="_d30s"))
    runs.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    tables = tmp_path / "results" / "tables"
    tables.mkdir()
    mod.DONE.clear(); mod.SKIP.clear()
    mod.table_rq1(tmp_path, tables)

    out = pd.read_csv(tables / "rq1.csv").set_index("recipe")
    assert set(out.index) == {"baseline", "_d30s"}
    # The regularised arm must show the smaller leakage gap it was given.
    assert out.loc["baseline", "delta_balanced_accuracy"] == pytest.approx(0.20)
    assert out.loc["_d30s", "delta_balanced_accuracy"] == pytest.approx(0.05)


def test_leak_split_needs_folds_present_in_all_three_modes(tmp_path):
    """patient_leak and copy_leak must never subtract unequal coverage.

    The real failure: five seeds of `leaky` were in the log against one of
    `leaky_originals`, and subtracting the two column means reported a
    copy_leak of 0.006 on DermaCon -- a dataset with no augmented copies,
    where the only correct answer is 0.
    """
    import json
    mod = _load_table_builder()
    runs = tmp_path / "results" / "runs.jsonl"
    runs.parent.mkdir(parents=True)
    rows = []
    for seed in (0, 1, 2, 3, 4):
        rows.append(_fold(f"g{seed}", "grouped", seed, 0, 0.40))
        rows.append(_fold(f"l{seed}", "leaky", seed, 0, 0.50))
    # leaky_originals ran for ONE seed only, and scored the same as leaky
    rows.append(_fold("lo0", "leaky_originals", 0, 0, 0.50))
    runs.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    tables = tmp_path / "results" / "tables"; tables.mkdir()
    mod.DONE.clear(); mod.SKIP.clear()
    mod.table_rq1(tmp_path, tables)
    out = pd.read_csv(tables / "rq1.csv").iloc[0]

    assert out["n_leak_split_folds"] == 1, "only one fold has all three modes"
    assert out["copy_leak_balanced_accuracy"] == pytest.approx(0.0), \
        "leaky_originals equals leaky on this fold, so copy_leak must be 0"
    assert out["patient_leak_balanced_accuracy"] == pytest.approx(0.10)


def test_leak_split_is_empty_when_a_mode_never_ran(tmp_path):
    """No leaky_originals rows at all -> report nothing, not a wrong number."""
    import json
    mod = _load_table_builder()
    runs = tmp_path / "results" / "runs.jsonl"
    runs.parent.mkdir(parents=True)
    rows = [_fold("g0", "grouped", 0, 0, 0.40), _fold("l0", "leaky", 0, 0, 0.90)]
    runs.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    tables = tmp_path / "results" / "tables"; tables.mkdir()
    mod.DONE.clear(); mod.SKIP.clear()
    mod.table_rq1(tmp_path, tables)
    out = pd.read_csv(tables / "rq1.csv").iloc[0]
    assert out["n_leak_split_folds"] == 0
    assert pd.isna(out["copy_leak_balanced_accuracy"])
    assert out["delta_balanced_accuracy"] == pytest.approx(0.50), \
        "the ordinary leaky-minus-grouped delta must still be reported"
