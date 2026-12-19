"""Small examples with known errors and engine-level sampling distributions."""

import numpy as np
import pandas as pd
import pytest

from assetpulse.evaluation.metrics import cluster_intervals, nasa_score, score


def test_metrics_keep_capped_and_true_targets_separate() -> None:
    rows = pd.DataFrame({"true_rul": [0, 130], "capped_rul": [0, 125], "estimate": [3, 126]})
    metrics = score(rows, "estimate")
    assert metrics["mae_true"] == 3.5
    assert metrics["rmse_true"] == pytest.approx(np.sqrt(12.5))
    assert metrics["r2_true"] == pytest.approx(1 - 25 / (2 * 65**2))
    assert metrics["mae_capped"] == 2
    assert metrics["rmse_capped"] == pytest.approx(np.sqrt(5))
    assert metrics["r2_capped"] == pytest.approx(1 - 10 / (2 * 62.5**2))
    assert metrics["bias_true"] == -0.5
    assert metrics["nasa_mean"] == pytest.approx((np.expm1(0.3) + np.expm1(4 / 13)) / 2)
    assert "r2_true" not in score(rows.iloc[:1], "estimate")


def test_nasa_penalizes_late_forecasts_more_and_reports_per_sample() -> None:
    penalties = nasa_score(np.array([-13, 0, 13]))
    np.testing.assert_allclose(penalties, [np.e - 1, 0, np.expm1(1.3)])
    assert penalties[2] > penalties[0]
    rows = pd.DataFrame({"true_rul": 20, "capped_rul": 20, "estimate": [7, 20, 33]})
    metrics = score(rows, "estimate")
    assert metrics["nasa_mean"] == pytest.approx(penalties.mean())
    assert metrics["nasa_median"] == pytest.approx(np.e - 1)


def test_true_bands_include_each_boundary_once() -> None:
    true = np.array([0, 25, 26, 50, 51, 100, 101])
    rows = pd.DataFrame({"true_rul": true, "capped_rul": true, "estimate": true + np.arange(7)})
    metrics = score(rows, "estimate")
    for band, n, bias in (
        ("0_25", 2, 0.5),
        ("26_50", 2, 2.5),
        ("51_100", 2, 4.5),
        ("above_100", 1, 6),
    ):
        assert metrics[f"n_{band}"] == n
        assert metrics[f"bias_true_{band}"] == bias
    assert metrics["rmse_true_0_25"] == pytest.approx(np.sqrt(0.5))
    assert "rmse_true_above_100" not in score(rows.iloc[:2], "estimate")


def engine_errors() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "engine_id": [1, 1, 1, 2],
            "cycle": [30, 31, 32, 30],
            "fold": 0,
            "true_rul": [2, 1, 0, 0],
            "capped_rul": [2, 1, 0, 0],
            "a": [2, 1, 0, 10],
            "b": [3, 2, 1, 11],
        }
    )


def test_cluster_draws_preserve_engines_and_pair_candidates() -> None:
    rows = engine_errors()
    models = ("a", "b")
    estimates, paired = cluster_intervals(rows, models)
    again = cluster_intervals(rows.iloc[::-1], models)
    pd.testing.assert_frame_equal(estimates, again[0])
    pd.testing.assert_frame_equal(paired, again[1])
    # Drawing engine 2 twice has probability 1/4. Drawing its lone row four times
    # would have probability 1/256, too small to put the upper percentile at ten.
    scores = estimates.set_index(["model", "metric"])
    assert scores.loc[("a", "mae_true")].tolist() == [2.5, 0, 10]
    assert scores.loc[("b", "mae_true")].tolist() == [3.5, 1, 11]
    assert scores.loc[("a", "rmse_capped"), "estimate"] == 5
    comparison = paired.set_index("metric").loc["mae_true"]
    assert comparison[["model", "reference"]].tolist() == ["b", "a"]
    assert comparison[["estimate", "low", "high"]].tolist() == [1, 1, 1]
    assert comparison["conclusion"] == "higher error"
    _, reversed_pair = cluster_intervals(rows, ("b", "a"))
    assert reversed_pair["conclusion"].eq("lower error").all()


def test_equal_fold_weight_and_no_difference_when_interval_contains_zero() -> None:
    rows = engine_errors()
    rows["fold"] = [0, 0, 0, 1]
    rows["b"] = rows["a"]
    estimates, paired = cluster_intervals(rows, ("a", "b"))
    # Each fold has one engine. The unweighted mean of the two RMSEs is five.
    assert estimates[["estimate", "low", "high"]].eq(5).all().all()
    assert paired["conclusion"].eq("no detectable difference").all()
    rows["fold"] = 0
    rows["b"] = [3, 2, 1, 9]
    _, paired = cluster_intervals(rows, ("a", "b"))
    assert paired["conclusion"].eq("no detectable difference").all()


def test_bootstrap_refuses_invalid_or_unpaired_rows() -> None:
    rows = engine_errors()
    with pytest.raises(ValueError, match="unique"):
        cluster_intervals(pd.concat([rows, rows]), ("a", "b"))
    with pytest.raises(ValueError, match="multiple folds"):
        cluster_intervals(rows.assign(fold=[0, 1, 0, 1]), ("a", "b"))
    with pytest.raises(ValueError, match="Missing"):
        cluster_intervals(rows.assign(fold=[0, np.nan, 0, 0]), ("a", "b"))
    with pytest.raises(ValueError, match="finite"):
        cluster_intervals(rows.assign(b=np.nan), ("a", "b"))
    with pytest.raises(ValueError, match="finite"):
        score(rows.assign(b=np.inf), "b")
