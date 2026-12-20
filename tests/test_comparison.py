"""Protocol v1 decisions on saved scores and synthetic prediction examples."""

import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from assetpulse.core.cmapss import SENSORS
from assetpulse.data.splits import SPLIT_PATH, development_folds
from assetpulse.evaluation import stage_a
from assetpulse.evaluation.comparison import read_predictions
from assetpulse.evaluation.comparison_report import crossing_brackets
from assetpulse.evaluation.metrics import cluster_intervals
from assetpulse.evaluation.search import (
    REFIT_SEEDS,
    SPACES,
    configurations,
    trial_budget,
    trials_for,
)
from assetpulse.evaluation.selection import (
    FAMILIES,
    choose_cap,
    fold_errors,
    keep_cycle,
    select_family,
    variants,
)


def test_timing_rule_changes_both_budgets_only_above_three_hours() -> None:
    assert trials_for(10800) == 30
    assert trials_for(10800.01) == 20
    with pytest.raises(ValueError, match="positive"):
        trials_for(np.nan)
    for name in SPACES:
        choices = configurations(name, trial_budget())
        assert len({json.dumps(p) for p in choices}) == trial_budget() == 30
        assert choices == configurations(name, 30)
        assert len(configurations(name, 20)) == 20


def test_default_cap_and_one_standard_error_rule() -> None:
    errors = pd.DataFrame({100: [1, 2, 3, 4, 5], 125: 3.7, 130: 4, 150: 5})
    assert choose_cap(errors) == 125
    errors[125] = 3.8
    assert choose_cap(errors) == 100
    errors[130] = 2.9
    assert choose_cap(errors) == 130
    errors[100] = 2.9
    assert choose_cap(errors) == 100


def test_only_paired_capped_rmse_can_keep_cycle() -> None:
    pairs = pd.DataFrame(
        {
            "model": "with_cycle",
            "reference": "without_cycle",
            "metric": ["rmse_true", "rmse_capped"],
            "high": [-0.2, 0.0],
        }
    )
    assert not keep_cycle(pairs)
    pairs.loc[1, "high"] = 0.1
    assert not keep_cycle(pairs)
    pairs.loc[1, "high"] = -0.001
    assert keep_cycle(pairs)


def test_simpler_finalist_wins_even_when_references_and_xgboost_score_lower() -> None:
    scores = pd.DataFrame(
        {
            "constant": 0.1,
            "cycle_only": 0.2,
            "linear_regression": 3.7,
            "random_forest": 3.2,
            "xgboost": [1, 2, 3, 4, 5],
        }
    )
    decision = select_family(scores)
    assert decision["lowest_rmse"] == "xgboost"
    assert decision["cutoff"] == pytest.approx(3 + sqrt(0.5))
    assert decision["selected"] == "linear_regression"
    scores["linear_regression"] = 3.8
    assert select_family(scores)["selected"] == "random_forest"
    scores["random_forest"] = 4.0
    assert select_family(scores)["finalists"] == ["xgboost"]
    with pytest.raises(ValueError, match="five folds"):
        select_family(scores.iloc[:4])
    with pytest.raises(ValueError, match="finite"):
        select_family(scores.assign(xgboost=np.nan))


def test_average_seed_scores_before_folds_and_bootstrap_differences() -> None:
    rows = pd.DataFrame(
        {
            "engine_id": np.arange(5),
            "cycle": 30,
            "fold": np.arange(5),
            "test_like": True,
            "capped_rul": 10,
            "true_rul": 10,
        }
    )
    columns = {name: variants(name) for name in FAMILIES}
    for group in columns.values():
        for col, value in zip(group, [12] if len(group) == 1 else [7, 10, 13], strict=True):
            rows[col] = value
    # Both a seed ensemble and pooled squared errors would give different answers.
    errors = fold_errors(rows)
    assert errors.eq(2).all().all()
    table, pairs = cluster_intervals(rows, FAMILIES, prediction_columns=columns)
    assert table[["estimate", "low", "high"]].eq(2).all().all()
    assert pairs["estimate"].eq(0).all()
    rows.loc[1, f"xgboost_{REFIT_SEEDS[0]}"] = np.nan
    with pytest.raises(ValueError, match="seed"):
        fold_errors(rows)


def test_inner_split_preserves_strata_and_excludes_every_outer_engine() -> None:
    ids = np.arange(80)
    table = pd.DataFrame({"fold": ids % 5, "bin": (ids // 5) % 4}, index=ids)
    for fold in range(5):
        train, valid = stage_a.inner_engines(table, fold)
        assert len(train) == 51 and len(valid) == 13
        assert set(train).isdisjoint(valid)
        assert set(train + valid) == set(table.index[table["fold"] != fold])
        assert sorted(table.loc[valid, "bin"].value_counts()) == [3, 3, 3, 4]
        altered = table.copy()
        altered.loc[table["fold"] == fold, "bin"] = 99
        assert (train, valid) == stage_a.inner_engines(altered.iloc[::-1], fold)


def sample_histories() -> pd.DataFrame:
    frames = []
    for i in range(1, 6):
        cycle = np.arange(1, 55 + i)
        frame = pd.DataFrame(
            {
                "source": "train",
                "engine_id": i,
                "cycle": cycle,
                "fold": i % 5,
                "true_rul": cycle[-1] - cycle,
                **dict.fromkeys(SENSORS, 1.0),
            }
        )
        frame["sensor_4"] = cycle + i
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_nested_preprocessing_keeps_both_validation_partitions_out_of_training() -> None:
    rows = sample_histories()
    first = stage_a.partition(rows, [1, 2, 3], [4], False)
    rows.loc[rows["engine_id"] == 5, ["sensor_4", "true_rul"]] = -999
    rows.loc[rows["engine_id"] == 4, "sensor_3"] = np.arange(58)
    after = stage_a.partition(rows, [1, 2, 3], [4], False)
    assert first.feature_hash == after.feature_hash
    for key in ("x", "y", "valid", "targets", "sampled"):
        np.testing.assert_array_equal(getattr(first, key), getattr(after, key))
    assert first.sampled.sum() == 20
    with pytest.raises(ValueError, match="disjoint"):
        stage_a.partition(rows, [1, 2], [2, 3], True)


def test_early_stopping_freezes_tree_count_for_outer_refit(monkeypatch) -> None:
    inner = stage_a.partition(sample_histories(), [1, 2, 3], [4], True)
    candidate = {"n_estimators": 25, "max_depth": 2}
    monkeypatch.setattr(stage_a, "configurations", lambda *_: [candidate, candidate])
    best, history = stage_a.tune(inner, "xgboost", 100, 2)
    assert history.selected.tolist() == [True, False]
    assert 1 <= best["n_estimators"] <= 25
    model = stage_a.estimator("xgboost", best, REFIT_SEEDS[0])
    assert model.early_stopping_rounds is None
    assert model.n_estimators == best["n_estimators"]


def test_prediction_replay_rejects_changed_coverage_targets_and_samples(tmp_path: Path) -> None:
    folds = development_folds(SPLIT_PATH.read_bytes())
    (tmp_path / "settings.json").write_text(json.dumps({"rul_cap": "100"}))
    for fold in range(5):
        ids = folds.index[folds == fold]
        cycle = np.tile(np.arange(1, 51), len(ids))
        rows = pd.DataFrame(
            {
                "engine_id": np.repeat(ids, 50),
                "cycle": cycle,
                "fold": fold,
                "true_rul": 50 - cycle,
                "capped_rul": 50 - cycle,
                "test_like": (cycle >= 30) & (cycle < 50),
                "state": np.where(cycle >= 30, "OK", "INSUFFICIENT_DATA"),
            }
        )
        for name in FAMILIES:
            for col in variants(name):
                rows[col] = np.where(cycle >= 30, 50 - cycle, np.nan)
        target = tmp_path / f"fold_{fold}"
        target.mkdir()
        path = target / "predictions.csv"
        rows.to_csv(path, index=False)
    assert fold_errors(read_predictions(tmp_path)).eq(0).all().all()
    for column, value, message in [
        ("test_like", False, "truncations"),
        ("true_rul", 999, "targets"),
        ("random_forest_101", np.nan, "coverage"),
    ]:
        invalid = rows.copy()
        invalid.loc[30, column] = value
        invalid.to_csv(path, index=False)
        with pytest.raises(ValueError, match=message):
            read_predictions(tmp_path)


def test_public_scores_reproduce_the_choice_without_the_model_or_raw_data() -> None:
    errors = pd.read_csv("evaluations/m5_scores.csv", index_col="fold")
    decision = select_family(errors)
    assert decision["lowest_rmse"] == "xgboost"
    assert decision["finalists"] == ["random_forest", "xgboost"]
    assert decision["selected"] == "random_forest"
    assert decision["cutoff"] == pytest.approx(10.349169345372818)


def test_grid_crossings_include_reversals_without_interpolating() -> None:
    comparisons = pd.DataFrame(
        {
            "metric": "vs_preventive",
            "model": "example",
            "lead": 10,
            "ratio": [1.2, 2, 5, 10, 20, 50],
            "estimate": [0.0, -0.01, -0.02, 0.0, 0.01, -0.02],
        }
    )
    row = crossing_brackets(comparisons.iloc[::-1]).iloc[0]
    assert not row["wins_at_lowest_ratio"]
    assert json.loads(row["crossings"]) == [[1.2, 2], [5, 10], [20, 50]]
