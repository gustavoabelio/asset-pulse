"""Offline policy checks on invented lifetimes and forecasts."""

import numpy as np
import pandas as pd
import pytest

from assetpulse.evaluation.economics import (
    ALERTS,
    INTERVALS,
    cost_ratio,
    engine_draws,
    evaluate_policies,
    fleet_metrics,
    interval,
    predictive_grid,
    preventive_grid,
    trigger_grid,
    tune_policy,
)


def test_strict_trigger_persistence_and_maintenance_deadline() -> None:
    forecasts = np.array(
        [
            [np.nan, 5, 4, np.nan, 3, 2, 1, 0],
            [8, 4, 4, 4, 9, 2, 2, 1],
            [6, 5, 5, 5, 5, 5, 5, 5],
        ]
    )
    triggers = trigger_grid(forecasts, ((5, 2), (5, 1), (5, 10)))
    assert triggers.tolist() == [[6, 3, 9], [3, 2, 9], [9, 9, 9]]
    lives = np.array([8, 8, 8])
    # Cycle 6 plus two cycles of lead time ties the failure cycle and is too late.
    grid = predictive_grid(lives, triggers, 2)
    assert grid[1].tolist() == [8, 5, 8]
    assert grid[2].tolist() == [5, 4, 8]
    assert preventive_grid(lives, (8, 7)).tolist() == [[8] * 3, [8] * 3, [7] * 3]
    outcome = fleet_metrics(lives, grid[0], grid[1], 10, engine_draws(3))
    assert outcome["failures"][0, 2] == 2
    assert outcome["wasted"][0, 2] == 3
    assert outcome["avoided"][0, 2] == outcome["planned"][0, 2] == 1


def test_fleet_cost_is_ratio_of_totals_and_compares_against_cheaper_strategy() -> None:
    lives = np.array([10, 30])
    weights = np.array([[1, 1], [2, 0], [0, 2]])
    report = fleet_metrics(lives, np.array([9, 9]), np.array([9, 29]), cost_ratio(20, 2), weights)
    assert report["rate"][0] == pytest.approx([20 / 40, 2 / 18, 2 / 38, 2 / 38])
    assert report["saving"][0] == pytest.approx(1 - 18 / 38)
    assert report["captured_share"][0] == 1
    assert np.isnan(report["captured_share"][1])
    assert report["rate"][2, 2] == pytest.approx(1 / 29)
    # An interval tuned on other folds can actually lose to corrective.
    report = fleet_metrics(lives, np.array([2, 2]), lives, 2, weights)
    assert report["saving"][0] == 0


def test_oracle_computes_both_rates_even_above_one() -> None:
    lives = np.array([2, 3])
    draws = engine_draws(2)
    outcome = fleet_metrics(lives, lives, lives, 1.2, draws)
    assert outcome["rate"][0, 3] == pytest.approx(2.4 / 5)
    assert outcome["failures"][0, 3] == 2
    assert np.isnan(outcome["captured_share"]).all()
    # Almost equal, with the planned oracle narrowly better.
    close = fleet_metrics(lives, lives, lives, (5 / 3) * (1 + 1e-10), draws)
    assert np.isnan(close["captured_share"][0])
    assert engine_draws(1).shape == (2001, 1)
    assert (engine_draws(1) == 1).all()


def test_share_interval_excludes_invalid_draws_and_suppresses_above_five_percent() -> None:
    draws = np.ones(21)
    draws[1] = np.nan
    assert interval(draws) == {"estimate": 1, "low": 1, "high": 1, "undefined": 1}
    draws[2] = np.nan
    result = interval(draws)
    assert result["undefined"] == 2
    assert np.isnan(result["low"]) and np.isnan(result["high"])


def test_policy_tuning_is_fold_isolated_and_respects_grid_order() -> None:
    assert len(INTERVALS) == len(ALERTS) == 60
    assert INTERVALS[0] == 355 and ALERTS[0] == (3, 5)
    # Each fold learns from the other. Only the longer engine would benefit at I=90.
    lives = np.array([60, 100])
    folds = np.array([0, 1])
    grid = preventive_grid(lives, (90, 90))
    end, choices = tune_policy(grid, folds, 10)
    assert choices == {0: 1, 1: 0}
    assert end.tolist() == [60, 100]
    _, changed = tune_policy(preventive_grid(np.array([95, 100]), (90, 90)), folds, 10)
    assert changed[0] == choices[0]
    assert changed[1] != choices[1]
    _, low_ratio = tune_policy(grid, folds, 0.9)
    assert low_ratio == {0: 0, 1: 0}


def test_sensitivity_replays_saved_predictions_for_every_setting() -> None:
    frames = []
    for engine, length in enumerate((75, 81, 92, 106), 1):
        cycles = np.arange(1, length + 1)
        frames.append(
            pd.DataFrame(
                {
                    "engine_id": engine,
                    "cycle": cycles,
                    "fold": engine % 2,
                    "estimate": np.where(cycles >= 30, length - cycles, np.nan),
                }
            )
        )
    rows = pd.concat(frames)
    rates, policies, outcomes = evaluate_policies(rows, ("estimate",))
    assert len(rates) == 24 * 4
    assert len(policies) == 24 * 2
    assert len(outcomes) == 24 * 3
    assert (rates["failures"] + rates["planned"]).eq(4).all()
    assert (
        rates.query("strategy == 'predictive' and ratio == 10 and lead == 10")["planned"].item()
        == 4
    )
    assert rates.query("strategy == 'corrective'")["wasted"].eq(0).all()
    with pytest.raises(ValueError, match="complete"):
        evaluate_policies(rows.iloc[1:], ("estimate",))


def test_economic_guards() -> None:
    lives = np.array([30, 40])
    for failure, planned in [(0, 1), (1, -1), (np.nan, 1), (1, np.inf)]:
        with pytest.raises(ValueError, match="costs"):
            cost_ratio(failure, planned)
    for invalid in (np.array([]), np.array([1]), np.array([0])):
        with pytest.raises(ValueError):
            preventive_grid(invalid)
    with pytest.raises(ValueError, match="Intervals"):
        preventive_grid(lives, (0,))
    with pytest.raises(ValueError, match="Lead"):
        predictive_grid(lives, np.array([[2, 3]]), -1)
    for rule in ((0, 1), (1, 0)):
        with pytest.raises(ValueError, match="threshold"):
            trigger_grid(np.ones((2, 5)), (rule,))
    with pytest.raises(ValueError, match="positive fleet"):
        fleet_metrics(lives, lives, lives, 10, np.zeros((1, 2)))
    with pytest.raises(ValueError, match="operated"):
        fleet_metrics(lives, lives, np.zeros(2), 10, engine_draws(2))
    with pytest.raises(ValueError, match="folds"):
        tune_policy(preventive_grid(lives), np.array([1, 1]), 1)
