"""Feature contract and leakage checks on synthetic engine histories."""

import numpy as np
import pandas as pd
import pytest

from assetpulse.core.cmapss import SENSORS
from assetpulse.core.features import (
    FD001_SPEC,
    FEATURE_SPEC_HASH,
    WINDOW,
    FeatureSpec,
    build_features,
    fit_preprocessor,
)

ONE_SENSOR = FeatureSpec(("sensor_4",))


def history(engine: int, length: int = 43) -> pd.DataFrame:
    cycle = np.arange(1, length + 1)
    data = pd.DataFrame(
        {
            "engine_id": engine,
            "cycle": cycle,
            "source": "train",
            "fold": engine % 5,
            "true_rul": length - cycle,
            **dict.fromkeys(SENSORS, 1.0),
        }
    )
    data["sensor_4"] = engine * 100 + 2 * cycle
    return data


def test_statistics_use_only_the_last_30_cycles_and_preserve_order() -> None:
    # At cycle 35 the window is 6..35. The sensor increases by two units per cycle.
    data = history(1)
    spec = FeatureSpec(("sensor_4", "sensor_1"), include_cycle=True)
    row = build_features(data, spec).values.loc[(1, 35)]
    assert row.index[:7].tolist() == [
        "sensor_4_last",
        "sensor_4_mean",
        "sensor_4_std",
        "sensor_4_min",
        "sensor_4_max",
        "sensor_4_slope",
        "sensor_4_delta",
    ]
    assert row.index[-1] == "cycle"
    expected = [170, 141, np.std(np.arange(112, 171, 2)), 112, 170, 2, 58]
    np.testing.assert_allclose(row, [*expected, 1, 1, 0, 1, 1, 0, 0, 35])


def test_slope_uses_the_whole_window() -> None:
    data = history(1, WINDOW)
    data["sensor_4"] = 0.0
    data.loc[2, "sensor_4"] = 10.0
    row = build_features(data, ONE_SENSOR).values.iloc[0]
    assert row["sensor_4_delta"] == 0
    expected = np.polyfit(data["cycle"], data["sensor_4"], 1)[0]
    assert row["sensor_4_slope"] == pytest.approx(expected)


def test_prefix_invariance_and_independence_from_labels_and_other_engines() -> None:
    data = history(1)
    prefix = build_features(data[data["cycle"] <= 35], ONE_SENSOR)
    data.loc[data["cycle"] > 35, "sensor_4"] = 1e9
    data["true_rul"] = -1
    shuffled = pd.concat([data, history(2)]).sample(frac=1, random_state=42)
    full = build_features(shuffled, ONE_SENSOR)
    pd.testing.assert_frame_equal(prefix.values, full.values.loc[prefix.values.index])
    pd.testing.assert_series_equal(prefix.state, full.state.loc[prefix.state.index])
    assert full.state.loc[(2, 1)] == "INSUFFICIENT_DATA"


def test_online_and_offline_features_match_after_scaling() -> None:
    data = pd.concat([history(1), history(2)], ignore_index=True)
    data["sensor_3"] = np.sin(data["cycle"])
    processor = fit_preprocessor(data, train_engine_ids=[1])
    validation = data[data["engine_id"] == 2]
    batch = processor.transform(validation)
    for end in range(1, len(validation) + 1):
        recent = validation.iloc[:end].tail(WINDOW)
        current = processor.transform(recent)
        assert current.state.iloc[-1] == batch.state.loc[(2, end)]
        if end >= WINDOW:
            pd.testing.assert_frame_equal(
                current.values, batch.values.loc[[(2, end)]], check_exact=True
            )
        else:
            assert current.values.empty


def test_fold_isolation_for_sensor_selection_and_scaling() -> None:
    data = pd.concat([history(1), history(2), history(3)], ignore_index=True)
    training = data["fold"] != 3
    ids = data.loc[training, "engine_id"].unique()
    first = fit_preprocessor(data, train_engine_ids=ids)
    # This column varies only in validation. The second edit would distort the scaler.
    data.loc[~training, "sensor_1"] = data.loc[~training, "cycle"]
    data.loc[~training, "sensor_4"] *= 1000
    second = fit_preprocessor(data, train_engine_ids=ids)
    assert first.spec == second.spec == ONE_SENSOR
    np.testing.assert_array_equal(first.scaler.mean_, second.scaler.mean_)
    np.testing.assert_array_equal(first.scaler.scale_, second.scaler.scale_)
    assert first.scaler.n_samples_seen_ == 2 * (43 - WINDOW + 1)
    assert first.scaler.mean_[0] == pytest.approx(223.0)
    training_values = first.transform(data[training]).values
    np.testing.assert_allclose(training_values.mean(), 0, atol=1e-12)
    assert second.transform(data[~training]).values["sensor_4_last"].min() > 100


def test_warm_up_has_explicit_state_and_no_numeric_rows() -> None:
    data = history(1, WINDOW)
    data["cycle"] += 120
    batch = build_features(data, ONE_SENSOR)
    assert batch.state.iloc[:-1].eq("INSUFFICIENT_DATA").all()
    assert batch.state.iloc[-1] == "OK"
    assert batch.values.index.tolist() == [(1, 150)]
    assert build_features(data.iloc[:-1], ONE_SENSOR).values.empty


@pytest.mark.parametrize("gap", [1, 2, 3])
def test_gaps_use_only_the_last_observed_value(gap: int) -> None:
    data = history(1, 40)
    data = data[~data["cycle"].between(35, 34 + gap)]
    batch = build_features(data, ONE_SENSOR)
    if gap > 2:
        assert batch.state.loc[(1, 40)] == "INSUFFICIENT_DATA"
        assert (1, 40) not in batch.values.index
    else:
        assert batch.state.loc[(1, 40)] == "DEGRADED"
        expected = data.set_index("cycle")["sensor_4"].reindex(range(11, 41)).ffill()
        assert batch.values.loc[(1, 40), "sensor_4_mean"] == pytest.approx(expected.mean())


def test_feature_contract_changes_with_order_selection_or_cycle() -> None:
    assert len(FD001_SPEC.columns) == 77
    assert FEATURE_SPEC_HASH == "6f4d3a4913c13c3b8b6a414bdfa354befa74f775b9b8924bdf9686ab1d237486"
    assert FEATURE_SPEC_HASH == FD001_SPEC.feature_spec_hash
    assert FEATURE_SPEC_HASH != FeatureSpec(FD001_SPEC.sensors[::-1]).feature_spec_hash
    assert FEATURE_SPEC_HASH != ONE_SENSOR.feature_spec_hash
    with_cycle = FeatureSpec(FD001_SPEC.sensors, include_cycle=True)
    assert with_cycle.columns == (*FD001_SPEC.columns, "cycle")
    assert with_cycle.feature_spec_hash != FEATURE_SPEC_HASH


@pytest.mark.parametrize("sensors", [(), ("sensor_4", "sensor_4"), ("true_rul",), ("engine_id",)])
def test_invalid_feature_spec(sensors: tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        FeatureSpec(sensors)


def test_refuses_duplicate_cycles_and_mixed_runs_or_partitions() -> None:
    data = history(1)
    with pytest.raises(ValueError, match="Duplicate"):
        build_features(pd.concat([data, data]), ONE_SENSOR)
    with pytest.raises(ValueError, match="source"):
        build_features(pd.concat([data, history(2).assign(source="test")]), ONE_SENSOR)
    mixed_runs = data.assign(run_id=np.where(data["cycle"] < WINDOW, 1, 2))
    with pytest.raises(ValueError, match="run_id"):
        build_features(mixed_runs, ONE_SENSOR)


def test_input_checks_apply_to_the_required_sensors_only() -> None:
    data = history(1)
    minimal = data[["cycle", "engine_id", "sensor_4"]]
    pd.testing.assert_frame_equal(
        build_features(data, ONE_SENSOR).values, build_features(minimal, ONE_SENSOR).values
    )
    with pytest.raises(ValueError, match="sensor_4"):
        build_features(data.drop(columns="sensor_4"), ONE_SENSOR)
    with pytest.raises(ValueError, match="finite"):
        build_features(data.assign(sensor_4=np.nan), ONE_SENSOR)
    with pytest.raises(ValueError, match="positive integers"):
        build_features(data.assign(cycle=0), ONE_SENSOR)


def test_fitting_rejects_unassigned_or_non_development_rows() -> None:
    data = history(1)
    for other in (
        data.drop(columns="fold"),
        data.assign(source="test"),
        data.assign(fold="reserved"),
    ):
        with pytest.raises(ValueError, match="development trajectories"):
            fit_preprocessor(other, train_engine_ids=[1])
    with pytest.raises(ValueError, match="subset"):
        fit_preprocessor(data, train_engine_ids=[1, 2])
    with pytest.raises(ValueError, match="No usable training windows"):
        fit_preprocessor(data.iloc[: WINDOW - 1], train_engine_ids=[1])
