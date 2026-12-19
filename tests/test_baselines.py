"""Development-only comparisons on synthetic histories with the frozen fold assignment."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from assetpulse.core.cmapss import SENSORS
from assetpulse.core.features import WINDOW, FeatureSpec
from assetpulse.data import splits
from assetpulse.evaluation.baselines import (
    CAP,
    MODELS,
    TRUNCATIONS,
    cross_validate,
    predict_fold,
    sample_truncations,
)
from assetpulse.evaluation.report import baseline_table, summarize, write_report


def history(engine: int, fold: int, length: int) -> pd.DataFrame:
    cycle = np.arange(1, length + 1)
    readings = pd.DataFrame(
        {
            "engine_id": engine,
            "cycle": cycle,
            "fold": fold,
            "source": "train",
            "true_rul": length - cycle,
            **dict.fromkeys(SENSORS, 1.0),
        }
    )
    readings["sensor_4"] = cycle + engine
    return readings


def test_truncations_include_window_start_and_exclude_failure() -> None:
    points = sample_truncations(pd.Series({7: 50}))
    assert points.tolist() == [(7, cycle) for cycle in range(30, 50)]
    with pytest.raises(ValueError, match="too few"):
        sample_truncations(pd.Series({7: 49}))
    with pytest.raises(ValueError, match="unique"):
        sample_truncations(pd.Series([88, 90], index=[1, 1]))


def test_truncations_are_reproducible_per_engine() -> None:
    lengths = pd.Series({3: 151, 9: 215})
    points = sample_truncations(lengths)
    assert points.is_unique
    assert points.equals(sample_truncations(lengths.iloc[::-1]))
    assert not points.equals(sample_truncations(lengths, seed=88))
    for engine, length in lengths.items():
        single = sample_truncations(lengths.loc[[engine]])
        assert len(single) == TRUNCATIONS
        assert single.isin(points).all()
        assert all(WINDOW <= cycle < length for _, cycle in single)


def test_fold_training_uses_only_eligible_capped_training_targets() -> None:
    training = history(1, 0, 170)
    validation = history(2, 1, 190)
    dev = pd.concat([training, validation], ignore_index=True)
    rows, feature_hash = predict_fold(dev, 1)
    assert feature_hash == FeatureSpec(("sensor_4",)).feature_spec_hash
    assert rows.index.get_level_values("engine_id").unique().tolist() == [2]
    warmup = rows.iloc[:29]
    assert warmup["state"].eq("INSUFFICIENT_DATA").all()
    assert warmup[list(MODELS)].isna().all().all()
    eligible = rows.iloc[29:]
    assert eligible["state"].eq("OK").all()
    assert eligible.iloc[0]["true_rul"] == 160
    assert eligible.iloc[0]["capped_rul"] == 125
    assert eligible.iloc[-1]["true_rul"] == 0
    cycles = np.arange(30, 171)
    target = np.minimum(170 - cycles, CAP)
    np.testing.assert_allclose(eligible["constant"], target.mean())
    age_line = np.polyfit(cycles, target, 1)
    np.testing.assert_allclose(eligible["cycle_only"], np.polyval(age_line, np.arange(30, 191)))
    assert eligible.iloc[-1]["cycle_only"] < 0

    dev.loc[dev["fold"] == 1, "true_rul"] = 0
    changed, _ = predict_fold(dev, 1)
    pd.testing.assert_frame_equal(changed[list(MODELS)], rows[list(MODELS)])
    dev.loc[dev["fold"] == 1, "sensor_4"] += 2
    changed, _ = predict_fold(dev, 1)
    references = ["constant", "cycle_only"]
    pd.testing.assert_frame_equal(changed[references], rows[references])
    assert not changed["linear_regression"].equals(rows["linear_regression"])


def test_reject_ineligible_engines_and_changed_fold_assignments() -> None:
    folds = splits.development_folds(splits.SPLIT_PATH.read_bytes())
    dev = folds.reset_index().assign(source="train")
    reserved = min(splits.ENGINE_IDS.difference(folds.index))
    with pytest.raises(ValueError, match="development"):
        cross_validate(pd.concat([dev, history(reserved, 0, 51)]))
    with pytest.raises(ValueError, match="development"):
        cross_validate(dev.assign(source="test"))
    with pytest.raises(ValueError, match="recorded folds"):
        cross_validate(dev.assign(fold=(dev["fold"] + 1) % 5))
    with pytest.raises(ValueError, match="disjoint"):
        predict_fold(pd.concat([history(1, 0, 51), history(1, 1, 51)]), 1)


def test_both_views_can_be_reproduced_from_saved_predictions(tmp_path: Path) -> None:
    folds = splits.development_folds(splits.SPLIT_PATH.read_bytes())
    dev = pd.concat([history(i, fold, 50 + i % 4) for i, fold in folds.items()], ignore_index=True)
    rows, hashes = cross_validate(dev)
    assert set(hashes) == set(range(5))
    assert len(rows) == len(dev)
    sampled = rows.loc[rows["test_like"]]
    assert sampled.groupby("engine_id").size().tolist() == [20] * 80
    assert sampled["true_rul"].gt(0).all()
    assert sampled[list(MODELS)].notna().all().all()
    report = write_report(rows, tmp_path)
    saved = pd.read_csv(tmp_path / "predictions.csv")
    assert not any(col.endswith("_ns") for col in saved.columns)
    pd.testing.assert_frame_equal(saved[list(MODELS)], rows[list(MODELS)], check_exact=True)
    replay = summarize(saved)
    for name in ("headlines", "paired", "diagnostics"):
        pd.testing.assert_frame_equal(report[name], replay[name])
    assert len(report["paired"]) == 2 * 3 * 4
    assert report["latency"]["p95_us"].ge(report["latency"]["median_us"]).all()
    pooled = report["diagnostics"].query("fold == 'pooled'")
    all_cycles = pooled.loc[pooled["view"] == "all_cycles"]
    assert all_cycles["predictions"].eq(len(dev) - 29 * 80).all()
    assert all_cycles["coverage"].eq((len(dev) - 29 * 80) / len(dev)).all()
    assert pooled.loc[pooled["view"] == "test_like", "coverage"].eq(1).all()
    table = baseline_table(report["headlines"])
    assert len(table.splitlines()) == 5
    assert "Linear Regression" in table

    sample = saved.index[saved["test_like"]][0]
    saved.loc[sample, "true_rul"] = 0
    with pytest.raises(ValueError, match="before failure"):
        summarize(saved)
    saved.loc[sample, "test_like"] = False
    with pytest.raises(ValueError, match="sampled cycles per engine"):
        summarize(saved)
