"""Protocol boundaries and isolation checks. No NASA files are required."""

from pathlib import Path

import pandas as pd
import pytest

from assetpulse.data import eda, source, splits


@pytest.fixture
def development() -> pd.DataFrame:
    folds = splits.development_folds(splits.SPLIT_PATH.read_bytes())
    frame = folds.repeat(3).reset_index()
    frame["source"] = "train"
    frame["cycle"] = frame.groupby("engine_id").cumcount() + 1
    for column in eda.MEASUREMENTS:
        frame[column] = (frame["cycle"] - 1) * 5.0
    return frame


@pytest.mark.parametrize(("shortest", "window"), [(22, 22), (30, 30), (31, 30)])
def test_window_uses_only_official_keys(
    monkeypatch: pytest.MonkeyPatch, shortest: int, window: int
) -> None:
    def read_keys(directory: Path, member: Path) -> bytes:
        assert member == source.TEST
        return b"".join(
            f"{engine} {cycle} ignored\n".encode()
            for engine, length in [(1, 40), (2, shortest)]
            for cycle in range(1, length + 1)
        )

    monkeypatch.setattr(source, "read_verified", read_keys)
    assert eda.window_constraint() == (shortest, window)


def test_quartiles_use_all_training_lifetimes_and_count_development_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folds = splits.development_folds(splits.SPLIT_PATH.read_bytes())
    # All 20 reserves fall in the shortest quartile, leaving only 5 development engines.
    ordered = [*sorted(splits.ENGINE_IDS - set(folds.index)), *folds.index]
    raw = b"".join(
        f"{engine} {cycle}\n".encode()
        for lifetime, engine in enumerate(ordered, start=2)
        for cycle in range(1, lifetime + 1)
    )

    def read_training(directory: Path, member: Path) -> bytes:
        assert member == source.TRAIN
        return raw

    monkeypatch.setattr(source, "read_verified", read_training)
    counts = eda.quartile_counts()
    assert counts.sum().tolist() == [5, 25, 25, 25]
    assert counts.sum(axis=1).tolist() == [16] * 5
    assert eda.required_bins(counts) == 3


@pytest.mark.parametrize(("smallest", "bins"), [(0, 3), (2, 3), (3, 4), (4, 4)])
def test_bin_threshold(smallest: int, bins: int) -> None:
    counts = pd.DataFrame(4, index=range(5), columns=range(4))
    counts.loc[1, 2] = smallest
    assert eda.required_bins(counts) == bins


def test_variation_rules_and_absolute_mean(development: pd.DataFrame) -> None:
    development["setting_1"] = development["cycle"] % 2
    development["sensor_1"] = -10_000 + development["cycle"]
    development["sensor_2"] = development["cycle"] - 2
    stats = eda.column_variation(development)
    assert stats.loc["setting_1", "drop"]
    assert stats.loc["sensor_1", "drop"]
    assert not stats.loc["sensor_2", "drop"]
    assert set(stats.index) == set(eda.MEASUREMENTS)


def test_held_out_values_never_define_their_own_limits(development: pd.DataFrame) -> None:
    original, _ = eda.fold_diagnostics(development)
    row = development.index[development["fold"].eq(0)][0]
    # Training spans [0, 10]. Both sensor violations count as one flagged reading.
    development.loc[row, ["sensor_1", "sensor_2"]] = [-1.01, 11.01]
    development.loc[row + 1, ["sensor_1", "sensor_2"]] = [-1, 11]
    development.loc[row + 2, "setting_1"] = 100
    variation, quality = eda.fold_diagnostics(development)
    pd.testing.assert_frame_equal(variation.loc[0], original.loc[0])
    assert quality["flagged"].tolist() == [1, 0, 0, 0, 0]
    assert quality["readings"].sum() == len(development)
    assert quality["fit_engines"].eq(64).all()
    assert quality["check_engines"].eq(16).all()


@pytest.mark.parametrize(("field", "value"), [("fold", 3), ("source", "test"), ("engine_id", 5)])
def test_folds_reject_misassigned_or_held_out_rows(
    development: pd.DataFrame, field: str, value: int | str
) -> None:
    development.loc[0, field] = value
    with pytest.raises(ValueError, match="development engines"):
        eda.fold_diagnostics(development)


def test_margin_uses_pooled_readings_and_strict_threshold() -> None:
    quality = pd.DataFrame({"flagged": [1, 0], "readings": [100, 900]})
    assert eda.sensor_margin(quality) == 0.10
    quality.loc[1, "flagged"] = 1
    assert eda.sensor_margin(quality) == 0.20
