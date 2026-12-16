"""Causal FD001 features shared by training and inference.

For a development fold, fit once and use the same preprocessor for both partitions.

    train = dev["fold"] != 0
    pipeline = fit_preprocessor(dev, train_engine_ids=dev.loc[train, "engine_id"].unique())
    validation = pipeline.transform(dev.loc[~train])

Align targets to validation.values.index by (engine_id, cycle). Warm-up rows
have a state but no features. Record pipeline.spec.feature_spec_hash with each fit.
"""

import json
from collections.abc import Collection
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from assetpulse.core.cmapss import SENSORS, measurement_variation

WINDOW = 30
STATISTICS = ("last", "mean", "std", "min", "max", "slope", "delta")
_STD_DDOF = 0
_KEYS = ["engine_id", "cycle"]


@dataclass(frozen=True)
class FeatureSpec:
    """Ordered input contract. Each fitted partition records its own sensor selection."""

    sensors: tuple[str, ...]
    include_cycle: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "sensors", tuple(self.sensors))
        if not self.sensors or len(set(self.sensors)) != len(self.sensors):
            raise ValueError("Expected a non-empty sequence of distinct sensors")
        if not set(self.sensors).issubset(SENSORS):
            raise ValueError("Only FD001 sensor columns are allowed")

    @property
    def columns(self) -> tuple[str, ...]:
        names = tuple(f"{sensor}_{stat}" for sensor in self.sensors for stat in STATISTICS)
        return (*names, "cycle") if self.include_cycle else names

    @property
    def feature_spec_hash(self) -> str:
        contract = {
            "version": "fd001-v1",
            "window": WINDOW,
            "statistics": STATISTICS,
            "std_ddof": _STD_DDOF,
            "sensors": self.sensors,
            "columns": self.columns,
        }
        encoded = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("ascii")
        return sha256(encoded).hexdigest()


# Reference layout observed in M2. Selection is fitted again on each training partition.
FD001_SPEC = FeatureSpec(tuple(f"sensor_{i}" for i in (3, 4, 7, 9, 11, 12, 14, 15, 17, 20, 21)))
FEATURE_SPEC_HASH = FD001_SPEC.feature_spec_hash


@dataclass(frozen=True)
class FeatureBatch:
    """States cover every observed engine-cycle. Only usable windows have numeric rows."""

    values: pd.DataFrame
    state: pd.Series


def _statistics(windows: np.ndarray) -> np.ndarray:
    """Summarize arrays ordered by window, sensor and ascending cycle."""
    last = windows[:, :, -1]
    # Least-squares slope per cycle with an intercept, using centered cycle offsets.
    x = np.arange(WINDOW) - (WINDOW - 1) / 2
    slope = ((windows - windows[:, :, :1]) * x).sum(axis=2) / (x @ x)
    stats = (
        last,
        windows.mean(axis=2),
        windows.std(axis=2, ddof=_STD_DDOF),
        windows.min(axis=2),
        windows.max(axis=2),
        slope,
        last - windows[:, :, 0],
    )
    return np.stack(stats, axis=2).reshape(len(windows), -1)


def build_features(readings: pd.DataFrame, spec: FeatureSpec) -> FeatureBatch:
    """Build windows for one run, keyed by (engine_id, cycle).

    For one prediction supply the last 30 observed readings through its cycle.
    Training can pass all trajectories at once. Extra columns such as RUL are ignored.
    """
    columns = [*_KEYS, *spec.sensors]
    missing_columns = set(columns).difference(readings.columns)
    if missing_columns:
        raise ValueError(f"Missing input columns: {sorted(missing_columns)}")
    for key in _KEYS:
        ids = readings[key]
        if not pd.api.types.is_integer_dtype(ids) or ids.isna().any() or ids.le(0).any():
            raise ValueError("Engine IDs and cycles must be positive integers")
    for partition in ("source", "run_id"):
        if partition in readings and readings[partition].nunique(dropna=False) > 1:
            raise ValueError(f"Cannot mix multiple {partition} values")
    data = readings.loc[:, columns].set_index(_KEYS)
    if not data.index.is_unique:
        raise ValueError("Duplicate engine and cycle")
    data = data.sort_index()
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Expected finite sensor readings")

    state = pd.Series("INSUFFICIENT_DATA", index=data.index, name="state")
    rows = []
    for _, engine in data.groupby(level="engine_id", sort=False):
        if len(engine) < WINDOW:
            continue
        cycles = engine.index.get_level_values("cycle").to_numpy(dtype=np.int64)
        ends = cycles[WINDOW - 1 :]
        targets = ends[:, None] - np.arange(WINDOW - 1, -1, -1)
        # The previous observation carries forward across a gap. Never look ahead.
        positions = np.searchsorted(cycles, targets, side="right") - 1
        missing = (cycles[positions] != targets).sum(axis=1)
        usable = missing <= 2
        if not usable.any():
            continue
        keys = engine.index[WINDOW - 1 :][usable]
        state.loc[keys] = np.where(missing[usable] == 0, "OK", "DEGRADED")
        windows = engine.to_numpy(dtype=float)[positions[usable]].transpose(0, 2, 1)
        values = _statistics(windows)
        if spec.include_cycle:
            values = np.column_stack([values, ends[usable]])
        rows.append(pd.DataFrame(values, index=keys, columns=spec.columns))

    if rows:
        return FeatureBatch(pd.concat(rows), state)
    empty = pd.DataFrame(index=data.index[:0], columns=spec.columns, dtype=float)
    return FeatureBatch(empty, state)


@dataclass(frozen=True)
class FeaturePreprocessor:
    """Reuse the fitted sensor order and training statistics on every subsequent call."""

    spec: FeatureSpec
    scaler: StandardScaler

    def transform(self, readings: pd.DataFrame) -> FeatureBatch:
        batch = build_features(readings, self.spec)
        if batch.values.empty:
            return batch
        scaled = self.scaler.transform(batch.values)
        values = pd.DataFrame(scaled, index=batch.values.index, columns=self.spec.columns)
        return FeatureBatch(values, batch.state)


def fit_preprocessor(
    development: pd.DataFrame, *, train_engine_ids: Collection[int], include_cycle: bool = False
) -> FeaturePreprocessor:
    """Fit selection and scaling exclusively on the explicitly supplied training engines."""
    if (
        "source" not in development
        or "fold" not in development
        or not development["source"].eq("train").all()
        or not development["fold"].isin(range(5)).all()
    ):
        raise ValueError("Only development trajectories may be used for fitting")
    ids = set(train_engine_ids)
    training = development.loc[development["engine_id"].isin(ids)]
    if not ids or set(training["engine_id"]) != ids:
        raise ValueError("Expected a non-empty subset of development engine IDs")
    if not set(SENSORS).issubset(training.columns):
        raise ValueError("Sensor selection requires all 21 FD001 sensors")
    variation = measurement_variation(training[SENSORS])
    sensors = tuple(variation.index[~variation["drop"]])
    spec = FeatureSpec(sensors, include_cycle=include_cycle)
    batch = build_features(training, spec)
    if batch.values.empty:
        raise ValueError("No usable training windows")
    return FeaturePreprocessor(spec, StandardScaler().fit(batch.values))
