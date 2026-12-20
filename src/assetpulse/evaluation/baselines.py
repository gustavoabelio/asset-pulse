"""Untuned FD001 development references using the same eligible cycles in every fold."""

from time import perf_counter_ns

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from assetpulse.core.features import WINDOW, fit_preprocessor
from assetpulse.data import splits

CAP = 125
TRUNCATIONS = 20
SAMPLE_SEED = 1729
MODELS = ("constant", "cycle_only", "linear_regression")
KEYS = ["engine_id", "cycle"]


def sample_truncations(
    lifetimes: pd.Series, *, count: int = TRUNCATIONS, seed: int = SAMPLE_SEED
) -> pd.MultiIndex:
    """Uniform distinct cycles in [W, L-1], keyed by engine for order-independent replay."""
    if lifetimes.empty or not lifetimes.index.is_unique or count < 1:
        raise ValueError("Expected unique engine lifetimes and a positive sample count")
    points = []
    for engine, lifetime in lifetimes.sort_index().items():
        if lifetime - WINDOW < count:
            raise ValueError(f"Engine {engine} has too few eligible truncation points")
        rng = np.random.default_rng([seed, int(engine)])
        cycles = rng.choice(lifetime - WINDOW, size=count, replace=False) + WINDOW
        points.extend((engine, cycle) for cycle in sorted(cycles))
    return pd.MultiIndex.from_tuples(points, names=KEYS)


def _predict(
    model: DummyRegressor | LinearRegression, inputs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Time individual predictions after warm-up, excluding feature construction and I/O."""
    model.predict(inputs[:1])
    predictions = np.empty(len(inputs))
    elapsed = np.empty(len(inputs), dtype=np.int64)
    for i in range(len(inputs)):
        row = inputs[i : i + 1]
        start = perf_counter_ns()
        prediction = model.predict(row)
        elapsed[i] = perf_counter_ns() - start
        predictions[i] = prediction[0]
    return predictions, elapsed


def predict_fold(
    dev: pd.DataFrame, fold: int, *, cap: int = CAP, include_cycle: bool = False
) -> tuple[pd.DataFrame, str]:
    """Fit on four engine groups. Preserve the fifth group's warm-up states for coverage."""
    training = dev.loc[dev["fold"] != fold]
    validation = dev.loc[dev["fold"] == fold]
    train_ids = training["engine_id"].unique()
    if validation.empty or set(train_ids).intersection(validation["engine_id"]):
        raise ValueError("Expected a non-empty validation fold with disjoint engine IDs")
    processor = fit_preprocessor(dev, train_engine_ids=train_ids, include_cycle=include_cycle)
    train = processor.transform(training).values
    batch = processor.transform(validation)
    valid = batch.values
    target = training.set_index(KEYS).loc[train.index, "true_rul"].clip(upper=cap).to_numpy()
    result = validation.set_index(KEYS)[["fold", "true_rul"]].copy()
    result["capped_rul"] = result["true_rul"].clip(upper=cap)
    result["state"] = batch.state

    def cycle_only(frame: pd.DataFrame) -> np.ndarray:
        return frame.index.get_level_values("cycle").to_numpy(dtype=float).reshape(-1, 1)

    # DummyRegressor only needs the row count. Neither reference sees sensor values.
    models = {
        "constant": (
            DummyRegressor(strategy="mean"),
            np.ones((len(train), 1)),
            np.ones((len(valid), 1)),
        ),
        "cycle_only": (LinearRegression(), cycle_only(train), cycle_only(valid)),
        "linear_regression": (LinearRegression(), train.to_numpy(), valid.to_numpy()),
    }
    for name, (model, x_train, x_valid) in models.items():
        model.fit(x_train, target)
        estimates, latency = _predict(model, x_valid)
        result.loc[valid.index, name] = estimates
        result.loc[valid.index, f"{name}_ns"] = latency
    return result, processor.spec.feature_spec_hash


def validate_development(dev: pd.DataFrame) -> None:
    """Only the pinned development assignment is eligible."""
    folds = splits.development_folds(splits.SPLIT_PATH.read_bytes())
    ids = dev["engine_id"]
    if (
        not dev["source"].eq("train").all()
        or set(ids) != set(folds.index)
        or not dev["fold"].equals(ids.map(folds))
    ):
        raise ValueError("Expected only FD001 development engines in their recorded folds")


def cross_validate(dev: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, str]]:
    """Collect out-of-fold predictions."""
    validate_development(dev)
    points = sample_truncations(dev.groupby("engine_id")["cycle"].max())
    predictions = []
    hashes = {}
    for fold in range(splits.N_FOLDS):
        rows, hashes[fold] = predict_fold(dev, fold)
        predictions.append(rows)
    result = pd.concat(predictions, verify_integrity=True).sort_index()
    result["test_like"] = result.index.isin(points)
    if result["test_like"].sum() != len(points) or not result.loc[points, "state"].eq("OK").all():
        raise ValueError("Missing eligible validation predictions at sampled cycles")
    return result.reset_index(), hashes
