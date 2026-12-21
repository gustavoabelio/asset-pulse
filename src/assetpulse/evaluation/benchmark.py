"""Single-pass FD001 inference and aggregate scoring for the offline final job only."""

from time import perf_counter_ns

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from assetpulse.core.cmapss import complete_rul, parse_readings, truncated_rul
from assetpulse.core.features import FD001_SPEC, WINDOW, build_features
from assetpulse.data import source, splits
from assetpulse.data.fd001 import RAW_DIR
from assetpulse.evaluation.baselines import KEYS, sample_truncations
from assetpulse.evaluation.metrics import cluster_intervals, score
from assetpulse.evaluation.stage_b import RUL_CAP


def reserved_histories() -> pd.DataFrame:
    folds = splits.development_folds(splits.SPLIT_PATH.read_bytes())
    train = parse_readings(source.read_verified(RAW_DIR, source.TRAIN), source="train")
    reserved = train.loc[~train["engine_id"].isin(folds.index)].copy()
    if set(reserved["engine_id"]) != splits.ENGINE_IDS.difference(folds.index):
        raise ValueError("Unexpected reserved engine IDs")
    reserved["true_rul"] = complete_rul(reserved)
    return reserved


def official_windows() -> pd.DataFrame:
    test = parse_readings(source.read_verified(RAW_DIR, source.TEST), source="test")
    if (
        set(test["engine_id"]) != splits.ENGINE_IDS
        or test.groupby("engine_id").size().min() < WINDOW
    ):
        raise ValueError("Invalid official trajectories")
    raw = source.read_verified(RAW_DIR, source.LABELS).splitlines()
    labels = pd.Series([int(value) for value in raw], index=sorted(splits.ENGINE_IDS))
    windows = test.groupby("engine_id").tail(WINDOW).copy()
    windows["true_rul"] = truncated_rul(windows, labels)
    return windows


def predict(rows: pd.DataFrame, model: Pipeline, *, official: bool) -> pd.DataFrame:
    """One inference per eligible cycle. Only last-window targets enter the official table."""
    batch = build_features(rows, FD001_SPEC)
    result = rows.set_index(KEYS)[["true_rul"]].copy()
    if official:
        result = result.groupby(level="engine_id").tail(1)
    else:
        points = sample_truncations(rows.groupby("engine_id")["cycle"].max())
        result["test_like"] = result.index.isin(points)
    eligible = result.index.get_level_values("cycle") >= WINDOW
    if not result.index[eligible].equals(batch.values.index):
        raise ValueError("Forecast coverage differs from the required windows")
    estimates, elapsed = [], []
    for i in range(len(batch.values)):
        window = batch.values.iloc[i : i + 1]
        start = perf_counter_ns()
        prediction = model.predict(window).item()
        elapsed.append((perf_counter_ns() - start) / 1000)
        if not np.isfinite(prediction):
            raise ValueError("Non-finite prediction")
        estimates.append(prediction)
    result.loc[eligible, "prediction"] = estimates
    result.loc[eligible, "latency_us"] = elapsed
    result["capped_rul"] = result["true_rul"].clip(upper=RUL_CAP)
    result["state"] = batch.state
    return result.reset_index()


def diagnostics(rows: pd.DataFrame) -> dict:
    """One evaluation fleet, with engines resampled as clusters."""
    valid = rows.loc[rows["state"].eq("OK")]
    estimates, _ = cluster_intervals(valid.assign(fold=0), ("prediction",))
    headline = estimates.set_index("metric")[["estimate", "low", "high"]].to_dict("index")
    scores = score(valid, "prediction")
    return {
        "engines": int(rows.engine_id.nunique()),
        "observations": len(rows),
        "predictions": len(valid),
        "coverage": len(valid) / len(rows),
        "headline": headline,
        "diagnostics": {k: float(v) for k, v in scores.items() if k not in headline},
        "latency_us": {"median": valid.latency_us.median(), "p95": valid.latency_us.quantile(0.95)},
    }
