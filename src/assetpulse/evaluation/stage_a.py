"""Grouped Stage A fits on complete FD001 development histories."""

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from assetpulse.core.features import fit_preprocessor
from assetpulse.evaluation.baselines import KEYS, MODELS, predict_fold, sample_truncations
from assetpulse.evaluation.search import (
    INNER_SEED,
    PATIENCE,
    REFIT_SEEDS,
    SPACES,
    TUNING_SEED,
    configurations,
)
from assetpulse.evaluation.selection import CAPS


@dataclass(frozen=True)
class Partition:
    x: np.ndarray
    y: np.ndarray
    valid: np.ndarray
    targets: np.ndarray
    index: pd.MultiIndex
    sampled: np.ndarray
    feature_hash: str


def inner_engines(assignments: pd.DataFrame, fold: int) -> tuple[list[int], list[int]]:
    """Split only the outer training engines on the original lifetime strata."""
    pool = assignments.loc[assignments["fold"] != fold].sort_index()
    if not pool.index.is_unique or len(pool) == len(assignments):
        raise ValueError("Expected distinct engines and a non-empty outer validation fold")
    train, valid = train_test_split(
        pool.index, test_size=0.2, random_state=INNER_SEED, stratify=pool["bin"]
    )
    return sorted(train.tolist()), sorted(valid.tolist())


def partition(
    dev: pd.DataFrame, train_ids: list[int], valid_ids: list[int], include_cycle: bool
) -> Partition:
    """Fit a fresh preprocessor for this partition and align targets by engine and cycle."""
    if set(train_ids) & set(valid_ids) or not valid_ids:
        raise ValueError("Training and validation engines must be disjoint and non-empty")
    train = dev.loc[dev["engine_id"].isin(train_ids)]
    valid = dev.loc[dev["engine_id"].isin(valid_ids)]
    if set(valid["engine_id"]) != set(valid_ids):
        raise ValueError("Unknown validation engine")
    processor = fit_preprocessor(train, train_engine_ids=train_ids, include_cycle=include_cycle)
    x = processor.transform(train).values
    v = processor.transform(valid).values
    points = sample_truncations(valid.groupby("engine_id")["cycle"].max())
    if not points.isin(v.index).all():
        raise ValueError("Missing sampled cycles")
    return Partition(
        x.to_numpy(),
        train.set_index(KEYS).loc[x.index, "true_rul"].to_numpy(),
        v.to_numpy(),
        valid.set_index(KEYS).loc[v.index, "true_rul"].to_numpy(),
        v.index,
        v.index.isin(points),
        processor.spec.feature_spec_hash,
    )


def outer_partition(dev: pd.DataFrame, fold: int, include_cycle: bool) -> Partition:
    ids = dev.loc[dev["fold"] == fold, "engine_id"].unique().tolist()
    others = dev.loc[dev["fold"] != fold, "engine_id"].unique().tolist()
    return partition(dev, others, ids, include_cycle)


def default_predictions(dev: pd.DataFrame, fold: int, cap: int | None = None) -> pd.DataFrame:
    """Compare four caps first, then two input specifications at the selected cap."""
    result = None
    for include in [False] if cap is None else [False, True]:
        part = outer_partition(dev, fold, include)
        sample = part.sampled
        if result is None:
            result = pd.DataFrame(
                {"fold": fold, "true_rul": part.targets[sample]}, index=part.index[sample]
            )
        if not result.index.equals(part.index[sample]):
            raise ValueError("Cycle ablation must use the same observations")
        for limit in CAPS if cap is None else [cap]:
            name = str(limit) if cap is None else ("with_cycle" if include else "without_cycle")
            model = XGBRegressor(n_jobs=1, random_state=TUNING_SEED)
            model.fit(part.x, np.minimum(part.y, limit))
            result[name] = model.predict(part.valid[sample])
            result[f"hash_{name}"] = part.feature_hash
    return result.reset_index()


def estimator(family: str, params: dict, seed: int):
    if family == "random_forest":
        return RandomForestRegressor(n_jobs=1, random_state=seed, **params)
    if family == "xgboost":
        return XGBRegressor(n_jobs=1, random_state=seed, **params)
    raise ValueError(f"Unknown tunable family {family}")


def tune(inner: Partition, family: str, cap: int, count: int) -> tuple[dict, pd.DataFrame]:
    """Use only the inner test-like points for scoring and early stopping."""
    target = np.minimum(inner.y, cap)
    inputs = inner.valid[inner.sampled]
    truth = np.minimum(inner.targets[inner.sampled], cap)
    trials = []
    for i, params in enumerate(configurations(family, count)):
        model = estimator(family, params, TUNING_SEED)
        refit = dict(params)
        if family == "xgboost":
            model.set_params(early_stopping_rounds=PATIENCE, eval_metric="rmse")
            model.fit(inner.x, target, eval_set=[(inputs, truth)], verbose=False)
            refit["n_estimators"] = model.best_iteration + 1
        else:
            model.fit(inner.x, target)
        residual = model.predict(inputs) - truth
        trials.append(
            {
                "model": family,
                "trial": i,
                "params": json.dumps(params, sort_keys=True),
                "refit": json.dumps(refit, sort_keys=True),
                "feature_spec_hash": inner.feature_hash,
                "rmse_capped": float(np.sqrt(np.mean(residual**2))),
            }
        )
    history = pd.DataFrame(trials)
    if not np.isfinite(history["rmse_capped"]).all():
        raise ValueError("Non-finite inner score")
    winner = history["rmse_capped"].idxmin()
    history["selected"] = history.index == winner
    return json.loads(history.at[winner, "refit"]), history


def latency(model, inputs: np.ndarray) -> np.ndarray:
    """Time 64 evenly spaced single requests after one untimed prediction."""
    model.predict(inputs[:1])
    times = []
    for i in np.linspace(0, len(inputs) - 1, 64, dtype=int):
        row = inputs[i : i + 1]
        start = perf_counter_ns()
        model.predict(row)
        times.append((perf_counter_ns() - start) / 1000)
    return np.array(times)


def run_fold(
    dev: pd.DataFrame,
    assignments: pd.DataFrame,
    fold: int,
    cap: int,
    include: bool,
    trials: int,
    folder: Path,
) -> None:
    """Persist the assignment and trials before refitting the two families."""
    inner_train, inner_valid = inner_engines(assignments, fold)
    outer_ids = set(dev.loc[dev["fold"] != fold, "engine_id"])
    if set(inner_train + inner_valid) != outer_ids:
        raise ValueError("Inner split differs from the outer training partition")
    inner = partition(dev, inner_train, inner_valid, include)
    path = folder / f"fold_{fold}"
    path.mkdir()
    (path / "inner.json").write_text(json.dumps({"train": inner_train, "validation": inner_valid}))
    chosen = {}
    for family in SPACES:
        chosen[family], history = tune(inner, family, cap, trials)
        history.assign(fold=fold).to_csv(path / f"{family}.csv", index=False)
        print(f"Fold {fold} · {family} · {len(history)} trials complete", flush=True)
    outer = outer_partition(dev, fold, include)
    result, feature_hash = predict_fold(dev, fold, cap=cap, include_cycle=include)
    if feature_hash != outer.feature_hash or not result.index[result.state.eq("OK")].equals(
        outer.index
    ):
        raise ValueError("References and trees must share inputs and eligible points")
    times = []
    for name in MODELS:
        ns = result.pop(f"{name}_ns").dropna().to_numpy()
        times.append(pd.DataFrame({"model": name, "us": ns / 1000}))
    result["test_like"] = result.index.isin(outer.index[outer.sampled])
    for family, params in chosen.items():
        for seed in REFIT_SEEDS:
            model = estimator(family, params, seed)
            model.fit(outer.x, np.minimum(outer.y, cap))
            name = f"{family}_{seed}"
            result.loc[outer.index, name] = model.predict(outer.valid).astype(float)
            times.append(
                pd.DataFrame({"model": name, "us": latency(model, outer.valid[outer.sampled])})
            )
    pd.concat(times).assign(fold=fold).to_csv(path / "latency.csv", index=False)
    result.to_csv(path / "predictions.csv")
    print(f"Fold {fold} · refits complete", flush=True)
