"""RUL diagnostics and paired, engine-level uncertainty on saved predictions."""

from itertools import combinations

import numpy as np
import pandas as pd

BOOTSTRAP_SEED = 2026
RESAMPLES = 2000
HEADLINES = ("mae_true", "rmse_true", "mae_capped", "rmse_capped")
BANDS = ("0_25", "26_50", "51_100", "above_100")


def nasa_score(error: np.ndarray) -> np.ndarray:
    """Return per-sample penalties for predicted minus true RUL."""
    return np.expm1(np.where(error < 0, -error / 13, error / 10))


def score(rows: pd.DataFrame, model: str) -> dict[str, float]:
    """Score eligible rows only. Omit undefined R² and errors for empty bands."""
    prediction = rows[model].to_numpy(dtype=float)
    true = rows["true_rul"].to_numpy(dtype=float)
    capped = rows["capped_rul"].to_numpy(dtype=float)
    if not len(rows) or not np.isfinite([prediction, true, capped]).all():
        raise ValueError("Expected non-empty, finite targets and predictions")
    scores = {}
    for label, target in (("true", true), ("capped", capped)):
        error = prediction - target
        mse = np.mean(error**2)
        scores[f"mae_{label}"] = np.mean(np.abs(error))
        scores[f"rmse_{label}"] = np.sqrt(mse)
        variance = np.var(target)
        if variance > 0:
            scores[f"r2_{label}"] = 1 - mse / variance

    error = prediction - true
    nasa = nasa_score(error)
    scores.update(bias_true=error.mean(), nasa_mean=nasa.mean(), nasa_median=np.median(nasa))
    bands = np.searchsorted([25, 50, 100], true, side="left")
    for i, band in enumerate(BANDS):
        residuals = error[bands == i]
        scores[f"n_{band}"] = len(residuals)
        if len(residuals):
            scores[f"bias_true_{band}"] = residuals.mean()
            scores[f"rmse_true_{band}"] = np.sqrt(np.mean(residuals**2))
    return scores


def _fold_draws(
    fold: pd.DataFrame, models: tuple[str, ...], rng: np.random.Generator, resamples: int
) -> np.ndarray:
    """Row zero is the original fold. Other rows resample engines, preserving all their cycles."""
    prediction = fold[list(models)].to_numpy(dtype=float)
    losses = []
    for label in ("true_rul", "capped_rul"):
        error = prediction - fold[[label]].to_numpy(dtype=float)
        losses.extend([np.abs(error), error**2])
    # Keep sums and counts so engines with more cycles contribute more in the all-cycle view.
    grouped = pd.DataFrame(np.column_stack(losses)).groupby(fold["engine_id"].to_numpy())
    totals = grouped.sum().to_numpy()
    counts = grouped.size().to_numpy()
    n = len(counts)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=resamples)
    weights = np.vstack([np.ones(n), draws])
    averages = (weights @ totals) / (weights @ counts)[:, None]
    values = averages.reshape(resamples + 1, len(HEADLINES), len(models))
    values[:, 1::2, :] = np.sqrt(values[:, 1::2, :])
    return values


def cluster_intervals(
    rows: pd.DataFrame,
    models: tuple[str, ...],
    *,
    resamples: int = RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    prediction_columns: dict[str, tuple[str, ...]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bootstrap the mean of fold scores with identical engine draws for all models."""
    if rows.empty or resamples < 1 or rows.duplicated(["engine_id", "cycle"]).any():
        raise ValueError("Expected unique, non-empty engine-cycle rows and positive resamples")
    if rows[["engine_id", "cycle", "fold"]].isna().any().any():
        raise ValueError("Missing engine, cycle or fold would invalidate the bootstrap")
    if rows.groupby("engine_id")["fold"].nunique().ne(1).any():
        raise ValueError("An engine cannot appear in multiple folds")
    groups = prediction_columns or {model: (model,) for model in models}
    columns = tuple(col for name in models for col in groups[name])
    if not all(groups[name] for name in models) or len(set(columns)) != len(columns):
        raise ValueError("Each model requires distinct prediction columns")
    if not np.isfinite(rows[["true_rul", "capped_rul", *columns]].to_numpy()).all():
        raise ValueError("All models must have finite predictions on the same observations")
    rng = np.random.default_rng(seed)
    draws = [
        _fold_draws(fold, columns, rng, resamples) for _, fold in rows.groupby("fold", sort=True)
    ]
    # Take the square root per seed and fold before averaging scores. Never ensemble outputs.
    boundaries = np.cumsum([len(groups[name]) for name in models])[:-1]
    by_model = np.split(np.asarray(draws), boundaries, axis=-1)
    means = np.stack([group.mean(axis=-1).mean(axis=0) for group in by_model], axis=-1)

    def interval(values: np.ndarray) -> dict[str, float]:
        low, high = np.quantile(values[1:], [0.025, 0.975])
        return {"estimate": values[0], "low": low, "high": high}

    estimates, differences = [], []
    for k, metric in enumerate(HEADLINES):
        for i, name in enumerate(models):
            estimates.append({"model": name, "metric": metric, **interval(means[:, k, i])})
        for i, j in combinations(range(len(models)), 2):
            diff = interval(means[:, k, j] - means[:, k, i])
            conclusion = "no detectable difference"
            if diff["high"] < 0:
                conclusion = "lower error"
            elif diff["low"] > 0:
                conclusion = "higher error"
            differences.append(
                {
                    "model": models[j],
                    "reference": models[i],
                    "metric": metric,
                    **diff,
                    "conclusion": conclusion,
                }
            )
    return pd.DataFrame(estimates), pd.DataFrame(differences)
