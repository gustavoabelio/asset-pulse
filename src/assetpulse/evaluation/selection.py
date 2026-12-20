"""Protocol v1 decisions from development scores. No model fitting or economics."""

from math import sqrt

import numpy as np
import pandas as pd

from assetpulse.data.splits import N_FOLDS
from assetpulse.evaluation.baselines import CAP, MODELS
from assetpulse.evaluation.search import REFIT_SEEDS, SPACES

CAPS = (100, 125, 130, 150)
CANDIDATES = ("linear_regression", *SPACES)
FAMILIES = (*MODELS, *SPACES)


def variants(model: str) -> tuple[str, ...]:
    """Map a family to its prediction columns without averaging predictions."""
    if model in SPACES:
        return tuple(f"{model}_{seed}" for seed in REFIT_SEEDS)
    return (model,)


def _summary(folds: pd.DataFrame) -> pd.DataFrame:
    if set(folds.index) != set(range(N_FOLDS)) or len(folds) != N_FOLDS:
        raise ValueError("Expected one score for each of the five folds")
    if not np.isfinite(folds.to_numpy()).all() or (folds < 0).any().any():
        raise ValueError("Expected finite nonnegative fold errors")
    return pd.DataFrame({"mean": folds.mean(), "se": folds.std(ddof=1) / sqrt(N_FOLDS)})


def choose_cap(errors: pd.DataFrame) -> int:
    """Keep the default unless the lowest true-band RMSE beats it by more than its SE."""
    summary = _summary(errors.loc[:, list(CAPS)])
    best = summary["mean"].idxmin()
    if summary.at[CAP, "mean"] <= summary.at[best, "mean"] + summary.at[best, "se"]:
        return CAP
    return int(best)


def keep_cycle(paired: pd.DataFrame) -> bool:
    """The interval for with-cycle minus without-cycle must lie strictly below zero."""
    row = paired.loc[
        paired["model"].eq("with_cycle")
        & paired["reference"].eq("without_cycle")
        & paired["metric"].eq("rmse_capped")
    ]
    return bool(row["high"].item() < 0)


def fold_errors(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute each seed's RMSE before taking its family mean in each fold."""
    rows = predictions.loc[predictions["test_like"]]
    scores = {}
    for family in FAMILIES:
        values = rows[list(variants(family))]
        error = values.subtract(rows["capped_rul"], axis=0)
        if not np.isfinite(error.to_numpy()).all():
            raise ValueError("Missing seed prediction")
        scores[family] = np.sqrt(error.pow(2).groupby(rows["fold"]).mean()).mean(axis=1)
    return pd.DataFrame(scores)


def select_family(errors: pd.DataFrame) -> dict:
    """Use only the eligible families in simplicity order. References cannot win."""
    table = _summary(errors.loc[:, list(CANDIDATES)])
    best = table["mean"].idxmin()
    cutoff = float(table.at[best, "mean"] + table.at[best, "se"])
    finalists = table.index[table["mean"] <= cutoff].tolist()
    return {
        "lowest_rmse": best,
        "cutoff": cutoff,
        "finalists": finalists,
        "selected": finalists[0],
    }
