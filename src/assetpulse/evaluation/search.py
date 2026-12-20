"""Fixed CPU search plan and pre-run timing gate for FD001 protocol v1."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterSampler
from xgboost import XGBRegressor

from assetpulse.data.splits import N_FOLDS

TUNING_SEED = 31415
INNER_SEED = 2718
REFIT_SEEDS = (101, 202, 303)
PATIENCE = 20
BUDGET_FILE = Path("evaluations/m5_budget.json")
SPACES = {
    "random_forest": {
        "n_estimators": [64, 96, 128],
        "max_depth": [8, 12, 16],
        "min_samples_leaf": [2, 5, 10],
        "max_features": ["sqrt", 0.25, 0.5],
        "max_samples": [0.65, 0.85],
    },
    "xgboost": {
        "n_estimators": [400],
        "max_depth": [3, 4, 6],
        "learning_rate": [0.03, 0.07, 0.15],
        "min_child_weight": [1, 5, 10],
        "subsample": [0.7, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [1.0, 5.0],
    },
}


def trials_for(seconds: float) -> int:
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected a positive timing projection")
    return 20 if seconds > 3 * 3600 else 30


def configurations(model: str, trials: int) -> list[dict]:
    if trials not in (20, 30):
        raise ValueError("Expected the fixed 20 or 30 trial budget")
    return list(ParameterSampler(SPACES[model], n_iter=trials, random_state=TUNING_SEED))


def timing_check() -> dict:
    """Project the entire search sequentially from representative full-size synthetic fits."""
    rng = np.random.default_rng(TUNING_SEED)
    x = rng.normal(size=(12000, 78))
    y = np.clip(70 + 20 * x[:, :4].sum(axis=1) + rng.normal(0, 15, len(x)), 0, 125)
    models = {
        "default": XGBRegressor(n_jobs=1, random_state=TUNING_SEED),
        "random_forest": RandomForestRegressor(
            n_jobs=1,
            random_state=TUNING_SEED,
            n_estimators=96,
            max_depth=12,
            min_samples_leaf=5,
            max_features=0.25,
            max_samples=0.85,
        ),
        "xgboost": XGBRegressor(
            n_jobs=1,
            random_state=TUNING_SEED,
            n_estimators=400,
            max_depth=4,
            learning_rate=0.07,
            min_child_weight=5,
            subsample=0.9,
            colsample_bytree=0.8,
        ),
    }
    times = {}
    for name, model in models.items():
        start = perf_counter()
        model.fit(x, y)
        times[name] = perf_counter() - start
    rf, xgb = times["random_forest"], times["xgboost"]
    projected = (
        30 * times["default"]
        + (30 + len(REFIT_SEEDS)) * N_FOLDS * (rf + xgb)
        + (30 * N_FOLDS + 1) * max(rf, xgb)
    )
    return {
        "seconds_per_fit": times,
        "projected_seconds": projected,
        "trials": trials_for(projected),
    }


def trial_budget() -> int:
    record = json.loads(BUDGET_FILE.read_text())
    count = trials_for(record["projected_seconds"])
    if count != record["trials"]:
        raise ValueError("Trial count differs from the pre-run timing decision")
    return count


if __name__ == "__main__":
    # Never overwrite the budget on a rerun or after seeing development scores.
    if BUDGET_FILE.exists():
        print(f"Existing timing decision retained at {BUDGET_FILE}. Trials: {trial_budget()}")
    else:
        result = json.dumps(timing_check(), indent=2)
        with BUDGET_FILE.open("x") as handle:
            handle.write(result + "\n")
        print(result)
