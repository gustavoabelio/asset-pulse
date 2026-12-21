"""Stage B for the FD001 family selected by the committed M5 scores."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from assetpulse.core.features import FEATURE_SPEC_HASH
from assetpulse.data.fd001 import load_development
from assetpulse.data.splits import N_FOLDS
from assetpulse.evaluation.baselines import SAMPLE_SEED, TRUNCATIONS, validate_development
from assetpulse.evaluation.search import TUNING_SEED, configurations, trial_budget
from assetpulse.evaluation.selection import select_family
from assetpulse.evaluation.stage_a import Partition, estimator, outer_partition
from assetpulse.evaluation.tracking import provenance

FAMILY = "random_forest"
RUL_CAP = 100
FINAL_SEED = 4242
SCORES = Path("evaluations/m5_scores.csv")
STAGE_B = Path("artifacts/m6/search")


def score_trials(part: Partition, grid: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Keep each trial's progressive validation forecasts for policy fitting without refits."""
    target = np.minimum(part.y, RUL_CAP)
    truth = np.minimum(part.targets[part.sampled], RUL_CAP)
    estimates = []
    scores = []
    for params in grid:
        forest = estimator(FAMILY, params, TUNING_SEED)
        forest.fit(part.x, target)
        prediction = forest.predict(part.valid)
        estimates.append(prediction)
        scores.append(np.sqrt(np.mean((prediction[part.sampled] - truth) ** 2)))
    return np.asarray(scores), np.asarray(estimates)


def best_trial(scores: np.ndarray) -> int:
    """Equal weight per fold. Exact ties retain the earliest sampled configuration."""
    if scores.ndim != 2 or scores.shape[0] != N_FOLDS or not scores.shape[1]:
        raise ValueError("Every Stage B trial needs five fold errors")
    if not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("Invalid Stage B RMSE")
    return int(scores.mean(axis=0).argmin())


def search(dev: pd.DataFrame, grid: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use the five original StratifiedKFold assignments, fitting transforms inside each."""
    validate_development(dev)

    def run_fold(fold: int) -> tuple[np.ndarray, pd.DataFrame]:
        part = outer_partition(dev, fold, False)
        if part.feature_hash != FEATURE_SPEC_HASH:
            raise ValueError("Unexpected sensor selection for Stage B")
        scores, predictions = score_trials(part, grid)
        print(f"Stage B fold {fold} complete", flush=True)
        return scores, pd.DataFrame(predictions.T, index=part.index)

    with ThreadPoolExecutor(max_workers=N_FOLDS) as pool:
        results = list(pool.map(run_fold, range(N_FOLDS)))
    scores = np.stack([s for s, _ in results])
    winner = best_trial(scores)
    history = pd.DataFrame(scores.T, columns=[f"fold_{i}" for i in range(N_FOLDS)])
    history["params"] = [json.dumps(item, sort_keys=True) for item in grid]
    history["rmse_capped"] = scores.mean(axis=0)
    history["selected"] = history.index == winner
    estimates = pd.concat([values[winner] for _, values in results], verify_integrity=True)
    rows = dev[["engine_id", "cycle", "fold"]].join(
        estimates.rename("prediction"), on=["engine_id", "cycle"], validate="one_to_one"
    )
    return history, rows


def main() -> None:
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    import mlflow

    decision = select_family(pd.read_csv(SCORES, index_col="fold"))
    if decision["selected"] != FAMILY:
        raise ValueError("Stage B is limited to the selected FD001 family")
    grid = configurations(FAMILY, trial_budget())
    dev = load_development()
    tags = {
        **provenance(),
        "model": FAMILY,
        "settings": "stage_b",
        "feature_spec_hash": FEATURE_SPEC_HASH,
        "rul_cap": str(RUL_CAP),
    }
    mlflow.set_tracking_uri(f"sqlite:///{Path('mlflow.db').resolve()}")
    mlflow.set_experiment("FD001 development")
    STAGE_B.mkdir(parents=True, exist_ok=False)
    with mlflow.start_run(run_name="M6 Stage B search", tags=tags) as run:
        mlflow.log_params(
            {
                "tuning_seed": TUNING_SEED,
                "final_seed": FINAL_SEED,
                "trials": len(grid),
                "sample_seed": SAMPLE_SEED,
                "truncations": TRUNCATIONS,
                "include_cycle": False,
            }
        )
        history, rows = search(dev, grid)
        history.to_csv(STAGE_B / "trials.csv", index_label="trial")
        rows.to_csv(STAGE_B / "development.csv", index=False)
        winner = history.loc[history["selected"]].iloc[0]
        result = {
            "search_run_id": run.info.run_id,
            "model": FAMILY,
            "rul_cap": RUL_CAP,
            "trial": int(winner.name),
            "params": json.loads(winner["params"]),
            "seed": FINAL_SEED,
            "include_cycle": False,
            "rmse_capped": winner["rmse_capped"],
        }
        (STAGE_B / "winner.json").write_text(json.dumps(result, indent=2) + "\n")
        mlflow.log_metric("test_like.rmse_capped", winner["rmse_capped"])
        mlflow.log_artifacts(str(STAGE_B))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
