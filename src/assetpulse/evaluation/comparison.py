"""Run Stage A on development engines or recover the selection from cached predictions."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from assetpulse.core.features import WINDOW
from assetpulse.data import splits
from assetpulse.data.eda import development_bins
from assetpulse.data.fd001 import load_development
from assetpulse.evaluation.baselines import (
    KEYS,
    SAMPLE_SEED,
    TRUNCATIONS,
    sample_truncations,
    validate_development,
)
from assetpulse.evaluation.metrics import BOOTSTRAP_SEED, RESAMPLES, cluster_intervals
from assetpulse.evaluation.search import (
    BUDGET_FILE,
    INNER_SEED,
    PATIENCE,
    REFIT_SEEDS,
    SPACES,
    TUNING_SEED,
    trial_budget,
)
from assetpulse.evaluation.selection import (
    CAPS,
    FAMILIES,
    choose_cap,
    fold_errors,
    keep_cycle,
    select_family,
    variants,
)
from assetpulse.evaluation.stage_a import default_predictions, run_fold
from assetpulse.evaluation.tracking import provenance

FOLDS = range(splits.N_FOLDS)


def configure(dev: pd.DataFrame, pool: ThreadPoolExecutor, folder: Path) -> tuple[int, bool, str]:
    """Run the cap and cycle experiments in order, preserving their paired observations."""
    caps = pd.concat(pool.map(partial(default_predictions, dev), FOLDS), ignore_index=True)
    caps.to_csv(folder / "caps.csv", index=False)
    band = caps.loc[caps["true_rul"] <= 100]
    errors = {}
    for limit in CAPS:
        squared = (band[str(limit)] - band["true_rul"]) ** 2
        errors[limit] = np.sqrt(squared.groupby(band["fold"]).mean())
    scores = pd.DataFrame(errors)
    scores.to_csv(folder / "cap_folds.csv")
    cap = choose_cap(scores)
    print(f"Selected cap {cap}", flush=True)
    ablation = pd.concat(
        pool.map(partial(default_predictions, dev, cap=cap), FOLDS), ignore_index=True
    )
    ablation["capped_rul"] = ablation["true_rul"].clip(upper=cap)
    ablation.to_csv(folder / "ablation.csv", index=False)
    _, pairs = cluster_intervals(ablation, ("without_cycle", "with_cycle"))
    pairs.to_csv(folder / "ablation_pairs.csv", index=False)
    include = keep_cycle(pairs)
    key = "hash_with_cycle" if include else "hash_without_cycle"
    hashes = ablation[key].unique()
    if len(hashes) != 1:
        raise ValueError("Review differing fold specifications before comparison")
    print(f"Include cycle {include}", flush=True)
    return cap, include, hashes[0]


def read_predictions(folder: Path) -> pd.DataFrame:
    blocks = []
    for fold in FOLDS:
        block = pd.read_csv(folder / f"fold_{fold}/predictions.csv")
        if not block["fold"].eq(fold).all():
            raise ValueError("Unexpected fold in saved predictions")
        blocks.append(block)
    rows = pd.concat(blocks, ignore_index=True).sort_values(["engine_id", "cycle"])
    validate_development(rows.assign(source="train"))
    settings = json.loads((folder / "settings.json").read_text())
    engines = rows.groupby("engine_id")
    points = sample_truncations(engines["cycle"].max())
    if not (rows["cycle"] == engines.cumcount() + 1).all():
        raise ValueError("Missing or duplicate development cycles")
    if not np.array_equal(rows["test_like"], pd.MultiIndex.from_frame(rows[KEYS]).isin(points)):
        raise ValueError("Unexpected truncations")
    truth = engines["cycle"].transform("max") - rows["cycle"]
    if not truth.equals(rows["true_rul"]) or not truth.clip(upper=int(settings["rul_cap"])).equals(
        rows["capped_rul"]
    ):
        raise ValueError("Invalid saved RUL targets")
    ready = rows["cycle"] >= WINDOW
    values = rows[[col for family in FAMILIES for col in variants(family)]]
    if (
        not rows["state"].eq("OK").equals(ready)
        or not values.loc[~ready].isna().all().all()
        or not np.isfinite(values.loc[ready].to_numpy()).all()
    ):
        raise ValueError("Unexpected coverage or missing predictions")
    return rows


def train() -> None:
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    import mlflow

    trials = trial_budget()
    params = {
        "trials_per_family_per_fold": trials,
        "tuning_seed": TUNING_SEED,
        "inner_seed": INNER_SEED,
        "refit_seeds": REFIT_SEEDS,
        "patience": PATIENCE,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": RESAMPLES,
        "sample_seed": SAMPLE_SEED,
        "truncations": TRUNCATIONS,
        "split_seed": splits.SPLIT_SEED,
    }
    dev = load_development()
    validate_development(dev)
    assignments = development_bins()
    tags = {**provenance(), "settings": "stage_a", "rul_cap": "under comparison"}
    mlflow.set_tracking_uri(f"sqlite:///{Path('mlflow.db').resolve()}")
    mlflow.set_experiment("FD001 development")
    with mlflow.start_run(run_name="M5 comparison", tags=tags) as run:
        folder = Path("artifacts/m5") / run.info.run_id
        folder.mkdir(parents=True)
        print(f"Stage A output {folder}", flush=True)
        mlflow.log_params(params)
        mlflow.log_dict(SPACES, "search.json")
        mlflow.log_artifact(str(BUDGET_FILE))
        with ThreadPoolExecutor(max_workers=splits.N_FOLDS) as pool:
            cap, include, feature_hash = configure(dev, pool, folder)
            tags.update(rul_cap=str(cap), feature_spec_hash=feature_hash)
            mlflow.set_tags(tags)
            mlflow.log_param("include_cycle", include)
            metadata = {**tags, **params, "include_cycle": include, "run_id": run.info.run_id}
            (folder / "settings.json").write_text(json.dumps(metadata, indent=2))
            tasks = [
                pool.submit(run_fold, dev, assignments, f, cap, include, trials, folder)
                for f in FOLDS
            ]
            for task in tasks:
                task.result()
        errors = fold_errors(read_predictions(folder))
        errors.to_csv(folder / "fold_scores.csv")
        decision = select_family(errors)
        (folder / "selection.json").write_text(json.dumps(decision, indent=2))
        mlflow.log_metrics(
            {f"{name}.test_like.rmse_capped": value for name, value in errors.mean().items()}
        )
        mlflow.set_tag("selected_family", decision["selected"])
        mlflow.log_artifacts(str(folder))
        print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", type=Path, help="Read a Stage A directory or fold score CSV without training"
    )
    args = parser.parse_args()
    if args.replay:
        saved = (
            pd.read_csv(args.replay, index_col="fold")
            if args.replay.is_file()
            else fold_errors(read_predictions(args.replay))
        )
        print(json.dumps(select_family(saved), indent=2))
    else:
        train()
