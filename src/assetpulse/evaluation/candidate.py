"""Fit the Stage B winner once on development data and store the candidate locally."""

import json
import os
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from assetpulse.core.features import (
    FD001_SPEC,
    FEATURE_SPEC_HASH,
    WINDOW,
    build_features,
    fit_preprocessor,
)
from assetpulse.data.fd001 import load_development
from assetpulse.evaluation.baselines import KEYS, validate_development
from assetpulse.evaluation.final_policies import fit_policies
from assetpulse.evaluation.search import configurations, trial_budget
from assetpulse.evaluation.stage_a import estimator
from assetpulse.evaluation.stage_b import FAMILY, FINAL_SEED, RUL_CAP, STAGE_B, best_trial
from assetpulse.evaluation.tracking import provenance

MANIFEST = Path("evaluations/candidate.json")


def check_search(history: pd.DataFrame, winner: dict) -> None:
    """Reject changes to the search budget, winner or predetermined fit settings."""
    grid = configurations(FAMILY, trial_budget())
    fold_columns = [f"fold_{fold}" for fold in range(5)]
    scores = history[fold_columns].to_numpy().T
    best = best_trial(scores)
    if (
        history["params"].map(json.loads).tolist() != grid
        or history["trial"].tolist() != list(range(len(grid)))
        or history.loc[history["selected"], "trial"].tolist() != [best]
        or winner["trial"] != best
        or winner["params"] != grid[best]
        or winner["model"] != FAMILY
        or winner["seed"] != FINAL_SEED
        or winner["rul_cap"] != RUL_CAP
        or winner["include_cycle"]
        or not np.isclose(winner["rmse_capped"], scores[:, best].mean())
    ):
        raise ValueError("Stage B winner or search history differs from the declared plan")


def fit_forest(dev: pd.DataFrame, params: dict) -> Pipeline:
    """Bundle the training-only scaler and forest. The shared core builds ordered inputs."""
    validate_development(dev)
    processor = fit_preprocessor(dev, train_engine_ids=dev["engine_id"].unique())
    if processor.spec != FD001_SPEC:
        raise ValueError("Final sensor selection differs from the shared feature specification")
    x = processor.transform(dev).values
    truth = dev.set_index(KEYS).loc[x.index, "true_rul"]
    model = estimator(FAMILY, params, FINAL_SEED)
    model.fit(x.to_numpy(), truth.clip(upper=RUL_CAP).to_numpy())
    return Pipeline([("scaler", processor.scaler), ("forest", model)])


def log_candidate(model: Pipeline, fixture: pd.DataFrame, tags: dict) -> dict:
    """Store an MLflow sklearn model and a raw development-only warm-up fixture."""
    import mlflow

    features = build_features(fixture, FD001_SPEC).values
    expected = model.predict(features)
    if len(expected) != 1 or not 0 <= expected[0] <= RUL_CAP:
        raise ValueError("Expected one finite, in-range warm-up forecast")
    mlflow.log_text(fixture.to_csv(index=False), "fixture.csv")
    info = mlflow.sklearn.log_model(
        model,
        name="fd001-forest",
        serialization_format="skops",
        # Only the tree nodes of the forest just fitted in this process.
        skops_trusted_types=["sklearn.tree._tree.Tree"],
        signature=mlflow.models.infer_signature(features, expected),
        pip_requirements=[
            f"{pkg}=={version(pkg)}"
            for pkg in ("scikit-learn", "numpy", "pandas", "scipy", "skops")
        ],
        metadata={"feature_spec_hash": FEATURE_SPEC_HASH, "rul_cap": RUL_CAP},
        tags=tags,
    )
    path = Path(mlflow.artifacts.download_artifacts(artifact_uri=info.model_uri))
    stored = mlflow.sklearn.load_model(str(path))
    if not np.array_equal(stored.predict(features), expected):
        raise ValueError("Stored model does not reproduce the fixture")
    return {
        "model_uri": info.model_uri,
        "model_sha256": model_digest(path),
        "fixture_prediction": float(expected[0]),
    }


def model_digest(directory: Path) -> str:
    """Include the model definition and every serialized model file in the identity."""
    digest = sha256()
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def main() -> None:
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    import mlflow

    if MANIFEST.exists():
        raise FileExistsError("A candidate already exists. Do not refit after selection.")
    winner = json.loads((STAGE_B / "winner.json").read_text())
    history = pd.read_csv(STAGE_B / "trials.csv")
    check_search(history, winner)
    dev = load_development()
    forecasts = pd.read_csv(STAGE_B / "development.csv")
    if not forecasts[[*KEYS, "fold"]].equals(dev[[*KEYS, "fold"]]):
        raise ValueError("Policy fitting requires exactly the development histories")
    plan = fit_policies(forecasts)
    tags = {
        **provenance(),
        "model": FAMILY,
        "settings": "final_fit",
        "rul_cap": str(RUL_CAP),
        "feature_spec_hash": FEATURE_SPEC_HASH,
        "search_run_id": winner["search_run_id"],
    }
    mlflow.set_tracking_uri(f"sqlite:///{Path('mlflow.db').resolve()}")
    mlflow.set_experiment("FD001 development")
    search = mlflow.get_run(winner["search_run_id"])
    if search.info.status != "FINISHED" or search.data.tags.get("settings") != "stage_b":
        raise ValueError("Stage B run is missing or incomplete")
    for key in (
        "model",
        "feature_spec_hash",
        "rul_cap",
        "window",
        "split_sha256",
        "protocol_version",
        "dataset_sha256",
        "training_sha256",
    ):
        if search.data.tags.get(key) != tags[key]:
            raise ValueError(f"Stage B identity changed for {key}")
    for name in ("winner.json", "trials.csv", "development.csv"):
        if (Path(search.info.artifact_uri) / name).read_bytes() != (STAGE_B / name).read_bytes():
            raise ValueError("Stage B artifacts changed")
    with mlflow.start_run(run_name="M6 final fit", tags=tags) as run:
        mlflow.log_params({**winner["params"], "seed": FINAL_SEED, "include_cycle": False})
        model = fit_forest(dev, winner["params"])
        fixture = dev.iloc[:WINDOW][[*KEYS, *FD001_SPEC.sensors]]
        identity = log_candidate(model, fixture, tags)
        manifest = {
            **winner,
            **identity,
            "candidate_run_id": run.info.run_id,
            "trials_sha256": sha256((STAGE_B / "trials.csv").read_bytes()).hexdigest(),
            "policy_inputs_sha256": sha256((STAGE_B / "development.csv").read_bytes()).hexdigest(),
            "training_engines": sorted(dev["engine_id"].unique().tolist()),
            "training_windows": int(model["scaler"].n_samples_seen_),
            "policies": plan,
            **{
                key: tags[key]
                for key in (
                    "feature_spec_hash",
                    "protocol_version",
                    "window",
                    "source_sha256",
                    "dataset_sha256",
                    "training_sha256",
                    "split_version",
                    "split_sha256",
                )
            },
        }
        mlflow.log_dict(manifest, "candidate.json")
        with MANIFEST.open("x") as handle:
            handle.write(json.dumps(manifest, indent=2) + "\n")
        print(f"Candidate {run.info.run_id} saved. Registration requires the Git freeze.")


if __name__ == "__main__":
    main()
