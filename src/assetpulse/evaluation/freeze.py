"""Register a local, Git-frozen candidate without reading any held-out outcomes."""

import json
import os
import subprocess
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from assetpulse.core.features import FD001_SPEC, FEATURE_SPEC_HASH, build_features
from assetpulse.data.splits import SPLIT_PATH, development_folds
from assetpulse.evaluation.candidate import MANIFEST, model_digest
from assetpulse.evaluation.final_policies import validate_plan
from assetpulse.evaluation.stage_b import FAMILY, FINAL_SEED, RUL_CAP
from assetpulse.evaluation.tracking import provenance

TAG = "candidate-v1-frozen"
NAME = "assetpulse-fd001"
IDENTITIES = (
    "dataset_sha256",
    "training_sha256",
    "split_version",
    "split_sha256",
    "window",
    "protocol_version",
    "source_sha256",
)


def revision() -> str:
    """Only the owner creates the freeze tag. Subsequent results may live in another commit."""
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"refs/tags/{TAG}^{{commit}}"], text=True
    ).strip()
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", commit, "--", "src"], text=True
    ).splitlines()
    if not {p.as_posix() for p in Path("src").rglob("*.py")}.issubset(paths):
        raise ValueError("The freeze tag is missing source files")
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            "--quiet",
            commit,
            "--",
            "src",
            "uv.lock",
            "pyproject.toml",
            ".python-version",
            str(SPLIT_PATH),
            str(MANIFEST),
        ],
        check=True,
    )
    if subprocess.check_output(["git", "show", f"{commit}:{MANIFEST}"]) != MANIFEST.read_bytes():
        raise ValueError("The tag must contain the exact candidate manifest")
    return commit


def candidate_tags(candidate: dict) -> dict[str, str]:
    tags = provenance()
    if any(candidate[k] != tags[k] for k in IDENTITIES):
        raise ValueError("Candidate data, protocol or source identity changed")
    if (
        candidate["feature_spec_hash"] != FEATURE_SPEC_HASH
        or candidate["rul_cap"] != RUL_CAP
        or candidate["model"] != FAMILY
        or candidate["seed"] != FINAL_SEED
        or candidate["include_cycle"]
    ):
        raise ValueError("Incompatible model or feature specification")
    folds = development_folds(SPLIT_PATH.read_bytes())
    if candidate["training_engines"] != sorted(folds.index):
        raise ValueError("Candidate was not fitted on the development partition")
    validate_plan(candidate["policies"])
    return {
        **{k: tags[k] for k in IDENTITIES},
        "git_sha": revision(),
        "feature_spec_hash": FEATURE_SPEC_HASH,
        "rul_cap": str(RUL_CAP),
        "candidate": "frozen",
        "candidate_run_id": candidate["candidate_run_id"],
        "model_sha256": candidate["model_sha256"],
        "model": FAMILY,
    }


def check_pipeline(model: Pipeline, candidate: dict, fixture: pd.DataFrame) -> None:
    if tuple(model["scaler"].feature_names_in_) != FD001_SPEC.columns:
        raise ValueError("Scaler columns differ from the feature specification")
    if model["scaler"].n_samples_seen_ != candidate["training_windows"]:
        raise ValueError("Unexpected preprocessing sample count")
    params = model["forest"].get_params()
    if params["random_state"] != FINAL_SEED or any(
        params[key] != value for key, value in candidate["params"].items()
    ):
        raise ValueError("Unexpected forest parameters")
    features = build_features(fixture, FD001_SPEC).values
    value = model.predict(features).item()
    if not 0 <= value <= RUL_CAP or value != candidate["fixture_prediction"]:
        raise ValueError("Warm-up prediction differs from the fitted candidate")


def load_artifact(uri: str, candidate: dict, fixture: pd.DataFrame) -> Pipeline:
    """Check the frozen digest before deserializing the local model."""
    import mlflow

    path = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri))
    if model_digest(path) != candidate["model_sha256"]:
        raise ValueError("Model artifact changed")
    model = mlflow.sklearn.load_model(str(path))
    check_pipeline(model, candidate, fixture)
    return model


def resolve(candidate: dict, *, register: bool = False) -> tuple[Pipeline, str, dict]:
    """Verify training evidence, registry identity and the stored development fixture."""
    import mlflow

    tags = candidate_tags(candidate)
    client = mlflow.MlflowClient()
    run_id = candidate["candidate_run_id"]
    run = client.get_run(run_id)
    path = Path(run.info.artifact_uri)
    if (
        run.info.status != "FINISHED"
        or json.loads((path / "candidate.json").read_text()) != candidate
    ):
        raise ValueError("Candidate does not match a completed fit")
    fixture = pd.read_csv(path / "fixture.csv")
    versions = [v for v in client.search_model_versions(f"name='{NAME}'") if v.run_id == run_id]
    if register and not versions:
        load_artifact(candidate["model_uri"], candidate, fixture)
        client.set_tag(run_id, "training_base_git_sha", run.data.tags["git_sha"])
        for key, value in tags.items():
            client.set_tag(run_id, key, value)
        mlflow.register_model(candidate["model_uri"], NAME, tags=tags)
        return resolve(candidate)
    if len(versions) != 1:
        raise ValueError("Expected exactly one registered frozen candidate. Run freeze first.")
    version = versions[0]
    if version.source != candidate["model_uri"] or any(
        version.tags.get(k) != value or run.data.tags.get(k) != value for k, value in tags.items()
    ):
        raise ValueError("Frozen version or training tags changed")
    model = load_artifact(f"models:/{NAME}/{version.version}", candidate, fixture)
    return model, str(version.version), tags


def local_tracking() -> None:
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    import mlflow

    uri = f"sqlite:///{Path('mlflow.db').resolve()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)


if __name__ == "__main__":
    local_tracking()
    _, version, _ = resolve(json.loads(MANIFEST.read_text()), register=True)
    print(f"Verified frozen {NAME} version {version}")
