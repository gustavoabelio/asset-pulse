"""Run the provisional FD001 comparison with local MLflow tracking."""

import os
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from assetpulse.core.features import WINDOW
from assetpulse.data import source, splits
from assetpulse.data.fd001 import load_development
from assetpulse.evaluation.baselines import CAP, MODELS, SAMPLE_SEED, TRUNCATIONS, cross_validate
from assetpulse.evaluation.metrics import BOOTSTRAP_SEED, RESAMPLES
from assetpulse.evaluation.report import baseline_table, write_report


def provenance() -> dict[str, str]:
    """Distinguish the Git base commit from the actual source tree, including new files."""
    digest = sha256()
    for path in [Path("pyproject.toml"), Path("uv.lock"), *sorted(Path("src").rglob("*.py"))]:
        digest.update(path.as_posix().encode() + b"\0" + sha256(path.read_bytes()).digest())
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    return {
        "git_sha": head,
        "git_dirty": str(bool(changes)).lower(),
        "source_sha256": digest.hexdigest(),
        "dataset_sha256": source.ARCHIVE_SHA256,
        "training_sha256": source.FILE_SHA256[source.TRAIN],
        "split_version": splits.SPLIT_PATH.stem,
        "split_sha256": splits.SPLIT_SHA256,
        "protocol_version": "protocol-v1",
        "rul_cap": str(CAP),
        "window": str(WINDOW),
        "evaluation": "development",
        "settings": "provisional",
    }


def main() -> None:
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    import mlflow

    tags = provenance()
    params = {
        "split_seed": splits.SPLIT_SEED,
        "folds": splits.N_FOLDS,
        "sample_seed": SAMPLE_SEED,
        "truncations_per_engine": TRUNCATIONS,
        "sample_with_replacement": False,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": RESAMPLES,
        "rul_cap": CAP,
        "window": WINDOW,
        "include_cycle_in_sensor_model": False,
        "prediction_clipping": False,
        "mlflow_version": mlflow.__version__,
    }
    dev = load_development()
    mlflow.set_tracking_uri(f"sqlite:///{Path('mlflow.db').resolve()}")
    mlflow.set_experiment("FD001 development")
    with mlflow.start_run(run_name="M4 baselines", tags=tags) as run:
        mlflow.log_params(params)
        predictions, hashes = cross_validate(dev)
        unique = set(hashes.values())
        tags["feature_spec_hash"] = next(iter(unique)) if len(unique) == 1 else "per-fold"
        mlflow.set_tag("feature_spec_hash", tags["feature_spec_hash"])
        mlflow.log_dict({str(k): v for k, v in hashes.items()}, "feature_hashes.json")
        with TemporaryDirectory() as folder:
            report = write_report(predictions, Path(folder))
            mlflow.log_artifacts(folder)
        table = baseline_table(report["headlines"])
        mlflow.log_text(table, "test_like.md")
        model_params = {
            "constant": {"estimator": "DummyRegressor", "strategy": "mean"},
            "cycle_only": {"estimator": "LinearRegression", "inputs": "cycle"},
            "linear_regression": {"estimator": "LinearRegression", "inputs": "sensors"},
        }
        for name in MODELS:
            with mlflow.start_run(run_name=name, nested=True, tags={**tags, "model": name}):
                mlflow.log_params({**params, **model_params[name]})
                metrics = report["latency"].set_index("model").loc[name].to_dict()
                for row in report["headlines"].query("model == @name").itertuples():
                    key = f"{row.view}.{row.metric}"
                    metrics.update(
                        {key: row.estimate, f"{key}.low": row.low, f"{key}.high": row.high}
                    )
                mlflow.log_metrics(metrics)
        print("FD001 development · test-like mean fold errors in cycles [95% engine intervals]")
        print(table)
        print(f"MLflow run {run.info.run_id}")
        print(f"Artifacts at {run.info.artifact_uri}")


if __name__ == "__main__":
    main()
