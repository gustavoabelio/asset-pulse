"""Run the provisional FD001 comparison with local MLflow tracking."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from assetpulse.core.features import WINDOW
from assetpulse.data import splits
from assetpulse.data.fd001 import load_development
from assetpulse.evaluation.baselines import CAP, MODELS, SAMPLE_SEED, TRUNCATIONS, cross_validate
from assetpulse.evaluation.metrics import BOOTSTRAP_SEED, RESAMPLES
from assetpulse.evaluation.report import baseline_table, write_report
from assetpulse.evaluation.tracking import provenance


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
