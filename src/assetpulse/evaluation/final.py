"""Offline FD001 evaluation. Requires the tagged, registered candidate and a fresh ledger."""

import argparse
import json
import os
from datetime import UTC, datetime
from fcntl import LOCK_EX, flock
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from assetpulse.evaluation import benchmark
from assetpulse.evaluation.candidate import MANIFEST
from assetpulse.evaluation.final_policies import apply_policies
from assetpulse.evaluation.freeze import NAME, local_tracking, resolve
from assetpulse.evaluation.ledger import (
    EXHAUSTED_LABEL,
    FINAL_DATASETS,
    LEDGER,
    check_final_access,
)
from assetpulse.evaluation.metrics import BOOTSTRAP_SEED, RESAMPLES

PUBLIC = Path("evaluations/results")
PRIVATE = Path("artifacts/m6/final")


def record_access(identity: dict) -> None:
    """Claim the look before reading outcomes. A crash must never grant a second look."""
    entries = json.loads(LEDGER.read_text())
    for dataset in sorted(FINAL_DATASETS):
        entries.append({"dataset": dataset, **identity})
    with NamedTemporaryFile(mode="w", dir=LEDGER.parent, delete=False) as temp:
        json.dump(entries, temp, indent=2)
        temp.write("\n")
        temp.flush()
        os.fsync(temp.fileno())
    os.replace(temp.name, LEDGER)


def json_safe(value):
    """Represent undefined captured shares and suppressed intervals as JSON null."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and np.isnan(value) else value


def save_new(path: Path, result: dict) -> str:
    """Never replace published evidence. Record its digest for verification."""
    data = (json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    path.chmod(0o444)
    return sha256(data).hexdigest()


def evaluate(model, candidate: dict, identity: dict, folder: Path) -> dict:
    """Reuse cached predictions for all views and cost scenarios. Never publish labels."""
    reserved = benchmark.predict(benchmark.reserved_histories(), model, official=False)
    official = benchmark.predict(benchmark.official_windows(), model, official=True)
    columns = ["engine_id", "cycle", "state", "prediction"]
    save_new(
        folder / "predictions.json",
        {
            **identity,
            "reserved": reserved[columns].to_dict("records"),
            "official": official[columns].to_dict("records"),
        },
    )
    return {
        **identity,
        "model": NAME,
        "feature_spec_hash": candidate["feature_spec_hash"],
        "rul_cap": candidate["rul_cap"],
        "window": candidate["window"],
        "bootstrap_seed": BOOTSTRAP_SEED,
        "engine_resamples": RESAMPLES,
        "reserved_all_cycles": benchmark.diagnostics(reserved),
        "reserved_test_like": benchmark.diagnostics(reserved.loc[reserved["test_like"]]),
        "official_last_window": benchmark.diagnostics(official),
        "reserved_economics": apply_policies(reserved, candidate["policies"]),
    }


def run(*, allow_exhausted: bool = False) -> Path:
    """Serialize access across local jobs. Refuse reuse unless explicitly labelled."""
    local_tracking()
    import mlflow

    PRIVATE.mkdir(parents=True, exist_ok=True)
    with (PRIVATE / "access.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        labels = {
            check_final_access(dataset, allow_exhausted=allow_exhausted)
            for dataset in FINAL_DATASETS
        }
        label = EXHAUSTED_LABEL if EXHAUSTED_LABEL in labels else labels.pop()
        candidate = json.loads(MANIFEST.read_text())
        model, version, tags = resolve(candidate)
        client = mlflow.MlflowClient()
        mlflow.set_experiment("FD001 final")
        tags.update(evaluation="final", evidence=label, model_version=version)
        with mlflow.start_run(run_name=f"FD001 · {label}", tags=tags) as active:
            run_id = active.info.run_id
            identity = {
                "date": datetime.now(UTC).isoformat(),
                "evaluation": "final",
                "evidence": label,
                "protocol_version": candidate["protocol_version"],
                "candidate_run_id": candidate["candidate_run_id"],
                "evaluation_run_id": run_id,
                "git_sha": tags["git_sha"],
                "model_version": version,
                "model_sha256": candidate["model_sha256"],
            }
            folder = PRIVATE / run_id
            folder.mkdir()
            PUBLIC.mkdir(parents=True, exist_ok=True)
            path = PUBLIC / f"{run_id}.json"
            record_access(identity)
            result = evaluate(model, candidate, identity, folder)
            digest = save_new(path, result)
            mlflow.log_artifact(str(path))
            mlflow.set_tag("result_sha256", digest)
            mlflow.log_metrics(
                {
                    f"{view}.{metric}": summary["estimate"]
                    for view in (
                        "reserved_all_cycles",
                        "reserved_test_like",
                        "official_last_window",
                    )
                    for metric, summary in result[view]["headline"].items()
                }
            )
            if label != EXHAUSTED_LABEL:
                client.set_model_version_tag(NAME, version, "promotion_run_id", run_id)
                client.set_registered_model_alias(NAME, "champion", version)
            print(f"{label} · {path}")
            return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-exhausted",
        action="store_true",
        help="Reuse remains exhausted and cannot promote a candidate",
    )
    run(allow_exhausted=parser.parse_args().allow_exhausted)


if __name__ == "__main__":
    main()
