"""Produce both views and cross-fitted economic diagnostics without training any models."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from assetpulse.evaluation.comparison import FOLDS, read_predictions
from assetpulse.evaluation.economics import ALERTS, INTERVALS, LEADS, RATIOS, evaluate_policies
from assetpulse.evaluation.metrics import cluster_intervals
from assetpulse.evaluation.report import summarize
from assetpulse.evaluation.selection import CAPS, FAMILIES, fold_errors, select_family, variants
from assetpulse.evaluation.tracking import provenance


def crossing_brackets(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Keep every change in sign on the tested ratio grid, including reversals."""
    differences = comparisons.loc[comparisons["metric"] == "vs_preventive"]
    records = []
    for (model, lead), group in differences.groupby(["model", "lead"]):
        ordered = group.sort_values("ratio")
        wins = ordered["estimate"].to_numpy() < 0
        ratios = ordered["ratio"].to_numpy()
        brackets = [
            [float(ratios[i - 1]), float(ratios[i])]
            for i in range(1, len(wins))
            if wins[i - 1] != wins[i]
        ]
        records.append(
            {
                "model": model,
                "lead": lead,
                "wins_at_lowest_ratio": bool(wins[0]),
                "crossings": json.dumps(brackets),
            }
        )
    return pd.DataFrame(records)


def describe_settings(folder: Path) -> dict[str, pd.DataFrame]:
    """Resample the saved default XGBoost comparisons using their actual scoring bands."""
    caps = pd.read_csv(folder / "caps.csv")
    near = caps.loc[caps.true_rul <= 100].copy()
    # Within this band the true target equals all four capped targets.
    near["capped_rul"] = near["true_rul"]
    scores, pairs = cluster_intervals(near, tuple(map(str, CAPS)))
    ablation = pd.read_csv(folder / "ablation.csv")
    cycle, differences = cluster_intervals(ablation, ("without_cycle", "with_cycle"))
    return {
        "cap_rmse": scores.loc[scores["metric"] == "rmse_true"],
        "cap_pairs": pairs.loc[pairs["metric"] == "rmse_true"],
        "cycle_scores": cycle,
        "cycle_pairs": differences,
    }


def analyze(folder: Path) -> dict[str, pd.DataFrame]:
    """Use all cached seeds for diagnostics. Check the decision before evaluating policies."""
    rows = read_predictions(folder)
    errors = fold_errors(rows)
    if select_family(errors) != json.loads((folder / "selection.json").read_text()):
        raise ValueError("Saved selection differs from the development predictions")
    groups = {name: variants(name) for name in FAMILIES}
    report = summarize(rows, groups)
    report.update(describe_settings(folder))
    timings = pd.concat([pd.read_csv(folder / f"fold_{fold}/latency.csv") for fold in FOLDS])
    times, rates, policies, comparisons = [], [], [], []
    for model, columns in groups.items():
        us = timings.loc[timings["model"].isin(columns), "us"]
        times.append({"model": model, "median_us": us.median(), "p95_us": us.quantile(0.95)})
        fleet, choices, savings = evaluate_policies(rows, columns)
        rates.append(fleet.assign(model=model))
        policies.append(choices.assign(model=model))
        comparisons.append(savings.assign(model=model))
    report["latency"] = pd.DataFrame(times)
    report["rates"] = pd.concat(rates, ignore_index=True)
    report["policies"] = pd.concat(policies, ignore_index=True)
    report["economics"] = pd.concat(comparisons, ignore_index=True)
    report["crossings"] = crossing_brackets(report["economics"])
    primary = report["headlines"].query("view == 'test_like' and metric == 'rmse_capped'")
    np.testing.assert_allclose(
        primary.set_index("model").loc[list(FAMILIES), "estimate"], errors.mean()
    )
    return report


def main(folder: Path) -> None:
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    import mlflow

    results = analyze(folder)
    settings = json.loads((folder / "settings.json").read_text())
    tags = {
        **provenance(),
        "settings": "stage_a_diagnostics",
        "training_run_id": settings["run_id"],
        "training_source_sha256": settings["source_sha256"],
        "rul_cap": settings["rul_cap"],
        "feature_spec_hash": settings["feature_spec_hash"],
    }
    mlflow.set_tracking_uri(f"sqlite:///{Path('mlflow.db').resolve()}")
    mlflow.set_experiment("FD001 development")
    with mlflow.start_run(run_name="M5 diagnostics", tags=tags) as run:
        output = folder / "reports" / run.info.run_id
        output.mkdir(parents=True)
        mlflow.log_dict(
            {
                "ratios": RATIOS,
                "leads": LEADS,
                "intervals": INTERVALS,
                "alerts": ALERTS,
                "include_never": True,
            },
            "policy_grids.json",
        )
        for name, table in results.items():
            table.to_csv(output / f"{name}.csv", index=False)
        mlflow.log_artifacts(str(output))
        headline = results["headlines"]
        print(
            headline.query("view == 'test_like' and metric == 'rmse_capped'").to_string(index=False)
        )
        print(f"Development diagnostics {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Stage A output directory")
    main(parser.parse_args().folder)
