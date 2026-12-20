"""Summarize saved out-of-fold predictions without refitting any model."""

from pathlib import Path

import numpy as np
import pandas as pd

from assetpulse.evaluation.baselines import MODELS, TRUNCATIONS
from assetpulse.evaluation.metrics import cluster_intervals, score


def summarize(
    predictions: pd.DataFrame, prediction_columns: dict[str, tuple[str, ...]] | None = None
) -> dict[str, pd.DataFrame]:
    """Report fold and pooled diagnostics separately from mean-fold headline metrics."""
    counts = predictions.groupby("engine_id")["test_like"].sum()
    if not counts.eq(TRUNCATIONS).all():
        raise ValueError(f"Expected {TRUNCATIONS} sampled cycles per engine")
    sampled = predictions.loc[predictions["test_like"]]
    if not sampled["state"].eq("OK").all() or not sampled["true_rul"].gt(0).all():
        raise ValueError("Sampled cycles require a prediction before failure")
    groups = prediction_columns or {model: (model,) for model in MODELS}
    scores, estimates, comparisons = [], [], []
    for view, rows in (("all_cycles", predictions), ("test_like", sampled)):
        eligible = rows.loc[rows["state"].eq("OK")]
        headline, paired = cluster_intervals(eligible, tuple(groups), prediction_columns=groups)
        estimates.append(headline.assign(view=view))
        comparisons.append(paired.assign(view=view))
        for fold, group in [*rows.groupby("fold"), ("pooled", rows)]:
            valid = group.loc[group["state"].eq("OK")]
            for model, columns in groups.items():
                diagnostics = [score(valid, column) for column in columns]
                scores.append(
                    {
                        "view": view,
                        "fold": fold,
                        "model": model,
                        "observations": len(group),
                        "predictions": len(valid),
                        "coverage": len(valid) / len(group),
                        **{key: np.mean([s[key] for s in diagnostics]) for key in diagnostics[0]},
                    }
                )
    return {
        "diagnostics": pd.DataFrame(scores),
        "headlines": pd.concat(estimates, ignore_index=True),
        "paired": pd.concat(comparisons, ignore_index=True),
    }


def write_report(predictions: pd.DataFrame, folder: Path) -> dict[str, pd.DataFrame]:
    """Keep hardware-dependent timings separate from the reproducible score inputs."""
    timing = []
    for model in MODELS:
        latency_us = predictions.loc[predictions["state"].eq("OK"), f"{model}_ns"] / 1000
        median, p95 = np.quantile(latency_us, [0.5, 0.95])
        timing.append({"model": model, "median_us": median, "p95_us": p95})

    path = folder / "predictions.csv"
    predictions.drop(columns=[f"{name}_ns" for name in MODELS]).to_csv(path, index=False)
    report = summarize(pd.read_csv(path))
    report["latency"] = pd.DataFrame(timing)
    for name, frame in report.items():
        frame.to_csv(folder / f"{name}.csv", index=False)
    return report


def baseline_table(headlines: pd.DataFrame) -> str:
    """Format the provisional test-like results for the console and study notes."""
    test_like = headlines.loc[headlines["view"] == "test_like"]
    lines = [
        "| Model | MAE true | RMSE true | MAE capped | RMSE capped |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in MODELS:
        measures = test_like.loc[test_like["model"] == name]
        values = [
            f"{row.estimate:.2f} [{row.low:.2f}, {row.high:.2f}]" for row in measures.itertuples()
        ]
        lines.append("| " + " | ".join([name.replace("_", " ").title(), *values]) + " |")
    return "\n".join(lines)
