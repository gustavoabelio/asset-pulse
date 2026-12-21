"""Offline cost-rate diagnostics on complete histories with cached causal predictions."""

from itertools import product

import numpy as np
import pandas as pd

from assetpulse.evaluation.metrics import BOOTSTRAP_SEED, RESAMPLES

RATIOS = (1.2, 2, 5, 10, 20, 50)
LEADS = (0, 5, 10, 20)
# Column zero always runs to failure. The remaining columns follow the tie-break order.
INTERVALS = tuple(range(355, 59, -5))
ALERTS = tuple(product(range(3, 61, 3), (5, 3, 1)))
STRATEGIES = ("corrective", "preventive", "predictive", "oracle")


def cost_ratio(failure: float, planned: float = 1.0) -> float:
    if not np.isfinite([failure, planned]).all() or min(failure, planned) <= 0:
        raise ValueError("Both costs must be finite and positive")
    return failure / planned


def check_lives(lives: np.ndarray) -> None:
    if lives.ndim != 1 or not lives.size or not np.issubdtype(lives.dtype, np.integer):
        raise ValueError("Expected a non-empty vector of integer lifetimes")
    if (lives < 2).any():
        raise ValueError("Each engine must run for at least two cycles")


def preventive_grid(lives: np.ndarray, intervals: tuple[int, ...] = INTERVALS) -> np.ndarray:
    """Each row is a candidate policy, each column is an engine's last operated cycle."""
    check_lives(lives)
    if any(not isinstance(i, int) or i < 1 for i in intervals):
        raise ValueError("Intervals must be positive integers")
    return np.vstack([lives, np.minimum(np.array(intervals)[:, None], lives)])


def trigger_grid(
    predictions: np.ndarray, alerts: tuple[tuple[int, int], ...] = ALERTS
) -> np.ndarray:
    """First qualifying cycle for each rule. Warm-up and missing values break a streak."""
    if predictions.ndim != 2 or not predictions.size:
        raise ValueError("Expected engine histories with one column per cycle starting at one")
    if any(
        theta <= 0 or not np.isfinite(theta) or not isinstance(k, int) or k < 1
        for theta, k in alerts
    ):
        raise ValueError("Expected a positive threshold and positive integer persistence")
    width = predictions.shape[1]
    triggers = np.full((len(alerts), len(predictions)), width + 1, dtype=int)
    maxima = {}
    for i, (theta, k) in enumerate(alerts):
        if k > width:
            continue
        if k not in maxima:
            windows = np.lib.stride_tricks.sliding_window_view(predictions, k, axis=1)
            maxima[k] = windows.max(axis=-1)
        hits = maxima[k] < theta
        triggers[i] = np.where(hits.any(axis=1), hits.argmax(axis=1) + k, width + 1)
    return triggers


def predictive_grid(lives: np.ndarray, triggers: np.ndarray, lead: int) -> np.ndarray:
    check_lives(lives)
    if not isinstance(lead, int) or lead < 0:
        raise ValueError("Lead time must be a nonnegative integer")
    if triggers.ndim != 2 or triggers.shape[1] != len(lives) or np.any(triggers < 1):
        raise ValueError("Expected positive trigger cycles for every engine")
    return np.vstack([lives, np.minimum(triggers + lead, lives)])


def policy_index(times: np.ndarray, ratio: float) -> int:
    """Minimize cost per operated cycle on a training fleet, keeping grid order for ties."""
    cost_ratio(ratio)
    lives = times[0]
    check_lives(lives)
    if (times <= 0).any() or (times > lives).any():
        raise ValueError("Invalid operated cycles")
    failures = (times == lives).sum(axis=1)
    rates = (failures * ratio + (times.shape[1] - failures)) / times.sum(axis=1)
    return int(rates.argmin())


def tune_policy(times: np.ndarray, folds: np.ndarray, ratio: float) -> tuple[np.ndarray, dict]:
    """Fit each fold's policy exclusively on the other folds. Ties go to the first row."""
    lives = times[0]
    if len(folds) != len(lives) or len(np.unique(folds)) < 2:
        raise ValueError("Policy tuning requires at least two disjoint folds")
    chosen = {}
    applied = np.empty_like(lives)
    for fold in np.unique(folds):
        held = folds == fold
        best = policy_index(times[:, ~held], ratio)
        chosen[int(fold)] = best
        applied[held] = times[best, held]
    return applied, chosen


def engine_draws(n: int, *, resamples: int = RESAMPLES) -> np.ndarray:
    """Row zero represents the original fleet. Remaining rows are bootstrap multiplicities."""
    if n < 1 or resamples < 1:
        raise ValueError("A bootstrap requires at least one engine and one draw")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return np.vstack([np.ones(n, dtype=int), rng.multinomial(n, np.full(n, 1 / n), size=resamples)])


def fleet_metrics(
    lives: np.ndarray,
    preventive: np.ndarray,
    predictive: np.ndarray,
    ratio: float,
    weights: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute ratios of fleet totals and the better uniform oracle for every draw."""
    check_lives(lives)
    cost_ratio(ratio)
    times = np.column_stack([lives, preventive, predictive, lives - 1])
    if (times <= 0).any() or (times > lives[:, None]).any():
        raise ValueError("Invalid operated cycles")
    if weights.shape[1] != len(lives) or (weights < 0).any() or (weights.sum(axis=1) == 0).any():
        raise ValueError("Each draw must have positive fleet exposure")
    failures = weights @ (times == lives[:, None])
    cycles = weights @ times
    planned = weights.sum(axis=1, keepdims=True) - failures
    rates = (failures * ratio + planned) / cycles
    # Compare running every engine to failure with replacing every engine at L - 1.
    use_failure = rates[:, 0] <= rates[:, 3]
    for table in (rates, failures, planned, cycles):
        table[use_failure, 3] = table[use_failure, 0]
    alt = np.minimum(rates[:, 0], rates[:, 1])
    gain = alt - rates[:, 2]
    available = alt - rates[:, 3]
    share = np.divide(
        gain, available, out=np.full_like(gain, np.nan), where=np.abs(available) >= 1e-9 * alt
    )
    return {
        "rate": rates,
        "failures": failures,
        "planned": planned,
        "avoided": failures[:, :1] - failures,
        "cycles": cycles,
        "wasted": cycles[:, :1] - cycles,
        "saving": gain / alt,
        "captured_share": share,
        "vs_preventive": rates[:, 2] - rates[:, 1],
    }


def interval(draws: np.ndarray) -> dict:
    """Suppress the interval when over 5% of resampled shares are undefined."""
    valid = np.isfinite(draws[1:])
    undefined = int((~valid).sum())
    low = high = np.nan
    if undefined <= len(valid) * 0.05 and np.isfinite(draws[0]):
        low, high = np.quantile(draws[1:][valid], [0.025, 0.975])
    return {"estimate": draws[0], "low": low, "high": high, "undefined": undefined}


def evaluate_policies(
    rows: pd.DataFrame, columns: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tune each seed separately. Bootstrap the mean of the resulting fleet metrics."""
    groups = rows.groupby("engine_id", sort=True)
    lives = groups["cycle"].max().to_numpy()
    check_lives(lives)
    if (groups["fold"].nunique() != 1).any() or not (groups.size() == lives).all():
        raise ValueError("Each engine needs one complete history in one fold")
    folds = groups["fold"].first().to_numpy()
    preventive = preventive_grid(lives)
    draws = engine_draws(len(lives))
    triggers = {}
    for column in columns:
        matrix = rows.pivot(index="engine_id", columns="cycle", values=column)
        triggers[column] = trigger_grid(matrix.reindex(columns=range(1, max(lives) + 1)).to_numpy())
    outputs, policies, comparisons = [], [], []
    for lead, ratio in product(LEADS, RATIOS):
        setting = {"ratio": ratio, "lead": lead}
        scheduled, indices = tune_policy(preventive, folds, ratio)
        results = []
        for column in columns:
            choices = predictive_grid(lives, triggers[column], lead)
            predicted, rules = tune_policy(choices, folds, ratio)
            for fold, i in rules.items():
                theta, k = ALERTS[i - 1] if i else (None, None)
                j = indices[fold]
                policies.append(
                    {
                        **setting,
                        "prediction": column,
                        "fold": fold,
                        "interval": INTERVALS[j - 1] if j else None,
                        "threshold": theta,
                        "persistence": k,
                    }
                )
            results.append(fleet_metrics(lives, scheduled, predicted, ratio, draws))
        # Undefined seed shares stay undefined in that draw.
        mean = {key: np.mean([r[key] for r in results], axis=0) for key in results[0]}
        for i, strategy in enumerate(STRATEGIES):
            outputs.append(
                {
                    **setting,
                    "strategy": strategy,
                    **interval(mean["rate"][:, i]),
                    **{
                        key: mean[key][0, i]
                        for key in ("failures", "planned", "avoided", "cycles", "wasted")
                    },
                }
            )
        for key in ("saving", "captured_share", "vs_preventive"):
            comparisons.append({**setting, "metric": key, **interval(mean[key])})
    return pd.DataFrame(outputs), pd.DataFrame(policies), pd.DataFrame(comparisons)
