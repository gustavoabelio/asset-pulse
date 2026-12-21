"""Fit maintenance rules on out-of-fold predictions and apply them to a separate fleet."""

from itertools import product

import numpy as np
import pandas as pd

from assetpulse.core.features import WINDOW
from assetpulse.evaluation.economics import (
    ALERTS,
    INTERVALS,
    LEADS,
    RATIOS,
    STRATEGIES,
    engine_draws,
    fleet_metrics,
    interval,
    policy_index,
    predictive_grid,
    preventive_grid,
    trigger_grid,
)

SETTINGS = tuple(product(LEADS, RATIOS))


def fleet(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """One complete life per engine. Keep every warm-up cycle in its original position."""
    ordered = rows.sort_values(["engine_id", "cycle"])
    groups = ordered.groupby("engine_id", sort=True)
    if ordered.empty or not (ordered["cycle"] == groups.cumcount() + 1).all():
        raise ValueError("Expected a complete trajectory per engine")
    ready = ordered["cycle"] >= WINDOW
    if (
        not ordered.loc[~ready, "prediction"].isna().all()
        or not np.isfinite(ordered.loc[ready, "prediction"]).all()
    ):
        raise ValueError("Unexpected warm-up or missing prediction")
    lives = groups["cycle"].max().to_numpy()
    matrix = ordered.pivot(index="engine_id", columns="cycle", values="prediction")
    return lives, trigger_grid(matrix.to_numpy())


def fit_policies(development: pd.DataFrame) -> list[dict]:
    """Use the M5 grids and tie-breaks. Null settings mean never intervene."""
    lives, triggers = fleet(development)
    scheduled = preventive_grid(lives)
    plan = []
    for lead, ratio in SETTINGS:
        i = policy_index(scheduled, ratio)
        j = policy_index(predictive_grid(lives, triggers, lead), ratio)
        theta, k = ALERTS[j - 1] if j else (None, None)
        plan.append(
            {
                "lead": lead,
                "ratio": ratio,
                "interval": INTERVALS[i - 1] if i else None,
                "threshold": theta,
                "persistence": k,
            }
        )
    return plan


def validate_plan(plan: list[dict]) -> None:
    if tuple((p["lead"], p["ratio"]) for p in plan) != SETTINGS:
        raise ValueError("Expected the 24 protocol settings in order")
    for p in plan:
        if p["interval"] not in (None, *INTERVALS) or (p["threshold"], p["persistence"]) not in (
            (None, None),
            *ALERTS,
        ):
            raise ValueError("Unrecognized policy setting")


def apply_policies(reserved: pd.DataFrame, plan: list[dict]) -> dict:
    """Apply fixed decisions once and resample the resulting engine costs in pairs."""
    validate_plan(plan)
    lives, triggers = fleet(reserved)
    drawings = engine_draws(len(lives))
    preventive = preventive_grid(lives)
    predictive = {lead: predictive_grid(lives, triggers, lead) for lead in LEADS}
    settings = []
    crossings = []
    for rule in plan:
        lead, ratio = rule["lead"], rule["ratio"]
        i = (None, *INTERVALS).index(rule["interval"])
        j = ((None, None), *ALERTS).index((rule["threshold"], rule["persistence"]))
        results = fleet_metrics(lives, preventive[i], predictive[lead][j], ratio, drawings)
        strategies = {}
        for position, strategy in enumerate(STRATEGIES):
            strategies[strategy] = {
                "rate": interval(results["rate"][:, position]),
                **{
                    key: int(results[key][0, position])
                    for key in ("cycles", "failures", "planned", "avoided", "wasted")
                },
            }
        settings.append(
            {
                **rule,
                "strategies": strategies,
                **{
                    key: interval(results[key])
                    for key in ("saving", "captured_share", "vs_preventive")
                },
            }
        )
    for lead in LEADS:
        wins = [p["vs_preventive"]["estimate"] < 0 for p in settings if p["lead"] == lead]
        crossings.append(
            {
                "lead": lead,
                "lower_at_first_ratio": bool(wins[0]),
                "brackets": [
                    [RATIOS[i - 1], RATIOS[i]]
                    for i in range(1, len(wins))
                    if wins[i] != wins[i - 1]
                ],
            }
        )
    return {"settings": settings, "break_even": crossings}
