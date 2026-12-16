"""C-MAPSS trajectory schema and retrospective target definitions."""

from io import BytesIO
from typing import Literal

import numpy as np
import pandas as pd

READING_COLUMNS = (
    "engine_id",
    "cycle",
    *(f"setting_{i}" for i in range(1, 4)),
    *(f"sensor_{i}" for i in range(1, 22)),
)
MEASUREMENTS = [c for c in READING_COLUMNS if c.startswith(("setting_", "sensor_"))]
SENSORS = [c for c in MEASUREMENTS if c.startswith("sensor_")]


def measurement_variation(values: pd.DataFrame) -> pd.DataFrame:
    """Apply the protocol's exclusion rules to training measurements only."""
    stats = pd.DataFrame(
        {
            "distinct": values.nunique(),
            "std": values.std(ddof=0),
            "cutoff": 1e-3 * values.mean().abs(),
        }
    )
    stats["drop"] = (stats["distinct"] <= 2) | (stats["std"] < stats["cutoff"])
    return stats


def parse_readings(raw: bytes, *, source: Literal["train", "test"]) -> pd.DataFrame:
    """Read full trajectories from a single file. IDs restart in the official test file."""
    if source not in ("train", "test"):
        raise ValueError("Expected train or test as the source partition")
    if not raw.strip() or any(not line.strip() for line in raw.splitlines()):
        raise ValueError("Empty file or blank reading")
    try:
        values = np.loadtxt(BytesIO(raw), comments=None, ndmin=2)
    except ValueError as exc:
        raise ValueError("Malformed numeric reading or inconsistent row width") from exc
    if values.shape[1] != len(READING_COLUMNS):
        raise ValueError(f"Expected {len(READING_COLUMNS)} columns per reading")
    if not np.isfinite(values).all():
        raise ValueError("Missing or non-finite reading")

    keys = values[:, :2]
    if (keys < 1).any() or (keys >= 2**63).any() or (keys != np.floor(keys)).any():
        raise ValueError("Engine IDs and cycles must be positive integers")
    frame = pd.DataFrame(values, columns=READING_COLUMNS)
    frame = frame.astype({"engine_id": "int64", "cycle": "int64"})
    if frame.duplicated(["engine_id", "cycle"]).any():
        raise ValueError("Duplicate engine and cycle")
    frame = frame.sort_values(["engine_id", "cycle"], ignore_index=True)
    engines = frame.groupby("engine_id", sort=False)
    if (engines.size() < 2).any():
        raise ValueError("Every engine needs at least two observed cycles")
    if not frame["cycle"].eq(engines.cumcount() + 1).all():
        raise ValueError("Engine cycles must start at one and have no gaps")
    frame["source"] = source
    return frame


def complete_rul(readings: pd.DataFrame) -> pd.Series:
    """Compute L - t on complete training trajectories, including zero at failure."""
    if not readings["source"].eq("train").all():
        raise ValueError("Complete RUL requires training trajectories")
    lifetime = readings.groupby("engine_id")["cycle"].transform("max")
    return (lifetime - readings["cycle"]).rename("true_rul")


def truncated_rul(readings: pd.DataFrame, last_rul: pd.Series) -> pd.Series:
    """Derive r + (t_last - t). Only the last label r per test engine is official."""
    if not readings["source"].eq("test").all():
        raise ValueError("Truncated RUL requires test trajectories")
    if not last_rul.index.is_unique or set(last_rul.index) != set(readings["engine_id"]):
        raise ValueError("Expected exactly one last-cycle label per test engine ID")
    if not pd.api.types.is_integer_dtype(last_rul) or last_rul.isna().any() or (last_rul < 0).any():
        raise ValueError("RUL labels must be non-negative integers")
    last_cycle = readings.groupby("engine_id")["cycle"].transform("max")
    remaining = readings["engine_id"].map(last_rul)
    return (remaining + (last_cycle - readings["cycle"])).rename("true_rul")
