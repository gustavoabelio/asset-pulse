"""FD001 protocol v1 checks for the exploratory analysis."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from assetpulse.core.cmapss import READING_COLUMNS
from assetpulse.data import source, splits
from assetpulse.data.fd001 import RAW_DIR

MEASUREMENTS = [c for c in READING_COLUMNS if c.startswith(("setting_", "sensor_"))]
SENSORS = [c for c in MEASUREMENTS if c.startswith("sensor_")]
INITIAL_MARGIN = 0.10


def _cycle_keys(root: Path, member: Path) -> pd.DataFrame:
    """Read only engine IDs and cycles from the checksum-verified M1 files."""
    raw = source.read_verified(root / RAW_DIR, member)
    keys = np.loadtxt(BytesIO(raw), usecols=(0, 1), dtype=np.int64, ndmin=2)
    return pd.DataFrame(keys, columns=["engine_id", "cycle"])


def window_constraint(root: Path = Path(".")) -> tuple[int, int]:
    """Return the shortest official observation count and the permitted window."""
    keys = _cycle_keys(root, source.TEST)
    shortest = int(keys.groupby("engine_id").size().min())
    return shortest, min(30, shortest)


def quartile_counts(root: Path = Path(".")) -> pd.DataFrame:
    """Use all 100 training lifetimes for the original edges, then count development only."""
    folds = splits.development_folds((root / splits.SPLIT_PATH).read_bytes())
    keys = _cycle_keys(root, source.TRAIN)
    engines = splits.engine_table(keys.assign(source="train"))
    development = engines.join(folds, on="engine_id", how="inner", validate="one_to_one")
    counts = pd.crosstab(development["fold"], development["bin"])
    return counts.reindex(index=range(splits.N_FOLDS), columns=range(4), fill_value=0)


def required_bins(counts: pd.DataFrame) -> int:
    """A sparse quartile requires a reviewed re-split before the protocol freeze."""
    return 3 if (counts < 3).any().any() else 4


def column_variation(training: pd.DataFrame) -> pd.DataFrame:
    """Apply the two exclusion rules to one fold's training measurements."""
    values = training[MEASUREMENTS]
    stats = pd.DataFrame(
        {
            "distinct": values.nunique(),
            "std": values.std(ddof=0),
            "cutoff": 1e-3 * values.mean().abs(),
        }
    )
    stats["drop"] = (stats["distinct"] <= 2) | (stats["std"] < stats["cutoff"])
    return stats


def fold_diagnostics(
    development: pd.DataFrame, root: Path = Path(".")
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Screen columns on training engines and test sensor ranges on unseen engines."""
    folds = splits.development_folds((root / splits.SPLIT_PATH).read_bytes())
    ids = development["engine_id"]
    if (
        not development["source"].eq("train").all()
        or set(ids) != set(folds.index)
        or not development["fold"].equals(ids.map(folds))
    ):
        raise ValueError("Expected only development engines with their recorded folds")

    variation = {}
    quality = []
    for fold in range(splits.N_FOLDS):
        held_out = development["fold"].eq(fold)
        training = development.loc[~held_out, MEASUREMENTS]
        validation = development.loc[held_out, SENSORS]
        variation[fold] = column_variation(training)

        low = training[SENSORS].min()
        high = training[SENSORS].max()
        padding = INITIAL_MARGIN * (high - low)
        outside = (validation < low - padding) | (validation > high + padding)
        quality.append(
            {
                "fold": fold,
                "fit_engines": ids[~held_out].nunique(),
                "check_engines": ids[held_out].nunique(),
                "readings": len(validation),
                "flagged": int(outside.any(axis=1).sum()),
            }
        )
    return (
        pd.concat(variation, names=["fold", "column"]),
        pd.DataFrame(quality).set_index("fold"),
    )


def sensor_margin(quality: pd.DataFrame) -> float:
    """Pool out-of-fold readings. Count a cycle once even if several sensors breach limits."""
    rate = quality["flagged"].sum() / quality["readings"].sum()
    return 0.20 if rate > 0.001 else INITIAL_MARGIN
