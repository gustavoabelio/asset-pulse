"""Protocol v1 assignments for the 100 complete FD001 engines."""

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

SPLIT_SEED = 42
SPLIT_PATH = Path("splits/fd001_protocol-v1.json")
SPLIT_SHA256 = "b989b40d2cdada2e1a0717c8f1a616db698cac51ba882a260988c3f0272284b5"
ENGINE_IDS = frozenset(range(1, 101))
RESERVED_COUNT = 20
N_FOLDS = 5


def engine_table(training: pd.DataFrame) -> pd.DataFrame:
    """Compute lifetime quartiles on all training engines for stratification only."""
    if not training["source"].eq("train").all():
        raise ValueError("Only complete training trajectories may define the split")
    if set(training["engine_id"]) != ENGINE_IDS:
        raise ValueError("Expected FD001 training engine IDs 1 through 100")
    table = training.groupby("engine_id", sort=True)["cycle"].max().reset_index(name="lifetime")
    table["bin"] = pd.qcut(table["lifetime"], q=4, labels=False)
    return table


def split_manifest(training: pd.DataFrame) -> bytes:
    """Serialize one zero-based fold or 'reserved' per training engine in ID order."""
    engines = engine_table(training)
    development, reserved = train_test_split(
        engines, test_size=RESERVED_COUNT, stratify=engines["bin"], random_state=SPLIT_SEED
    )
    development = development.sort_values("engine_id")
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    assignments: dict[int, int | str] = dict.fromkeys(reserved["engine_id"], "reserved")
    for fold, (_, validation) in enumerate(splitter.split(development, development["bin"])):
        assignments.update(dict.fromkeys(development.iloc[validation]["engine_id"], fold))

    # Never persist lifetimes or stratification bins as model inputs.
    return (json.dumps(assignments, sort_keys=True, indent=2) + "\n").encode("ascii")


def development_folds(manifest: bytes) -> pd.Series:
    """Use the recorded assignment for every run, even if engine counts still match."""
    if sha256(manifest).hexdigest() != SPLIT_SHA256:
        raise ValueError("Unexpected FD001 split SHA-256 for protocol-v1")
    folds = {int(k): v for k, v in json.loads(manifest).items() if v != "reserved"}
    return pd.Series(folds, name="fold").rename_axis("engine_id")
