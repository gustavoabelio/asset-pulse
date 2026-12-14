"""Run `uv run --locked python -m assetpulse.data.fd001` from the repository root."""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd

from assetpulse.core.cmapss import complete_rul, parse_readings
from assetpulse.data import source, splits

RAW_DIR = Path("data/raw/FD001")


def _check_official_files(directory: Path) -> None:
    """Check file structure without calculating targets or returning held-out data."""
    test = parse_readings(source.read_verified(directory, source.TEST), source="test")
    if set(test["engine_id"]) != splits.ENGINE_IDS:
        raise ValueError("Expected FD001 test engine IDs 1 through 100")
    labels = source.read_verified(directory, source.LABELS).splitlines()
    if len(labels) != len(splits.ENGINE_IDS) or not all(row.strip().isdigit() for row in labels):
        raise ValueError("Expected one unsigned integer label per official test engine")


def load_development(root: Path = Path(".")) -> pd.DataFrame:
    """Return only development readings, their fold and true RUL. No official files needed."""
    folds = splits.development_folds((root / splits.SPLIT_PATH).read_bytes())
    raw = source.read_verified(root / RAW_DIR, source.TRAIN)
    training = parse_readings(raw, source="train")
    development = training.join(folds, on="engine_id", how="inner", validate="many_to_one")
    development = development.reset_index(drop=True)
    development["true_rul"] = complete_rul(development)
    return development


def prepare(root: Path = Path("."), *, archive_path: Path | None = None) -> None:
    """Verify FD001 and reproduce the split without changing an existing assignment."""
    directory = root / RAW_DIR
    source.fetch_fd001(directory, archive_path)
    training = parse_readings(source.read_verified(directory, source.TRAIN), source="train")
    _check_official_files(directory)
    manifest = splits.split_manifest(training)
    folds = splits.development_folds(manifest)
    path = root / splits.SPLIT_PATH
    if path.exists():
        if path.read_bytes() != manifest:
            raise ValueError(f"Existing assignments differ from protocol-v1 in {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(manifest)

    report = {
        "dataset": "FD001",
        "protocol": "protocol-v1",
        "source": source.URL,
        "archive_sha256": source.ARCHIVE_SHA256,
        "files": {k.name: v for k, v in source.FILE_SHA256.items()},
        "split_sha256": splits.SPLIT_SHA256,
        "split_seed": splits.SPLIT_SEED,
        "development_engines": len(folds),
        "reserved_engines": len(splits.ENGINE_IDS) - len(folds),
        "engines_per_fold": folds.value_counts().sort_index().to_dict(),
        "official_test_engines": len(splits.ENGINE_IDS),
        "integrity": "Passed schema, finite values, unique cycles, continuity and length checks",
        "train_rul": "L - t, zero at the failure cycle",
        "test_rul": "r + (t_last - t), only r at t_last is official",
    }
    summary = json.dumps(report, indent=2)
    (root / "data/fd001_m1.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify NASA FD001 and prepare protocol-v1.")
    parser.add_argument(
        "--archive", type=Path, help="Use a local CMAPSSData.zip for missing files instead of HTTP."
    )
    args = parser.parse_args()
    try:
        prepare(archive_path=args.archive)
    except (OSError, ValueError, BadZipFile) as error:
        raise SystemExit(f"FD001 preparation failed: {error}") from error
