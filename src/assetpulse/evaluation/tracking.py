"""Source and data identities shared by local experiments."""

import subprocess
from hashlib import sha256
from pathlib import Path

from assetpulse.core.features import WINDOW
from assetpulse.data import source, splits
from assetpulse.evaluation.baselines import CAP


def provenance() -> dict[str, str]:
    """Distinguish the Git base commit from the actual source tree, including new files."""
    digest = sha256()
    for path in [Path("pyproject.toml"), Path("uv.lock"), *sorted(Path("src").rglob("*.py"))]:
        digest.update(path.as_posix().encode() + b"\0" + sha256(path.read_bytes()).digest())
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    return {
        "git_sha": head,
        "git_dirty": str(bool(changes)).lower(),
        "source_sha256": digest.hexdigest(),
        "dataset_sha256": source.ARCHIVE_SHA256,
        "training_sha256": source.FILE_SHA256[source.TRAIN],
        "split_version": splits.SPLIT_PATH.stem,
        "split_sha256": splits.SPLIT_SHA256,
        "protocol_version": "protocol-v1",
        "rul_cap": str(CAP),
        "window": str(WINDOW),
        "evaluation": "development",
        "settings": "provisional",
    }
