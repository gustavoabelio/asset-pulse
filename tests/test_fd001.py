"""Offline FD001 preparation, split reproducibility and development isolation."""

import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from urllib.error import URLError
from zipfile import ZipFile

import pandas as pd
import pytest

from assetpulse.core.cmapss import parse_readings
from assetpulse.data import fd001, source, splits


def trajectories(count: int) -> bytes:
    return b"".join(
        f"{engine} {cycle}".encode() + b" 0" * 24 + b"\n"
        for engine in range(1, count + 1)
        for cycle in range(1, 3 + engine // 4)
    )


def test_versioned_manifest_matches_protocol() -> None:
    manifest = splits.SPLIT_PATH.read_bytes()
    folds = splits.development_folds(manifest)
    assignments = json.loads(manifest)
    assert set(map(int, assignments)) == set(range(1, 101))
    assert Counter(assignments.values()) == {"reserved": 20, 0: 16, 1: 16, 2: 16, 3: 16, 4: 16}
    assert len(folds) == 80


def test_split_is_stratified_and_independent_of_row_order() -> None:
    training = parse_readings(trajectories(100), source="train")
    manifest = splits.split_manifest(training)
    assert splits.split_manifest(training.iloc[::-1]) == manifest
    assignments = json.loads(manifest)
    engines = splits.engine_table(training)
    assert len(engines) == engines["engine_id"].nunique() == 100
    assert engines["bin"].nunique() == 4
    for _, group in engines.groupby("bin"):
        assert {assignments[str(i)] for i in group["engine_id"]} == {"reserved", 0, 1, 2, 3, 4}


def test_split_rejects_truncated_or_incomplete_population() -> None:
    raw = trajectories(99)
    with pytest.raises(ValueError, match="training trajectories"):
        splits.split_manifest(parse_readings(raw, source="test"))
    with pytest.raises(ValueError, match="1 through 100"):
        splits.split_manifest(parse_readings(raw, source="train"))


@pytest.fixture
def download(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Substitute a small in-memory NASA archive and pin its independent digests."""
    training = trajectories(100)
    files = {
        source.TRAIN: training,
        source.TEST: trajectories(100),
        source.LABELS: b"7\n" * 100,
    }
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for path, data in files.items():
            archive.writestr(path.name, data)
        archive.writestr("train_FD002.txt", b"excluded")
    payload = buffer.getvalue()
    request = Mock(return_value=BytesIO(payload))
    monkeypatch.setattr(source, "urlopen", request)
    monkeypatch.setattr(source, "ARCHIVE_SHA256", sha256(payload).hexdigest())
    for member, data in files.items():
        monkeypatch.setitem(source.FILE_SHA256, member, sha256(data).hexdigest())
    manifest = splits.split_manifest(parse_readings(training, source="train"))
    monkeypatch.setattr(splits, "SPLIT_SHA256", sha256(manifest).hexdigest())
    return request


def test_preparation_and_development_isolation(tmp_path: Path, download: Mock) -> None:
    fd001.prepare(tmp_path)
    fd001.prepare(tmp_path)
    download.assert_called_once()
    directory = tmp_path / fd001.RAW_DIR
    assert {p.relative_to(directory) for p in directory.rglob("*.txt")} == set(source.FILE_SHA256)
    manifest = json.loads((tmp_path / splits.SPLIT_PATH).read_text())
    reserved = {int(engine) for engine, group in manifest.items() if group == "reserved"}
    assert len(reserved) == 20

    # Development must work without the official test inputs or labels.
    (directory / source.TEST).unlink()
    (directory / source.LABELS).unlink()
    data = fd001.load_development(tmp_path)
    assert set(data["engine_id"]) == set(range(1, 101)) - reserved
    assert data["source"].eq("train").all()
    assert {"lifetime", "bin"}.isdisjoint(data.columns)
    assert data.groupby("engine_id")["fold"].nunique().eq(1).all()
    assert data.groupby("fold")["engine_id"].nunique().tolist() == [16] * 5
    assert data["fold"].tolist() == [manifest[str(i)] for i in data["engine_id"]]
    expected = 2 + data["engine_id"] // 4 - data["cycle"]
    pd.testing.assert_series_equal(data["true_rul"], expected.rename("true_rul"))


def test_invalid_archive_writes_nothing(tmp_path: Path, download: Mock) -> None:
    download.return_value = BytesIO(b"invalid zip")
    with pytest.raises(ValueError, match=r"SHA-256 mismatch for CMAPSSData.zip"):
        fd001.prepare(tmp_path)
    assert not any(tmp_path.iterdir())


def test_verified_local_archive_needs_no_network(tmp_path: Path, download: Mock) -> None:
    path = tmp_path / "CMAPSSData.zip"
    path.write_bytes(download.return_value.getvalue())
    fd001.prepare(tmp_path, archive_path=path)
    download.assert_not_called()
    assert (tmp_path / splits.SPLIT_PATH).is_file()


def test_connection_timeout_is_retried_once(tmp_path: Path, download: Mock) -> None:
    download.side_effect = [URLError(TimeoutError()), download.return_value]
    source.fetch_fd001(tmp_path)
    assert download.call_count == 2
    assert (tmp_path / source.TRAIN).is_file()


def test_persistent_timeout_leaves_no_partial_files(tmp_path: Path, download: Mock) -> None:
    download.side_effect = TimeoutError()
    with pytest.raises(TimeoutError, match="--archive"):
        source.fetch_fd001(tmp_path)
    assert download.call_count == 2
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("member", "contents", "message"),
    [
        (source.TEST, trajectories(99), "test engine IDs"),
        (source.LABELS, b"1\n" * 99, "one unsigned integer"),
        (source.LABELS, b"1\n" * 99 + b"1 2\n", "one unsigned integer"),
    ],
)
def test_official_schema_errors_prevent_split_creation(
    tmp_path: Path,
    download: Mock,
    monkeypatch: pytest.MonkeyPatch,
    member: Path,
    contents: bytes,
    message: str,
) -> None:
    directory = tmp_path / fd001.RAW_DIR
    source.fetch_fd001(directory)
    (directory / member).write_bytes(contents)
    monkeypatch.setitem(source.FILE_SHA256, member, sha256(contents).hexdigest())
    with pytest.raises(ValueError, match=message):
        fd001.prepare(tmp_path)
    assert not (tmp_path / splits.SPLIT_PATH).exists()


def test_corrupt_member_is_rejected_before_extraction(
    tmp_path: Path, download: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(source.FILE_SHA256, source.LABELS, "0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch for RUL"):
        fd001.prepare(tmp_path)
    assert not any(tmp_path.iterdir())


def test_changed_cache_is_rejected_without_overwrite(tmp_path: Path, download: Mock) -> None:
    fd001.prepare(tmp_path)
    training = tmp_path / fd001.RAW_DIR / source.TRAIN
    training.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch for train"):
        fd001.prepare(tmp_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch for train"):
        fd001.load_development(tmp_path)
    assert training.read_bytes() == b"changed"
    download.assert_called_once()


def test_existing_assignment_drift_fails_closed(tmp_path: Path, download: Mock) -> None:
    fd001.prepare(tmp_path)
    path = tmp_path / splits.SPLIT_PATH
    assignments = json.loads(path.read_bytes())
    first = next(k for k, v in assignments.items() if v == "reserved")
    second = next(k for k, v in assignments.items() if v == 0)
    assignments[first], assignments[second] = 0, "reserved"
    path.write_text(json.dumps(assignments, indent=2) + "\n")
    with pytest.raises(ValueError, match="split SHA-256"):
        fd001.load_development(tmp_path)
    with pytest.raises(ValueError, match="Existing assignments differ"):
        fd001.prepare(tmp_path)
    assert json.loads(path.read_bytes()) == assignments
