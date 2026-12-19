"""The final evaluation guard works across candidate and protocol changes."""

import json
from pathlib import Path

import pytest

from assetpulse.evaluation.ledger import check_final_access


@pytest.mark.parametrize("dataset", ["FD001_reserved", "FD001_official_test"])
def test_exhaustion_is_per_dataset_and_override_keeps_the_label(
    tmp_path: Path, dataset: str
) -> None:
    path = tmp_path / "ledger.json"
    path.write_text("[]")
    assert check_final_access(dataset, ledger=path) == "first final evaluation"
    record = {
        "dataset": dataset,
        "protocol_version": "older-protocol",
        "candidate_run_id": "previous-candidate",
        "date": "2026-01-01",
    }
    contents = json.dumps([record])
    path.write_text(contents)
    with pytest.raises(ValueError, match="exhausted"):
        check_final_access(dataset, ledger=path)
    label = check_final_access(dataset, ledger=path, allow_exhausted=True)
    assert label == "exhausted set, not an unbiased estimate"
    other = "FD001_reserved" if dataset == "FD001_official_test" else "FD001_official_test"
    assert check_final_access(other, ledger=path) == "first final evaluation"
    assert path.read_text() == contents


def test_guard_fails_closed_for_missing_or_invalid_ledger(tmp_path: Path) -> None:
    path = tmp_path / "ledger.json"
    with pytest.raises(FileNotFoundError):
        check_final_access("FD001_reserved", ledger=path)
    for contents in ("{", "{}", "[null]", '[{"dataset":"FD001_reserved"}]'):
        path.write_text(contents)
        with pytest.raises(ValueError):
            check_final_access("FD001_reserved", ledger=path, allow_exhausted=True)
    with pytest.raises(ValueError, match="Unknown"):
        check_final_access("FD001_development", ledger=path)
