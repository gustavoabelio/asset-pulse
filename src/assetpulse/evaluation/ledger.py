"""Check data exhaustion before any future final evaluation opens held-out files."""

import json
from pathlib import Path

LEDGER = Path("evaluations/ledger.json")
FINAL_DATASETS = {"FD001_reserved", "FD001_official_test"}
EXHAUSTED_LABEL = "exhausted set, not an unbiased estimate"


def check_final_access(
    dataset: str, *, ledger: Path = LEDGER, allow_exhausted: bool = False
) -> str:
    """Return the mandatory output label. Missing or malformed ledgers block access."""
    if dataset not in FINAL_DATASETS:
        raise ValueError(f"Unknown held-out dataset {dataset!r}")
    entries = json.loads(ledger.read_text(encoding="utf-8"))
    fields = ("dataset", "protocol_version", "candidate_run_id", "date")
    if not isinstance(entries, list) or any(
        not isinstance(entry, dict)
        or not all(isinstance(entry.get(key), str) and entry[key].strip() for key in fields)
        or entry["dataset"] not in FINAL_DATASETS
        for entry in entries
    ):
        raise ValueError("Invalid evaluation ledger")
    if any(entry["dataset"] == dataset for entry in entries):
        if not allow_exhausted:
            raise ValueError(f"{dataset} is exhausted. A new candidate cannot reset the ledger.")
        return EXHAUSTED_LABEL
    return "first final evaluation"
