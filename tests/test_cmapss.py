"""Schema and RUL conventions using synthetic trajectories only."""

import pandas as pd
import pytest

from assetpulse.core.cmapss import complete_rul, parse_readings, truncated_rul


def reading(engine: int, cycle: int, *, fields: int = 24) -> bytes:
    return f"{engine} {cycle}".encode() + b"  1.25" * fields + b"  \r\n"


TRAJECTORIES = reading(2, 1) + reading(1, 2) + reading(2, 2) + reading(1, 1) + reading(2, 3)


def test_accepts_whitespace_and_orders_each_engine() -> None:
    frame = parse_readings(TRAJECTORIES, source="train")
    assert frame["engine_id"].tolist() == [1, 1, 2, 2, 2]
    assert frame["cycle"].tolist() == [1, 2, 1, 2, 3]
    assert frame.filter(regex=r"^setting_").shape[1] == 3
    assert frame.filter(regex=r"^sensor_").shape[1] == 21
    assert frame["sensor_21"].eq(1.25).all()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b"", "Empty"),
        (TRAJECTORIES + b"\n", "blank"),
        (reading(1, 1, fields=23), "26 columns"),
        (reading(1, 1, fields=25), "26 columns"),
        (TRAJECTORIES + reading(1, 3, fields=23), "inconsistent"),
        (TRAJECTORIES.replace(b"1.25", b"bad", 1), "Malformed"),
        (TRAJECTORIES.replace(b"1.25", b"nan", 1), "non-finite"),
        (TRAJECTORIES.replace(b"1.25", b"-inf", 1), "non-finite"),
        (reading(0, 1), "positive integers"),
        (reading(1, 0), "positive integers"),
        (reading(1, 1).replace(b"1 1", b"1 1.5"), "positive integers"),
        (TRAJECTORIES + reading(1, 2), "Duplicate"),
        (TRAJECTORIES + reading(3, 1), "at least two"),
        (reading(1, 2) + reading(1, 3), "start at one"),
        (reading(1, 1) + reading(1, 3), "no gaps"),
    ],
)
def test_rejects_invalid_readings(raw: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_readings(raw, source="train")


def test_complete_rul_reaches_zero_only_at_each_failure() -> None:
    train = parse_readings(TRAJECTORIES, source="train")
    assert complete_rul(train).tolist() == [1, 0, 2, 1, 0]


def test_truncated_rul_uses_last_observed_label_by_id() -> None:
    test = parse_readings(TRAJECTORIES, source="test")
    last_rul = pd.Series({2: 135, 1: 7})
    assert truncated_rul(test, last_rul).tolist() == [8, 7, 137, 136, 135]


def test_reused_engine_ids_cannot_mix_partitions() -> None:
    train = parse_readings(TRAJECTORIES, source="train")
    test = parse_readings(TRAJECTORIES, source="test")
    mixed = pd.concat([train, test])
    with pytest.raises(ValueError, match="training trajectories"):
        complete_rul(mixed)
    with pytest.raises(ValueError, match="test trajectories"):
        truncated_rul(mixed, pd.Series({1: 10, 2: 20}))


@pytest.mark.parametrize(
    "labels",
    [
        pd.Series({1: 5}),
        pd.Series({1: 5, 2: 9, 3: 7}),
        pd.Series([5, 9], index=[1, 1]),
        pd.Series({1: -1, 2: 9}),
        pd.Series({1: 0.5, 2: 9}),
        pd.Series({1: pd.NA, 2: 9}, dtype="Int64"),
    ],
)
def test_invalid_truncated_labels(labels: pd.Series) -> None:
    with pytest.raises(ValueError, match="label"):
        truncated_rul(parse_readings(TRAJECTORIES, source="test"), labels)
