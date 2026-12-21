"""Offline M6 checks. Every trajectory and outcome in this file is synthetic."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from assetpulse.core.cmapss import SENSORS
from assetpulse.core.features import FD001_SPEC, FEATURE_SPEC_HASH, WINDOW
from assetpulse.data.splits import SPLIT_PATH, development_folds
from assetpulse.evaluation import benchmark, candidate, final, freeze, stage_b
from assetpulse.evaluation.baselines import KEYS
from assetpulse.evaluation.final_policies import SETTINGS, apply_policies, fit_policies
from assetpulse.evaluation.ledger import EXHAUSTED_LABEL, LEDGER


def histories(assignments: dict, length: int = 57) -> pd.DataFrame:
    rows = []
    for engine, fold in assignments.items():
        cycle = np.arange(1, length + 1)
        frame = pd.DataFrame(
            {
                "engine_id": engine,
                "cycle": cycle,
                "source": "train",
                "fold": fold,
                "true_rul": length - cycle,
                **dict.fromkeys(SENSORS, 1.0),
            }
        )
        for i, name in enumerate(FD001_SPEC.sensors):
            frame[name] = cycle * (i + 1) + engine
        frame["prediction"] = np.where(cycle < WINDOW, np.nan, frame["true_rul"])
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def test_stage_b_scores_five_fold_mean_and_rejects_missing_or_invalid_scores() -> None:
    errors = np.array([[10, 1, 1], [0, 2, 2], [0, 2, 2], [0, 2, 2], [0, 2, 2]], dtype=float)
    assert stage_b.best_trial(errors) == 1
    with pytest.raises(ValueError, match="five"):
        stage_b.best_trial(errors[:4])
    errors[1, 2] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        stage_b.best_trial(errors)


def test_stage_b_fold_alignment_and_preprocessing() -> None:
    folds = development_folds(SPLIT_PATH.read_bytes())
    dev = histories(folds.to_dict())
    params = {"n_estimators": 2, "max_depth": 3}
    history, forecast = stage_b.search(dev, [params])
    assert history["selected"].tolist() == [True]
    assert forecast[KEYS].equals(dev[KEYS])
    assert forecast["prediction"].isna().equals(dev["cycle"] < WINDOW)
    with pytest.raises(ValueError, match="development"):
        candidate.fit_forest(dev.assign(source="test"), params)
    model = candidate.fit_forest(dev, params)
    assert model["scaler"].n_samples_seen_ == 80 * (57 - 29)
    assert model["forest"].random_state == stage_b.FINAL_SEED


def test_all_settings_apply_the_fixed_policy_including_no_intervention() -> None:
    dev = histories({1: 0, 2: 1}, 90)
    reserved = histories({3: 2, 4: 2}, 77)
    plan = fit_policies(dev)
    assert len(plan) == len(SETTINGS) == 24
    choices = apply_policies(reserved, plan)
    assert len(choices["break_even"]) == 4
    assert len(choices["settings"]) == 24
    never = [dict(rule, threshold=None, persistence=None, interval=None) for rule in plan]
    for entry in apply_policies(reserved, never)["settings"]:
        assert entry["strategies"]["predictive"] == entry["strategies"]["corrective"]
        assert entry["saving"]["estimate"] == 0
    with pytest.raises(ValueError, match="24"):
        apply_policies(reserved, plan[:-1])
    with pytest.raises(ValueError, match="Unrecognized"):
        apply_policies(reserved, [dict(plan[0], threshold=999), *plan[1:]])
    with pytest.raises(ValueError, match="complete"):
        fit_policies(dev.iloc[1:])
    with pytest.raises(ValueError, match="warm-up"):
        fit_policies(dev.assign(prediction=5))


def test_immutable_result_and_undefined_values(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    final.save_new(path, {"share": np.nan, "cycles": np.int64(1)})
    assert json.loads(path.read_text()) == {"share": None, "cycles": 1}
    with pytest.raises(FileExistsError):
        final.save_new(path, {})


def test_official_only_forecasts_last_window(monkeypatch) -> None:
    short = histories({1: 0, 2: 0}, 55)
    short = short.drop(columns=["source", "true_rul", "fold", "prediction"]).assign(source="test")
    monkeypatch.setattr(benchmark.splits, "ENGINE_IDS", {1, 2})
    monkeypatch.setattr(benchmark, "parse_readings", lambda *_args, **_kwargs: short)
    monkeypatch.setattr(benchmark.source, "read_verified", lambda *_args: b"4\n155")
    windows = benchmark.official_windows()
    assert len(windows) == 2 * WINDOW

    class Counter:
        calls = 0

        def predict(self, features):
            self.calls += 1
            return np.array([12.0])

    model = Counter()
    scored = benchmark.predict(windows, model, official=True)
    assert model.calls == 2
    assert scored.true_rul.tolist() == [4, 155]
    assert scored.capped_rul.tolist() == [4, 100]
    assert scored.cycle.tolist() == [55, 55]


def test_isolated_mlflow_and_cli_job(tmp_path: Path, monkeypatch) -> None:
    """Use a temporary SQLite registry and synthetic inputs even if real data exists."""
    folds = development_folds(SPLIT_PATH.read_bytes())
    dev = histories(folds.to_dict())
    params = {"n_estimators": 2, "max_depth": 3}
    model = candidate.fit_forest(dev, params)
    fixture = dev.iloc[:WINDOW][[*KEYS, *FD001_SPEC.sensors]]
    split = SPLIT_PATH.read_bytes()
    monkeypatch.chdir(tmp_path)
    SPLIT_PATH.parent.mkdir()
    SPLIT_PATH.write_bytes(split)
    LEDGER.parent.mkdir()
    LEDGER.write_text("[]")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow

    old_tracking, old_registry = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    freeze.local_tracking()
    tags = dict.fromkeys(freeze.IDENTITIES, "fixture")
    monkeypatch.setattr(freeze, "provenance", lambda: tags)
    monkeypatch.setattr(freeze, "revision", lambda: "test-revision")
    try:
        mlflow.set_experiment("test")
        with mlflow.start_run(tags={"git_sha": "base"}) as run:
            stored = candidate.log_candidate(
                model, fixture, {"feature_spec_hash": FEATURE_SPEC_HASH}
            )
            record = {
                **tags,
                **stored,
                "candidate_run_id": run.info.run_id,
                "feature_spec_hash": FEATURE_SPEC_HASH,
                "rul_cap": 100,
                "model": stage_b.FAMILY,
                "params": params,
                "seed": stage_b.FINAL_SEED,
                "include_cycle": False,
                "training_engines": sorted(folds.index),
                "training_windows": 80 * (57 - 29),
                "policies": fit_policies(dev),
            }
            mlflow.log_dict(record, "candidate.json")
            candidate.MANIFEST.write_text(json.dumps(record))
        with pytest.raises(ValueError, match="Incompatible"):
            freeze.candidate_tags(dict(record, feature_spec_hash="wrong"))
        with pytest.raises(ValueError, match="development"):
            freeze.candidate_tags(dict(record, training_engines=[999]))
        with pytest.raises(ValueError, match="artifact"):
            freeze.load_artifact(stored["model_uri"], dict(record, model_sha256="changed"), fixture)
        with pytest.raises(ValueError, match="freeze first"):
            final.run()
        assert json.loads(LEDGER.read_text()) == []
        _, version, _ = freeze.resolve(record, register=True)
        assert freeze.resolve(record, register=True)[1] == version
        calls = []

        def mock_reserved():
            assert len(json.loads(LEDGER.read_text())) >= 2
            calls.append("reserved")
            return histories({500: 0, 501: 0}, 75)

        def mock_official():
            calls.append("official")
            return histories({1: 0, 2: 0}, 45).groupby("engine_id").tail(WINDOW)

        monkeypatch.setattr(benchmark, "reserved_histories", mock_reserved)
        monkeypatch.setattr(benchmark, "official_windows", mock_official)
        monkeypatch.setattr(sys, "argv", ["final"])
        final.main()
        output = next(final.PUBLIC.glob("*.json"))
        report = json.loads(output.read_text())
        assert report["reserved_all_cycles"]["observations"] == 150
        assert report["reserved_test_like"]["predictions"] == 40
        assert report["official_last_window"]["predictions"] == 2
        assert len(report["reserved_economics"]["settings"]) == 24
        client = mlflow.MlflowClient()
        promoted = client.get_model_version_by_alias(freeze.NAME, "champion")
        assert str(promoted.version) == version
        assert promoted.tags["promotion_run_id"] == report["evaluation_run_id"]
        assert client.get_run(report["evaluation_run_id"]).data.tags["evaluation"] == "final"
        with pytest.raises(ValueError, match="exhausted"):
            final.main()
        assert calls == ["reserved", "official"]
        monkeypatch.setattr(sys, "argv", ["final", "--allow-exhausted"])
        final.main()
        other = next(p for p in final.PUBLIC.glob("*.json") if p != output)
        reused = json.loads(other.read_text())
        assert reused["evidence"] == EXHAUSTED_LABEL
        assert client.get_run(reused["evaluation_run_id"]).data.tags["evidence"] == EXHAUSTED_LABEL
        assert json.loads(LEDGER.read_text())[-1]["evidence"] == EXHAUSTED_LABEL
        assert (
            client.get_model_version(freeze.NAME, version).tags["promotion_run_id"]
            == report["evaluation_run_id"]
        )
    finally:
        mlflow.set_tracking_uri(old_tracking)
        mlflow.set_registry_uri(old_registry)


def test_search_evidence_rejects_substituted_configuration() -> None:
    grid = stage_b.configurations(stage_b.FAMILY, stage_b.trial_budget())
    scores = np.arange(len(grid), dtype=float) + 1
    history = pd.DataFrame(
        {
            "trial": np.arange(len(grid)),
            "params": [json.dumps(g) for g in grid],
            "selected": scores == 1,
            **{f"fold_{i}": scores for i in range(5)},
        }
    )
    winner = {
        "trial": 0,
        "model": stage_b.FAMILY,
        "seed": stage_b.FINAL_SEED,
        "params": grid[0],
        "rul_cap": 100,
        "include_cycle": False,
        "rmse_capped": 1.0,
    }
    candidate.check_search(history, winner)
    with pytest.raises(ValueError, match="declared plan"):
        candidate.check_search(history, dict(winner, params=grid[1]))
    with pytest.raises(ValueError, match="declared plan"):
        candidate.check_search(history.assign(selected=True), winner)
