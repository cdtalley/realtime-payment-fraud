from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import average_precision_score

from rtfraud.api import create_app
from rtfraud.benchmark import BenchmarkConfig, recall_at_fpr, run_benchmark
from rtfraud.cli import main
from rtfraud.features import FeatureEngine, build_offline_features, iter_transactions
from rtfraud.model import FraudModel, SplitConfig, observed_labels, time_split, train_booster
from tests.conftest import SMALL


@pytest.fixture(scope="module")
def trained(small_df: pd.DataFrame) -> tuple[FraudModel, pd.DataFrame]:
    X, _ = build_offline_features(small_df)
    split = SplitConfig()
    m = time_split(small_df, split)
    y = observed_labels(small_df, split.label_cutoff_day)
    booster = train_booster(X[m["train"]], y[m["train"]], X[m["valid"]], y[m["valid"]])
    return FraudModel(booster=booster, threshold=0.2), X


def test_observed_labels_hide_future_chargebacks(small_df: pd.DataFrame) -> None:
    y10 = observed_labels(small_df, 10)
    y60 = observed_labels(small_df, 200)
    assert y10.sum() < y60.sum()
    visible = small_df["chargeback_ts"].to_numpy()[y10 == 1]
    assert (visible <= 10 * 86_400).all()


def test_time_split_is_ordered_and_disjoint(small_df: pd.DataFrame) -> None:
    m = time_split(small_df, SplitConfig())
    stacked = np.vstack(list(m.values()))
    assert (stacked.sum(axis=0) <= 1).all()
    ts = small_df["ts"]
    assert ts[m["train"]].max() < ts[m["valid"]].min() < ts[m["test"]].min()


def test_model_beats_base_rate(small_df: pd.DataFrame, trained) -> None:
    model, X = trained
    test = time_split(small_df, SplitConfig())["test"]
    y = small_df["is_fraud"].to_numpy()[test]
    scores = model.score_many(X[test])
    assert average_precision_score(y, scores) > 5 * y.mean()
    assert recall_at_fpr(y, scores, 0.01) > 0.3


def test_save_load_roundtrip(tmp_path: Path, trained) -> None:
    model, X = trained
    model.save(tmp_path)
    loaded = FraudModel.load(tmp_path)
    np.testing.assert_allclose(loaded.score_many(X.iloc[:200]), model.score_many(X.iloc[:200]))
    assert loaded.threshold == model.threshold
    row = X.iloc[5].to_dict()
    assert loaded.score(row) == pytest.approx(model.score_many(X.iloc[[5]])[0])


def test_api_matches_offline_features_and_decisions(small_df: pd.DataFrame, trained) -> None:
    model, X = trained
    client = TestClient(create_app(model=model, engine=FeatureEngine()))
    assert client.get("/health").json()["status"] == "ok"
    offline_scores = model.score_many(X.iloc[:400])
    for i, t in enumerate(iter_transactions(small_df.iloc[:400])):
        body = client.post("/score", params={"return_features": True}, json=asdict(t)).json()
        assert body["features"] == pytest.approx(X.iloc[i].to_dict(), abs=1e-9)
        assert body["score"] == pytest.approx(offline_scores[i], abs=1e-9)
        expected = "decline" if offline_scores[i] >= model.threshold else "approve"
        assert body["decision"] == expected
        assert body["latency_ms"] > 0


def test_api_rejects_bad_input(trained) -> None:
    model, _ = trained
    client = TestClient(create_app(model=model))
    bad = {
        "txn_id": 1,
        "ts": 0,
        "account_id": 1,
        "card_id": 1,
        "device_id": 1,
        "merchant_id": 1,
        "merchant_category": 0,
        "amount": -5,
    }
    assert client.post("/score", json=bad).status_code == 422


def test_benchmark_end_to_end(tmp_path: Path) -> None:
    cfg = BenchmarkConfig(sim=SMALL, latency_requests=200)
    res = run_benchmark(cfg, out_dir=tmp_path / "docs", model_dir=tmp_path / "model", plots=True)
    assert res["data"]["synthetic"] is True
    assert res["latency"]["online_offline_feature_mismatches"] == 0
    assert res["latency"]["online_offline_decision_agreement"] == 1.0
    assert 0 < res["test_metrics"]["pr_auc"] <= 1
    saved = json.loads((tmp_path / "docs" / "results.json").read_text())
    assert saved["test_metrics"] == res["test_metrics"]
    assert (tmp_path / "docs" / "pr_curve.png").stat().st_size > 0
    assert (tmp_path / "docs" / "cost_curve.png").stat().st_size > 0
    loaded = FraudModel.load(tmp_path / "model").threshold
    assert loaded == pytest.approx(res["model"]["threshold"], abs=1e-6)


def test_cli_generate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "tx.csv"
    assert main(["generate", "--out", str(out), "--accounts", "200"]) == 0
    assert "transactions" in capsys.readouterr().out
    assert len(pd.read_csv(out)) > 1000
