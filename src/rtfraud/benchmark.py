"""End-to-end benchmark: generate, featurize, train, tune, compare, serve, time.

Every number in the README comes from :func:`run_benchmark` and is written to
``docs/results.json``.
"""

from __future__ import annotations

import copy
import json
import platform
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from rtfraud.decision import CostModel, choose_threshold, cost_curve, evaluate_policy
from rtfraud.features import FEATURES, build_offline_features, iter_transactions
from rtfraud.model import (
    FraudModel,
    SplitConfig,
    TrainConfig,
    observed_labels,
    time_split,
    train_booster,
)
from rtfraud.rules import rules_decline
from rtfraud.synthetic import SimConfig, generate_transactions


@dataclass(frozen=True)
class BenchmarkConfig:
    sim: SimConfig = field(default_factory=SimConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    cost: CostModel = field(default_factory=CostModel)
    latency_requests: int = 3_000
    fixed_fpr: float = 0.01


def recall_at_fpr(y: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    """Highest recall achievable while declining at most ``max_fpr`` of good traffic."""
    fpr, tpr, _ = roc_curve(y, scores)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def _percentiles(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values)
    return {f"p{q}": round(float(np.percentile(arr, q)), 3) for q in (50, 95, 99)}


@contextmanager
def _serve(app: Any) -> Iterator[str]:
    """Run ``app`` under a real uvicorn server on a free localhost port."""
    import uvicorn

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("uvicorn did not start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def measure_latency(
    model: FraudModel,
    engine_state: Any,
    stream: pd.DataFrame,
    offline: pd.DataFrame,
) -> dict[str, Any]:
    """Replay ``stream`` through the live HTTP API and check online == offline features.

    ``server_ms`` is measured inside the handler (features + model + decision).
    ``round_trip_ms`` is the client's view over localhost HTTP with keep-alive,
    including JSON encoding and the uvicorn/FastAPI stack.
    """
    import httpx2

    from rtfraud.api import create_app

    server_ms: list[float] = []
    client_ms: list[float] = []
    mismatches = 0
    decisions_match = 0
    offline_scores = model.score_many(offline)
    app = create_app(model=model, engine=engine_state)
    with _serve(app) as base_url, httpx2.Client(base_url=base_url, timeout=10) as client:
        for i, txn in enumerate(iter_transactions(stream)):
            t0 = time.perf_counter()
            resp = client.post("/score", params={"return_features": True}, json=asdict(txn))
            client_ms.append((time.perf_counter() - t0) * 1000)
            resp.raise_for_status()
            body = resp.json()
            server_ms.append(body["latency_ms"])
            online = np.array([body["features"][f] for f in FEATURES])
            expected = offline.iloc[i][list(FEATURES)].to_numpy()
            if not np.allclose(online, expected, rtol=0, atol=1e-9):
                mismatches += 1
            declined = body["decision"] == "decline"
            decisions_match += declined == (offline_scores[i] >= model.threshold)
    return {
        "requests": len(server_ms),
        "server_ms": _percentiles(server_ms),
        "round_trip_ms": _percentiles(client_ms),
        "online_offline_feature_mismatches": mismatches,
        "online_offline_decision_agreement": round(decisions_match / len(server_ms), 6),
    }


def run_benchmark(
    cfg: BenchmarkConfig | None = None,
    out_dir: str | Path | None = "docs",
    model_dir: str | Path | None = "artifacts/model",
    plots: bool = True,
) -> dict[str, Any]:
    cfg = cfg or BenchmarkConfig()
    t_start = time.perf_counter()

    df = generate_transactions(cfg.sim)
    masks = time_split(df, cfg.split)
    test = masks["test"]

    # Offline replay. Snapshot the online store at the deployment date so the API
    # latency run starts from exactly the state a production service would have.
    t0 = time.perf_counter()
    X_hist, engine = build_offline_features(df[~test])
    snapshot = copy.deepcopy(engine)
    X_test, _ = build_offline_features(df[test], engine)
    replay_s = time.perf_counter() - t0
    X = pd.concat([X_hist, X_test]).loc[df.index]

    y_true = df["is_fraud"].to_numpy()
    y_obs = observed_labels(df, cfg.split.label_cutoff_day)
    amount = df["amount"].to_numpy()
    tr, va = masks["train"], masks["valid"]

    booster = train_booster(X[tr], y_obs[tr], X[va], y_obs[va], cfg.train)
    probe = FraudModel(booster=booster, threshold=0.5, cost=cfg.cost)
    s_valid = probe.score_many(X[va])
    threshold = choose_threshold(s_valid, y_obs[va], amount[va], cfg.cost)
    model = FraudModel(booster=booster, threshold=threshold, cost=cfg.cost)
    s_test = model.score_many(X[test])

    # Ablation: ignore label delay and train right up to the training date,
    # treating not-yet-disputed fraud as legitimate.
    day = df["ts"].to_numpy() / 86_400.0
    cut = cfg.split.label_cutoff_day
    span = cfg.split.valid_end_day - cfg.split.train_end_day
    naive_tr, naive_va = day < cut - span, (day >= cut - span) & (day < cut)
    naive = train_booster(X[naive_tr], y_obs[naive_tr], X[naive_va], y_obs[naive_va], cfg.train)
    s_naive = np.asarray(naive.predict(X[test][list(FEATURES)]), dtype=float)

    yt, at = y_true[test], amount[test]
    model_policy = evaluate_policy(s_test >= threshold, yt, at, cfg.cost)
    rules_policy = evaluate_policy(rules_decline(X[test]), yt, at, cfg.cost)
    # Rules run at their own false-positive rate; also show the model at that same rate.
    rules_fpr = rules_policy.false_positive_rate
    legit_scores = np.sort(s_test[yt == 0])
    matched_t = legit_scores[int(np.ceil((1 - rules_fpr) * len(legit_scores))) - 1]
    matched_policy = evaluate_policy(s_test > matched_t, yt, at, cfg.cost)

    def label_coverage(mask: np.ndarray) -> float:
        return round(float(y_obs[mask].sum() / max(y_true[mask].sum(), 1)), 4)

    importance = dict(
        zip(FEATURES, booster.feature_importance(importance_type="gain").tolist(), strict=True)
    )
    top_features = sorted(importance, key=importance.__getitem__, reverse=True)[:8]

    latency = measure_latency(
        model, snapshot, df[test].iloc[: cfg.latency_requests], X[test].iloc[: cfg.latency_requests]
    )

    results: dict[str, Any] = {
        "data": {
            "synthetic": True,
            "seed": cfg.sim.seed,
            "transactions": len(df),
            "fraud_rate": round(float(y_true.mean()), 5),
            "fraud_by_type": df.loc[df["is_fraud"] == 1, "fraud_type"].value_counts().to_dict(),
            "days": cfg.sim.days,
        },
        "split": {
            **asdict(cfg.split),
            "rows": {k: int(v.sum()) for k, v in masks.items()},
            "fraud_labels_visible_at_training_date": {
                "train": label_coverage(tr),
                "valid": label_coverage(va),
                "gap": label_coverage(masks["gap"]),
            },
        },
        "model": {
            "algorithm": f"LightGBM {lgb.__version__}",
            "best_iteration": booster.best_iteration,
            "threshold": round(threshold, 6),
            "top_features_by_gain": top_features,
        },
        "test_metrics": {
            "pr_auc": round(float(average_precision_score(yt, s_test)), 4),
            "roc_auc": round(float(roc_auc_score(yt, s_test)), 4),
            f"recall_at_{cfg.fixed_fpr:.0%}_fpr": round(
                recall_at_fpr(yt, s_test, cfg.fixed_fpr), 4
            ),
            "recall_at_0.1%_fpr": round(recall_at_fpr(yt, s_test, 0.001), 4),
            "base_rate": round(float(yt.mean()), 5),
        },
        "label_delay_ablation": {
            "pr_auc_with_maturity_gap": round(float(average_precision_score(yt, s_test)), 4),
            "pr_auc_training_to_cutoff": round(float(average_precision_score(yt, s_naive)), 4),
        },
        "cost_model": asdict(cfg.cost),
        "dollars": {
            "test_fraud_exposure_usd": round(float(cfg.cost.fraud_loss(at[yt == 1]).sum()), 2),
            "model_cost_tuned": model_policy.to_dict(),
            "rules_baseline": rules_policy.to_dict(),
            "model_at_rules_fpr": matched_policy.to_dict(),
            "model_extra_net_savings_vs_rules_usd": round(
                model_policy.net_savings_usd - rules_policy.net_savings_usd, 2
            ),
        },
        "latency": latency,
        "throughput": {
            "offline_replay_events_per_sec": round(len(df) / replay_s),
        },
        "environment": {
            "python": platform.python_version(),
            "lightgbm": lgb.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "machine": platform.machine(),
        },
        "runtime_seconds": None,
    }
    results["runtime_seconds"] = round(time.perf_counter() - t_start, 1)

    if model_dir is not None:
        model.save(model_dir)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        if plots:
            from rtfraud.plots import plot_cost_curve, plot_pr_curve

            plot_pr_curve(yt, s_test, rules_policy, out / "pr_curve.png")
            grid, totals = cost_curve(s_valid, y_obs[va], amount[va], cfg.cost)
            plot_cost_curve(grid, totals, threshold, out / "cost_curve.png")
    return results
