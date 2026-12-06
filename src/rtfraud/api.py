"""FastAPI scoring service: features, score and decision in one synchronous call.

``POST /score`` computes streaming features from the online store, scores them,
applies the cost-tuned threshold, then folds the transaction into the store so
the next request sees it. ``latency_ms`` in the response is measured inside the
handler, from request parsed to decision made.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from rtfraud.features import FeatureEngine, Transaction
from rtfraud.model import FraudModel
from rtfraud.store import InMemoryStore, RedisStore, Store


class ScoreRequest(BaseModel):
    txn_id: int
    ts: float = Field(ge=0, description="Event time in seconds")
    account_id: int
    card_id: int
    device_id: int
    merchant_id: int
    merchant_category: int = Field(ge=0, le=7)
    amount: float = Field(gt=0)


class ScoreResponse(BaseModel):
    txn_id: int
    score: float
    threshold: float
    decision: Literal["approve", "decline"]
    latency_ms: float
    features: dict[str, float] | None = None


def default_store() -> Store:
    url = os.environ.get("RTFRAUD_REDIS_URL")
    return RedisStore.from_url(url) if url else InMemoryStore()


def create_app(model: FraudModel | None = None, engine: FeatureEngine | None = None) -> FastAPI:
    """Build the app. Without arguments, loads the model from ``RTFRAUD_MODEL_DIR``."""
    if model is None:
        model = FraudModel.load(os.environ.get("RTFRAUD_MODEL_DIR", "artifacts/model"))
    engine = engine or FeatureEngine(default_store())
    # compute -> update must be atomic per request; one lock keeps a single worker
    # consistent. Across workers, a Redis store would need per-entity locking.
    lock = threading.Lock()
    app = FastAPI(title="realtime-payment-fraud", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "threshold": model.threshold}

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest, return_features: bool = False) -> ScoreResponse:
        start = time.perf_counter()
        txn = Transaction(**req.model_dump())
        with lock:
            feats = engine.process(txn)
        p = model.score(feats)
        decision: Literal["approve", "decline"] = "decline" if p >= model.threshold else "approve"
        elapsed = (time.perf_counter() - start) * 1000
        return ScoreResponse(
            txn_id=req.txn_id,
            score=p,
            threshold=model.threshold,
            decision=decision,
            latency_ms=elapsed,
            features=feats if return_features else None,
        )

    return app
