"""Training with a time-based split that respects chargeback delay.

Timeline (days of the synthetic stream, defaults)::

    0 ─────────── 30 ──── 36 ────────── 45 ─────────────── 60
    |  train      | valid |  maturity    |  test (deployed)  |
                          |  gap         ^ training date
                                         labels = chargebacks seen by day 45

At the training date only chargebacks filed *by then* are known. Recent fraud has
not been disputed yet, so it would be labeled as legitimate. The maturity gap drops
the most recent days instead of training on those wrong labels. The test window is
scored against ground truth, which only a synthetic dataset can provide.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from rtfraud.decision import CostModel
from rtfraud.features import DAY, FEATURES, to_vector


@dataclass(frozen=True)
class SplitConfig:
    train_end_day: float = 30.0
    valid_end_day: float = 36.0
    label_cutoff_day: float = 45.0
    test_end_day: float = 60.0


@dataclass(frozen=True)
class TrainConfig:
    num_leaves: int = 31
    learning_rate: float = 0.05
    num_boost_round: int = 600
    early_stopping_rounds: int = 50
    min_child_samples: int = 40
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    scale_pos_weight: float = 5.0
    seed: int = 42


def observed_labels(df: pd.DataFrame, as_of_day: float) -> np.ndarray:
    """Labels as the business sees them on ``as_of_day``: a chargeback has been filed."""
    cb = df["chargeback_ts"].to_numpy()
    return (~np.isnan(cb) & (cb <= as_of_day * DAY)).astype(np.int8)


def time_split(df: pd.DataFrame, cfg: SplitConfig) -> dict[str, np.ndarray]:
    """Boolean masks for train / valid / gap / test by transaction time."""
    day = df["ts"].to_numpy() / DAY
    return {
        "train": day < cfg.train_end_day,
        "valid": (day >= cfg.train_end_day) & (day < cfg.valid_end_day),
        "gap": (day >= cfg.valid_end_day) & (day < cfg.label_cutoff_day),
        "test": (day >= cfg.label_cutoff_day) & (day < cfg.test_end_day),
    }


def train_booster(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    y_valid: np.ndarray,
    cfg: TrainConfig | None = None,
) -> lgb.Booster:
    """Gradient-boosted trees with early stopping on the validation window."""
    cfg = cfg or TrainConfig()
    params = {
        "objective": "binary",
        "metric": "average_precision",
        "num_leaves": cfg.num_leaves,
        "learning_rate": cfg.learning_rate,
        "min_child_samples": cfg.min_child_samples,
        "feature_fraction": cfg.feature_fraction,
        "bagging_fraction": cfg.bagging_fraction,
        "bagging_freq": 1,
        "scale_pos_weight": cfg.scale_pos_weight,
        "seed": cfg.seed,
        "deterministic": True,
        "num_threads": 1,
        "verbosity": -1,
    }
    cat = ["merchant_category"]
    dtrain = lgb.Dataset(X_train[list(FEATURES)], y_train, categorical_feature=cat)
    dvalid = lgb.Dataset(X_valid[list(FEATURES)], y_valid, categorical_feature=cat)
    return lgb.train(
        params,
        dtrain,
        num_boost_round=cfg.num_boost_round,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
    )


@dataclass
class FraudModel:
    """A trained booster plus the decision threshold and the costs it was tuned for."""

    booster: lgb.Booster
    threshold: float
    cost: CostModel = field(default_factory=CostModel)
    feature_names: tuple[str, ...] = FEATURES

    def score_many(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.booster.predict(X[list(self.feature_names)]), dtype=float)

    def score(self, features: dict[str, float]) -> float:
        # One row: threading overhead dwarfs the work, so score on a single thread.
        return float(self.booster.predict(to_vector(features), num_threads=1)[0])

    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(d / "model.txt"))
        meta = {
            "threshold": self.threshold,
            "cost": asdict(self.cost),
            "feature_names": list(self.feature_names),
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        return d

    @classmethod
    def load(cls, directory: str | Path) -> FraudModel:
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        if tuple(meta["feature_names"]) != FEATURES:
            raise ValueError("saved model was trained on a different feature set")
        return cls(
            booster=lgb.Booster(model_file=str(d / "model.txt")),
            threshold=float(meta["threshold"]),
            cost=CostModel(**meta["cost"]),
        )
