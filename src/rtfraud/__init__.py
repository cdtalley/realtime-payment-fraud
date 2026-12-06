"""Real-time payment fraud scoring: streaming features, graph signals, cost-based decisions."""

from rtfraud.decision import CostModel, PolicyOutcome, choose_threshold, evaluate_policy
from rtfraud.features import FEATURES, FeatureEngine, Transaction, build_offline_features
from rtfraud.model import FraudModel, SplitConfig, TrainConfig, observed_labels, time_split
from rtfraud.store import InMemoryStore, RedisStore, Store
from rtfraud.synthetic import SimConfig, generate_transactions

__all__ = [
    "FEATURES",
    "CostModel",
    "FeatureEngine",
    "FraudModel",
    "InMemoryStore",
    "PolicyOutcome",
    "RedisStore",
    "SimConfig",
    "SplitConfig",
    "Store",
    "TrainConfig",
    "Transaction",
    "build_offline_features",
    "choose_threshold",
    "evaluate_policy",
    "generate_transactions",
    "observed_labels",
    "time_split",
]
__version__ = "0.1.0"
