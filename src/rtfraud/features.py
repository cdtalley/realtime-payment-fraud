"""Streaming feature computation shared by training and serving.

One class, :class:`FeatureEngine`, produces every model feature. Offline training
replays the historical stream through it in time order; the online API calls the
same two methods per request. Because there is a single code path, training and
serving features cannot drift apart. ``tests/test_parity.py`` and the benchmark
both check that they are identical.

The contract for each event is **compute, then update**: features describe what
was known *before* the transaction arrived, so a transaction never sees itself.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from rtfraud.store import InMemoryStore, State, Store

HOUR = 3_600.0
DAY = 86_400.0
NEVER_SECONDS = 30 * DAY  # value for "no previous transaction"

FEATURES: tuple[str, ...] = (
    "amount",
    "log_amount",
    "hour_of_day",
    "merchant_category",
    # velocity windows
    "card_txn_1h",
    "card_txn_24h",
    "card_amount_24h",
    "account_txn_24h",
    "device_txn_1h",
    "secs_since_card_txn",
    # behavioural baselines
    "card_txn_total",
    "card_amount_zscore",
    "account_txn_total",
    "device_new_for_account",
    "account_distinct_devices",
    "card_distinct_devices",
    # merchant aggregates
    "merchant_txn_24h",
    "amount_to_merchant_mean",
    # graph features over the account-card-device graph
    "device_distinct_accounts",
    "device_distinct_cards",
    "component_size",
)


@dataclass(frozen=True)
class Transaction:
    """One authorization request, as the scoring service sees it."""

    txn_id: int
    ts: float
    account_id: int
    card_id: int
    device_id: int
    merchant_id: int
    merchant_category: int
    amount: float


def _window(events: list[list[float]], now: float, span: float) -> list[list[float]]:
    cutoff = now - span
    return [e for e in events if e[0] > cutoff]


class FeatureEngine:
    """Point-in-time feature engine over a pluggable :class:`Store`.

    State per entity is a small dict, so an in-memory dict and Redis behave the same.
    Velocity windows keep only the last 24 hours of events per key. Graph features
    use an incremental union-find (by size) over ``a:<account>``, ``c:<card>`` and
    ``d:<device>`` nodes, which is how fraud rings show up: stolen cards and mule
    accounts collapse into one large connected component through shared devices.
    """

    def __init__(self, store: Store | None = None) -> None:
        self.store: Store = store if store is not None else InMemoryStore()

    # ------------------------------------------------------------------ graph
    def _find(self, node: str, compress: bool = False) -> tuple[str, int]:
        path: list[str] = []
        cur = node
        state = self.store.get("uf:" + cur)
        if state is None:
            return node, 1
        while state["p"] != cur:
            path.append(cur)
            cur = state["p"]
            state = self.store.get("uf:" + cur)
            assert state is not None
        if compress:
            for n in path:
                s = self.store.get("uf:" + n)
                assert s is not None
                if s["p"] != cur:
                    s["p"] = cur
                    self.store.put("uf:" + n, s)
        return cur, int(state["s"])

    def _union(self, a: str, b: str) -> None:
        ra, sa = self._find(a, compress=True)
        rb, sb = self._find(b, compress=True)
        for root, size in ((ra, sa), (rb, sb)):
            if self.store.get("uf:" + root) is None:
                self.store.put("uf:" + root, {"p": root, "s": size})
        if ra == rb:
            return
        if sa < sb:
            ra, rb, sa, sb = rb, ra, sb, sa
        self.store.put("uf:" + rb, {"p": ra, "s": sb})
        self.store.put("uf:" + ra, {"p": ra, "s": sa + sb})

    def component_size(self, txn: Transaction) -> int:
        """Size of the union of the components this transaction would touch."""
        roots: dict[str, int] = {}
        for node in (f"a:{txn.account_id}", f"c:{txn.card_id}", f"d:{txn.device_id}"):
            root, size = self._find(node)
            roots[root] = size
        return sum(roots.values())

    # --------------------------------------------------------------- features
    def compute(self, txn: Transaction) -> dict[str, float]:
        """Features for ``txn`` from state strictly before it. Read-only."""
        now = txn.ts
        card: State = self.store.get(f"card:{txn.card_id}") or {}
        acct: State = self.store.get(f"acct:{txn.account_id}") or {}
        dev: State = self.store.get(f"dev:{txn.device_id}") or {}
        merch: State = self.store.get(f"merch:{txn.merchant_id}") or {}

        card_24h = _window(card.get("w", []), now, DAY)
        card_n = card.get("n", 0)
        if card_n >= 2:
            std = math.sqrt(card["m2"] / (card_n - 1))
            zscore = (txn.amount - card["mean"]) / max(std, 1.0)
        else:
            zscore = 0.0
        merch_n = merch.get("n", 0)
        acct_devs = acct.get("dev", {})

        return {
            "amount": txn.amount,
            "log_amount": math.log1p(txn.amount),
            "hour_of_day": (now % DAY) / HOUR,
            "merchant_category": float(txn.merchant_category),
            "card_txn_1h": float(sum(1 for e in card_24h if e[0] > now - HOUR)),
            "card_txn_24h": float(len(card_24h)),
            "card_amount_24h": float(sum(e[1] for e in card_24h)),
            "account_txn_24h": float(len(_window(acct.get("w", []), now, DAY))),
            "device_txn_1h": float(len(_window(dev.get("w", []), now, HOUR))),
            "secs_since_card_txn": float(now - card["last"]) if card else NEVER_SECONDS,
            "card_txn_total": float(card_n),
            "card_amount_zscore": float(zscore),
            "account_txn_total": float(acct.get("n", 0)),
            "device_new_for_account": float(str(txn.device_id) not in acct_devs),
            "account_distinct_devices": float(len(acct_devs)),
            "card_distinct_devices": float(len(card.get("dev", {}))),
            "merchant_txn_24h": float(len(_window(merch.get("w", []), now, DAY))),
            "amount_to_merchant_mean": txn.amount / merch["mean"] if merch_n else 1.0,
            "device_distinct_accounts": float(len(dev.get("acct", {}))),
            "device_distinct_cards": float(len(dev.get("card", {}))),
            "component_size": float(self.component_size(txn)),
        }

    def update(self, txn: Transaction) -> None:
        """Fold ``txn`` into the online state. Call after scoring."""
        now, amt = txn.ts, txn.amount

        card = self.store.get(f"card:{txn.card_id}") or {"w": [], "n": 0, "mean": 0.0, "m2": 0.0}
        card["w"] = [*_window(card["w"], now, DAY), [now, amt]]
        card["n"] += 1  # Welford running mean / variance of amount
        delta = amt - card["mean"]
        card["mean"] += delta / card["n"]
        card["m2"] += delta * (amt - card["mean"])
        card["last"] = now
        card.setdefault("dev", {})[str(txn.device_id)] = 1
        self.store.put(f"card:{txn.card_id}", card)

        acct = self.store.get(f"acct:{txn.account_id}") or {"w": [], "n": 0, "dev": {}}
        acct["w"] = [*_window(acct["w"], now, DAY), [now]]
        acct["n"] += 1
        acct["dev"][str(txn.device_id)] = 1
        self.store.put(f"acct:{txn.account_id}", acct)

        dev = self.store.get(f"dev:{txn.device_id}") or {"w": [], "acct": {}, "card": {}}
        dev["w"] = [*_window(dev["w"], now, HOUR), [now]]
        dev["acct"][str(txn.account_id)] = 1
        dev["card"][str(txn.card_id)] = 1
        self.store.put(f"dev:{txn.device_id}", dev)

        merch = self.store.get(f"merch:{txn.merchant_id}") or {"w": [], "n": 0, "mean": 0.0}
        merch["w"] = [*_window(merch["w"], now, DAY), [now]]
        merch["n"] += 1
        merch["mean"] += (amt - merch["mean"]) / merch["n"]
        self.store.put(f"merch:{txn.merchant_id}", merch)

        a, c, d = f"a:{txn.account_id}", f"c:{txn.card_id}", f"d:{txn.device_id}"
        self._union(a, c)
        self._union(c, d)

    def process(self, txn: Transaction) -> dict[str, float]:
        """Compute features, then update state. The streaming hot path."""
        feats = self.compute(txn)
        self.update(txn)
        return feats


def iter_transactions(df: pd.DataFrame) -> Iterator[Transaction]:
    """Yield :class:`Transaction` objects from a frame in row order."""
    cols = ["txn_id", "ts", "account_id", "card_id", "device_id", "merchant_id"]
    for row in df[[*cols, "merchant_category", "amount"]].itertuples(index=False):
        yield Transaction(
            txn_id=int(row[0]),
            ts=float(row[1]),
            account_id=int(row[2]),
            card_id=int(row[3]),
            device_id=int(row[4]),
            merchant_id=int(row[5]),
            merchant_category=int(row[6]),
            amount=float(row[7]),
        )


def build_offline_features(
    df: pd.DataFrame, engine: FeatureEngine | None = None
) -> tuple[pd.DataFrame, FeatureEngine]:
    """Replay a time-ordered stream through the engine to get training features.

    Returns the feature matrix (one row per transaction, same index as ``df``) and
    the engine, whose store now holds the online state as of the last event.
    """
    if not df["ts"].is_monotonic_increasing:
        raise ValueError("transactions must be sorted by ts for point-in-time features")
    engine = engine or FeatureEngine()
    rows = [engine.process(t) for t in iter_transactions(df)]
    feats = pd.DataFrame(rows, columns=list(FEATURES), index=df.index)
    return feats.astype(np.float64), engine


def to_vector(features: dict[str, float]) -> np.ndarray:
    """Order a feature dict into the model's column order as a 1 x n array."""
    return np.array([[features[f] for f in FEATURES]], dtype=np.float64)
