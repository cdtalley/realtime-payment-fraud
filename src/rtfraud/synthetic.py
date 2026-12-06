"""Synthetic card-not-present transaction stream with realistic fraud patterns.

Nothing here is real customer data. The generator plants three things that make
payment fraud hard in production:

* **Fraud rings**: a few devices and mule accounts cycling through many stolen
  cards, often starting with small card-testing charges.
* **Account takeover (ATO)**: a fraudster logs into a real customer's account from
  a new device and spends fast on the customer's own cards.
* **Delayed labels**: fraud is only confirmed when the cardholder files a
  chargeback, days or weeks later, and some fraud is never reported at all.

Legitimate traffic includes the hard negatives that keep simple rules honest:
new customers, shared household devices, customers switching phones, and large
one-off purchases.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DAY = 86_400.0
HOUR = 3_600.0

CATEGORIES: tuple[str, ...] = (
    "grocery",
    "restaurants",
    "fuel",
    "retail",
    "travel",
    "electronics",
    "digital_goods",
    "gift_cards",
)
CATEGORY_MEDIAN_USD = np.array([45.0, 30.0, 40.0, 70.0, 320.0, 240.0, 25.0, 100.0])
LEGIT_CATEGORY_P = np.array([0.25, 0.22, 0.15, 0.18, 0.03, 0.05, 0.09, 0.03])
RISKY_CATEGORIES = np.array([5, 6, 7])  # electronics, digital_goods, gift_cards

# Probability of a legitimate purchase by hour of day (shopping peaks mid-day/evening).
_HOUR_WEIGHTS = np.array(
    [1, 0.6, 0.4, 0.3, 0.3, 0.5, 1, 2, 3, 3.5, 4, 4.5, 5, 4.5, 4, 4, 4.5, 5, 5.5, 5, 4, 3, 2, 1.5]
)
HOUR_P = _HOUR_WEIGHTS / _HOUR_WEIGHTS.sum()

COLUMNS: tuple[str, ...] = (
    "txn_id",
    "ts",
    "account_id",
    "card_id",
    "device_id",
    "merchant_id",
    "merchant_category",
    "amount",
    "is_fraud",
    "fraud_type",
    "chargeback_ts",
)


@dataclass(frozen=True)
class SimConfig:
    """Knobs for the synthetic stream. Defaults produce roughly 110k transactions."""

    n_accounts: int = 6_000
    n_merchants: int = 300
    days: int = 60
    legit_rate_per_day: float = 0.45
    n_rings: int = 30
    n_ato: int = 250
    chargeback_median_days: float = 9.0
    chargeback_sigma: float = 0.7
    unreported_fraud_rate: float = 0.08
    friendly_fraud_rate: float = 0.001
    household_share_rate: float = 0.05
    new_device_rate: float = 0.015
    seed: int = 42

    @classmethod
    def scaled(cls, n_accounts: int, seed: int = 42) -> SimConfig:
        """Default mix of fraud rings and takeovers, scaled to ``n_accounts``."""
        ratio = n_accounts / cls.n_accounts
        return cls(
            n_accounts=n_accounts,
            n_merchants=max(len(CATEGORIES), round(cls.n_merchants * ratio)),
            n_rings=max(1, round(cls.n_rings * ratio)),
            n_ato=max(1, round(cls.n_ato * ratio)),
            seed=seed,
        )


class _Ids:
    """Monotonic id allocator so new devices/accounts never collide with existing ones."""

    def __init__(self, start: int) -> None:
        self._next = start

    def take(self, n: int = 1) -> np.ndarray:
        out = np.arange(self._next, self._next + n)
        self._next += n
        return out


def _times(rng: np.random.Generator, n: int, start_day: float, end_day: float) -> np.ndarray:
    days = rng.integers(np.floor(start_day), np.ceil(end_day), size=n).astype(float)
    hours = rng.choice(24, size=n, p=HOUR_P)
    secs = days * DAY + hours * HOUR + rng.uniform(0, HOUR, size=n)
    return np.clip(secs, start_day * DAY, end_day * DAY - 1)


def generate_transactions(cfg: SimConfig | None = None) -> pd.DataFrame:
    """Generate a time-ordered transaction stream with ground truth and chargeback times.

    ``is_fraud`` is ground truth, only knowable because the data is synthetic.
    ``chargeback_ts`` is when the label becomes visible to the business (NaN if the
    transaction is never disputed). Training code must only use chargebacks that
    happened before its training date.
    """
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    horizon = cfg.days * DAY

    n_m = cfg.n_merchants
    merchant_cat = rng.choice(len(CATEGORIES), size=n_m, p=LEGIT_CATEGORY_P)
    # Make sure every category has merchants, so fraudsters can always find one.
    merchant_cat[: len(CATEGORIES)] = np.arange(len(CATEGORIES))
    merchant_mult = rng.lognormal(0.0, 0.25, size=n_m)
    merchants_by_cat = [np.flatnonzero(merchant_cat == c) for c in range(len(CATEGORIES))]

    def pick_merchants(cats: np.ndarray) -> np.ndarray:
        out = np.empty(len(cats), dtype=np.int64)
        for c in np.unique(cats):
            mask = cats == c
            out[mask] = rng.choice(merchants_by_cat[c], size=int(mask.sum()))
        return out

    n_a = cfg.n_accounts
    account_ids = np.arange(n_a)
    card_ids = _Ids(0)
    device_ids = _Ids(0)
    extra_accounts = _Ids(n_a)

    spend = rng.lognormal(0.0, 0.4, size=n_a)
    activity = rng.lognormal(0.0, 0.5, size=n_a)
    # A third of customers sign up during the window, so "new account" is not a fraud tell.
    start_day = np.where(rng.random(n_a) < 0.33, rng.uniform(0, cfg.days - 1, size=n_a), 0.0)
    acct_cards = [card_ids.take(1 + int(rng.random() < 0.3)) for _ in range(n_a)]
    acct_devices = [device_ids.take(1 + int(rng.random() < 0.4)) for _ in range(n_a)]
    # Households: some customers share a device with another customer.
    for a in np.flatnonzero(rng.random(n_a) < cfg.household_share_rate):
        partner = int(rng.integers(n_a))
        if partner != a:
            acct_devices[a] = np.append(acct_devices[a], acct_devices[partner][0])

    frames: list[dict[str, np.ndarray]] = []

    # ---- legitimate traffic -------------------------------------------------
    for a in account_ids:
        span = cfg.days - start_day[a]
        n = rng.poisson(cfg.legit_rate_per_day * activity[a] * span)
        if n == 0:
            continue
        ts = _times(rng, n, start_day[a], cfg.days)
        cats = rng.choice(len(CATEGORIES), size=n, p=LEGIT_CATEGORY_P)
        merch = pick_merchants(cats)
        amount = rng.lognormal(
            np.log(CATEGORY_MEDIAN_USD[cats] * spend[a] * merchant_mult[merch]), 0.6
        )
        devs = acct_devices[a]
        device = np.where(rng.random(n) < 0.85, devs[0], rng.choice(devs, size=n))
        swap = rng.random(n) < cfg.new_device_rate  # customer gets a new phone/laptop
        if swap.any():
            device = device.copy()
            device[swap] = device_ids.take(int(swap.sum()))
        frames.append(
            {
                "ts": ts,
                "account_id": np.full(n, a),
                "card_id": rng.choice(acct_cards[a], size=n),
                "device_id": device,
                "merchant_id": merch,
                "merchant_category": cats,
                "amount": amount,
                "fraud_type": np.full(n, "none", dtype=object),
            }
        )

    # ---- fraud rings: shared devices + mule accounts + stolen cards ----------
    for _ in range(cfg.n_rings):
        ring_devices = device_ids.take(int(rng.integers(2, 5)))
        mules = extra_accounts.take(int(rng.integers(3, 7)))
        victims = rng.choice(n_a, size=int(rng.integers(5, 16)), replace=False)
        ring_start = rng.uniform(1, cfg.days - 3) * DAY
        for v in victims:
            card = rng.choice(acct_cards[v])
            n = int(rng.integers(1, 8))
            burst_start = ring_start + rng.uniform(0, 3 * DAY)
            ts = np.sort(burst_start + rng.uniform(0, 6 * HOUR, size=n))
            cats = np.where(
                rng.random(n) < 0.8,
                rng.choice(RISKY_CATEGORIES, size=n),
                rng.choice(len(CATEGORIES), size=n, p=LEGIT_CATEGORY_P),
            )
            amount = rng.lognormal(np.log(180.0), 0.7, size=n)
            if rng.random() < 0.5:  # card testing: a tiny charge first
                amount[0] = rng.uniform(1.0, 5.0)
            frames.append(
                {
                    "ts": ts,
                    "account_id": rng.choice(mules, size=n),
                    "card_id": np.full(n, card),
                    "device_id": rng.choice(ring_devices, size=n),
                    "merchant_id": pick_merchants(cats),
                    "merchant_category": cats,
                    "amount": amount,
                    "fraud_type": np.full(n, "ring", dtype=object),
                }
            )

    # ---- account takeover: new device on a real account, fast spend ----------
    for v in rng.choice(n_a, size=cfg.n_ato, replace=False):
        n = int(rng.integers(2, 7))
        t0 = rng.uniform(max(start_day[v], 1.0), cfg.days - 0.2) * DAY
        ts = np.sort(t0 + rng.uniform(0, 2 * HOUR, size=n))
        cats = np.where(
            rng.random(n) < 0.7,
            rng.choice(RISKY_CATEGORIES, size=n),
            rng.choice(len(CATEGORIES), size=n, p=LEGIT_CATEGORY_P),
        )
        amount = rng.lognormal(
            np.log(CATEGORY_MEDIAN_USD[cats] * spend[v] * rng.uniform(1.5, 5)), 0.6
        )
        frames.append(
            {
                "ts": ts,
                "account_id": np.full(n, v),
                "card_id": rng.choice(acct_cards[v], size=n),
                "device_id": np.full(n, device_ids.take(1)[0]),
                "merchant_id": pick_merchants(cats),
                "merchant_category": cats,
                "amount": amount,
                "fraud_type": np.full(n, "ato", dtype=object),
            }
        )

    df = pd.DataFrame({k: np.concatenate([f[k] for f in frames]) for k in frames[0]})
    df = df[df["ts"] < horizon].sort_values("ts", kind="stable").reset_index(drop=True)
    df["amount"] = df["amount"].round(2).clip(lower=0.5)
    df["is_fraud"] = (df["fraud_type"] != "none").astype(np.int8)

    # ---- delayed chargebacks --------------------------------------------------
    n = len(df)
    delay = rng.lognormal(np.log(cfg.chargeback_median_days), cfg.chargeback_sigma, size=n) * DAY
    reported = np.where(
        df["is_fraud"].to_numpy() == 1,
        rng.random(n) >= cfg.unreported_fraud_rate,
        rng.random(n) < cfg.friendly_fraud_rate,  # "friendly fraud": a legit buyer disputes
    )
    df["chargeback_ts"] = np.where(reported, df["ts"].to_numpy() + delay, np.nan)
    df.insert(0, "txn_id", np.arange(n))
    for col in ("account_id", "card_id", "device_id", "merchant_id", "merchant_category"):
        df[col] = df[col].astype(np.int64)
    return df[list(COLUMNS)]
