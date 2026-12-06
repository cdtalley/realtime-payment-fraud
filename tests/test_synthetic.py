from __future__ import annotations

import numpy as np
import pandas as pd

from rtfraud.synthetic import COLUMNS, generate_transactions
from tests.conftest import SMALL


def test_schema_and_ordering(small_df: pd.DataFrame) -> None:
    assert tuple(small_df.columns) == COLUMNS
    assert small_df["ts"].is_monotonic_increasing
    assert small_df["txn_id"].is_unique
    assert (small_df["amount"] > 0).all()


def test_deterministic_for_seed() -> None:
    a = generate_transactions(SMALL)
    b = generate_transactions(SMALL)
    pd.testing.assert_frame_equal(a, b)


def test_fraud_mix_is_realistic(small_df: pd.DataFrame) -> None:
    rate = small_df["is_fraud"].mean()
    assert 0.005 < rate < 0.05
    assert set(small_df.loc[small_df["is_fraud"] == 1, "fraud_type"]) == {"ring", "ato"}


def test_chargebacks_arrive_after_the_transaction(small_df: pd.DataFrame) -> None:
    cb = small_df.dropna(subset=["chargeback_ts"])
    assert (cb["chargeback_ts"] > cb["ts"]).all()
    fraud = small_df[small_df["is_fraud"] == 1]
    # most fraud is eventually disputed, but not all of it
    reported = fraud["chargeback_ts"].notna().mean()
    assert 0.8 < reported < 1.0
    delay_days = (cb["chargeback_ts"] - cb["ts"]) / 86_400
    assert delay_days.median() > 3


def test_rings_share_devices_across_cards(small_df: pd.DataFrame) -> None:
    ring = small_df[small_df["fraud_type"] == "ring"]
    cards_per_device = ring.groupby("device_id")["card_id"].nunique()
    assert cards_per_device.max() >= 3


def test_ato_uses_a_device_the_account_never_used(small_df: pd.DataFrame) -> None:
    legit = small_df[small_df["fraud_type"] == "none"]
    ato = small_df[small_df["fraud_type"] == "ato"]
    known = set(zip(legit["account_id"], legit["device_id"], strict=True))
    pairs = list(zip(ato["account_id"], ato["device_id"], strict=True))
    assert np.mean([p not in known for p in pairs]) == 1.0
