from __future__ import annotations

import pandas as pd
import pytest

from rtfraud.features import Transaction
from rtfraud.synthetic import SimConfig, generate_transactions

SMALL = SimConfig(n_accounts=600, n_merchants=60, n_rings=8, n_ato=40, seed=7)


@pytest.fixture(scope="session")
def small_df() -> pd.DataFrame:
    return generate_transactions(SMALL)


def txn(
    i: int,
    ts: float,
    *,
    account: int = 1,
    card: int = 10,
    device: int = 100,
    merchant: int = 5,
    category: int = 0,
    amount: float = 50.0,
) -> Transaction:
    return Transaction(i, ts, account, card, device, merchant, category, amount)
