from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rtfraud.decision import CostModel, choose_threshold, cost_curve, evaluate_policy
from rtfraud.rules import rules_decline


def test_evaluate_policy_dollars() -> None:
    cost = CostModel(chargeback_fee=25, friction_fixed=8, friction_rate=0.0)
    y = np.array([1, 1, 0, 0])
    amount = np.array([100.0, 200.0, 50.0, 70.0])
    out = evaluate_policy(np.array([True, False, True, False]), y, amount, cost)
    assert out.fraud_loss_prevented_usd == pytest.approx(125)
    assert out.fraud_loss_missed_usd == pytest.approx(225)
    assert out.friction_cost_usd == pytest.approx(8)
    assert out.net_savings_usd == pytest.approx(117)
    assert out.recall == 0.5
    assert out.precision == 0.5
    assert out.false_positive_rate == 0.5


def test_threshold_minimizes_total_cost() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(5_000) < 0.02).astype(int)
    scores = np.clip(rng.normal(0.2 + 0.6 * y, 0.15), 0, 1)
    amount = rng.lognormal(4, 0.8, size=y.size)
    cost = CostModel()
    t = choose_threshold(scores, y, amount, cost)
    _grid, totals = cost_curve(scores, y, amount, cost)
    assert totals.min() == pytest.approx(
        cost.fraud_loss(amount)[(scores < t) & (y == 1)].sum()
        + cost.friction(amount)[(scores >= t) & (y == 0)].sum()
    )
    assert totals.min() < totals[0]  # better than declining everything
    assert totals.min() < totals[-1]  # better than approving everything


def test_expensive_friction_raises_the_threshold() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random(5_000) < 0.02).astype(int)
    scores = np.clip(rng.normal(0.2 + 0.5 * y, 0.2), 0, 1)
    amount = rng.lognormal(4, 0.8, size=y.size)
    cheap = choose_threshold(scores, y, amount, CostModel(friction_fixed=1, friction_rate=0))
    dear = choose_threshold(scores, y, amount, CostModel(friction_fixed=60, friction_rate=0.2))
    assert dear > cheap


def test_rules_fire_on_each_condition() -> None:
    base = {
        "card_txn_1h": 0,
        "device_new_for_account": 0,
        "amount": 50.0,
        "device_distinct_accounts": 1,
        "card_amount_zscore": 0.0,
    }
    rows = [
        base,
        {**base, "card_txn_1h": 4},
        {**base, "device_new_for_account": 1, "amount": 600.0},
        {**base, "device_new_for_account": 1, "amount": 100.0},
        {**base, "device_distinct_accounts": 3},
        {**base, "card_amount_zscore": 6.0},
    ]
    assert rules_decline(pd.DataFrame(rows)).tolist() == [False, True, True, False, True, True]
