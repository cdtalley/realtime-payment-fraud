from __future__ import annotations

import fakeredis
import pandas as pd
import pytest

from rtfraud.features import (
    FEATURES,
    NEVER_SECONDS,
    FeatureEngine,
    build_offline_features,
)
from rtfraud.store import InMemoryStore, RedisStore
from tests.conftest import txn

H = 3_600.0


def test_first_transaction_sees_empty_history() -> None:
    f = FeatureEngine().process(txn(0, 1_000.0))
    assert set(f) == set(FEATURES)
    assert f["card_txn_24h"] == 0
    assert f["card_txn_total"] == 0
    assert f["secs_since_card_txn"] == NEVER_SECONDS
    assert f["device_new_for_account"] == 1
    assert f["component_size"] == 3  # account, card and device, none seen before


def test_velocity_windows_count_only_recent_events() -> None:
    e = FeatureEngine()
    e.process(txn(0, 0.0, amount=10))
    e.process(txn(1, 0.5 * H, amount=20))
    e.process(txn(2, 23.5 * H, amount=30))
    f = e.compute(txn(3, 24.2 * H, amount=40))
    assert f["card_txn_1h"] == 1  # only the 23.5h event is inside the last hour
    assert f["card_txn_24h"] == 2  # the event at t=0 aged out
    assert f["card_amount_24h"] == pytest.approx(50.0)
    assert f["card_txn_total"] == 3
    assert f["secs_since_card_txn"] == pytest.approx(0.7 * H)


def test_compute_is_read_only_and_excludes_current_event() -> None:
    e = FeatureEngine()
    e.process(txn(0, 0.0))
    first = e.compute(txn(1, 60.0))
    second = e.compute(txn(1, 60.0))
    assert first == second
    assert first["card_txn_total"] == 1


def test_new_device_flag_and_device_degree() -> None:
    e = FeatureEngine()
    e.process(txn(0, 0.0, account=1, device=100))
    assert e.compute(txn(1, 10.0, account=1, device=100))["device_new_for_account"] == 0
    assert e.compute(txn(1, 10.0, account=1, device=200))["device_new_for_account"] == 1
    e.process(txn(2, 20.0, account=2, card=11, device=100))
    e.process(txn(3, 30.0, account=3, card=12, device=100))
    f = e.compute(txn(4, 40.0, account=4, card=13, device=100))
    assert f["device_distinct_accounts"] == 3
    assert f["device_distinct_cards"] == 3


def test_connected_components_merge_through_shared_device() -> None:
    e = FeatureEngine()
    # two unrelated customers
    e.process(txn(0, 0.0, account=1, card=10, device=100))
    e.process(txn(1, 1.0, account=2, card=20, device=200))
    assert e.compute(txn(2, 2.0, account=1, card=10, device=100))["component_size"] == 3
    # a mule account on a ring device uses both cards: both customers, the mule
    # account and the ring device collapse into one component of 8 nodes
    e.process(txn(2, 2.0, account=9, card=10, device=999))
    e.process(txn(3, 3.0, account=9, card=20, device=999))
    assert e.compute(txn(4, 4.0, account=1, card=10, device=100))["component_size"] == 8


def test_zscore_flags_spend_spikes() -> None:
    e = FeatureEngine()
    for i, amt in enumerate([40, 50, 60, 45, 55]):
        e.process(txn(i, i * H, amount=amt))
    assert e.compute(txn(9, 6 * H, amount=52))["card_amount_zscore"] < 1
    assert e.compute(txn(9, 6 * H, amount=500))["card_amount_zscore"] > 20


def test_offline_rejects_unsorted_stream(small_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="sorted"):
        build_offline_features(small_df.iloc[::-1])


def test_redis_store_produces_identical_features(small_df: pd.DataFrame) -> None:
    sample = small_df.iloc[:1500]
    mem, _ = build_offline_features(sample, FeatureEngine(InMemoryStore()))
    redis_engine = FeatureEngine(RedisStore(fakeredis.FakeRedis()))
    red, _ = build_offline_features(sample, redis_engine)
    pd.testing.assert_frame_equal(mem, red)
