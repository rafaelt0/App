"""Warm-up hydrates persisted L2 entries after a restart instead of refetching."""

import sqlite3
import threading
import time

import pytest

from backend import warmup
from utils import cache, l2_cache


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


@pytest.fixture(autouse=True)
def isolate_l2(tmp_path, monkeypatch):
    path = tmp_path / "cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(path))
    l2_cache.close_connections()
    yield path
    l2_cache.close_connections()
    cache.clear_all()


@pytest.fixture
def quiet_providers(monkeypatch):
    """Neutralize every warm-up group except the one each test wires in."""
    for name in ("market_strip", "get_liquidity_by_ticker", "get_fii_market_data", "_market_headlines",
                 "get_treasury_history", "get_selic_rate", "get_benchmark_prices", "get_sector_peers",
                 "get_us_market_data", "get_universe_changes"):
        monkeypatch.setattr(warmup, name, lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(warmup, "get_listed_stocks", lambda: {"Ticker": ["PETR4"]})
    return monkeypatch


def test_warmup_hydrates_a_fresh_l2_entry_without_touching_the_provider(quiet_providers):
    calls = []

    @cache.cache_data(ttl=600, stale=600, persist=True, namespace="warmup-l2-fresh")
    def shared_group():
        calls.append("provider")
        time.sleep(0.2)  # any upstream call would blow the 100 ms budget
        return {"tickers": ["PETR4", "VALE3"], "rows": 730}

    assert shared_group()["rows"] == 730
    assert calls == ["provider"]
    assert shared_group.peek() is not None

    cache.clear_all()  # simulated process restart: L1 is gone, L2 is not
    assert shared_group.peek() is None

    quiet_providers.setattr(warmup, "get_us_market_data", shared_group)
    started = time.perf_counter()
    warmup.warm()
    elapsed_ms = (time.perf_counter() - started) * 1000

    assert elapsed_ms < 100, f"warm-up took {elapsed_ms:.0f} ms with a populated L2"
    assert calls == ["provider"], "a fresh L2 entry must never reach the provider"
    assert shared_group.peek() is not None, "warm-up must leave the entry in L1"


def test_warmup_serves_a_stale_l2_entry_and_revalidates_in_the_background(quiet_providers, isolate_l2):
    gate = threading.Event()
    calls = []
    refreshed = threading.Event()

    @cache.cache_data(ttl=10, stale=600, persist=True, namespace="warmup-l2-stale")
    def shared_group():
        calls.append(len(calls) + 1)
        if len(calls) > 1:
            refreshed.set()
            gate.wait(5)  # keep the refresh off warm()'s critical path
        return {"version": len(calls), "rows": 730}

    assert shared_group()["version"] == 1
    assert shared_group()["version"] == 1

    # Age the persisted entry past ttl while keeping it inside the stale window.
    with sqlite3.connect(isolate_l2) as conn:
        conn.execute(
            "UPDATE kv_cache SET fetched_at = ? WHERE namespace = ?",
            (time.time() - 20, "warmup-l2-stale"),
        )
        conn.commit()

    cache.clear_all()
    quiet_providers.setattr(warmup, "get_us_market_data", shared_group)
    started = time.perf_counter()
    warmup.warm()
    elapsed_ms = (time.perf_counter() - started) * 1000

    assert elapsed_ms < 100, f"a stale L2 entry must answer immediately, took {elapsed_ms:.0f} ms"
    assert _wait_for(refreshed.is_set), "the stale entry must trigger one background refresh"
    assert len(calls) == 2, "exactly one background recompute, never one per reader"
    assert shared_group.freshness()["stale"] is True

    gate.set()
    for thread in threading.enumerate():
        if thread.name.startswith("refresh-"):
            thread.join(5)
    assert shared_group()["version"] == 2
