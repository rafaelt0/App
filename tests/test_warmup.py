"""Warm-up ordering: the heatmap never waits behind US equities, macro caches prime."""

import datetime
import threading
import time

import pandas as pd
import pytest

from backend import warmup


def _noop(*args, **kwargs):
    return None


@pytest.fixture
def quiet_providers(monkeypatch):
    """Neutralize every warm-up task except the ones each test inspects."""
    for name in ("market_strip", "get_liquidity_by_ticker", "get_fii_market_data", "_market_headlines",
                 "get_treasury_history", "get_selic_rate", "get_benchmark_prices", "get_sector_peers",
                 "get_us_market_data", "get_universe_changes"):
        monkeypatch.setattr(warmup, name, _noop, raising=False)
    monkeypatch.setattr(warmup, "get_listed_stocks", lambda: pd.DataFrame({"Ticker": ["AAA3", "BBB4"]}))
    return monkeypatch


def _wait_for(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_universe_changes_do_not_wait_behind_us_market_data(quiet_providers):
    blocked, released = threading.Event(), threading.Event()
    finished = []

    def us_market_data():
        blocked.set()
        released.wait(15)
        finished.append("us")

    def universe_changes(tickers):
        finished.append(("changes", tuple(tickers)))

    quiet_providers.setattr(warmup, "get_us_market_data", us_market_data)
    quiet_providers.setattr(warmup, "get_universe_changes", universe_changes)

    runner = threading.Thread(target=warmup.warm, name="warm-test")
    runner.start()
    try:
        assert blocked.wait(10)
        assert _wait_for(lambda: ("changes", ("AAA3", "BBB4")) in finished)
    finally:
        released.set()
        runner.join(15)
    assert not runner.is_alive()
    assert "us" in finished


def test_warm_prewarms_selic_benchmark_and_sector_peers(quiet_providers):
    calls = []

    def benchmark(start):
        calls.append(("benchmark", start))

    quiet_providers.setattr(warmup, "get_selic_rate", lambda: calls.append(("selic", None)))
    quiet_providers.setattr(warmup, "get_benchmark_prices", benchmark)
    quiet_providers.setattr(warmup, "get_sector_peers", lambda: calls.append(("peers", None)))

    warmup.warm()

    names = [name for name, _ in calls]
    assert sorted(names) == ["benchmark", "peers", "selic"]
    start = next(value for name, value in calls if name == "benchmark")
    assert isinstance(start, datetime.date)
    assert 700 <= (datetime.date.today() - start).days <= 760


def test_every_warm_task_runs_even_when_one_provider_fails(quiet_providers):
    calls, guard = [], threading.Lock()

    def record(name):
        with guard:
            calls.append(name)

    for name in ("market_strip", "get_liquidity_by_ticker", "get_fii_market_data", "_market_headlines",
                 "get_treasury_history", "get_selic_rate", "get_benchmark_prices", "get_sector_peers",
                 "get_universe_changes"):
        quiet_providers.setattr(warmup, name, lambda *args, name=name: record(name))

    def failing():
        raise RuntimeError("provider down")

    quiet_providers.setattr(warmup, "get_us_market_data", failing)

    warmup.warm()

    assert set(calls) == {"market_strip", "get_liquidity_by_ticker", "get_fii_market_data", "_market_headlines",
                          "get_treasury_history", "get_selic_rate", "get_benchmark_prices", "get_sector_peers",
                          "get_universe_changes"}
    assert all(not thread.name.startswith("warm-") for thread in threading.enumerate())
