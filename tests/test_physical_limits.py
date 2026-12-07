"""Deterministic, network-free regressions for the physical-limit optimizations."""

from __future__ import annotations

import datetime
import json
import sqlite3
import threading
import time

import numpy as np
import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

from backend import app as app_module
from backend import home as home_module
from backend import market as market_module
from backend import warmup
from utils import cache, http_client, l2_cache, market_strip as strip_module, yahoo_http


def _chart_bytes(symbol: str, days: int = 30) -> bytes:
    index = pd.bdate_range(end=datetime.date(2026, 6, 1), periods=days)
    closes = [round(20.0 + i * 0.1, 4) for i in range(len(index))]
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {"symbol": symbol, "exchangeTimezoneName": "America/Sao_Paulo"},
                    "timestamp": [int(pd.Timestamp(d).tz_localize("UTC").timestamp()) for d in index],
                    "indicators": {
                        "quote": [{"close": closes}],
                        "adjclose": [{"adjclose": closes}],
                    },
                }
            ],
            "error": None,
        }
    }
    return json.dumps(payload).encode("utf-8")


class _BytesResponse:
    def __init__(self, body: bytes, status_code: int = 200):
        self.content = body
        self.status_code = status_code

    def json(self):
        return json.loads(self.content.decode("utf-8"))

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


def test_single_flight_coalesces_concurrent_cold_misses(monkeypatch):
    calls = []
    started = threading.Event()
    release = threading.Event()
    body = _chart_bytes("PETR4.SA")

    def fake_get(url, **kwargs):
        calls.append(url)
        started.set()
        release.wait(5)
        return _BytesResponse(body)

    monkeypatch.setattr(http_client, "http_get", fake_get)
    results = []
    errors = []

    def worker():
        try:
            results.append(
                yahoo_http.fetch_chart_series(
                    "PETR4.SA",
                    start_date=datetime.date(2026, 1, 1),
                    end_date=datetime.date(2026, 6, 1),
                    hedge_delay=None,
                )
            )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    assert started.wait(5)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(5)

    assert not errors
    assert len(results) == 8
    assert len(calls) == 1, f"Expected 1 coalesced upstream call, got {len(calls)}"


def test_hedged_failover_races_alternate_host_when_primary_stalls(monkeypatch):
    monkeypatch.setattr(yahoo_http, "_rate_limit_until", 0.0)
    urls_called = []
    release_primary = threading.Event()
    body = _chart_bytes("VALE3.SA")

    def fake_get(url, **kwargs):
        urls_called.append(url)
        if "query2.finance.yahoo.com" in url:
            release_primary.wait(2.0)
            return _BytesResponse(body)
        return _BytesResponse(body)

    monkeypatch.setattr(http_client, "http_get", fake_get)
    t0 = time.perf_counter()
    try:
        series = yahoo_http.fetch_chart_series(
            "VALE3.SA",
            period="1mo",
            timeout=3.0,
            hedge_delay=0.05,
        )
    finally:
        release_primary.set()
    elapsed = time.perf_counter() - t0

    assert not series.close.empty
    assert elapsed < 0.8, f"Hedged failover should beat stalled primary, took {elapsed:.2f}s"
    assert any("query2" in u for u in urls_called)
    assert any("query1" in u for u in urls_called)


def test_rate_limit_cooldown_disables_hedging(monkeypatch):
    monkeypatch.setattr(yahoo_http, "_rate_limit_until", time.monotonic() + 60.0)
    urls_called = []
    body = _chart_bytes("ITUB4.SA")

    def fake_get(url, **kwargs):
        urls_called.append(url)
        time.sleep(0.06)
        return _BytesResponse(body)

    monkeypatch.setattr(http_client, "http_get", fake_get)
    series = yahoo_http.fetch_chart_series("ITUB4.SA", period="1mo", timeout=2.0, hedge_delay=0.02)
    assert not series.close.empty
    assert len(urls_called) == 1, "Hedging must stay disabled during 429 cooldown"


def test_fetch_spark_quotes_batches_symbols_and_falls_back_for_missing(monkeypatch):
    calls = []
    index = pd.bdate_range(end=datetime.date(2026, 6, 1), periods=5)
    stamps = [int(pd.Timestamp(d).tz_localize("UTC").timestamp()) for d in index]

    spark_payload = {
        "spark": {
            "result": [
                {
                    "symbol": "PETR4.SA",
                    "response": [
                        {
                            "meta": {"symbol": "PETR4.SA", "exchangeTimezoneName": "America/Sao_Paulo"},
                            "timestamp": stamps,
                            "indicators": {"quote": [{"close": [30.0, 30.5, 31.0, 31.5, 32.0]}]},
                        }
                    ],
                }
            ]
        }
    }

    def fake_get(url, params=None, **kwargs):
        calls.append((url, params))
        if "v8/finance/spark" in url:
            return _BytesResponse(json.dumps(spark_payload).encode("utf-8"))
        return _BytesResponse(_chart_bytes("VALE3.SA", days=5))

    monkeypatch.setattr(http_client, "http_get", fake_get)
    frame = yahoo_http.fetch_spark_quotes(["PETR4.SA", "VALE3.SA"], period="5d")

    assert list(frame.columns) == ["PETR4.SA", "VALE3.SA"]
    assert frame["PETR4.SA"].iloc[-1] == pytest.approx(32.0)
    assert frame["VALE3.SA"].notna().any()
    assert any("v8/finance/spark" in u for u, _ in calls)
    assert any("v8/finance/chart/VALE3.SA" in u for u, _ in calls)


def test_l2_ohlcv_auto_migrates_legacy_ohlcv_daily_rows(monkeypatch, tmp_path):
    db_path = tmp_path / "legacy_cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(db_path))
    l2_cache.close_connections()

    # Seed a legacy row-based ohlcv_daily table directly.
    with sqlite3.connect(db_path) as conn:
        conn.executescript(l2_cache._SCHEMA)
        conn.executemany(
            "INSERT INTO ohlcv_daily (symbol, trade_date, close, adj_close) VALUES (?, ?, ?, ?)",
            [
                ("PETR4.SA", "2026-05-04", 35.0, 34.0),
                ("PETR4.SA", "2026-05-05", 36.0, 35.0),
            ],
        )
        now = time.time()
        conn.execute(
            "INSERT INTO ohlcv_meta (symbol, min_date, max_date, last_synced_at, last_full_sync_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("PETR4.SA", "2026-05-04", "2026-05-05", now, now),
        )
        conn.commit()

    series = l2_cache.get_ohlcv_incremental(
        "PETR4.SA",
        start_date=datetime.date(2026, 5, 4),
        end_date=datetime.date(2026, 5, 5),
        auto_adjust=True,
        fresh_ttl=3600,
        fetcher=lambda *a, **k: pytest.fail("migrated legacy rows should not call fetcher"),
    )
    assert list(series.values) == [34.0, 35.0]

    with sqlite3.connect(db_path) as conn:
        blob_count = conn.execute("SELECT COUNT(*) FROM ohlcv_blobs WHERE symbol = 'PETR4.SA'").fetchone()[0]
        legacy_count = conn.execute("SELECT COUNT(*) FROM ohlcv_daily WHERE symbol = 'PETR4.SA'").fetchone()[0]
    assert blob_count == 1
    assert legacy_count == 0
    l2_cache.close_connections()


def test_hot_public_routes_return_etag_and_304_and_invalidate_on_clear(monkeypatch):
    build_calls = {"count": 0}

    @cache.cache_data(ttl=600)
    def fake_changes(tickers):
        build_calls["count"] += 1
        return {
            "session": "2026-06-01",
            "changes": {t: {"day": 0.01 * build_calls["count"], "week": 0.02} for t in tickers},
            "fetched_at": "2026-06-01T18:00:00+00:00",
        }

    monkeypatch.setattr(home_module, "get_listed_stocks", lambda: pd.DataFrame({"Ticker": ["PETR4", "VALE3"]}))
    monkeypatch.setattr(home_module, "get_universe_changes", fake_changes)
    home_module._UNIVERSE_CHANGES_HOT_CACHE.clear()

    with TestClient(app_module.app) as client:
        first = client.get("/api/universe/changes")
        assert first.status_code == 200
        etag = first.headers.get("etag")
        assert etag and etag.startswith('W/"')
        assert build_calls["count"] == 1

        not_modified = client.get("/api/universe/changes", headers={"If-None-Match": etag})
        assert not_modified.status_code == 304
        assert not_modified.headers.get("etag") == etag
        assert "public" in not_modified.headers.get("cache-control", "")
        assert build_calls["count"] == 1

        # Clearing the underlying cache must invalidate the pre-serialized response.
        fake_changes.clear()
        refreshed = client.get("/api/universe/changes", headers={"If-None-Match": etag})
        assert refreshed.status_code == 200
        assert refreshed.headers.get("etag") != etag
        assert build_calls["count"] == 2


def test_prefetch_prices_validates_bounds_and_deduplicates(monkeypatch):
    submitted = []
    monkeypatch.setattr(market_module, "get_listed_stocks", lambda: pd.DataFrame({"Ticker": ["PETR4", "VALE3"]}))
    monkeypatch.setattr(market_module, "_run_prefetch", lambda syms, s, e: submitted.append(syms))
    market_module.reset_prefetch_state()

    headers = {"x-b3lab-request": "1", "origin": "http://localhost:3000"}
    with TestClient(app_module.app) as client:
        # Reject invalid ticker
        bad = client.post("/api/prefetch/prices", json={"tickers": ["INVALID!!!"]}, headers=headers)
        assert bad.status_code == 422

        # Reject > 10 tickers
        too_many = client.post(
            "/api/prefetch/prices",
            json={"tickers": [f"T{i}SA3" for i in range(11)]},
            headers=headers,
        )
        assert too_many.status_code == 422

        # Accept valid ticker and deduplicate immediate repeat
        ok = client.post("/api/prefetch/prices", json={"tickers": ["petr4", "VALE3"]}, headers=headers)
        assert ok.status_code == 202
        data = ok.json()
        assert data["accepted"] == ["PETR4", "VALE3"]
        assert data["queued"] is True

        repeat = client.post("/api/prefetch/prices", json={"tickers": ["PETR4"]}, headers=headers)
        assert repeat.status_code == 202
        assert repeat.json()["accepted"] == []
        assert repeat.json()["skipped"] == ["PETR4"]


def test_liquid_universe_seeder_skips_warm_and_yields_to_live_requests(monkeypatch, tmp_path):
    db_path = tmp_path / "seed_cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(db_path))
    l2_cache.close_connections()
    monkeypatch.setattr(yahoo_http, "_rate_limit_until", 0.0)

    fetched_batches = []

    def fake_fetcher(symbols, *, start_date, end_date=None):
        fetched_batches.append(list(symbols))
        index = pd.bdate_range(start_date, end_date)
        close = pd.DataFrame({s: np.linspace(10.0, 12.0, len(index)) for s in symbols}, index=index)
        return close, close * 0.95, {s: [] for s in symbols}

    # Pre-warm PETR4.SA so the seeder skips it.
    end = datetime.date.today()
    start = end - datetime.timedelta(days=warmup.BENCHMARK_LOOKBACK_DAYS)
    l2_cache.get_ohlcv_incremental(
        ["PETR4.SA"], start_date=start, end_date=end, fetcher=fake_fetcher, fresh_ttl=3600
    )
    fetched_batches.clear()

    busy_checks = {"remaining": 1}

    def yield_check():
        if busy_checks["remaining"] > 0:
            busy_checks["remaining"] -= 1
            return True
        return False

    monkeypatch.setattr(warmup, "SEED_YIELD_PAUSE_SECONDS", 0.01)
    stopping = threading.Event()
    summary = warmup.seed_liquid_universe(
        stopping,
        symbols=["PETR4.SA", "VALE3.SA", "ITUB4.SA", "BBDC4.SA"],
        batch_size=2,
        batch_pause=0.0,
        yield_check=yield_check,
        fetcher=fake_fetcher,
    )

    assert summary["skipped"] == 1
    assert summary["seeded"] == 3
    assert summary["batches"] == 2
    assert fetched_batches == [["ITUB4.SA", "VALE3.SA"], ["BBDC4.SA"]]
    l2_cache.close_connections()
