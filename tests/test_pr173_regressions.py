"""Behavioral regression tests for defects introduced in PR #173."""

from __future__ import annotations

import datetime
import threading
import time

import httpx
import numpy as np
import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

import backend.app as app_module
import backend.home as home_module
import backend.market as market_module
import backend.warmup as warmup_module
from backend.hot_cache import HotJsonCache
from utils import cache, http_client, l2_cache, yahoo_http


def test_http_get_merges_headers_case_insensitively(monkeypatch):
    captured: dict[str, object] = {}

    class _FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

    class _FakeClient:
        def get(self, url, *, params=None, headers=None, timeout=None):
            captured["headers"] = dict(headers or {})
            return _FakeResponse()

    monkeypatch.setattr(http_client, "HTTP2_AVAILABLE", True)
    monkeypatch.setattr(http_client, "get_h2_client", lambda: _FakeClient())

    http_client.http_get(
        "http://fundamentus.com.br/detalhes.php?papel=PETR4",
        headers={"user-agent": "Mozilla/5.0 Custom"},
    )

    sent = captured["headers"]
    assert isinstance(sent, dict)
    ua_keys = [k for k in sent if k.lower() == "user-agent"]
    assert ua_keys == ["user-agent"]
    assert sent["user-agent"] == "Mozilla/5.0 Custom"


def test_http_get_http2_false_uses_session_even_when_h2_is_default(monkeypatch):
    calls = []

    class _Response:
        def raise_for_status(self):
            return None

    response = _Response()

    class _Session:
        def get(self, url, **kwargs):
            calls.append((url, kwargs))
            return response

    session = _Session()
    fake_get_session = lambda: session
    monkeypatch.setattr(http_client, "get_session", fake_get_session)
    monkeypatch.setattr(http_client, "_DEFAULT_GET_SESSION", fake_get_session)
    monkeypatch.setattr(http_client, "get_h2_client", lambda: pytest.fail("unexpected HTTP/2 client"))

    result = http_client.http_get(
        "https://fundamentus.com.br/detalhes.php",
        params={"papel": "PETR4"},
        headers={"User-Agent": "test"},
        timeout=20,
        http2=False,
    )

    assert result is response
    assert len(calls) == 1
    assert calls[0][0] == "https://fundamentus.com.br/detalhes.php"
    assert calls[0][1]["params"] == {"papel": "PETR4"}
    assert calls[0][1]["timeout"] == 20


@pytest.mark.parametrize(
    ("exc_factory", "expected_type"),
    [
        (lambda: httpx.ConnectTimeout("connect timed out"), requests.Timeout),
        (lambda: httpx.ReadTimeout("read timed out"), requests.Timeout),
        (lambda: httpx.ConnectError("connection refused"), requests.ConnectionError),
        (lambda: httpx.ReadError("socket reset"), requests.RequestException),
    ],
)
def test_http_get_translates_httpx_transport_errors_to_requests(
    monkeypatch, exc_factory, expected_type
):
    class _FailingClient:
        def get(self, url, *, params=None, headers=None, timeout=None):
            raise exc_factory()

    monkeypatch.setattr(http_client, "HTTP2_AVAILABLE", True)
    monkeypatch.setattr(http_client, "get_h2_client", lambda: _FailingClient())

    with pytest.raises(expected_type):
        http_client.http_get("https://example.com/resource", timeout=(1.0, 2.0))


def test_legacy_migration_preserves_concurrent_blob_write(tmp_path, monkeypatch):
    db_file = tmp_path / "cache.db"
    monkeypatch.setattr(l2_cache, "database_path", lambda: db_file)
    l2_cache.close_connections()

    d1 = datetime.date(2026, 1, 2)
    d2 = datetime.date(2026, 1, 3)

    with l2_cache._connection() as conn:
        assert conn is not None
        with conn:
            conn.execute(
                "INSERT INTO ohlcv_daily (symbol, trade_date, close, adj_close) VALUES (?, ?, ?, ?)",
                ("PETR4.SA", d1.isoformat(), 30.0, 30.0),
            )
            # A concurrent refresh writes Jan 3 into ohlcv_blobs before migration finishes.
            day_idx = np.array([(d2 - l2_cache._EPOCH_DATE).days], dtype="<i8")
            vals = np.array([31.5], dtype="<f8")
            l2_cache._write_blob(conn, "PETR4.SA", day_idx, vals, vals)

    with l2_cache._connection() as conn:
        assert conn is not None
        l2_cache._migrate_legacy_symbols(conn, ["PETR4.SA"])

    with l2_cache._connection() as conn:
        assert conn is not None
        days, closes, _ = l2_cache._read_blob_full(conn, "PETR4.SA")
        remaining_legacy = conn.execute(
            "SELECT COUNT(*) FROM ohlcv_daily WHERE symbol = ?", ("PETR4.SA",)
        ).fetchone()[0]
    stored_dates = [l2_cache._EPOCH_DATE + datetime.timedelta(days=int(d)) for d in days]
    assert remaining_legacy == 0
    assert d2 in stored_dates
    assert d1 in stored_dates
    assert closes[stored_dates.index(d2)] == pytest.approx(31.5)


def test_hot_cache_rejects_stale_concurrent_build():
    version = {"v": 1}

    class _Provider:
        def version(self):
            return version["v"]

    provider = _Provider()
    hot = HotJsonCache(max_age=60.0)

    slow_entered = threading.Event()
    allow_slow_finish = threading.Event()

    def slow_build():
        slow_entered.set()
        allow_slow_finish.wait(timeout=5.0)
        return {"value": "stale"}

    def fast_build():
        version["v"] = 2
        return {"value": "fresh"}

    slow_thread = threading.Thread(
        target=lambda: hot.respond(None, providers=(provider,), build=slow_build)
    )
    slow_thread.start()
    assert slow_entered.wait(timeout=5.0)

    resp_fast = hot.respond(None, providers=(provider,), build=fast_build)
    assert b'"fresh"' in resp_fast.body

    allow_slow_finish.set()
    slow_thread.join(timeout=5.0)

    # Subsequent warm hit must still serve "fresh", never overwritten by "stale".
    resp_after = hot.respond(
        None,
        providers=(provider,),
        build=lambda: (_ for _ in ()).throw(AssertionError("should be warm hit")),
    )
    assert b'"fresh"' in resp_after.body


def test_universe_changes_invalidates_when_listed_stocks_cache_clears(monkeypatch):
    calls = {"listed": 0, "changes": 0}

    @cache.cache_data(ttl=300)
    def fake_listed():
        calls["listed"] += 1
        ticker = "PETR4" if calls["listed"] == 1 else "VALE3"
        return pd.DataFrame({"Ticker": [ticker]})

    @cache.cache_data(ttl=300)
    def fake_changes(tickers):
        calls["changes"] += 1
        return {"changes": {t: 0.01 for t in tickers}}

    monkeypatch.setattr(home_module, "get_listed_stocks", fake_listed)
    monkeypatch.setattr(home_module, "get_universe_changes", fake_changes)
    home_module._UNIVERSE_CHANGES_HOT_CACHE.clear()

    client = TestClient(app_module.app)
    r1 = client.get("/api/universe/changes")
    assert r1.status_code == 200
    assert "PETR4" in r1.json()["changes"]

    fake_listed.clear()
    r2 = client.get("/api/universe/changes")
    assert r2.status_code == 200
    assert "VALE3" in r2.json()["changes"]


def test_yahoo_inflight_coalescing_respects_caller_timeout(monkeypatch):
    leader_started = threading.Event()
    release_leader = threading.Event()

    def slow_uncached(symbol, params, interval, timeout, hedge_delay=None):
        leader_started.set()
        release_leader.wait(timeout=5.0)
        idx = pd.DatetimeIndex([datetime.date(2026, 1, 2)])
        return yahoo_http.ChartSeries(
            symbol=symbol,
            close=pd.Series([10.0], index=idx),
            adj_close=pd.Series([10.0], index=idx),
            event_dates=[],
        )

    monkeypatch.setattr(yahoo_http, "_fetch_chart_uncached", slow_uncached)

    leader = threading.Thread(
        target=lambda: yahoo_http.fetch_chart_series("PETR4.SA", period="1mo", timeout=5.0)
    )
    leader.start()
    assert leader_started.wait(timeout=5.0)

    t0 = time.monotonic()
    with pytest.raises(yahoo_http.YahooChartError):
        yahoo_http.fetch_chart_series("PETR4.SA", period="1mo", timeout=0.05)
    elapsed = time.monotonic() - t0

    release_leader.set()
    leader.join(timeout=5.0)
    assert elapsed < 1.0


def test_prefetch_skips_fixed_income_and_disabled_l2(monkeypatch):
    submitted: list[tuple] = []

    class _FakePool:
        def submit(self, fn, symbols, start_date, end_date):
            submitted.append(symbols)

    monkeypatch.setattr(market_module, "_prefetch_pool", _FakePool())
    monkeypatch.setattr(
        market_module,
        "get_listed_stocks",
        lambda: pd.DataFrame({"Ticker": ["PETR4", "VALE3"]}),
    )
    market_module.reset_prefetch_state()

    client = TestClient(app_module.app)
    headers = {"x-b3lab-request": "1", "origin": "http://localhost:3000"}

    # 1. With L2 enabled, fixed-income/Tesouro assets must be skipped.
    monkeypatch.setattr(l2_cache, "database_path", lambda: "/tmp/fake-l2.db")
    resp = client.post(
        "/api/prefetch/prices",
        json={"tickers": ["CDI", "TESOURO-SELIC", "PETR4"]},
        headers=headers,
    )
    assert resp.status_code == 202
    data = resp.json()
    assert data["accepted"] == ["PETR4"]
    assert set(data["skipped"]) == {"CDI", "TESOURO-SELIC"}
    assert submitted == [("PETR4.SA",)]

    # 2. With L2 disabled, nothing should be queued or downloaded.
    submitted.clear()
    market_module.reset_prefetch_state()
    monkeypatch.setattr(l2_cache, "database_path", lambda: None)
    resp2 = client.post(
        "/api/prefetch/prices",
        json={"tickers": ["VALE3"]},
        headers=headers,
    )
    assert resp2.status_code == 202
    assert resp2.json()["queued"] is False
    assert submitted == []


def test_warmup_sorts_fiis_by_liq2m(monkeypatch):
    monkeypatch.setattr(warmup_module, "get_liquidity_by_ticker", lambda: pd.Series(dtype=float))
    monkeypatch.setattr(warmup_module, "get_listed_stocks", lambda: pd.DataFrame({"Ticker": []}))
    monkeypatch.setattr(
        warmup_module,
        "get_fii_market_data",
        lambda: pd.DataFrame(
            {
                "Ticker": ["LOW11", "HIGH11", "MID11"],
                "liq2m": [100_000.0, 5_000_000.0, 900_000.0],
            }
        ),
    )

    symbols = warmup_module._liquid_seed_symbols()
    assert symbols[:3] == ["HIGH11.SA", "MID11.SA", "LOW11.SA"]


def test_public_route_increments_live_requests_counter(monkeypatch):
    observed: list[bool] = []

    def fake_strip():
        observed.append(app_module.live_request_active())
        return {"items": [], "fetched_at": "2026-01-01T00:00:00Z"}

    monkeypatch.setattr(market_module, "market_strip", fake_strip)
    market_module._STRIP_HOT_CACHE.clear()

    client = TestClient(app_module.app)
    resp = client.get("/api/market/strip")
    assert resp.status_code == 200
    assert observed == [True]
    assert app_module.live_request_active() is False
