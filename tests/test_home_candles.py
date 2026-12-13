"""Daily OHLC candles for the Home Histórico chart: parsing, ranges, failures and the owned route."""

import datetime as dt

import pandas as pd
import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import home
from backend.state import SessionState
from utils import home_candles

BRT = dt.timezone(dt.timedelta(hours=-3))


def _stamp(day: str, hour: int = 10, zone=BRT) -> int:
    """Yahoo daily stamps mark the session open in exchange time."""
    return int(dt.datetime.fromisoformat(day).replace(hour=hour, tzinfo=zone).timestamp())


def _payload(rows, *, currency="BRL", zone="America/Sao_Paulo", tz=BRT, hour=10):
    days = [row[0] for row in rows]
    column = lambda index: [row[index] for row in rows]
    return {"chart": {"result": [{
        "meta": {"currency": currency, "exchangeTimezoneName": zone},
        "timestamp": [_stamp(day, hour, tz) for day in days],
        "indicators": {
            "quote": [{"open": column(1), "high": column(2), "low": column(3), "close": column(4)}],
            "adjclose": [{"adjclose": [value * 0.9 if value else value for value in column(4)]}],
        },
    }], "error": None}}


class Response:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    home_candles.clear_candle_cache()
    # No test may reach yfinance unless it opts in.
    monkeypatch.setattr(home_candles, "_yfinance_history", lambda symbol, start: pytest.fail("unexpected yfinance call"))
    yield
    home_candles.clear_candle_cache()


def serve(monkeypatch, *responses):
    calls = []
    queue = list(responses)

    def fake_get(url, params=None, timeout=None):
        calls.append((url, dict(params or {})))
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        item.raise_for_status()  # http_client.http_get raises on non-2xx
        return item

    monkeypatch.setattr(home_candles.http_client, "http_get", fake_get)
    return calls


def test_candles_are_unadjusted_exchange_dated_sorted_and_clean(monkeypatch):
    rows = [
        ("2026-12-10", 47.0, 48.0, 46.5, 47.48),
        ("2026-12-08", 45.0, 46.0, 44.0, 45.5),
        ("2026-12-09", 45.5, 47.2, 45.1, 47.0),
        ("2026-12-07", None, 46.0, 44.0, 45.0),        # missing open: not a candle
        ("2026-12-04", 44.0, 43.0, 42.0, 43.5),        # high below close: corrupt
        ("2026-12-03", 0.0, 0.0, 0.0, 0.0),            # zero prices: not a session
    ]
    serve(monkeypatch, Response(_payload(rows)))

    result = home_candles.get_home_candles("WEGE3", "WEGE3.SA", 3)

    assert result["status"] == "ok"
    assert result["ticker"] == "WEGE3"
    assert result["currency"] == "BRL"
    assert result["source"] == "Yahoo Finance"
    assert result["months"] == 3
    # Raw quote OHLC, never the adjusted close; dates follow the exchange calendar.
    assert result["bars"] == [
        {"date": "2026-12-08", "open": 45.0, "high": 46.0, "low": 44.0, "close": 45.5},
        {"date": "2026-12-09", "open": 45.5, "high": 47.2, "low": 45.1, "close": 47.0},
        {"date": "2026-12-10", "open": 47.0, "high": 48.0, "low": 46.5, "close": 47.48},
    ]


def test_us_session_date_uses_new_york_time_not_utc(monkeypatch):
    # 09:30 New York on 11 Dec is already 11 Dec in UTC, but 20:00 would cross midnight UTC.
    new_york = dt.timezone(dt.timedelta(hours=-5))
    serve(monkeypatch, Response(_payload([("2026-12-11", 10, 11, 9, 10.5)], currency="USD",
                                         zone="America/New_York", tz=new_york, hour=20)))

    result = home_candles.get_home_candles("AAPL", "AAPL", 1)

    assert [bar["date"] for bar in result["bars"]] == ["2026-12-11"]
    assert result["currency"] == "USD"


def test_duplicate_session_keeps_the_latest_bar(monkeypatch):
    payload = _payload([("2026-12-10", 47.0, 48.0, 46.5, 47.2), ("2026-12-10", 47.0, 48.5, 46.5, 48.1)])
    serve(monkeypatch, Response(payload))

    bars = home_candles.get_home_candles("WEGE3", "WEGE3.SA", 1)["bars"]

    assert bars == [{"date": "2026-12-10", "open": 47.0, "high": 48.5, "low": 46.5, "close": 48.1}]


@pytest.mark.parametrize(("months", "first"), [(1, "2026-11-11"), (3, "2026-09-11"), (6, "2026-06-11"), (12, "2025-12-11")])
def test_ranges_count_back_from_the_latest_session(monkeypatch, months, first):
    days = pd.bdate_range("2025-11-03", "2026-12-11")
    rows = [(day.date().isoformat(), 10.0, 11.0, 9.0, 10.5) for day in days]
    calls = serve(monkeypatch, Response(_payload(rows)))

    bars = home_candles.get_home_candles("WEGE3", "WEGE3.SA", months)["bars"]

    assert bars[0]["date"] == first
    assert bars[-1]["date"] == "2026-12-11"
    # Every range is a slice of one cached year: switching range never refetches.
    home_candles.get_home_candles("WEGE3", "WEGE3.SA", 12)
    assert len(calls) == 1
    assert calls[0][1]["interval"] == "1d"


def test_unknown_range_is_rejected():
    with pytest.raises(ValueError):
        home_candles.get_home_candles("WEGE3", "WEGE3.SA", 2)


def test_symbol_without_data_is_empty_not_error(monkeypatch):
    not_found = {"chart": {"result": None, "error": {"code": "Not Found", "description": "No data found, symbol may be delisted"}}}
    serve(monkeypatch, Response(not_found, status=404))

    result = home_candles.get_home_candles("XPTO3", "XPTO3.SA", 3)

    assert result["status"] == "empty"
    assert result["bars"] == []


def test_provider_outage_is_error_after_both_hosts_and_fallback(monkeypatch):
    calls = serve(monkeypatch, Response({}, status=503), requests.ConnectionError("offline"))
    monkeypatch.setattr(home_candles, "_yfinance_history", lambda symbol, start: (_ for _ in ()).throw(RuntimeError("down")))

    result = home_candles.get_home_candles("WEGE3", "WEGE3.SA", 3)

    assert result["status"] == "error"
    assert result["bars"] == []
    assert result["note"]
    assert len(calls) == 2
    # A failure is not cached: the next request asks the provider again.
    serve(monkeypatch, Response(_payload([("2026-12-10", 47.0, 48.0, 46.5, 47.48)])))
    assert home_candles.get_home_candles("WEGE3", "WEGE3.SA", 3)["status"] == "ok"


def test_rate_limited_chart_falls_back_to_yfinance_unadjusted_history(monkeypatch):
    serve(monkeypatch, Response({}, status=429))
    index = pd.DatetimeIndex(["2026-12-09", "2026-12-10"]).tz_localize("America/Sao_Paulo")
    frame = pd.DataFrame({"Open": [45.5, 47.0], "High": [47.2, 48.0], "Low": [45.1, 46.5],
                          "Close": [47.0, 47.48], "Adj Close": [40.0, 41.0]}, index=index)
    seen = []
    monkeypatch.setattr(home_candles, "_yfinance_history", lambda symbol, start: seen.append(symbol) or frame)

    result = home_candles.get_home_candles("WEGE3", "WEGE3.SA", 1)

    assert seen == ["WEGE3.SA"]
    assert result["status"] == "ok"
    assert result["bars"][-1] == {"date": "2026-12-10", "open": 47.0, "high": 48.0, "low": 46.5, "close": 47.48}


def test_outage_with_empty_yfinance_frame_is_a_retryable_error_not_no_coverage(monkeypatch):
    # yfinance swallows connection errors and 5xx and returns an empty frame; that is no proof the symbol lacks data.
    serve(monkeypatch, Response({}, status=503), requests.ConnectionError("offline"))
    monkeypatch.setattr(home_candles, "_yfinance_history", lambda symbol, start: pd.DataFrame())

    assert home_candles.get_home_candles("WEGE3", "WEGE3.SA", 3)["status"] == "error"
    # Not cached: once Yahoo answers, the chart appears without re-running the analysis.
    serve(monkeypatch, Response(_payload([("2026-12-10", 47.0, 48.0, 46.5, 47.48)])))
    assert home_candles.get_home_candles("WEGE3", "WEGE3.SA", 3)["status"] == "ok"


def test_throttled_chart_is_shared_with_other_yahoo_callers(monkeypatch):
    from utils import yahoo_http
    recorded = []
    monkeypatch.setattr(yahoo_http, "_record_rate_limit", lambda: recorded.append(True))
    calls = serve(monkeypatch, Response({}, status=429))
    monkeypatch.setattr(home_candles, "_yfinance_history", lambda symbol, start: pd.DataFrame())

    assert home_candles.get_home_candles("WEGE3", "WEGE3.SA", 3)["status"] == "error"
    assert recorded == [True]
    assert len(calls) == 1  # the alternate host shares Yahoo's limit


def test_prices_lose_float32_noise(monkeypatch):
    serve(monkeypatch, Response({}, status=429))
    index = pd.DatetimeIndex(["2026-12-10"]).tz_localize("America/Sao_Paulo")
    frame = pd.DataFrame({"Open": [48.34000015258789], "High": [48.470001220703125],
                          "Low": [47.529998779296875], "Close": [47.529998779296875]}, index=index)
    monkeypatch.setattr(home_candles, "_yfinance_history", lambda symbol, start: frame)
    bars = home_candles.get_home_candles("WEGE3", "WEGE3.SA", 1)["bars"]
    assert bars == [{"date": "2026-12-10", "open": 48.34, "high": 48.47, "low": 47.53, "close": 47.53}]


# --- Route: GET /api/home/{id}/candles --------------------------------------


@pytest.fixture
def candle_api(monkeypatch):
    ctx = SessionState(uid="candles-test", selection=["WEGE3", "MXRF11"])
    ctx.artifacts["home"] = {"id": "art1", "result": {"revision": 0, "requested_tickers": ["WEGE3", "MXRF11"], "companies": [
        {"ticker": "WEGE3", "asset_class": "acao_br"},
        {"ticker": "MXRF11", "asset_class": "fii"},
    ]}}
    app = FastAPI()

    @app.middleware("http")
    async def owner(request, call_next):
        request.state.session = ctx
        return await call_next(request)

    app.include_router(home.router)
    requests_seen = []
    monkeypatch.setattr(home, "get_home_candles", lambda ticker, symbol, months: requests_seen.append((ticker, symbol, months)) or {
        "ticker": ticker, "currency": "BRL", "source": "Yahoo Finance", "status": "ok", "months": months, "note": None,
        "bars": [{"date": "2026-12-10", "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5}]})
    return TestClient(app), ctx, requests_seen


def test_route_returns_candles_for_an_eligible_ticker_of_the_owned_artifact(candle_api):
    client, _, seen = candle_api

    response = client.get("/api/home/art1/candles", params={"ticker": "WEGE3", "months": 6})

    assert response.status_code == 200
    assert response.json()["bars"][0]["close"] == 1.5
    assert seen == [("WEGE3", "WEGE3.SA", 6)]


def test_route_defaults_to_three_months(candle_api):
    client, _, seen = candle_api
    assert client.get("/api/home/art1/candles", params={"ticker": "WEGE3"}).status_code == 200
    assert seen[-1][2] == 3


@pytest.mark.parametrize(("path", "params", "status"), [
    ("/api/home/other/candles", {"ticker": "WEGE3"}, 404),          # not this session's artifact
    ("/api/home/art1/candles", {"ticker": "ZZZ3"}, 404),           # not in the analysis
    ("/api/home/art1/candles", {"ticker": "MXRF11"}, 404),         # FII: no equity chart
    ("/api/home/art1/candles", {"ticker": "WEGE3", "months": 2}, 422),
    ("/api/home/art1/candles", {"ticker": "WEGE3", "months": "x"}, 422),
    ("/api/home/art1/candles", {}, 422),
])
def test_route_rejects_before_fetching(candle_api, path, params, status):
    client, _, seen = candle_api

    assert client.get(path, params=params).status_code == status
    assert seen == []


def test_route_rejects_after_selection_change(candle_api):
    client, ctx, seen = candle_api
    ctx.artifacts.clear()  # replace_selection drops every artifact of the old revision

    assert client.get("/api/home/art1/candles", params={"ticker": "WEGE3"}).status_code == 404
    assert seen == []
