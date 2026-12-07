"""Fast Yahoo fetching: direct pooled HTTP without the serializing yfinance lock.

Every HTTP call is mocked at ``utils.http_client.http_get`` (the shared test
seam for the direct Yahoo chart client). ``yfinance`` remains the deterministic
fallback under ``YFINANCE_REQUEST_LOCK``.
"""

import datetime
import threading
from urllib.parse import unquote

import pandas as pd
import pytest
import requests

from utils import http_client, macro_shock, market_data, market_strip, portfolio_data

B3_OFFSET = datetime.timezone(datetime.timedelta(hours=-3))


def _stamp(year, month, day, hour=10):
    """B3 session timestamp (10:00 local) as Yahoo epoch seconds."""
    return int(datetime.datetime(year, month, day, hour, tzinfo=B3_OFFSET).timestamp())


def _chart_payload(symbol, dates, closes, adjusted=None):
    indicators = {"quote": [{"close": list(closes)}]}
    if adjusted is not None:
        indicators["adjclose"] = [{"adjclose": list(adjusted)}]
    return {
        "chart": {
            "result": [
                {
                    "meta": {"symbol": symbol, "exchangeTimezoneName": "America/Sao_Paulo"},
                    "timestamp": [_stamp(*day) for day in dates],
                    "indicators": indicators,
                }
            ],
            "error": None,
        }
    }


class _FakeResponse:
    def __init__(self, payload):
        self.status_code = 200
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        return None


def _symbol_from_url(url):
    return unquote(url.rsplit("/", 1)[-1])


def _install_payloads(monkeypatch, payloads, calls=None):
    """Serve a synthetic chart payload per symbol through the shared transport."""

    def fake_get(url, *, params=None, **kwargs):
        symbol = _symbol_from_url(url)
        if calls is not None:
            calls.append((symbol, dict(params or {})))
        return _FakeResponse(payloads[symbol]() if callable(payloads[symbol]) else payloads[symbol])

    monkeypatch.setattr(http_client, "http_get", fake_get)


class _ExplodingLock:
    def __enter__(self):  # pragma: no cover - only fails when the fast path regresses
        raise AssertionError("YFINANCE_REQUEST_LOCK acquired on the fast path")

    def __exit__(self, *exc):
        return False


class _RecordingLock:
    def __init__(self):
        self.entries = 0
        self._guard = threading.Lock()

    def __enter__(self):
        with self._guard:
            self.entries += 1
        return self

    def __exit__(self, *exc):
        return False


def test_portfolio_download_close_uses_direct_yahoo_without_the_lock(monkeypatch):
    payloads = {
        "PETR4.SA": _chart_payload("PETR4.SA", [(2024, 1, 2), (2024, 1, 3)], [30.0, 31.0], [25.0, 26.0]),
        "VALE3.SA": _chart_payload("VALE3.SA", [(2024, 1, 2), (2024, 1, 3)], [60.0, 61.0], [55.0, 56.0]),
    }
    calls = []
    _install_payloads(monkeypatch, payloads, calls)
    monkeypatch.setattr(portfolio_data, "YFINANCE_REQUEST_LOCK", _ExplodingLock())
    monkeypatch.setattr(market_data, "YFINANCE_REQUEST_LOCK", _ExplodingLock())

    adjusted = portfolio_data._download_close(
        ("PETR4.SA", "VALE3.SA"), datetime.date(2024, 1, 1)
    )

    assert isinstance(adjusted, pd.DataFrame)
    assert list(adjusted.columns) == ["PETR4.SA", "VALE3.SA"]
    assert adjusted["PETR4.SA"].tolist() == pytest.approx([25.0, 26.0])
    assert adjusted["VALE3.SA"].tolist() == pytest.approx([55.0, 56.0])
    assert {symbol for symbol, _ in calls} == {"PETR4.SA", "VALE3.SA"}
    assert all(params.get("period1") is not None for _, params in calls)


def test_portfolio_download_close_keeps_single_symbol_series(monkeypatch):
    payload = _chart_payload("^BVSP", [(2024, 1, 2), (2024, 1, 3)], [100.0, 101.0], [100.0, 101.0])
    _install_payloads(monkeypatch, {"^BVSP": payload})

    series = portfolio_data._download_close("^BVSP", datetime.date(2024, 1, 1))

    assert isinstance(series, pd.Series)
    assert series.tolist() == pytest.approx([100.0, 101.0])


def test_portfolio_download_close_uses_adjusted_or_raw_values(monkeypatch):
    payload = _chart_payload("PETR4.SA", [(2024, 1, 2)], [30.0], [25.0])
    _install_payloads(monkeypatch, {"PETR4.SA": payload})

    adjusted = portfolio_data._download_close(("PETR4.SA",), datetime.date(2024, 1, 1))
    raw = portfolio_data._download_close(("PETR4.SA",), datetime.date(2024, 1, 1), auto_adjust=False)

    assert adjusted["PETR4.SA"].tolist() == pytest.approx([25.0])
    assert raw["PETR4.SA"].tolist() == pytest.approx([30.0])


def test_portfolio_download_close_uses_the_incremental_l2_store(monkeypatch):
    seen = {}
    index = pd.to_datetime(["2024-01-02", "2024-01-03"])

    def fake_incremental(symbols, *, start_date, end_date=None, auto_adjust=True, **kwargs):
        seen.update(symbols=symbols, start_date=start_date, end_date=end_date, auto_adjust=auto_adjust)
        return pd.DataFrame({"AAA.SA": [10.0, 11.0]}, index=index)

    monkeypatch.setattr(portfolio_data.l2_cache, "get_ohlcv_incremental", fake_incremental)

    result = portfolio_data._download_close(("AAA.SA",), datetime.date(2024, 1, 1), auto_adjust=False)

    assert seen == {
        "symbols": ("AAA.SA",),
        "start_date": datetime.date(2024, 1, 1),
        "end_date": datetime.date.today(),
        "auto_adjust": False,
    }
    assert result["AAA.SA"].tolist() == [10.0, 11.0]


def test_portfolio_download_close_falls_back_to_yfinance_under_the_lock(monkeypatch):
    def failing_get(url, **kwargs):
        raise requests.ConnectionError("Yahoo chart offline")

    monkeypatch.setattr(http_client, "http_get", failing_get)

    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    columns = pd.MultiIndex.from_product([["Close", "Adj Close"], ["PETR4.SA"]])
    frame = pd.DataFrame([[30.0, 25.0], [31.0, 26.0]], index=index, columns=columns)
    calls = []

    def fake_download(tickers, **kwargs):
        calls.append((list(tickers), kwargs))
        return frame

    lock = _RecordingLock()
    monkeypatch.setattr(portfolio_data.yf, "download", fake_download)
    # Treat the fake as the default so the incremental/direct path is exercised
    # and yahoo_http's own lock-protected fallback receives the mock.
    monkeypatch.setattr(portfolio_data, "_DEFAULT_YF_DOWNLOAD", fake_download)
    monkeypatch.setattr(portfolio_data, "YFINANCE_REQUEST_LOCK", lock)
    monkeypatch.setattr(market_data, "YFINANCE_REQUEST_LOCK", lock)

    adjusted = portfolio_data._download_close(("PETR4.SA",), datetime.date(2024, 1, 1))

    assert adjusted["PETR4.SA"].tolist() == pytest.approx([25.0, 26.0])
    assert calls and calls[0][0] == ["PETR4.SA"]
    assert lock.entries >= 1, "the yfinance fallback must stay serialized"


def test_trade_prices_fetch_treasury_and_yahoo_concurrently(monkeypatch):
    barrier = threading.Barrier(2, timeout=5)
    arrivals = []
    dates = pd.bdate_range(end=pd.Timestamp(datetime.date.today()) - pd.Timedelta(days=1), periods=2)

    def treasury(tickers, start_date, adjusted):
        arrivals.append("treasury")
        barrier.wait()
        return pd.DataFrame({"TD-SELIC-2031": [10000.0, 10001.0]}, index=dates)

    def download(symbols, start_date, auto_adjust=True):
        arrivals.append("yahoo")
        barrier.wait()
        return pd.DataFrame({"PETR4.SA": [37.0, 38.0]}, index=dates)

    monkeypatch.setattr(portfolio_data, "treasury_prices", treasury)
    monkeypatch.setattr(portfolio_data, "_download_close", download)

    result = portfolio_data.get_portfolio_trade_prices.__wrapped__(("PETR4.SA", "TD-SELIC-2031"))

    assert list(result.columns) == ["PETR4.SA", "TD-SELIC-2031"]
    assert sorted(arrivals) == ["treasury", "yahoo"]


def test_market_strip_quotes_use_direct_yahoo_without_the_lock(monkeypatch):
    symbols = [quote[2] for quote in market_strip.QUOTES]
    payloads = {
        symbol: _chart_payload(symbol, [(2024, 1, 2), (2024, 1, 3)], [10.0, 11.0], [8.0, 9.0])
        for symbol in symbols
    }
    calls = []
    _install_payloads(monkeypatch, payloads, calls)
    monkeypatch.setattr(market_strip, "YFINANCE_REQUEST_LOCK", _ExplodingLock())
    monkeypatch.setattr(market_data, "YFINANCE_REQUEST_LOCK", _ExplodingLock())

    items, missing = market_strip.get_market_quotes.__wrapped__()

    assert missing == []
    assert {item["symbol"] for item in items} == set(symbols)
    bovespa = next(item for item in items if item["key"] == "ibov")
    assert bovespa["value"] == 11.0
    assert bovespa["change"] == pytest.approx(9.0 / 8.0 - 1)
    assert len(calls) == len(symbols), "one direct fetch per symbol yields both raw and adjusted closes"
    assert all(params.get("range") == "10d" for _, params in calls)
    assert all(params.get("includeAdjustedClose") == "true" for _, params in calls)


def test_market_strip_honors_a_patched_yfinance_download(monkeypatch):
    symbols = [quote[2] for quote in market_strip.QUOTES]
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    columns = pd.MultiIndex.from_product([["Close", "Adj Close"], symbols])
    frame = pd.DataFrame(
        [[10.0] * len(columns), [11.0] * len(columns)],
        index=index,
        columns=columns,
    )
    for field in ("Adj Close",):
        frame[field] = 9.0

    monkeypatch.setattr(market_strip.yf, "download", lambda *args, **kwargs: frame)

    items, missing = market_strip.get_market_quotes.__wrapped__()

    assert missing == []
    assert len(items) == len(market_strip.QUOTES)


def test_market_strip_falls_back_to_yfinance_under_the_lock(monkeypatch):
    def failing_get(url, **kwargs):
        raise requests.ConnectionError("Yahoo offline")

    monkeypatch.setattr(http_client, "http_get", failing_get)

    symbols = [quote[2] for quote in market_strip.QUOTES]
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    columns = pd.MultiIndex.from_product([["Close", "Adj Close"], symbols])
    frame = pd.DataFrame([[10.0] * len(columns), [11.0] * len(columns)], index=index, columns=columns)

    def fake_download(tickers, **kwargs):
        return frame

    lock = _RecordingLock()
    monkeypatch.setattr(market_strip.yf, "download", fake_download)
    monkeypatch.setattr(market_strip, "_DEFAULT_YF_DOWNLOAD", fake_download)
    monkeypatch.setattr(market_strip, "YFINANCE_REQUEST_LOCK", lock)
    monkeypatch.setattr(market_data, "YFINANCE_REQUEST_LOCK", lock)

    items, missing = market_strip.get_market_quotes.__wrapped__()

    assert missing == []
    assert len(items) == len(market_strip.QUOTES)
    assert lock.entries >= 1, "the yfinance fallback must stay serialized"


def test_universe_changes_use_direct_yahoo_without_the_lock(monkeypatch):
    dates = [(2024, 1, 2), (2024, 1, 3), (2024, 1, 4), (2024, 1, 5), (2024, 1, 8), (2024, 1, 9), (2024, 1, 10)]
    petr = [10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6]
    vale = [20.0, 20.2, 20.4, 20.6, 20.8, 21.0, 21.2]
    payloads = {
        "PETR4.SA": _chart_payload("PETR4.SA", dates, petr, petr),
        "VALE3.SA": _chart_payload("VALE3.SA", dates, vale, vale),
    }
    calls = []
    _install_payloads(monkeypatch, payloads, calls)
    monkeypatch.setattr(market_data, "YFINANCE_REQUEST_LOCK", _ExplodingLock())

    result = market_data.get_universe_changes.__wrapped__(("PETR4", "VALE3"))

    assert result["session"] == "2024-01-10"
    assert result["changes"]["PETR4"]["day"] == pytest.approx(petr[-1] / petr[-2] - 1)
    assert result["changes"]["PETR4"]["week"] == pytest.approx(petr[-1] / petr[-6] - 1)
    assert result["changes"]["VALE3"]["day"] == pytest.approx(vale[-1] / vale[-2] - 1)
    assert {symbol for symbol, _ in calls} == {"PETR4.SA", "VALE3.SA"}
    assert all(params.get("range") == "15d" for _, params in calls)
    assert all(params.get("period1") is None for _, params in calls)


def test_macro_factor_download_drops_the_unfinished_today_bar(monkeypatch):
    """The incremental store's inclusive end must still match yfinance's end=today."""
    today = datetime.date.today()
    index = pd.DatetimeIndex([
        pd.Timestamp(today - datetime.timedelta(days=2)),
        pd.Timestamp(today - datetime.timedelta(days=1)),
        pd.Timestamp(today),
    ])
    frame = pd.DataFrame(
        {symbol: [100.0, 101.0, 999.0] for symbol in macro_shock.FACTOR_SYMBOLS.values()},
        index=index,
    )
    seen = {}

    def fake_incremental(symbols, *, start_date, end_date=None, auto_adjust=True):
        seen.update(symbols=tuple(symbols), start_date=start_date, end_date=end_date, auto_adjust=auto_adjust)
        return frame

    monkeypatch.setattr(macro_shock.l2_cache, "get_ohlcv_incremental", fake_incremental)

    levels = macro_shock._download_factor(
        tuple(macro_shock.FACTOR_SYMBOLS.values()), today - datetime.timedelta(days=10)
    )

    assert seen["end_date"] == today
    assert pd.Timestamp(today) not in levels.index
    assert levels.index.max() == pd.Timestamp(today - datetime.timedelta(days=1))
    assert 999.0 not in levels.to_numpy()
