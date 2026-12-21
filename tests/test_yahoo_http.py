"""Deterministic tests for the shared HTTP pool and direct Yahoo chart client.

Every HTTP call is mocked at ``utils.http_client.http_get``; no test touches the
network. Yahoo payloads are synthetic ``v8/finance/chart`` fixtures.
"""

from __future__ import annotations

import datetime
import gc
import threading
from urllib.parse import unquote

import pandas as pd
import pytest
import requests
from requests.adapters import HTTPAdapter

from utils import http_client, yahoo_http

B3_OFFSET = datetime.timezone(datetime.timedelta(hours=-3))


def stamp(year: int, month: int, day: int, hour: int = 10) -> int:
    """B3 session timestamp (10:00 local) as Yahoo epoch seconds."""
    return int(datetime.datetime(year, month, day, hour, tzinfo=B3_OFFSET).timestamp())


def b3_dates(*parts: tuple[int, int, int]) -> list[int]:
    return [stamp(*part) for part in parts]


def chart_payload(
    symbol: str,
    dates: list[tuple[int, int, int]],
    *,
    closes: list[float],
    adjusted: list[float] | None = None,
    dividends: list[tuple[int, float]] | None = None,
    splits: list[int] | None = None,
    timezone_name: str = "America/Sao_Paulo",
) -> dict:
    indicators: dict[str, list[dict]] = {"quote": [{"close": list(closes)}]}
    if adjusted is not None:
        indicators["adjclose"] = [{"adjclose": list(adjusted)}]
    result: dict = {
        "meta": {"symbol": symbol, "exchangeTimezoneName": timezone_name},
        "timestamp": b3_dates(*dates),
        "indicators": indicators,
    }
    events: dict[str, dict] = {}
    if dividends:
        events["dividends"] = {
            str(int(epoch)): {"amount": amount, "date": int(epoch)} for epoch, amount in dividends
        }
    if splits:
        events["splits"] = {
            str(int(epoch)): {
                "date": int(epoch),
                "numerator": 2,
                "denominator": 1,
                "splitRatio": "2:1",
            }
            for epoch in splits
        }
    if events:
        result["events"] = events
    return {"chart": {"result": [result], "error": None}}


class FakeResponse:
    """Minimal requests.Response stand-in (status + JSON only)."""

    def __init__(self, payload: object = None, *, status_code: int = 200, malformed: bool = False):
        self.status_code = status_code
        self.payload = payload
        self.malformed = malformed

    def json(self):
        if self.malformed:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            # Mirror requests: HTTPError carries the response so callers can
            # inspect the status (the 5xx alternate-host retry depends on it).
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


def install_http(monkeypatch, handler):
    """Patch the single HTTP seam and record every direct chart request."""
    calls: list[dict] = []

    def fake_get(url, *, params=None, headers=None, timeout=None, stream=False):
        calls.append({"url": url, "params": params, "timeout": timeout})
        outcome = handler(url, params)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(http_client, "http_get", fake_get)
    return calls


def symbol_from_url(url: str) -> str:
    return unquote(url.rsplit("/", 1)[-1])


def payload_handler(payloads: dict[str, dict]):
    def handler(url, params):
        return FakeResponse(payloads[symbol_from_url(url)])

    return handler


@pytest.fixture(autouse=True)
def close_pooled_sessions():
    yield
    http_client.close_sessions()


# ---------------------------------------------------------------------------
# Shared HTTP transport
# ---------------------------------------------------------------------------


def test_get_session_reuses_one_pooled_session_per_thread():
    first = http_client.get_session()
    assert http_client.get_session() is first

    adapter = first.get_adapter("https://query2.finance.yahoo.com")
    assert isinstance(adapter, HTTPAdapter)
    assert adapter._pool_connections == 32
    assert adapter._pool_maxsize == 64
    assert adapter.max_retries.total == 0
    assert first.get_adapter("http://example.com") is adapter
    assert first.headers["Accept-Encoding"] == "gzip, deflate"
    assert "B3Lab" in first.headers["User-Agent"]


def test_sessions_are_isolated_across_threads():
    main = http_client.get_session()
    created: dict[str, object] = {}
    errors: list[BaseException] = []

    def worker(name):
        try:
            session = http_client.get_session()
            created[name] = session
            created[f"{name}_again"] = http_client.get_session()
            session.cookies.set("worker", name, domain="example.com", path="/")
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(name,)) for name in ("alpha", "beta")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)

    assert not errors
    assert created["alpha"] is created["alpha_again"]
    assert created["beta"] is created["beta_again"]
    assert len({id(main), id(created["alpha"]), id(created["beta"])}) == 3
    assert created["alpha"].cookies.get("worker") == "alpha"
    assert created["beta"].cookies.get("worker") == "beta"
    assert main.cookies.get("worker") is None


class RecordingResponse:
    def __init__(self):
        self.raise_for_status_calls = 0

    def raise_for_status(self):
        self.raise_for_status_calls += 1


class RecordingSession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def test_http_get_merges_default_headers_and_forwards_options(monkeypatch):
    response = RecordingResponse()
    session = RecordingSession(response)
    monkeypatch.setattr(http_client, "get_session", lambda: session)

    result = http_client.http_get(
        "https://query2.finance.yahoo.com/v8/finance/chart/PETR4.SA",
        params={"range": "1y"},
        headers={"User-Agent": "B3Lab-tests", "X-Probe": "1"},
        timeout=3,
        stream=True,
    )

    assert result is response
    assert response.raise_for_status_calls == 1
    url, kwargs = session.calls[0]
    assert url.endswith("/PETR4.SA")
    assert kwargs["params"] == {"range": "1y"}
    assert kwargs["timeout"] == 3
    assert kwargs["stream"] is True
    assert kwargs["headers"]["User-Agent"] == "B3Lab-tests"
    assert kwargs["headers"]["X-Probe"] == "1"
    assert kwargs["headers"]["Accept-Encoding"] == "gzip, deflate"


def test_http_get_propagates_status_errors(monkeypatch):
    response = FakeResponse({}, status_code=429)
    monkeypatch.setattr(http_client, "get_session", lambda: RecordingSession(response))

    with pytest.raises(requests.HTTPError):
        http_client.http_get("https://example.com")


def test_close_sessions_closes_pooled_sessions_and_rebuilds(monkeypatch):
    built = []
    closed = []
    original = http_client._build_session

    def tracking_build():
        session = original()
        session.close = lambda: closed.append(session)
        built.append(session)
        return session

    monkeypatch.setattr(http_client, "_build_session", tracking_build)
    first = http_client.get_session()
    assert http_client.get_session() is first

    http_client.close_sessions()

    assert first in closed
    second = http_client.get_session()
    assert second is not first
    assert second in built


def test_worker_thread_session_closes_when_the_thread_is_collected(monkeypatch):
    """A short-lived worker must not leave its pooled session (and sockets) behind."""
    closed = []
    original = http_client._build_session

    def tracking_build():
        session = original()
        session.close = lambda: closed.append(session)
        return session

    monkeypatch.setattr(http_client, "_build_session", tracking_build)
    captured: dict[str, object] = {}

    def worker():
        captured["session"] = http_client.get_session()
        captured["thread"] = threading.current_thread()

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(5)
    session = captured.pop("session")
    captured.pop("thread")
    del thread
    gc.collect()

    assert session in closed, "the exited thread's session was never closed"


# ---------------------------------------------------------------------------
# Direct chart parsing
# ---------------------------------------------------------------------------


def test_fetch_chart_series_returns_adjusted_and_unadjusted_closes(monkeypatch):
    payload = chart_payload(
        "PETR4.SA",
        [(2024, 1, 2), (2024, 1, 3), (2024, 1, 4)],
        closes=[10.0, 11.0, 12.0],
        adjusted=[9.0, 10.0, 11.0],
    )
    calls = install_http(monkeypatch, payload_handler({"PETR4.SA": payload}))

    chart = yahoo_http.fetch_chart_series(
        "PETR4.SA",
        start_date=datetime.date(2024, 1, 1),
        end_date=datetime.date(2024, 1, 4),
    )

    assert chart.symbol == "PETR4.SA"
    assert chart.close.dtype == "float64"
    assert chart.adj_close.dtype == "float64"
    assert chart.close.index.tz is None
    assert chart.close.index.equals(
        pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    )
    assert chart.close.tolist() == [10.0, 11.0, 12.0]
    assert chart.adj_close.tolist() == [9.0, 10.0, 11.0]
    assert chart.event_dates == []

    request = calls[0]
    assert request["url"] == "https://query2.finance.yahoo.com/v8/finance/chart/PETR4.SA"
    assert request["params"]["interval"] == "1d"
    assert request["params"]["events"] == "div,split"
    assert request["params"]["period1"] == int(
        datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc).timestamp()
    )
    # A date end bound includes the whole Jan 4 session.
    assert request["params"]["period2"] == int(
        datetime.datetime(2024, 1, 5, tzinfo=datetime.timezone.utc).timestamp()
    )


def test_fetch_chart_series_uses_range_for_period(monkeypatch):
    payload = chart_payload("^BVSP", [(2024, 1, 2)], closes=[100.0], adjusted=[100.0])
    calls = install_http(monkeypatch, payload_handler({"^BVSP": payload}))

    yahoo_http.fetch_chart_series("^BVSP", period="1y")

    assert calls[0]["params"]["range"] == "1y"
    assert "period1" not in calls[0]["params"]
    assert "period2" not in calls[0]["params"]


def test_fetch_chart_series_sorts_and_dedupes_keeping_last(monkeypatch):
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {"symbol": "PETR4.SA", "exchangeTimezoneName": "America/Sao_Paulo"},
                    "timestamp": [
                        stamp(2024, 1, 4),
                        stamp(2024, 1, 3),
                        stamp(2024, 1, 4, hour=11),
                    ],
                    "indicators": {
                        "quote": [{"close": [12.0, 11.0, 12.5]}],
                        "adjclose": [{"adjclose": [11.0, 10.0, 11.5]}],
                    },
                }
            ],
            "error": None,
        }
    }
    install_http(monkeypatch, payload_handler({"PETR4.SA": payload}))

    chart = yahoo_http.fetch_chart_series("PETR4.SA")

    assert chart.close.index.equals(pd.DatetimeIndex(["2024-01-03", "2024-01-04"]))
    assert chart.close.tolist() == [11.0, 12.5]
    assert chart.adj_close.tolist() == [10.0, 11.5]


def test_fetch_chart_series_falls_back_to_close_without_adjclose(monkeypatch):
    payload = chart_payload("^BVSP", [(2024, 1, 2), (2024, 1, 3)], closes=[100.0, 101.0])
    install_http(monkeypatch, payload_handler({"^BVSP": payload}))

    chart = yahoo_http.fetch_chart_series("^BVSP")

    assert chart.adj_close.tolist() == chart.close.tolist() == [100.0, 101.0]


def test_fetch_chart_series_extracts_dividend_and_split_dates(monkeypatch):
    dividend_one = stamp(2024, 1, 3)
    dividend_two = stamp(2024, 1, 3, hour=11)
    split = stamp(2024, 2, 5, hour=10)
    payload = chart_payload(
        "PETR4.SA",
        [(2024, 1, 2), (2024, 1, 3), (2024, 1, 4)],
        closes=[10.0, 11.0, 12.0],
        adjusted=[10.0, 11.0, 12.0],
        dividends=[(dividend_one, 0.5), (dividend_two, 0.6)],
        splits=[split],
    )
    install_http(monkeypatch, payload_handler({"PETR4.SA": payload}))

    chart = yahoo_http.fetch_chart_series("PETR4.SA")

    assert chart.event_dates == [datetime.date(2024, 1, 3), datetime.date(2024, 2, 5)]


def test_special_yahoo_symbols_are_url_encoded(monkeypatch):
    payload = chart_payload("USDBRL=X", [(2024, 1, 2)], closes=[5.0], adjusted=[5.0])
    calls = install_http(monkeypatch, payload_handler({"USDBRL=X": payload}))

    chart = yahoo_http.fetch_chart_series("USDBRL=X")

    assert chart.close.tolist() == [5.0]
    assert calls[0]["url"].endswith("/USDBRL%3DX")
    assert "%5E" not in calls[0]["url"]


def test_fetch_chart_series_raises_on_rate_limit_without_retrying_alternate_host(monkeypatch):
    def handler(url, params):
        return FakeResponse({}, status_code=429)

    calls = install_http(monkeypatch, handler)

    with pytest.raises(yahoo_http.YahooChartError):
        yahoo_http.fetch_chart_series("PETR4.SA")
    assert len(calls) == 1


class SessionResponses:
    """Fake pooled session whose GETs return queued responses in order."""

    def __init__(self, responses):
        self.responses = iter(responses)
        self.urls: list[str] = []

    def get(self, url, **kwargs):
        self.urls.append(url)
        return next(self.responses)


def test_fetch_chart_series_tries_alternate_host_on_raised_server_error(monkeypatch):
    """The real http_get raises HTTPError on a 5xx; query1 must still be tried."""
    payload = chart_payload("PETR4.SA", [(2024, 1, 2)], closes=[10.0], adjusted=[9.0])
    session = SessionResponses([FakeResponse({}, status_code=503), FakeResponse(payload)])
    monkeypatch.setattr(http_client, "get_session", lambda: session)

    chart = yahoo_http.fetch_chart_series("PETR4.SA")

    assert chart.adj_close.tolist() == [9.0]
    assert len(session.urls) == 2
    assert "query2.finance.yahoo.com" in session.urls[0]
    assert "query1.finance.yahoo.com" in session.urls[1]


def test_fetch_chart_series_tries_alternate_host_on_returned_server_error(monkeypatch):
    """A test seam that returns (instead of raising) a 5xx response is also retried."""
    payload = chart_payload("PETR4.SA", [(2024, 1, 2)], closes=[10.0], adjusted=[9.0])
    outcomes = iter([FakeResponse({}, status_code=500), FakeResponse(payload)])
    calls = install_http(monkeypatch, lambda url, params: next(outcomes))

    chart = yahoo_http.fetch_chart_series("PETR4.SA")

    assert chart.adj_close.tolist() == [9.0]
    assert "query2.finance.yahoo.com" in calls[0]["url"]
    assert "query1.finance.yahoo.com" in calls[1]["url"]


def test_fetch_chart_series_rejects_explicitly_blank_adjusted_close(monkeypatch):
    payload = chart_payload(
        "PETR4.SA", [(2024, 1, 2), (2024, 1, 3)], closes=[10.0, 11.0], adjusted=[None, None]
    )
    install_http(monkeypatch, payload_handler({"PETR4.SA": payload}))

    with pytest.raises(yahoo_http.YahooChartError):
        yahoo_http.fetch_chart_series("PETR4.SA")


def test_blank_adjusted_close_uses_the_fallback_instead_of_raw_close(monkeypatch):
    payload = chart_payload(
        "PETR4.SA", [(2024, 1, 2), (2024, 1, 3)], closes=[10.0, 11.0], adjusted=[None, None]
    )
    calls = install_http(monkeypatch, payload_handler({"PETR4.SA": payload}))
    fallback_calls = []

    def fallback(symbols, **kwargs):
        fallback_calls.append((list(symbols), kwargs))
        return pd.DataFrame(
            {"Close": [65.0, 66.0]}, index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
        )

    series = yahoo_http.download_close_batch("PETR4.SA", fallback_fn=fallback)

    assert calls, "the direct endpoint must be attempted first"
    assert fallback_calls and fallback_calls[0][0] == ["PETR4.SA"]
    assert series.tolist() == [65.0, 66.0]


# ---------------------------------------------------------------------------
# Concurrent batches
# ---------------------------------------------------------------------------


def test_download_close_batch_aligns_multiple_tickers(monkeypatch):
    payloads = {
        "^BVSP": chart_payload(
            "^BVSP", [(2024, 1, 2), (2024, 1, 3), (2024, 1, 4)], closes=[100.0, 101.0, 102.0],
            adjusted=[100.0, 101.0, 102.0],
        ),
        "PETR4.SA": chart_payload(
            "PETR4.SA", [(2024, 1, 3), (2024, 1, 4)], closes=[30.0, 31.0], adjusted=[20.0, 21.0]
        ),
    }
    calls = install_http(monkeypatch, payload_handler(payloads))

    frame = yahoo_http.download_close_batch(["^BVSP", "PETR4.SA"], auto_adjust=True)

    assert frame.columns.tolist() == ["^BVSP", "PETR4.SA"]
    assert frame.index.equals(pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"]))
    assert frame["^BVSP"].tolist() == [100.0, 101.0, 102.0]
    assert pd.isna(frame.at[pd.Timestamp("2024-01-02"), "PETR4.SA"])
    assert pd.isna(frame["PETR4.SA"].iloc[0])
    assert frame["PETR4.SA"].iloc[1:].tolist() == [20.0, 21.0]
    assert {symbol_from_url(call["url"]) for call in calls} == {"^BVSP", "PETR4.SA"}
    assert any("%5EBVSP" in call["url"] for call in calls)


def test_download_close_batch_honors_auto_adjust(monkeypatch):
    payload = chart_payload(
        "PETR4.SA", [(2024, 1, 2), (2024, 1, 3)], closes=[10.0, 11.0], adjusted=[8.0, 9.0]
    )
    install_http(monkeypatch, payload_handler({"PETR4.SA": payload}))

    adjusted = yahoo_http.download_close_batch(["PETR4.SA"], auto_adjust=True)
    unadjusted = yahoo_http.download_close_batch(["PETR4.SA"], auto_adjust=False)

    assert adjusted["PETR4.SA"].tolist() == [8.0, 9.0]
    assert unadjusted["PETR4.SA"].tolist() == [10.0, 11.0]


def test_download_close_batch_single_symbol_returns_series(monkeypatch):
    payload = chart_payload("PETR4.SA", [(2024, 1, 2)], closes=[10.0], adjusted=[9.0])
    install_http(monkeypatch, payload_handler({"PETR4.SA": payload}))

    series = yahoo_http.download_close_batch("PETR4.SA")

    assert isinstance(series, pd.Series)
    assert series.name == "Close"
    assert series.tolist() == [9.0]


def test_happy_path_never_acquires_the_yfinance_lock(monkeypatch):
    from utils import market_data

    class ExplodingLock:
        def __enter__(self):  # pragma: no cover - only fails when misused
            raise AssertionError("YFINANCE_REQUEST_LOCK acquired on the direct path")

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(market_data, "YFINANCE_REQUEST_LOCK", ExplodingLock())
    payload = chart_payload("PETR4.SA", [(2024, 1, 2)], closes=[10.0], adjusted=[9.0])
    install_http(monkeypatch, payload_handler({"PETR4.SA": payload}))

    frame = yahoo_http.download_close_batch(["PETR4.SA"], fallback_fn=lambda *a, **k: pytest.fail("fallback used"))

    assert frame["PETR4.SA"].tolist() == [9.0]


def test_direct_fetches_run_concurrently(monkeypatch):
    symbols = ["AAA.SA", "BBB.SA", "CCC.SA", "DDD.SA"]
    barrier = threading.Barrier(len(symbols), timeout=2)

    def handler(url, params):
        symbol = symbol_from_url(url)
        barrier.wait()
        return FakeResponse(chart_payload(symbol, [(2024, 1, 2)], closes=[1.0], adjusted=[1.0]))

    install_http(monkeypatch, handler)
    fallback = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("serial fetch"))
    frame = yahoo_http.download_close_batch(symbols, max_workers=len(symbols), fallback_fn=fallback)

    assert frame.columns.tolist() == symbols


def test_batches_reuse_one_long_lived_bounded_pool(monkeypatch):
    payload = chart_payload("PETR4.SA", [(2024, 1, 2)], closes=[10.0], adjusted=[9.0])
    install_http(monkeypatch, payload_handler({"PETR4.SA": payload}))

    yahoo_http.download_close_batch(["PETR4.SA"])
    pool = yahoo_http._worker_pool()
    yahoo_http.download_close_batch(["PETR4.SA"])

    assert yahoo_http._worker_pool() is pool, "each batch must reuse the shared pool"
    assert pool._max_workers == yahoo_http.YAHOO_POOL_WORKERS


def test_download_ohlcv_with_events_returns_raw_adjusted_and_events(monkeypatch):
    dividend = stamp(2024, 1, 3)
    payloads = {
        "^BVSP": chart_payload(
            "^BVSP", [(2024, 1, 2), (2024, 1, 3)], closes=[100.0, 101.0], adjusted=[100.0, 100.5]
        ),
        "PETR4.SA": chart_payload(
            "PETR4.SA",
            [(2024, 1, 2), (2024, 1, 3), (2024, 1, 4)],
            closes=[30.0, 31.0, 32.0],
            adjusted=[25.0, 26.0, 27.0],
            dividends=[(dividend, 0.5)],
        ),
    }
    install_http(monkeypatch, payload_handler(payloads))

    close, adjusted, events = yahoo_http.download_ohlcv_with_events(
        ["^BVSP", "PETR4.SA"],
        start_date=datetime.date(2024, 1, 1),
        end_date=datetime.date(2024, 1, 4),
    )

    assert close.columns.tolist() == ["^BVSP", "PETR4.SA"]
    assert adjusted.columns.tolist() == ["^BVSP", "PETR4.SA"]
    assert close["PETR4.SA"].tolist() == [30.0, 31.0, 32.0]
    assert adjusted["PETR4.SA"].tolist() == [25.0, 26.0, 27.0]
    assert events["PETR4.SA"] == [datetime.date(2024, 1, 3)]
    assert events["^BVSP"] == []


# ---------------------------------------------------------------------------
# Fallback behavior
# ---------------------------------------------------------------------------


FAILURES = {
    "rate-limit": lambda url, params: FakeResponse({}, status_code=429),
    "server-error": lambda url, params: FakeResponse({}, status_code=500),
    "timeout": lambda url, params: requests.Timeout("timed out"),
    "malformed-json": lambda url, params: FakeResponse(malformed=True),
    "empty-result": lambda url, params: FakeResponse({"chart": {"result": [], "error": None}}),
}


@pytest.mark.parametrize("failure", sorted(FAILURES))
def test_download_close_batch_falls_back_when_direct_http_fails(monkeypatch, failure):
    calls = install_http(monkeypatch, FAILURES[failure])
    fallback_calls = []
    fallback_frame = pd.DataFrame(
        {"Close": [55.0, 56.0]}, index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    )

    def fallback(symbols, **kwargs):
        fallback_calls.append((list(symbols), kwargs))
        return fallback_frame

    series = yahoo_http.download_close_batch("PETR4.SA", fallback_fn=fallback)

    assert calls, "the direct endpoint must be attempted first"
    assert fallback_calls == [
        (
            ["PETR4.SA"],
            {
                "start_date": None,
                "end_date": None,
                "period": None,
                "auto_adjust": True,
                "timeout": 8,
            },
        )
    ]
    assert series.tolist() == [55.0, 56.0]
    assert series.name == "Close"


def test_partial_failure_falls_back_only_for_missing_symbols(monkeypatch):
    direct = chart_payload(
        "PETR4.SA", [(2024, 1, 2), (2024, 1, 3)], closes=[10.0, 11.0], adjusted=[9.0, 10.0]
    )

    def handler(url, params):
        if symbol_from_url(url) == "PETR4.SA":
            return FakeResponse(direct)
        return FakeResponse({}, status_code=429)

    install_http(monkeypatch, handler)
    fallback_calls = []

    def fallback(symbols, **kwargs):
        fallback_calls.append(list(symbols))
        return pd.DataFrame(
            {"Close": [70.0, 71.0]}, index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
        )

    frame = yahoo_http.download_close_batch(["PETR4.SA", "^BVSP"], fallback_fn=fallback)

    assert fallback_calls == [["^BVSP"]]
    assert frame["PETR4.SA"].tolist() == [9.0, 10.0]
    assert frame["^BVSP"].tolist() == [70.0, 71.0]


def test_all_failed_symbols_use_one_whole_batch_fallback(monkeypatch):
    install_http(monkeypatch, FAILURES["rate-limit"])
    fallback_calls = []
    fallback_frame = pd.DataFrame(
        {"PETR4.SA": [10.0, 11.0], "^BVSP": [100.0, 101.0]},
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"]),
    )

    def fallback(symbols, **kwargs):
        fallback_calls.append(list(symbols))
        return fallback_frame

    frame = yahoo_http.download_close_batch(["PETR4.SA", "^BVSP"], fallback_fn=fallback)

    assert fallback_calls == [["PETR4.SA", "^BVSP"]]
    assert frame["PETR4.SA"].tolist() == [10.0, 11.0]
    assert frame["^BVSP"].tolist() == [100.0, 101.0]


def test_yfinance_style_fallback_receives_start_and_end(monkeypatch):
    install_http(monkeypatch, FAILURES["rate-limit"])
    captured = {}

    def fallback(tickers, start=None, end=None, period=None, auto_adjust=True, timeout=10):
        captured.update(
            tickers=list(tickers), start=start, end=end, period=period,
            auto_adjust=auto_adjust, timeout=timeout,
        )
        return pd.DataFrame({"Close": [1.0]}, index=pd.DatetimeIndex(["2024-01-02"]))

    series = yahoo_http.download_close_batch(
        "PETR4.SA",
        start_date=datetime.date(2024, 1, 2),
        end_date=datetime.date(2024, 1, 4),
        timeout=5,
        fallback_fn=fallback,
    )

    assert captured["tickers"] == ["PETR4.SA"]
    assert captured["start"] == datetime.date(2024, 1, 2)
    assert captured["end"] == datetime.date(2024, 1, 5)
    assert captured["period"] is None
    assert captured["auto_adjust"] is True
    assert captured["timeout"] == 5
    assert series.tolist() == [1.0]


def test_default_fallback_uses_yfinance_under_the_request_lock(monkeypatch):
    from utils import market_data
    import yfinance as yf

    install_http(monkeypatch, FAILURES["rate-limit"])
    order = []

    class RecordingLock:
        def __enter__(self):
            order.append("lock-enter")
            return self

        def __exit__(self, *exc):
            order.append("lock-exit")
            return False

    monkeypatch.setattr(market_data, "YFINANCE_REQUEST_LOCK", RecordingLock())

    downloaded = pd.DataFrame(
        {
            ("Close", "PETR4.SA"): [10.0, 11.0],
            ("Adj Close", "PETR4.SA"): [9.0, 10.0],
        },
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"]),
    )
    downloaded.columns = pd.MultiIndex.from_tuples(downloaded.columns)
    download_calls = []

    def fake_download(tickers, **kwargs):
        order.append("download")
        download_calls.append((tuple(tickers), kwargs))
        return downloaded

    monkeypatch.setattr(yf, "download", fake_download)

    series = yahoo_http.download_close_batch(
        "PETR4.SA",
        start_date=datetime.date(2024, 1, 2),
        end_date=datetime.date(2024, 1, 4),
        auto_adjust=False,
    )

    assert order == ["lock-enter", "download", "lock-exit"]
    assert download_calls[0][0] == ("PETR4.SA",)
    assert download_calls[0][1]["auto_adjust"] is False
    assert download_calls[0][1]["progress"] is False
    # yfinance's end bound is exclusive; our date bound includes Jan 4.
    assert download_calls[0][1]["start"] == datetime.date(2024, 1, 2)
    assert download_calls[0][1]["end"] == datetime.date(2024, 1, 5)
    assert series.tolist() == [10.0, 11.0]


def test_default_ohlcv_fallback_extracts_adj_close_and_events(monkeypatch):
    from utils import market_data
    import yfinance as yf

    def handler(url, params):
        return FakeResponse({}, status_code=429)

    install_http(monkeypatch, handler)

    class NullLock:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(market_data, "YFINANCE_REQUEST_LOCK", NullLock())

    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    downloaded = pd.DataFrame(
        {
            ("Close", "PETR4.SA"): [30.0, 31.0, 32.0],
            ("Adj Close", "PETR4.SA"): [25.0, 26.0, 27.0],
            ("Dividends", "PETR4.SA"): [0.0, 0.5, 0.0],
            ("Stock Splits", "PETR4.SA"): [0.0, 0.0, 2.0],
        },
        index=index,
    )
    downloaded.columns = pd.MultiIndex.from_tuples(downloaded.columns)
    monkeypatch.setattr(yf, "download", lambda tickers, **kwargs: downloaded)

    close, adjusted, events = yahoo_http.download_ohlcv_with_events(
        "PETR4.SA", start_date=datetime.date(2024, 1, 1), end_date=datetime.date(2024, 1, 4)
    )

    assert isinstance(close, pd.Series) and isinstance(adjusted, pd.Series)
    assert close.tolist() == [30.0, 31.0, 32.0]
    assert adjusted.tolist() == [25.0, 26.0, 27.0]
    assert events == {
        "PETR4.SA": [datetime.date(2024, 1, 3), datetime.date(2024, 1, 4)]
    }


def test_download_daily_bars_stops_direct_http_after_rate_limit_and_falls_back(monkeypatch):
    calls = install_http(monkeypatch, lambda url, params: FakeResponse({}, status_code=429))
    symbols = [f"ASSET{i:02d}.SA" for i in range(10)]
    fallback_batches = []
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])

    def fallback(missing, *, period, timeout):
        fallback_batches.append(list(missing))
        data = {}
        for field in ("Close", "Adj Close", "Volume"):
            for sym in missing:
                data[(field, sym)] = [100.0, 101.0] if field != "Volume" else [1000.0, 1200.0]
        frame = pd.DataFrame(data, index=index)
        frame.columns = pd.MultiIndex.from_tuples(frame.columns)
        return frame

    adj, close, vol = yahoo_http.download_daily_bars(
        symbols, period="3mo", max_workers=2, fallback_fn=fallback
    )

    assert len(calls) <= 2, f"expected direct HTTP to stop after 429, got {len(calls)} calls"
    assert fallback_batches == [symbols]
    assert list(close.columns) == symbols
    assert close["ASSET00.SA"].tolist() == [100.0, 101.0]

    # A second batch during the cooldown skips direct HTTP completely and uses fallback directly.
    calls_before = len(calls)
    yahoo_http.download_daily_bars(symbols[:3], period="3mo", max_workers=2, fallback_fn=fallback)
    assert len(calls) == calls_before
    assert fallback_batches[-1] == symbols[:3]


def test_fetch_spark_quotes_skips_direct_http_during_rate_limit_cooldown(monkeypatch):
    calls = install_http(monkeypatch, lambda url, params: FakeResponse({}, status_code=429))
    yahoo_http._record_rate_limit()
    fallback_batches = []
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])

    def fallback(missing, *, start_date, end_date, period, auto_adjust, timeout):
        fallback_batches.append(list(missing))
        return pd.DataFrame({sym: [50.0, 51.0] for sym in missing}, index=index)

    frame = yahoo_http.fetch_spark_quotes(["AAPL", "MSFT", "O"], period="5d", fallback_fn=fallback)

    assert calls == []
    assert fallback_batches == [["AAPL", "MSFT", "O"]]
    assert frame["AAPL"].tolist() == [50.0, 51.0]


def test_market_data_spark_429_triggers_shared_rate_limit_cooldown(monkeypatch):
    import requests
    from utils import market_data

    def rate_limited(*args, **kwargs):
        resp = FakeResponse({}, status_code=429)
        raise requests.HTTPError("429 Too Many Requests", response=resp)

    monkeypatch.setattr(market_data, "_fetch_public_market_data", rate_limited)

    assert not yahoo_http._is_rate_limited()
    assert market_data._spark_batch_rows(("AAPL", "MSFT"), "moves") is None
    assert yahoo_http._is_rate_limited()


def test_home_candles_skips_direct_chart_during_rate_limit_cooldown(monkeypatch):
    from utils import home_candles

    calls = install_http(monkeypatch, lambda url, params: FakeResponse({}, status_code=429))
    yahoo_http._record_rate_limit()
    fallback_symbols = []

    def fake_yfinance(symbol, start):
        fallback_symbols.append(symbol)
        return {"currency": "USD", "bars": [{"date": "2024-01-03", "open": 10.0, "high": 11.0, "low": 9.5, "close": 10.5}]}

    monkeypatch.setattr(home_candles, "_from_yfinance", fake_yfinance)
    home_candles.clear_candle_cache()

    result = home_candles.get_home_candles("AAPL", "AAPL", 1)

    assert calls == []
    assert fallback_symbols == ["AAPL"]
    assert result["status"] == "ok"
    assert len(result["bars"]) == 1
