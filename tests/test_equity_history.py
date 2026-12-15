"""Deterministic checks for the Yahoo Finance dividend and statement history."""

import datetime as dt
import threading
import time

import pandas as pd
import pytest

from utils import assets, equity_history


class FakeTicker:
    def __init__(self, *, dividends=None, income=None, cash=None, balance=None):
        self.dividends = dividends if dividends is not None else pd.Series(dtype=float)
        self.income_stmt = income if income is not None else pd.DataFrame()
        self.cashflow = cash if cash is not None else pd.DataFrame()
        self.balance_sheet = balance if balance is not None else pd.DataFrame()


@pytest.fixture(autouse=True)
def _clear_history_cache():
    equity_history.get_equity_history.clear()
    yield
    equity_history.get_equity_history.clear()


def _statement(columns, rows):
    return pd.DataFrame({column: list(values) for column, values in zip(columns, zip(*rows))},
                        index=["Total Revenue", "Net Income", "Operating Income"])


def test_history_aggregates_dividends_and_statements(monkeypatch):
    today = dt.date.today()
    recent = pd.Timestamp(today - dt.timedelta(days=30))
    older = pd.Timestamp(today - dt.timedelta(days=200))
    dividends = pd.Series([1.0, 2.0, 0.5, 0.25], index=pd.to_datetime(
        [recent, older, pd.Timestamp("2023-06-01"), pd.Timestamp("2022-06-01")]))
    income = _statement([pd.Timestamp("2025-12-31"), pd.Timestamp("2024-12-31")],
                        [(1000.0, 900.0), (120.0, 100.0), (180.0, 150.0)])
    cash = pd.DataFrame({
        pd.Timestamp("2025-12-31"): [200.0, 80.0],
        pd.Timestamp("2024-12-31"): [180.0, 70.0],
    }, index=["Operating Cash Flow", "Free Cash Flow"])
    balance = pd.DataFrame({
        pd.Timestamp("2025-12-31"): [3000.0, 1500.0],
        pd.Timestamp("2024-12-31"): [2800.0, 1400.0],
    }, index=["Total Assets", "Stockholders Equity"])
    monkeypatch.setattr(equity_history, "_ticker", lambda symbol: FakeTicker(
        dividends=dividends, income=income, cash=cash, balance=balance))
    monkeypatch.setattr(equity_history, "get_yahoo_info", lambda symbol: {
        "currency": "BRL", "lastFiscalYearEnd": 1767139200,
        "revenueGrowth": 0.1, "earningsGrowth": -0.05,
    })

    block = equity_history.get_equity_history("PETR4", "PETR4.SA")

    assert block["available"] is True
    assert block["currency"] == "BRL"
    assert block["dividends"]["total_12m"] == pytest.approx(3.0)
    assert block["dividends"]["payments_12m"] == 2
    assert block["dividends"]["last_payment"] == (today - dt.timedelta(days=30)).isoformat()
    assert {entry["year"] for entry in block["dividends"]["annual"]} == {2022, 2023, today.year}
    assert [row["period_end"] for row in block["statements"]] == ["2025-12-31", "2024-12-31"]
    assert block["statements"][0]["revenue"] == pytest.approx(1000.0)
    assert block["statements"][0]["free_cash_flow"] == pytest.approx(80.0)
    assert block["statements"][0]["total_equity"] == pytest.approx(1500.0)
    assert block["revenue_growth"] == pytest.approx(10.0)
    assert block["earnings_growth"] == pytest.approx(-5.0)
    assert block["fiscal_year_end"] == "2025-12-31"


def test_history_without_dividends_keeps_statements(monkeypatch):
    income = _statement([pd.Timestamp("2025-12-31")], [(500.0, 50.0, 70.0)])
    monkeypatch.setattr(equity_history, "_ticker", lambda symbol: FakeTicker(income=income))
    monkeypatch.setattr(equity_history, "get_yahoo_info", lambda symbol: {"currency": "USD"})

    block = equity_history.get_equity_history("XYZ", "XYZ")

    assert block["available"] is True
    assert block["dividends"] is None
    assert len(block["statements"]) == 1
    assert block["statements"][0]["operating_cash_flow"] is None


def test_history_failure_is_honest(monkeypatch):
    def fail(symbol):
        raise RuntimeError("source down")

    monkeypatch.setattr(equity_history, "_ticker", fail)

    block = equity_history.get_equity_history("PETR4", "PETR4.SA")

    assert block["available"] is False
    assert block["dividends"] is None
    assert block["statements"] == []
    assert "não retornou" in block["note"]


def test_extra_fundamentals_attaches_history(monkeypatch):
    monkeypatch.setattr(assets, "get_yahoo_info", lambda symbol: {
        "currency": "USD", "regularMarketPrice": 100.0, "marketCap": 1_000_000,
        "returnOnEquity": 0.2, "profitMargins": 0.1, "operatingMargins": 0.15,
    })
    monkeypatch.setattr(assets, "get_equity_history", lambda ticker, symbol=None: {
        "ticker": ticker, "available": True, "statements": [], "dividends": None,
    })

    detail = assets.get_extra_asset_fundamentals("AAPL")

    assert detail["history"] == {"ticker": "AAPL", "available": True, "statements": [], "dividends": None}


def test_extra_fundamentals_can_skip_history(monkeypatch):
    monkeypatch.setattr(assets, "get_yahoo_info", lambda symbol: {
        "currency": "USD", "regularMarketPrice": 100.0, "marketCap": 1_000_000,
        "returnOnEquity": 0.2, "profitMargins": 0.1, "operatingMargins": 0.15,
    })
    calls = []
    monkeypatch.setattr(assets, "get_equity_history", lambda ticker, symbol=None: calls.append(ticker) or {
        "ticker": ticker, "available": True, "statements": [], "dividends": None,
    })

    detail = assets.get_extra_asset_fundamentals("AAPL", include_history=False)

    assert "history" not in detail
    assert calls == []


def test_history_uses_an_independent_handle_per_concurrent_property(monkeypatch):
    seen = {}
    handles = []
    lock = threading.Lock()

    def record(name, handle):
        with lock:
            seen[name] = id(handle)

    class RecordingTicker:
        @property
        def dividends(self):
            record("dividends", self)
            return pd.Series([1.0], index=pd.to_datetime(["2025-06-01"]))

        @property
        def income_stmt(self):
            record("income_stmt", self)
            return _statement([pd.Timestamp("2025-12-31")], [(500.0, 50.0, 70.0)])

        @property
        def cashflow(self):
            record("cashflow", self)
            return pd.DataFrame({pd.Timestamp("2025-12-31"): [80.0]}, index=["Operating Cash Flow"])

        @property
        def balance_sheet(self):
            record("balance_sheet", self)
            return pd.DataFrame({pd.Timestamp("2025-12-31"): [900.0]}, index=["Total Assets"])

    def make_ticker(symbol):
        handle = RecordingTicker()
        handles.append(handle)
        return handle

    monkeypatch.setattr(equity_history, "_ticker", make_ticker)
    monkeypatch.setattr(equity_history, "get_yahoo_info", lambda symbol: {"currency": "BRL"})

    block = equity_history.get_equity_history("PETR4", "PETR4.SA")

    assert block["available"] is True
    assert set(seen) == {"dividends", "income_stmt", "cashflow", "balance_sheet"}
    assert len({seen[name] for name in seen}) == 4, "each concurrent property needs its own yfinance handle"
    assert {handle_id for handle_id in seen.values()} <= {id(handle) for handle in handles}


def test_history_upstream_property_calls_are_bounded_by_the_semaphore(monkeypatch):
    release = threading.Event()
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    def enter(value):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            release.wait(5)
        finally:
            with lock:
                state["active"] -= 1
        return value

    class SlowTicker:
        @property
        def dividends(self):
            return enter(pd.Series(dtype=float))

        @property
        def income_stmt(self):
            return enter(pd.DataFrame())

        @property
        def cashflow(self):
            return enter(pd.DataFrame())

        @property
        def balance_sheet(self):
            return enter(pd.DataFrame())

    monkeypatch.setattr(equity_history, "_ticker", lambda symbol: SlowTicker())
    monkeypatch.setattr(equity_history, "get_yahoo_info", lambda symbol: enter({}))

    threads = [
        threading.Thread(target=equity_history.get_equity_history, args=(ticker, f"{ticker}.SA"))
        for ticker in ("AAA3", "BBB3", "CCC3", "DDD3")
    ]
    for thread in threads:
        thread.start()
    try:
        deadline = time.monotonic() + 5
        while state["active"] < 8 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert state["peak"] == 8, "the process-wide semaphore must cap upstream property calls at 8"
    finally:
        release.set()
        for thread in threads:
            thread.join(10)

    assert all(not thread.is_alive() for thread in threads)
    assert state["peak"] <= 8


def test_history_bounds_yahoo_info_with_the_shared_semaphore(monkeypatch):
    acquired = []

    class RecordingSemaphore:
        def __enter__(self):
            acquired.append(True)

        def __exit__(self, *exc_info):
            return False

    monkeypatch.setattr(equity_history, "_UPSTREAM_HISTORY_SEMAPHORE", RecordingSemaphore())
    monkeypatch.setattr(equity_history, "_ticker", lambda symbol: FakeTicker())
    monkeypatch.setattr(equity_history, "get_yahoo_info", lambda symbol: {"currency": "BRL"})

    equity_history.get_equity_history("BOUND3", "BOUND3.SA")

    assert len(acquired) == 5, "info and the four history properties share one semaphore"


def test_history_keeps_dividends_when_a_statement_fails(monkeypatch):
    class PartialTicker:
        @property
        def dividends(self):
            return pd.Series([0.5], index=pd.to_datetime(["2025-06-01"]))

        @property
        def income_stmt(self):
            raise RuntimeError("income unavailable")

        @property
        def cashflow(self):
            return pd.DataFrame({pd.Timestamp("2025-12-31"): [80.0]}, index=["Operating Cash Flow"])

        @property
        def balance_sheet(self):
            raise RuntimeError("balance unavailable")

    monkeypatch.setattr(equity_history, "_ticker", lambda symbol: PartialTicker())
    monkeypatch.setattr(equity_history, "get_yahoo_info", lambda symbol: {"currency": "BRL"})

    block = equity_history.get_equity_history("PETR4", "PETR4.SA")

    assert block["available"] is True
    assert block["dividends"] is not None
    assert block["dividends"]["annual"] == [{"year": 2025, "total": 0.5}]
    assert [row["period_end"] for row in block["statements"]] == ["2025-12-31"]
    assert block["statements"][0]["operating_cash_flow"] == pytest.approx(80.0)
    assert block["statements"][0]["revenue"] is None


def test_history_hydrates_from_l2_after_restart_without_upstream_calls(monkeypatch, tmp_path):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    equity_history.get_equity_history.clear(include_l2=True)
    calls = {"ticker": 0, "info": 0}

    class PersistedTicker(FakeTicker):
        pass

    def make_ticker(symbol):
        calls["ticker"] += 1
        return PersistedTicker(
            dividends=pd.Series([0.5], index=pd.to_datetime(["2025-06-01"])),
            income=_statement([pd.Timestamp("2025-12-31")], [(500.0, 50.0, 70.0)]),
        )

    def load_info(symbol):
        calls["info"] += 1
        return {"currency": "BRL"}

    monkeypatch.setattr(equity_history, "_ticker", make_ticker)
    monkeypatch.setattr(equity_history, "get_yahoo_info", load_info)

    first = equity_history.get_equity_history("PETR4", "PETR4.SA")
    assert first["available"] is True
    assert calls == {"ticker": 4, "info": 1}

    equity_history.get_equity_history.clear()  # simulated process restart: L1 gone, L2 kept
    second = equity_history.get_equity_history("PETR4", "PETR4.SA")

    assert second == first
    assert calls == {"ticker": 4, "info": 1}, "a persisted history block must not touch Yahoo again"
    equity_history.get_equity_history.clear(include_l2=True)


def test_us_history_falls_back_to_nasdaq_statements_when_yahoo_is_empty(monkeypatch):
    monkeypatch.setattr(equity_history, "_ticker", lambda symbol: FakeTicker())
    monkeypatch.setattr(equity_history, "get_yahoo_info", lambda symbol: {})
    statements = [{"period_end": "2025-12-31", "revenue": 4.0e9, "net_income": 1.6e9, "operating_income": None,
                   "operating_cash_flow": None, "free_cash_flow": None, "total_assets": None, "total_equity": None}]
    monkeypatch.setattr(equity_history, "_nasdaq_statements", lambda ticker: statements if ticker == "PLTR" else [])

    block = equity_history.get_equity_history("PLTR", "PLTR")

    assert block["available"] is True
    assert block["source"] == "Nasdaq"
    assert block["statements"] == statements
    assert block["dividends"] is None and block["revenue_growth"] is None
    assert block["fiscal_year_end"] == "2025-12-31"


def test_us_history_falls_back_to_nasdaq_when_yahoo_raises(monkeypatch):
    def fail(symbol):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(equity_history, "_ticker", fail)
    monkeypatch.setattr(equity_history, "_nasdaq_statements", lambda ticker: [{"period_end": "2024-12-31", "revenue": 1.0}])

    block = equity_history.get_equity_history("PLTR", "PLTR")

    assert block["available"] is True and block["source"] == "Nasdaq"


def test_nasdaq_annual_statements_scale_thousands_and_derive_free_cash_flow(monkeypatch):
    def table(rows):
        return {"headers": {"value1": "Period Ending:", "value2": "12/31/2025", "value3": "12/31/2024"},
                "rows": [{"value1": label, "value2": a, "value3": b} for label, a, b in rows]}

    payload = {
        "incomeStatementTable": table([("Total Revenue", "$4,475,446", "$2,865,507"),
                                       ("Operating Income", "$1,414,015", "-$161,201"),
                                       ("Net Income", "$1,625,033", "--")]),
        "balanceSheetTable": table([("Total Assets", "$8,900,392", "$6,340,884"), ("Total Equity", "$7,387,268", "")]),
        "cashFlowTable": table([("Net Cash Flow-Operating", "$2,134,473", "$1,153,865"),
                                ("Capital Expenditures", "-$33,882", "--")]),
    }
    assets.nasdaq_annual_statements.clear()
    monkeypatch.setattr(assets, "_fetch_nasdaq_json", lambda path, params: payload if path == "company/PLTR/financials" else {})

    rows = assets.nasdaq_annual_statements("PLTR")
    assets.nasdaq_annual_statements.clear()

    assert [row["period_end"] for row in rows] == ["2025-12-31", "2024-12-31"]
    assert rows[0]["revenue"] == pytest.approx(4_475_446_000.0)
    assert rows[0]["free_cash_flow"] == pytest.approx(2_100_591_000.0)
    assert rows[1]["operating_income"] == pytest.approx(-161_201_000.0)
    assert rows[1]["net_income"] is None and rows[1]["total_equity"] is None and rows[1]["free_cash_flow"] is None
    # B3 stocks never reach Nasdaq.
    assert assets.nasdaq_annual_statements("PETR4") == []


def test_dividends_short_chart_covers_five_payment_years():
    year = dt.date.today().year
    dates = pd.to_datetime([f"{y}-01-01" for y in range(year - 5, year + 1)])

    class Handle:
        def get_dividends(self, *, period):
            assert period == "5y"
            return pd.Series(range(1, 7), index=dates)

        @property
        def dividends(self):
            pytest.fail("No full chart needed")

    assert equity_history._dividends(Handle())["annual"] == [
        {"year": year - 4 + i, "total": i + 2} for i in range(5)
    ]


@pytest.mark.parametrize("unavailable", [False, True])
def test_dividends_fall_back_for_missing_year_or_short_chart_error(unavailable):
    year = dt.date.today().year
    dates = pd.to_datetime([f"{year - i}-01-01" for i in (5, 4, 3, 1, 0)])
    full = pd.Series([3., 4., 5., 6., 7.], index=dates)

    class Handle:
        dividends = full

        def get_dividends(self, *, period):
            if unavailable:
                raise OSError("short chart failed")
            # The first calendar year of a rolling chart may be partial.
            return full.replace(3., 1.)

    assert equity_history._dividends(Handle()) == equity_history._dividends(FakeTicker(dividends=full))


def test_chart_dividends_use_exchange_dates_and_reject_ambiguous_payments(monkeypatch):
    stamp = int(dt.datetime(2025, 1, 1, 1, tzinfo=dt.timezone.utc).timestamp())
    event = {"date": stamp, "amount": 1.25, "currency": "BRL"}
    chart = {
        "meta": {"symbol": "TEST.SA", "exchangeTimezoneName": "America/Sao_Paulo", "currency": "BRL"},
        "timestamp": [stamp],
        "events": {"dividends": {"first": event}},
    }

    class Response:
        def json(self):
            return {"chart": {"result": [chart]}}

    monkeypatch.setattr(equity_history, "_fetch_public_market_data", lambda *a, **kw: Response())
    series = equity_history._chart_dividends("TEST.SA")
    assert series.to_dict() == {pd.Timestamp("2024-12-31"): 1.25}
    event["currency"] = "USD"
    with pytest.raises(ValueError):
        equity_history._chart_dividends("TEST.SA")
    event["currency"] = "BRL"
    chart["events"]["dividends"]["second"] = event
    with pytest.raises(ValueError):
        equity_history._chart_dividends("TEST.SA")


@pytest.mark.parametrize("mode", ["complete", "partial", "error"])
def test_combined_annual_history_preserves_standard_tables(monkeypatch, mode):
    from types import SimpleNamespace

    periods = pd.date_range("2022-12-31", periods=4, freq="YE")
    fields = ["TotalRevenue", "NetIncome", "EBIT", "OperatingCashFlow",
              "FreeCashFlow", "TotalAssets", "StockholdersEquity"]
    frame = pd.DataFrame({day: range(7) for day in periods}, index=fields)
    standard = frame.rename(index=dict(zip(fields, [
        "Total Revenue", "Net Income", "EBIT", "Operating Cash Flow",
        "Free Cash Flow", "Total Assets", "Stockholders Equity",
    ])))
    expected = equity_history._assemble_statements(standard, standard, standard)
    calls = []

    def read(freq, keys):
        calls.append((freq, keys))
        if mode == "error":
            raise OSError("unavailable")
        if mode == "partial":
            frame.iloc[0, 0] = float("nan")
        return frame

    def ticker(symbol):
        handle = FakeTicker(income=standard.iloc[:3], cash=standard.iloc[3:5], balance=standard.iloc[5:])
        handle._fundamentals = SimpleNamespace(financials=SimpleNamespace(_get_financials_time_series=read))
        return handle

    def fallback(handle, name):
        assert mode != "complete"
        return getattr(handle, name)

    monkeypatch.setattr(equity_history, "_ticker", ticker)
    monkeypatch.setattr(equity_history, "_safe_frame", fallback)
    monkeypatch.setattr(equity_history, "get_yahoo_info", lambda symbol: {"currency": "BRL"})
    assert equity_history.get_equity_history("TEST")["statements"] == expected
    assert len(calls) == 1 and calls[0][0] == "yearly"
    assert set(fields) <= set(calls[0][1])


@pytest.mark.parametrize("chart_error", [False, True])
def test_direct_chart_reuses_five_year_coverage_check(monkeypatch, chart_error):
    year = dt.date.today().year
    dates = pd.to_datetime([f"{year - i}-01-01" for i in range(5)])
    recent = pd.Series(range(1, 6), index=dates)

    class Handle:
        ticker = "TEST.SA"

        def get_dividends(self, *, period):
            assert chart_error and period == "5y"
            return recent

        @property
        def dividends(self):
            pytest.fail("Complete five-year history should be sufficient")

    def chart(symbol):
        assert symbol == "TEST.SA"
        if chart_error:
            raise OSError("chart unavailable")
        return recent

    monkeypatch.setattr(equity_history.yf.ticker, "Ticker", Handle)
    monkeypatch.setattr(equity_history, "_chart_dividends", chart)
    assert equity_history._dividend_series(Handle()) is recent
