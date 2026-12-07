"""Independent provider waterfalls in ``utils/portfolio_data`` run concurrently."""

import datetime
import threading
import urllib.parse

import pandas as pd
import pytest


def _arrivals(barrier):
    """Return an ``arrive(tag)`` helper: every tag joins the shared barrier once."""
    arrived, guard = set(), threading.Lock()

    def arrive(tag):
        with guard:
            first = tag not in arrived
            arrived.add(tag)
        if first:
            barrier.wait()
        return tag

    return arrive


def test_portfolio_prices_fetch_yahoo_treasury_and_cdi_concurrently(monkeypatch):
    from utils import portfolio_data

    portfolio_data.get_portfolio_prices.clear()
    dates = pd.bdate_range(end=pd.Timestamp(datetime.date.today()) - pd.Timedelta(days=1), periods=6)
    barrier = threading.Barrier(3, timeout=15)
    arrive = _arrivals(barrier)
    treasury_calls = []
    cdi_calls = []

    def download(symbols, start_date, auto_adjust=True):
        arrive("yahoo")
        assert tuple(symbols) == ("PETR4.SA",)
        return pd.DataFrame({"PETR4.SA": [37.0] * len(dates)}, index=dates)

    def treasury_prices(tickers, start_date, adjusted):
        arrive("treasury")
        treasury_calls.append((tuple(tickers), adjusted))
        return pd.DataFrame({"TD-SELIC-2031": [10000.0] * len(dates)}, index=dates)

    def cdi(start_date):
        arrive("cdi")
        cdi_calls.append(start_date)
        return pd.Series(.0005, index=dates)

    monkeypatch.setattr(portfolio_data, "_download_close", download)
    monkeypatch.setattr(portfolio_data, "treasury_prices", treasury_prices)
    monkeypatch.setattr(portfolio_data, "get_cdi_daily_rates", cdi)

    combined = portfolio_data.get_portfolio_prices(("PETR4.SA", "TD-SELIC-2031", "CDI"), dates[0].date())

    assert list(combined.columns) == ["PETR4.SA", "TD-SELIC-2031", "CDI"]
    assert treasury_calls == [(("TD-SELIC-2031",), True)]
    assert cdi_calls == [dates[0].date()]
    assert combined["PETR4.SA"].tolist() == pytest.approx([37.0] * len(dates))
    assert combined["CDI"].iloc[-1] > combined["CDI"].iloc[0]


def test_foreign_currency_rates_are_downloaded_concurrently(monkeypatch):
    from utils import portfolio_data

    dates = pd.bdate_range(end=pd.Timestamp(datetime.date.today()) - pd.Timedelta(days=1), periods=5)
    barrier = threading.Barrier(2, timeout=15)
    arrive = _arrivals(barrier)
    prices = pd.DataFrame({"AAPL": [10.0] * len(dates), "SAP.DE": [100.0] * len(dates)}, index=dates)

    def download(symbols, start_date, auto_adjust=True):
        assert auto_adjust is True
        if symbols == "BRL=X":
            arrive("usd")
            return pd.Series([5.0] * len(dates), index=dates)
        assert symbols == "EURBRL=X"
        arrive("eur")
        return pd.Series([6.0] * len(dates), index=dates)

    monkeypatch.setattr(portfolio_data, "_download_close", download)

    converted = portfolio_data._convert_foreign_columns_to_brl(
        prices, {"USD": ["AAPL"], "EUR": ["SAP.DE"]}, [], dates[0].date(), auto_adjust=True
    )

    assert converted["AAPL"].tolist() == pytest.approx([50.0] * len(dates))
    assert converted["SAP.DE"].tolist() == pytest.approx([600.0] * len(dates))


def test_bcb_cdi_windows_are_fetched_concurrently_and_keep_order(monkeypatch):
    from utils import portfolio_data

    portfolio_data.get_cdi_daily_rates.clear()
    barrier = threading.Barrier(2, timeout=15)
    arrive = _arrivals(barrier)
    calls = []

    def fetch(url):
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        first = datetime.datetime.strptime(query["dataInicial"][0], "%d/%m/%Y").date()
        last = datetime.datetime.strptime(query["dataFinal"][0], "%d/%m/%Y").date()
        calls.append((first, last))
        arrive(url)
        return [
            {"data": (first + datetime.timedelta(days=1)).strftime("%d/%m/%Y"), "valor": "0.05"},
            {"data": last.strftime("%d/%m/%Y"), "valor": "0.06"},
        ]

    monkeypatch.setattr(portfolio_data, "_fetch_bcb_series", fetch)

    rates = portfolio_data.get_cdi_daily_rates(datetime.date.today() - datetime.timedelta(days=2000))

    assert len(calls) == 2 and calls[0][1] < calls[1][0]
    assert rates.index.is_monotonic_increasing and not rates.index.duplicated().any()
    assert rates.tolist() == pytest.approx([.0005, .0006, .0005, .0006])


def test_selic_rate_sends_an_explicit_http_timeout(monkeypatch):
    from utils import portfolio_data

    portfolio_data.get_selic_rate.clear()
    seen = {}

    class SGS:
        def get(self, code, last=1, timeout=None):
            seen.update(code=code, last=last, timeout=timeout)
            return pd.DataFrame({432: [13.75]})

    monkeypatch.setattr(portfolio_data, "sgs", SGS())

    assert portfolio_data.get_selic_rate() == pytest.approx((1 + .1375) ** (1 / 252) - 1)
    assert seen == {"code": 432, "last": 1, "timeout": portfolio_data._BCB_TIMEOUT_SECONDS}
