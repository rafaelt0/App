"""Keep the network out of the test suite: history has its own unit tests."""

import os

import pytest

from backend import home
from utils import assets, equity_history, yahoo_http

# Every test starts with the shared L2 cache disabled. Tests that need it opt in
# with monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db")).
os.environ.setdefault("B3LAB_CACHE_DB", "off")


def _unavailable(ticker, symbol=None):
    return {
        "ticker": ticker,
        "available": False,
        "currency": None,
        "dividends": None,
        "statements": [],
        "fiscal_year_end": None,
        "revenue_growth": None,
        "earnings_growth": None,
        "source": "Yahoo Finance",
        "note": "stub",
    }


def _empty_institutional_targets(ticker, current_price=None, currency=None, company_name=None, asset_class=None):
    return {"ticker": ticker, "items": [], "sources": []}


@pytest.fixture(autouse=True)
def isolate_l2_cache(monkeypatch):
    monkeypatch.setenv("B3LAB_CACHE_DB", "off")
    monkeypatch.setattr(yahoo_http, "_rate_limit_until", 0.0)


@pytest.fixture(autouse=True)
def stub_equity_history(monkeypatch):
    monkeypatch.setattr(home, "get_equity_history", _unavailable)
    monkeypatch.setattr(assets, "get_equity_history", _unavailable)
    monkeypatch.setattr(home, "get_institutional_targets", _empty_institutional_targets)
    monkeypatch.setattr(home, "get_nasdaq_target_data", lambda ticker: {})
    monkeypatch.setattr(equity_history, "_nasdaq_statements", lambda ticker: [])
