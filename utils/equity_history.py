"""Dividend and annual statement history for listed equities, read from Yahoo Finance (Nasdaq statements for US stocks when Yahoo has none).

Every field is optional: a source that does not publish dividends, statements or a
fiscal-year end returns null for that block instead of a zero or an estimate.
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import logging
import threading
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from utils.cache import cache_data
from utils.formatting import epoch_date, finite_number
from utils.market_data import YAHOO_CHART_URL, _fetch_public_market_data, get_yahoo_info

logger = logging.getLogger(__name__)

HISTORY_TTL = 6 * 3600
MAX_PERIODS = 5
MAX_DIVIDEND_YEARS = 5

# Yahoo history properties are fetched concurrently; this process-wide cap keeps
# one analysis burst from opening an unbounded number of upstream connections.
_HISTORY_WORKERS = 8
_UPSTREAM_HISTORY_SEMAPHORE = threading.BoundedSemaphore(_HISTORY_WORKERS)
_HISTORY_PROPERTIES = ("dividends", "income_stmt", "cashflow", "balance_sheet")
# One shared bounded pool for every request: spawning a fresh pool per call
# would let concurrent analyses create unbounded threads even though the
# upstream calls themselves are capped by the semaphore.
_HISTORY_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=_HISTORY_WORKERS, thread_name_prefix="equity-history",
)

_INCOME_LABELS = {
    "revenue": ("Total Revenue", "Operating Revenue"),
    "net_income": ("Net Income", "Net Income Common Stockholders"),
    "operating_income": ("Operating Income", "EBIT"),
}
_CASH_LABELS = {
    "operating_cash_flow": ("Operating Cash Flow", "Total Cash From Operating Activities"),
    "free_cash_flow": ("Free Cash Flow",),
}
_BALANCE_LABELS = {
    "total_assets": ("Total Assets",),
    "total_equity": ("Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"),
}


def _ticker(symbol: str):
    """Yahoo handle; tests replace this single seam."""
    return yf.Ticker(symbol)


def _bounded(call):
    """Run one upstream history call under the process-wide concurrency cap."""
    with _UPSTREAM_HISTORY_SEMAPHORE:
        return call()


def _safe_frame(handle, name: str) -> pd.DataFrame | None:
    try:
        frame = getattr(handle, name, None)
    except Exception:
        logger.warning("Yahoo Finance %s unavailable for history", name, exc_info=True)
        return None
    return frame if isinstance(frame, pd.DataFrame) and not frame.empty else None


def _period(column: Any) -> pd.Timestamp | None:
    try:
        stamp = pd.Timestamp(column)
    except (TypeError, ValueError):
        return None
    if pd.isna(stamp):
        return None
    return stamp.tz_localize(None) if stamp.tzinfo is not None else stamp


def _periods(frame: pd.DataFrame | None) -> dict[pd.Timestamp, Any]:
    """Map each normalized period end to the frame's original column."""
    if frame is None:
        return {}
    result = {}
    for column in frame.columns:
        stamp = _period(column)
        if stamp is not None:
            result[stamp.normalize()] = column
    return result


def _cell(frame: pd.DataFrame | None, column: Any, labels: tuple[str, ...]) -> float | None:
    if frame is None or column is None:
        return None
    for label in labels:
        if label in frame.index:
            value = finite_number(frame.at[label, column])
            if value is not None:
                return value
    return None


def _chart_dividends(symbol: str) -> pd.Series:
    """Read only dividend events, avoiding daily price adjustment and joins."""
    response = _fetch_public_market_data(
        YAHOO_CHART_URL.format(symbol=quote(symbol, safe="")),
        params={"range": "5y", "interval": "1d", "events": "div"},
    )
    chart = response.json()["chart"]["result"][0]
    meta = chart["meta"]
    if meta["symbol"] != symbol:
        raise ValueError("Unexpected Yahoo chart symbol")
    zone = ZoneInfo(meta["exchangeTimezoneName"])
    timestamps = set(chart["timestamp"])
    payments = {}
    for event in chart.get("events", {}).get("dividends", {}).values():
        day = dt.datetime.fromtimestamp(event["date"], zone).date()
        amount = finite_number(event["amount"])
        if (event["date"] not in timestamps or day in payments or amount is None
                or event.get("currency") not in (None, "", meta["currency"])):
            raise ValueError("Ambiguous dividend event")
        if amount:
            payments[day] = amount
    return pd.Series(list(payments.values()), index=pd.to_datetime(list(payments)), dtype=float).sort_index()


def _dividend_series(handle):
    """Use a five-year chart only when it covers every displayed payment year."""
    fetch = getattr(handle, "get_dividends", None)
    if callable(fetch):
        try:
            if isinstance(handle, yf.ticker.Ticker):
                try:
                    recent = _chart_dividends(handle.ticker)
                except Exception:
                    logger.debug("Direct dividend chart unavailable", exc_info=True)
                    recent = fetch(period="5y")
            else:
                recent = fetch(period="5y")
            # The oldest calendar year can be truncated. Sparse payers need
            # the full series because we show the last five *paying* years.
            if isinstance(recent, pd.Series) and isinstance(recent.index, pd.DatetimeIndex):
                first_full_year = dt.date.today().year - MAX_DIVIDEND_YEARS + 1
                years = {stamp.year for stamp, amount in recent.items()
                         if stamp.year >= first_full_year and finite_number(amount) is not None}
                if len(years) >= MAX_DIVIDEND_YEARS:
                    return recent
        except Exception:
            logger.debug("Short dividend history unavailable", exc_info=True)
    return getattr(handle, "dividends", None)


def _dividends(handle) -> dict[str, Any] | None:
    try:
        series = _dividend_series(handle)
    except Exception:
        logger.warning("Yahoo Finance dividends unavailable for history", exc_info=True)
        return None
    if not isinstance(series, pd.Series) or series.empty:
        return None
    payments = []
    for stamp, value in series.items():
        amount = finite_number(value)
        date = _period(stamp)
        if amount is None or date is None:
            continue
        payments.append((date.date(), amount))
    if not payments:
        return None
    today = dt.date.today()
    window_start = today - dt.timedelta(days=365)
    recent = [(date, amount) for date, amount in payments if window_start <= date <= today]
    by_year: dict[int, float] = {}
    for date, amount in payments:
        by_year[date.year] = by_year.get(date.year, 0.0) + amount
    years = sorted(by_year)[-MAX_DIVIDEND_YEARS:]
    return {
        "total_12m": round(sum(amount for _, amount in recent), 6) if recent else 0.0,
        "last_payment": max(date for date, _ in payments).isoformat(),
        "payments_12m": len(recent),
        "annual": [{"year": year, "total": round(by_year[year], 6)} for year in years],
    }


def _combined_statements(handle):
    """Ask the pinned yfinance reader for just the annual rows used by Home."""
    try:
        # Only request aliases exposed by the three standard Yahoo tables.
        tables = yf.const.fundamentals_keys
        keys = set(tables["financials"] + tables["cash-flow"] + tables["balance-sheet"])
        names = {}
        for group in (_INCOME_LABELS, _CASH_LABELS, _BALANCE_LABELS):
            for alternatives in group.values():
                for label in alternatives:
                    key = label.replace(" ", "")
                    if key in keys:
                        names[key] = label
        reader = handle._fundamentals.financials
        frame = reader._get_financials_time_series("yearly", list(names)).rename(index=names)
        rows = _assemble_statements(frame, frame, frame)
        # Yahoo normally supplies four annual periods. Retry the original
        # tables for short histories or any missing metric (e.g. banks).
        if len(rows) >= 4 and all(value is not None for row in rows for value in row.values()):
            return rows
    except Exception:
        logger.debug("Combined Yahoo statements unavailable", exc_info=True)
    return None


def _statements(handle) -> list[dict[str, Any]]:
    return _assemble_statements(
        _safe_frame(handle, "income_stmt"),
        _safe_frame(handle, "cashflow"),
        _safe_frame(handle, "balance_sheet"),
    )


def _assemble_statements(
    income: pd.DataFrame | None, cash: pd.DataFrame | None, balance: pd.DataFrame | None,
) -> list[dict[str, Any]]:
    income_periods = _periods(income)
    cash_periods = _periods(cash)
    balance_periods = _periods(balance)
    periods = sorted(set(income_periods) | set(cash_periods) | set(balance_periods), reverse=True)[:MAX_PERIODS]
    rows = []
    for period in periods:
        row = {
            "period_end": period.date().isoformat(),
            "revenue": _cell(income, income_periods.get(period), _INCOME_LABELS["revenue"]),
            "net_income": _cell(income, income_periods.get(period), _INCOME_LABELS["net_income"]),
            "operating_income": _cell(income, income_periods.get(period), _INCOME_LABELS["operating_income"]),
            "operating_cash_flow": _cell(cash, cash_periods.get(period), _CASH_LABELS["operating_cash_flow"]),
            "free_cash_flow": _cell(cash, cash_periods.get(period), _CASH_LABELS["free_cash_flow"]),
            "total_assets": _cell(balance, balance_periods.get(period), _BALANCE_LABELS["total_assets"]),
            "total_equity": _cell(balance, balance_periods.get(period), _BALANCE_LABELS["total_equity"]),
        }
        if any(value is not None for key, value in row.items() if key != "period_end"):
            rows.append(row)
    return rows


def _empty(ticker: str, note: str | None = None) -> dict[str, Any]:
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
        "note": note,
    }


def _nasdaq_statements(ticker: str) -> list[dict[str, Any]]:
    """Nasdaq annual statements for US stocks and REITs; tests replace this seam."""
    from utils.assets import nasdaq_annual_statements

    return nasdaq_annual_statements(ticker)


def _nasdaq_fallback(canonical: str) -> dict[str, Any] | None:
    """Nasdaq annual statements when Yahoo returns nothing for a US stock or REIT.

    Nasdaq publishes no dividend history or growth rates, so those stay null.
    """
    try:
        statements = _nasdaq_statements(canonical)
    except Exception:
        logger.warning("Nasdaq history unavailable for %s", canonical, exc_info=True)
        return None
    if not statements:
        return None
    return {
        "ticker": canonical,
        "available": True,
        "currency": "USD",
        "dividends": None,
        "statements": statements,
        "fiscal_year_end": statements[0]["period_end"],
        "revenue_growth": None,
        "earnings_growth": None,
        "source": "Nasdaq",
        "note": None,
    }


@cache_data(ttl=HISTORY_TTL, stale=86400, max_entries=512, persist=True,
            cache_if=lambda block: block.get("available"))
def get_equity_history(ticker: str, symbol: str | None = None) -> dict[str, Any]:
    """Dividends and annual statements for one listed equity; never raises."""
    canonical = str(ticker or "").strip().upper()
    yahoo_symbol = str(symbol or canonical).strip()
    if not canonical or not yahoo_symbol:
        return _empty(canonical, "Ticker inválido para histórico.")
    try:
        # One handle per concurrently accessed property: a single yf.Ticker
        # instance is not safe to query from several threads at once.
        handles = {name: _ticker(yahoo_symbol) for name in _HISTORY_PROPERTIES}
        info_future = _HISTORY_POOL.submit(_bounded, lambda: get_yahoo_info(yahoo_symbol))
        dividends_future = _HISTORY_POOL.submit(_bounded, lambda: _dividends(handles["dividends"]))
        statements = None
        income = handles["income_stmt"]
        if yf.__version__ == "0.2.65" and hasattr(income, "_fundamentals"):
            statements = _HISTORY_POOL.submit(_bounded, lambda: _combined_statements(income)).result()
        if statements is None:
            frames = [_HISTORY_POOL.submit(_bounded, lambda key=name: _safe_frame(handles[key], key))
                      for name in ("income_stmt", "cashflow", "balance_sheet")]
            statements = _assemble_statements(*(future.result() for future in frames))
        info = info_future.result() or {}
        dividends = dividends_future.result()
    except Exception:
        logger.warning("Yahoo Finance history unavailable for %s", yahoo_symbol, exc_info=True)
        return _nasdaq_fallback(canonical) or _empty(canonical, "Yahoo Finance não retornou o histórico deste ativo.")
    currency = str(info.get("currency") or "").strip().upper() or None
    if currency is None:
        try:
            from utils.assets import asset_currency

            currency = asset_currency(yahoo_symbol)
        except Exception:
            currency = None
    growth = finite_number(info.get("revenueGrowth"))
    earnings_growth = finite_number(info.get("earningsGrowth"))
    available = bool(dividends or statements)
    if not available and (fallback := _nasdaq_fallback(canonical)) is not None:
        return fallback
    return {
        "ticker": canonical,
        "available": available,
        "currency": currency,
        "dividends": dividends,
        "statements": statements,
        "fiscal_year_end": epoch_date(info.get("lastFiscalYearEnd")),
        "revenue_growth": growth * 100.0 if growth is not None else None,
        "earnings_growth": earnings_growth * 100.0 if earnings_growth is not None else None,
        "source": "Yahoo Finance",
        "note": None if available else "Yahoo Finance não retornou proventos nem demonstrações para este ativo.",
    }
