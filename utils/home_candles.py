"""Daily unadjusted OHLC candles for the Home Histórico chart, read from Yahoo Finance.

One request fetches a little over a year of sessions per symbol; every range the
chart offers is a slice of that cached year. Prices are the raw quote block
(never the dividend-adjusted close) and each bar is dated by its exchange
session, so a candle matches what the exchange printed that day.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
from urllib.parse import quote as url_quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import requests

from utils import http_client, yahoo_http
from utils.cache import cache_data

logger = logging.getLogger(__name__)

CANDLE_MONTHS = (1, 3, 6, 12)
CANDLE_TTL = 15 * 60
SOURCE = "Yahoo Finance"
_LOOKBACK_DAYS = 400  # 12 months plus margin for holidays and the range cut-off
_TIMEOUT = 8
_FIELDS = ("open", "high", "low", "close")


class CandlesUnavailable(RuntimeError):
    """The provider failed (outage, throttling, malformed payload); nothing is cached."""


def _zone(name: object) -> dt.tzinfo:
    try:
        return ZoneInfo(str(name)) if name else dt.timezone.utc
    except (ZoneInfoNotFoundError, ValueError):
        return dt.timezone.utc


def _price(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _clean(rows) -> list[dict]:
    """Keep real sessions only: four positive prices whose high/low bound the body; last bar wins per date."""
    by_date: dict[str, dict] = {}
    for date, *values in rows:
        prices = [_price(value) for value in values]
        if any(value is None for value in prices):
            continue
        open_, high, low, close = prices
        tolerance = 1e-9 * high
        if high + tolerance < max(open_, close, low) or low - tolerance > min(open_, close):
            continue
        # Four decimals drop float32 noise (48.34000015) without touching a real quote tick.
        by_date[date] = dict(zip(("date", *_FIELDS), (date, *(round(value, 4) for value in prices))))
    return [by_date[date] for date in sorted(by_date)]


def _parse_chart(payload: object) -> dict:
    try:
        result = payload["chart"]["result"][0]  # type: ignore[index]
        meta = result.get("meta") or {}
        stamps = result.get("timestamp") or []
        quote = (result.get("indicators") or {}).get("quote") or [{}]
        columns = [quote[0].get(field) or [] for field in _FIELDS]
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise CandlesUnavailable("Yahoo chart payload without a result") from exc
    zone = _zone(meta.get("exchangeTimezoneName"))
    rows = []
    for position, stamp in enumerate(stamps):
        if not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
            continue
        date = dt.datetime.fromtimestamp(stamp, dt.timezone.utc).astimezone(zone).date().isoformat()
        rows.append((date, *(column[position] if position < len(column) else None for column in columns)))
    currency = str(meta.get("currency") or "").strip().upper() or None
    return {"currency": currency, "bars": _clean(rows)}


def _yfinance_history(symbol: str, start: dt.date) -> pd.DataFrame:
    """Unadjusted daily history through yfinance; the test seam for the fallback."""
    import yfinance as yf

    from utils.market_data import YFINANCE_REQUEST_LOCK

    with YFINANCE_REQUEST_LOCK:
        return yf.Ticker(symbol).history(start=start.isoformat(), interval="1d", auto_adjust=False, timeout=_TIMEOUT)


def _from_yfinance(symbol: str, start: dt.date) -> dict:
    frame = _yfinance_history(symbol, start)
    # yfinance swallows connection errors and 5xx into an empty frame, so emptiness here is not proof of no coverage;
    # only the chart API's 404 is. Same rule as yahoo_http._default_bars_fallback.
    if frame is None or frame.empty or not set(name.title() for name in _FIELDS) <= set(frame.columns):
        raise CandlesUnavailable(f"yfinance returned no OHLC history for {symbol}")
    rows = [(stamp.date().isoformat(), row["Open"], row["High"], row["Low"], row["Close"]) for stamp, row in frame.iterrows()]
    return {"currency": None, "bars": _clean(rows)}


@cache_data(ttl=CANDLE_TTL, max_entries=64)
def _session_year(symbol: str) -> dict:
    """About a year of sessions for one symbol; raises on provider failure so outages are never cached."""
    start = dt.date.today() - dt.timedelta(days=_LOOKBACK_DAYS)
    params = {
        "interval": "1d",
        "period1": int(dt.datetime.combine(start, dt.time.min, dt.timezone.utc).timestamp()),
        "period2": int(dt.datetime.now(dt.timezone.utc).timestamp()) + 86400,
        "includePrePost": "false",
    }
    last_error: Exception | None = None
    if not yahoo_http._is_rate_limited():
        for template in yahoo_http.YAHOO_CHART_URLS:
            url = template.format(symbol=url_quote(symbol, safe=""))
            try:
                return _parse_chart(http_client.http_get(url, params=params, timeout=_TIMEOUT).json())
            except requests.HTTPError as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status == 404:  # Yahoo answers 404 for a symbol it has no chart for: no coverage, not an outage
                    return {"currency": None, "bars": []}
                last_error = exc
                if status == 429:
                    yahoo_http._record_rate_limit()  # other Yahoo callers stop hedging while throttled
                    break  # the alternate host shares the limit
            except (requests.RequestException, ValueError, CandlesUnavailable) as exc:
                last_error = exc
    try:
        return _from_yfinance(symbol, start)
    except Exception as exc:
        raise CandlesUnavailable(f"No OHLC source answered for {symbol}") from (last_error or exc)


def clear_candle_cache() -> None:
    _session_year.clear()


def get_home_candles(ticker: str, symbol: str, months: int) -> dict:
    """Daily candles for the last ``months`` months up to the latest session; never raises on provider failure."""
    if months not in CANDLE_MONTHS:
        raise ValueError(f"months must be one of {CANDLE_MONTHS}")
    base = {"ticker": ticker, "source": SOURCE, "months": months}
    try:
        year = _session_year(symbol)
    except CandlesUnavailable:
        logger.warning("Yahoo Finance candles unavailable for %s", symbol, exc_info=True)
        return {**base, "currency": None, "status": "error", "bars": [],
                "note": "Yahoo Finance não respondeu com as cotações diárias deste ativo."}
    bars = year["bars"]
    if not bars:
        return {**base, "currency": year["currency"], "status": "empty", "bars": [],
                "note": "Yahoo Finance não tem cotações diárias para este ativo."}
    cutoff = (pd.Timestamp(bars[-1]["date"]) - pd.DateOffset(months=months)).date().isoformat()
    return {**base, "currency": year["currency"], "status": "ok", "note": None,
            "bars": [dict(bar) for bar in bars if bar["date"] >= cutoff]}
