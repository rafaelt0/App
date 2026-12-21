"""Shared cached access to B3 fundamentals and Yahoo Finance market targets.

Fetching the full Fundamentus table is expensive (scrapes & parses ~300+
tickers), so route callers through this module's shared cache.
"""

import datetime
import logging
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path
from urllib.parse import quote as url_quote, urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


import numpy as np
import pandas as pd
import requests
from utils import http_client, yahoo_http
from utils.cache import cache_data
import yfinance as yf
from utils.formatting import normalize_numeric_text

logger = logging.getLogger(__name__)
# Captured before anything can monkeypatch it, so tests that replace
# ``yf.download`` keep their deterministic seam.
_DEFAULT_YF_DOWNLOAD = yf.download
# ponytail: one global lock serializes Fundamentus' requests.Session patch;
# use private sessions instead if the shared fetch needs more concurrency.
FUNDAMENTUS_REQUEST_LOCK = threading.Lock()
# yfinance.download keeps state shared by the whole process (`shared._DFS` and
# the error table), and two downloads in flight corrupt it — "dictionary changed
# size during iteration" — or drop columns. Serialize every yf.download call on
# this lock, including the ones in market_strip and portfolio_data.
# yf.Ticker(symbol).info does not touch shared._DFS and uses YfData's own
# cookie lock, so it runs concurrently without blocking behind bulk downloads.
YFINANCE_REQUEST_LOCK = threading.Lock()
DAY_SECONDS = 86400
# Covers a weekend plus a holiday. Within it a stale quote snapshot is served at
# once, labelled with its fetch time, while a background refresh replaces it.
QUOTE_STALE_SECONDS = 4 * DAY_SECONDS
YAHOO_CHART_URL = "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
YAHOO_SPARK_URL = "https://query1.finance.yahoo.com/v7/finance/spark"
# Yahoo's spark endpoint answers at most this many symbols per request.
SPARK_BATCH_SIZE = 20
# Spark batches run concurrently, but stay well below Yahoo's rate limit.
SPARK_WORKERS = 4
# Explicit socket timeouts for the provider calls that yfinance does not bound.
_YF_INFO_TIMEOUT_SECONDS = 8
_FUNDAMENTUS_TIMEOUT_SECONDS = 20
# Fundamentus' Liq.2meses is a two-month mean; 61 days covers the sessions.
LIQUIDITY_WINDOW_DAYS = 61
# Chart history is fetched one symbol at a time and only on the fallback path.
LIQUIDITY_WORKERS = 6


def _clear_fundamentus_http_cache() -> None:
    """Remove non-expiring Fundamentus result responses before a fresh fetch."""
    import requests_cache

    with requests_cache.CachedSession("http_cache") as session:
        cache = session.cache
        for key in list(cache.responses.keys()):
            response = cache.responses.get(key)
            if response is None:
                continue
            url = urlsplit(response.url)
            if url.hostname == "www.fundamentus.com.br" and url.path == "/resultado.php":
                cache.delete(key)


def _normalize_listed_stocks(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize the local stock-universe schema."""
    required = {"Ticker", "Setor"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"B3 universe is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("B3 universe is empty")
    frame = frame.copy()
    frame["Ticker"] = frame["Ticker"].astype(str).str.strip().str.upper()
    frame = frame[frame["Ticker"].ne("") & frame["Ticker"].ne("NAN")]
    for column in ("Empresa", "RazaoSocial"):
        if column in frame:
            frame[column] = frame[column].fillna("").astype(str).str.strip()
    if frame.empty:
        raise ValueError("B3 universe contains no valid tickers")
    return frame.drop_duplicates(subset=["Ticker"]).reset_index(drop=True)


@cache_data(ttl=3600)
def get_listed_stocks() -> pd.DataFrame:
    """Load the shared local B3 universe once per hour."""
    frame = pd.read_csv(Path(__file__).resolve().parent.parent / "acoes-listadas-b3.csv")
    return _normalize_listed_stocks(frame)


def clean_numeric_column(col):
    """Parse Brazilian decimals and thousands into numeric values."""
    dtype = getattr(col, "dtype", None)
    if isinstance(col, pd.Series) and isinstance(dtype, np.dtype):
        if dtype.kind == "f":
            result = pd.to_numeric(col, errors="coerce").astype("float64", copy=True)
            values = result.to_numpy(copy=False)
            if not np.isfinite(values).all():
                result = result.mask(~np.isfinite(values))
            return result
        if dtype.kind in "iu":
            return pd.to_numeric(col, errors="coerce").astype("int64", copy=True)
        if dtype.kind == "b":
            return pd.Series(np.nan, index=col.index, dtype="float64")
    return pd.to_numeric(col.map(normalize_numeric_text), errors="coerce")


@cache_data(ttl=900, max_entries=512, cache_if=bool, persist=True)
def get_yahoo_info(symbol):
    """Share the full Yahoo response between analysis, screener, and analyst consensus."""
    return _yahoo_info(symbol)


_YF_INFO_THREAD_TIMEOUT = threading.local()
_YF_WRAP_LOCK = threading.Lock()


def _install_bounded_yf_raw_json(data):
    """Install a thread-local timeout cap once per YfData client (never stack wrappers)."""
    raw_json = getattr(data, "get_raw_json", None)
    if raw_json is None or getattr(raw_json, "_b3lab_bounded", False):
        return
    with _YF_WRAP_LOCK:
        raw_json = getattr(data, "get_raw_json", None)
        if raw_json is None or getattr(raw_json, "_b3lab_bounded", False):
            return

        def bounded(url, params=None, timeout=30):
            cap = getattr(_YF_INFO_THREAD_TIMEOUT, "limit", None)
            if cap is not None:
                limit = timeout if isinstance(timeout, (int, float)) else cap
                return raw_json(url, params=params, timeout=min(limit, cap))
            return raw_json(url, params=params, timeout=timeout)

        bounded._b3lab_bounded = True
        data.get_raw_json = bounded


def _yahoo_info(symbol):
    """Read Yahoo's quote summary with an explicit request timeout.

    ``yfinance.Ticker.info`` calls its shared ``YfData`` client without a timeout,
    so a slow Yahoo answer could hold a worker for the client's 30-second default.
    We install a thread-local cap once on the client so repeated calls never stack
    wrappers and unrelated requests keep their own timeouts.
    """
    ticker = yf.Ticker(symbol)
    data = getattr(ticker, "_data", None)
    if data is not None:
        _install_bounded_yf_raw_json(data)
    prev = getattr(_YF_INFO_THREAD_TIMEOUT, "limit", None)
    _YF_INFO_THREAD_TIMEOUT.limit = _YF_INFO_TIMEOUT_SECONDS
    try:
        return ticker.info or {}
    finally:
        _YF_INFO_THREAD_TIMEOUT.limit = prev


def _positive_number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _delayed_price(value):
    """A delayed print as a float; a zero quote is the documented -100% case, anything unusable is None."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def session_change(closes, price, bar_is_current=None, rounded_bar=False):
    """One-session fractional move, or None when no adjacent prior close exists.

    A hole between the last two valid closes is a longer span, not a daily
    change, so it stays None. A delayed price that has moved past the last bar
    is measured against that bar only when the bar is the series' final session.
    ``bar_is_current`` is True when timestamps prove the last bar is the session
    ``price`` belongs to (the move is measured against the prior bar), False when
    they prove it is an earlier session (the move is price against that bar even
    when equal), and None when identity is unknown, so price equality decides.
    ``rounded_bar`` applies only to unknown identity and allows Yahoo's index rounding (a
    ^BVSP bar of 165174.0 against a price of 165174.38) to count as the same bar.
    """
    if not isinstance(closes, list):
        return None
    if price is not None:
        price = _delayed_price(price)
        if price is None:
            return None
    valid = []
    for index, value in enumerate(closes):
        number = _positive_number(value)
        if number is not None:
            valid.append((index, number))
    if not valid:
        return None
    last_index, last_close = valid[-1]
    tolerance = 1e-5 if rounded_bar else 1e-8
    if bar_is_current is None:
        same_bar = price is not None and abs(price - last_close) / last_close <= tolerance
    else:
        same_bar = price is not None and bar_is_current
    if price is not None and not same_bar:
        if last_index != len(closes) - 1:
            return None
        return price / last_close - 1
    if len(valid) < 2 or last_index - valid[-2][0] != 1:
        return None
    # The shown price and its change must agree, even when the current bar lags the quote.
    return (price if price is not None else last_close) / valid[-2][1] - 1


def _fetch_public_market_data(url, session=None, **kwargs):
    """Bypass the global HTTP cache installed by the Fundamentus stock scraper.

    The pooled shared session keeps keep-alive connections across calls; callers
    that already hold a session (the spark batches) pass it to share one pool.
    """
    return _public_get(session or http_client.get_session(), url, **kwargs)


def _public_get(session, url, **kwargs):
    response = session.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=4, **kwargs)
    response.raise_for_status()
    return response


def _quote_date(stamp, zone_name):
    """Exchange-local calendar date for a Yahoo epoch quote stamp."""
    try:
        zone = ZoneInfo(zone_name or "UTC")
    except (TypeError, ValueError, ZoneInfoNotFoundError):
        zone = datetime.timezone.utc
    try:
        return datetime.datetime.fromtimestamp(stamp, zone).date().isoformat()
    except (OSError, OverflowError, ValueError):
        return None


def _average_daily_volume(result) -> float | None:
    """Mean daily volume over the last two months of real chart sessions."""
    timestamps = result.get("timestamp")
    blocks = (result.get("indicators") or {}).get("quote") or []
    volumes = blocks[0].get("volume") if blocks and isinstance(blocks[0], dict) else None
    if not isinstance(timestamps, list) or not isinstance(volumes, list):
        return None
    pairs = []
    for stamp, volume in zip(timestamps, volumes):
        stamp, volume = _positive_number(stamp), _positive_number(volume)
        if stamp is not None and volume is not None:
            pairs.append((stamp, volume))
    if not pairs:
        return None
    latest = max(stamp for stamp, _ in pairs)
    window = [volume for stamp, volume in pairs if stamp >= latest - LIQUIDITY_WINDOW_DAYS * DAY_SECONDS]
    return sum(window) / len(window) if len(window) > 1 else None


def _trailing_dividend_rate(result) -> float | None:
    """Cash dividends per share over the 365 days ending at the chart's last session.

    A missing events block is unknown. An empty dividend map means the window
    paid nothing, which is a real yield of zero rather than a blank.
    """
    events = result.get("events")
    if not isinstance(events, dict) or "dividends" not in events:
        return None
    dividends = events.get("dividends")
    if not isinstance(dividends, dict):
        return None
    latest = None
    for stamp in result.get("timestamp") or []:
        stamp = _positive_number(stamp)
        if stamp is not None and (latest is None or stamp > latest):
            latest = stamp
    if latest is None:
        return None
    cutoff = latest - 365 * DAY_SECONDS
    total = 0.0
    for item in dividends.values():
        if not isinstance(item, dict):
            continue
        stamp = _positive_number(item.get("date"))
        try:
            amount = float(item.get("amount"))
        except (TypeError, ValueError):
            continue
        if stamp is not None and stamp >= cutoff and math.isfinite(amount) and amount > 0:
            total += amount
    return total


def _fetch_public_chart_stats(symbol):
    """Two-month average daily volume and trailing dividends from Yahoo's public chart."""
    empty = {"volume": None, "dividend_rate": None}
    try:
        response = _fetch_public_market_data(
            YAHOO_CHART_URL.format(symbol=url_quote(symbol, safe="")),
            params={"range": "1y", "interval": "1d", "events": "div"},
        )
        results = (response.json().get("chart") or {}).get("result") or []
        result = results[0] if results and isinstance(results[0], dict) else None
        if not isinstance(result, dict) or (result.get("meta") or {}).get("symbol") != symbol:
            return symbol, empty
        return symbol, {"volume": _average_daily_volume(result), "dividend_rate": _trailing_dividend_rate(result)}
    except (requests.RequestException, AttributeError, KeyError, TypeError, ValueError):
        logger.debug("Yahoo Finance chart history unavailable for %s", symbol, exc_info=True)
        return symbol, empty


def _spark_batch_rows(batch, label):
    """One spark request's rows, or None when the batch fails.

    The session is resolved *inside* the worker thread so every concurrent
    batch uses its own thread-local pooled session instead of sharing one
    connection pool and cookie jar across threads.
    """
    try:
        response = _fetch_public_market_data(
            YAHOO_SPARK_URL,
            params={"symbols": ",".join(sorted(batch)), "range": "5d", "interval": "1d"},
            session=http_client.get_session(),
        )
        rows = response.json()["spark"]["result"]
        if not isinstance(rows, list):
            raise ValueError("Yahoo Finance não retornou uma lista de cotações.")
        return rows
    except requests.HTTPError as exc:
        if getattr(getattr(exc, "response", None), "status_code", None) == 429:
            yahoo_http._record_rate_limit()
        logger.warning("Yahoo Finance %s unavailable for %s", label, ", ".join(sorted(batch)), exc_info=True)
        return None
    except (requests.RequestException, AttributeError, KeyError, TypeError, ValueError):
        logger.warning("Yahoo Finance %s unavailable for %s", label, ", ".join(sorted(batch)), exc_info=True)
        return None


def _spark_batches(symbols, label, failed=None):
    """Yield ``(symbol, first spark entry)`` per batch, in symbol order.

    Batches run with bounded concurrency over the shared pooled transport;
    every worker owns its thread-local session. Results are consumed in batch
    order, so callers keep the same deterministic output they had when every
    request was sequential. Symbols of batches that failed outright are
    appended to ``failed`` when a list is given.
    """
    batches = [tuple(symbols[offset:offset + SPARK_BATCH_SIZE]) for offset in range(0, len(symbols), SPARK_BATCH_SIZE)]
    if not batches:
        return
    with ThreadPoolExecutor(max_workers=min(SPARK_WORKERS, len(batches))) as pool:
        results = list(pool.map(lambda batch: _spark_batch_rows(batch, label), batches))
    for batch, rows in zip(batches, results):
        if rows is None:
            if failed is not None:
                failed.extend(batch)
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            symbol, items = row.get("symbol"), row.get("response")
            if not isinstance(symbol, str) or symbol not in batch or not isinstance(items, list) or not items:
                continue
            yield symbol, items[0]


@cache_data(ttl=120, cache_if=bool)
def get_yahoo_quotes(symbols: tuple[str, ...]) -> dict[str, dict]:
    """Load delayed, unadjusted market quotes without requesting corporate fundamentals."""
    quotes = {}
    for symbol, item in _spark_batches(symbols, "quotes"):
        meta = item.get("meta") if isinstance(item, dict) else None
        if not isinstance(meta, dict):
            continue
        price = _positive_number(meta.get("regularMarketPrice"))
        currency = meta.get("currency")
        stamp = _positive_number(meta.get("regularMarketTime"))
        if meta.get("symbol") != symbol or price is None or stamp is None:
            continue
        if not isinstance(currency, str) or len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            continue
        quote_date = _quote_date(stamp, meta.get("exchangeTimezoneName"))
        if quote_date is None:
            continue
        quotes[symbol] = {
            "price": price, "currency": currency, "last_quote_date": quote_date,
            "low_52w": _positive_number(meta.get("fiftyTwoWeekLow")),
            "high_52w": _positive_number(meta.get("fiftyTwoWeekHigh")),
            "source": "Yahoo Finance",
        }
    return quotes


def _has_timestamps(closes, timestamps):
    return isinstance(closes, list) and isinstance(timestamps, list) and len(timestamps) == len(closes)


def _last_bar_is_current(closes, timestamps, meta, quote_date):
    """True when the last valid bar is dated on the quote's exchange-local day, False when it is
    an earlier day, None when the timestamps cannot say."""
    if not _has_timestamps(closes, timestamps):
        return None
    for index in range(len(closes) - 1, -1, -1):
        if _positive_number(closes[index]) is not None:
            stamp = _positive_number(timestamps[index])
            bar_date = _quote_date(stamp, meta.get("exchangeTimezoneName")) if stamp is not None else None
            return None if bar_date is None else bar_date == quote_date
    return None


def _spark_move(symbol, meta, closes, timestamps=None):
    """Delayed last price and session change from one spark meta block, or None."""
    if not isinstance(meta, dict):
        return None
    price = _positive_number(meta.get("regularMarketPrice"))
    currency = meta.get("currency")
    stamp = _positive_number(meta.get("regularMarketTime"))
    if meta.get("symbol") != symbol or price is None or stamp is None:
        return None
    if not isinstance(currency, str) or len(currency) != 3 or not currency.isascii() or not currency.isalpha():
        return None
    quote_date = _quote_date(stamp, meta.get("exchangeTimezoneName"))
    if quote_date is None:
        return None
    try:
        digits = int(meta.get("priceHint"))
    except (TypeError, ValueError):
        digits = 2
    identity = _last_bar_is_current(closes, timestamps, meta, quote_date)
    return {
        "price": price,
        "change": session_change(closes, price, identity, symbol.startswith("^") and identity is None),
        "currency": currency,
        "digits": min(6, max(0, digits)),
        "as_of": quote_date,
        "source": "Yahoo Finance",
    }


@cache_data(ttl=120, stale=QUOTE_STALE_SECONDS, cache_if=bool)
def get_yahoo_moves(symbols: tuple[str, ...]) -> dict[str, dict]:
    """Delayed last price and one-session change for Yahoo symbols.

    A failed batch is skipped. Symbols missing from the response are missing
    here too; nothing is filled in from a reference price.
    """
    moves = {}
    for symbol, item in _spark_batches(symbols, "moves"):
        indicators = item.get("indicators") if isinstance(item, dict) else None
        blocks = indicators.get("quote") if isinstance(indicators, dict) else None
        closes = blocks[0].get("close") if isinstance(blocks, list) and blocks and isinstance(blocks[0], dict) else None
        move = _spark_move(symbol, item.get("meta") if isinstance(item, dict) else None, closes, item.get("timestamp") if isinstance(item, dict) else None)
        if move is not None:
            moves[symbol] = move
    return moves


def get_yahoo_spark_entries(symbols, failed=None) -> dict[str, dict]:
    """Uncached delayed move plus the spark meta fields market-hours policy needs.

    Callers own caching: the live tape keeps its own short per-symbol TTL.
    Symbols Yahoo omits are absent from the result; symbols of batches that
    failed outright are also appended to ``failed`` when a list is given.
    A malformed row only loses its own symbol.
    """
    entries = {}
    for symbol, item in _spark_batches(tuple(symbols), "tape", failed):
        if not isinstance(item, dict):
            continue
        indicators = item.get("indicators")
        blocks = indicators.get("quote") if isinstance(indicators, dict) else None
        closes = blocks[0].get("close") if isinstance(blocks, list) and blocks and isinstance(blocks[0], dict) else None
        meta = item.get("meta")
        try:
            move = _spark_move(symbol, meta, closes, item.get("timestamp"))
        except (AttributeError, TypeError, ValueError, OverflowError):
            logger.debug("Malformed Yahoo spark row for %s", symbol, exc_info=True)
            continue
        if move is None:
            continue
        period = meta.get("currentTradingPeriod")
        entries[symbol] = {
            "move": move,
            "meta": {
                "exchangeTimezoneName": meta.get("exchangeTimezoneName"),
                "instrumentType": meta.get("instrumentType"),
                "currentTradingPeriod": {"regular": (period or {}).get("regular")} if isinstance(period, dict) else None,
            },
        }
    return entries


def _rate_token(rate: float) -> str:
    return str(int(rate)) if float(rate).is_integer() else f"{rate:g}"


def _rate_digits(rate: float) -> int:
    if abs(rate - round(rate)) < 1e-9:
        return 0
    if abs(rate * 10 - round(rate * 10)) < 1e-6:
        return 1
    return 2


def _contract_rate_quote(ticker: str) -> dict | None:
    """Contract rate written into the ticker, or None when the ticker does not name one.

    The number is the contracted percent of CDI or the contracted rate in
    percent a year. It is not a unit price, and it has no daily change.
    """
    from utils.assets import parse_fixed_income_asset

    spec = parse_fixed_income_asset(ticker)
    if spec is None or spec.get("ticker") != ticker:
        return None
    try:
        rate = float(spec["rate"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(rate):
        return None
    kind = spec.get("kind")
    token = _rate_token(rate)
    if kind == "cdi_pct" and re.search(rf"(?:^|-){re.escape(token)}CDI$", ticker):
        note, detail = "do CDI", "percentual contratado do CDI"
    elif kind == "ipca_plus" and re.search(rf"IPCA\+{re.escape(token)}$", ticker):
        note, detail = "a.a.", "taxa real contratada, IPCA+"
    elif kind == "cdi_spread" and "CDI+" in ticker:
        note, detail = "a.a.", "adicional contratado sobre o CDI"
    elif kind == "prefixado" and ticker.startswith("PRE-"):
        note, detail = "a.a.", "taxa prefixada contratada"
    else:
        return None
    return {
        "price": rate,
        "change": None,
        "currency": None,
        "digits": _rate_digits(rate),
        "as_of": None,
        "unit": "percent",
        "change_unit": None,
        "note": note,
        "source": f"Taxa contratada do título · {detail}, não é preço de mercado",
    }


def monitor_quotes(tickers: tuple[str, ...]) -> dict:
    """Delayed quotes for the home monitor.

    Listed names and catalog assets with a Yahoo symbol keep the delayed spark
    quote. Tesouro Direto titles that this app prices use the Tesouro
    Transparente buy PU. CDI uses the BCB annualized rate. A ticker that names
    its own contract, such as CDB % do CDI or IPCA+, shows that rate. Nothing
    is filled from a catalog reference price. A provider that fails leaves the
    ticker in `missing`. Titles with no market symbol and no rate stay in
    `unquoted`.
    """
    from utils.assets import EXTRA_ASSETS_BY_TICKER
    from utils.fund_data import get_cdi_annual_move
    from utils.treasury_data import resolve_treasury_ticker, treasury_moves

    listed = set(get_listed_stocks()["Ticker"])
    symbol_for = {}
    treasury_for = {}
    unquoted = []
    wants_cdi = False
    contract_quotes = {}
    for ticker in tickers:
        official = resolve_treasury_ticker(ticker)
        if official:
            treasury_for[ticker] = official
            continue
        if ticker in EXTRA_ASSETS_BY_TICKER:
            symbol = EXTRA_ASSETS_BY_TICKER[ticker].get("yahoo_symbol")
        elif ticker in listed:
            symbol = f"{ticker}.SA"
        else:
            symbol = None
        if symbol:
            symbol_for[ticker] = symbol
            continue
        if ticker == "CDI":
            wants_cdi = True
            continue
        contract = _contract_rate_quote(ticker)
        if contract is not None:
            contract_quotes[ticker] = contract
            continue
        if ticker in EXTRA_ASSETS_BY_TICKER:
            unquoted.append(ticker)
    found = get_yahoo_moves(tuple(sorted(symbol_for.values()))) if symbol_for else {}
    quotes = {}
    for ticker, symbol in symbol_for.items():
        move = found.get(symbol)
        if move is not None:
            quotes[ticker] = {**move, "symbol": symbol, "unit": "money", "note": None}
    if treasury_for:
        try:
            official_moves = treasury_moves(tuple(treasury_for.values()))
        except ValueError:
            logger.warning("Tesouro Transparente PU unavailable for the home monitor", exc_info=True)
            official_moves = {}
        for ticker, official in treasury_for.items():
            move = official_moves.get(official)
            if move is not None:
                quotes[ticker] = {**move, "symbol": official, "note": None}
    if wants_cdi:
        try:
            cdi = get_cdi_annual_move()
        except (OSError, ValueError, TypeError):
            logger.warning("BCB CDI unavailable for the home monitor", exc_info=True)
            cdi = None
        if cdi:
            quotes["CDI"] = cdi
    quotes.update(contract_quotes)
    missing = [ticker for ticker in tickers if ticker not in quotes and ticker not in unquoted]
    return {"source": "Yahoo Finance", "quotes": quotes, "unquoted": unquoted, "missing": missing}


@cache_data(ttl=900, stale=DAY_SECONDS, persist=True)
def get_fii_market_data() -> pd.DataFrame:
    """Read the dedicated Fundamentus FII table in one request; yields are percentage points."""
    response = _fetch_public_market_data("https://www.fundamentus.com.br/fii_resultado.php")
    columns = {"Papel": "ticker", "Segmento": "setor", "Cotação": "price",
               "P/VP": "pvp", "Dividend Yield": "dy", "Liquidez": "liq2m"}
    optional_columns = {"Vacância Média": "vacancia"}
    converters = {**dict.fromkeys(columns, str), **dict.fromkeys(optional_columns, str)}
    raw, *_ = pd.read_html(StringIO(response.content.decode("iso-8859-1")),
                           attrs={"id": "tabelaResultado"}, decimal=",", thousands=".",
                           converters=converters)
    if raw.empty or not columns.keys() <= set(raw.columns):
        raise ValueError("Fundamentus não retornou a tabela de FIIs esperada.")
    selected = dict(columns)
    for src, dest in optional_columns.items():
        if src in raw.columns:
            selected[src] = dest
    frame = raw[list(selected)].rename(columns=selected)
    frame["ticker"] = frame["ticker"].str.strip().str.upper()
    frame = frame.loc[frame["ticker"].str.fullmatch(r"[A-Z0-9]{4}11", na=False)]
    if frame.empty:
        raise ValueError("Fundamentus não retornou FIIs válidos.")
    frame = frame.drop_duplicates("ticker").set_index("ticker")
    for column in ("price", "pvp", "dy"):
        frame[column] = clean_numeric_column(frame[column]).replace([math.inf, -math.inf], float("nan"))
    if "vacancia" in frame.columns:
        frame["vacancia"] = clean_numeric_column(frame["vacancia"]).replace([math.inf, -math.inf], float("nan"))
        frame["vacancia"] = frame["vacancia"].where(frame["vacancia"].ge(0))
    frame["liq2m"] = clean_numeric_column(frame["liq2m"].str.replace(".", "", regex=False))
    frame["price"] = frame["price"].where(frame["price"].gt(0))
    frame["pvp"] = frame["pvp"].where(frame["pvp"].gt(0))
    frame.attrs["fetched_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return frame


_DIVIDEND_KEYS = ("trailingAnnualDividendYield", "dividendYield", "trailingAnnualDividendRate")
_NASDAQ_INDICATOR_KEYS = {"trailingPE", "priceToBook", "returnOnEquity", "profitMargins", "operatingMargins", "enterpriseToEbitda"}


def _us_frame_has_fundamentals(frame: pd.DataFrame) -> bool:
    """Cache a US screen only when at least one valuation or return column arrived."""
    if frame is None or frame.empty:
        return False
    return any(column in frame.columns and frame[column].notna().any() for column in ("pl", "roe", "dy"))


def _reit_frame_has_fundamentals(frame: pd.DataFrame) -> bool:
    """Cache a REIT screen only when at least one valuation or yield column arrived."""
    if frame is None or frame.empty:
        return False
    return any(column in frame.columns and frame[column].notna().any() for column in ("pvp", "dy"))


def _missing_statement(info: dict) -> bool:
    has_earnings = info.get("trailingPE") is not None or info.get("trailingEps") is not None
    return not has_earnings or info.get("priceToBook") is None or info.get("returnOnEquity") is None


def _missing_dividend(info: dict) -> bool:
    return all(info.get(key) is None for key in _DIVIDEND_KEYS)


def _fetch_us_class_market_data(
    asset_class: str,
    *,
    empty_error: str,
    default_source: str,
    quote_error: str,
) -> pd.DataFrame:
    """Shared live Yahoo/Nasdaq fetcher for US equities (``acao_us``) and REITs (``reit``)."""
    from utils.assets import EXTRA_ASSETS_BY_TICKER, nasdaq_equity_indicators, yahoo_equity_screener_row

    entries = [
        (ticker, item)
        for ticker, item in EXTRA_ASSETS_BY_TICKER.items()
        if item["asset_class"] == asset_class and item.get("yahoo_symbol")
    ]
    if not entries:
        raise ValueError(empty_error)

    yfd = yf.data.YfData()
    symbols = [item["yahoo_symbol"] for _, item in entries]
    quotes: dict[str, dict] = {}
    for offset in range(0, len(symbols), 50):
        batch = symbols[offset:offset + 50]
        try:
            payload = yfd.get_raw_json(
                "https://query1.finance.yahoo.com/v7/finance/quote",
                params={"symbols": ",".join(batch)},
                timeout=8,
            )
            for row in (payload.get("quoteResponse") or {}).get("result") or []:
                sym = row.get("symbol") if isinstance(row, dict) else None
                if isinstance(sym, str) and sym in batch:
                    quotes[sym] = row
        except Exception:
            logger.warning("Yahoo Finance %s batch quote unavailable for offset=%d", asset_class, offset, exc_info=True)

    def _fetch_summary(symbol: str) -> tuple[str, dict]:
        try:
            payload = yfd.get_raw_json(
                f"https://query2.finance.yahoo.com/v10/finance/quoteSummary/{symbol}",
                params={"modules": "financialData,defaultKeyStatistics,summaryDetail,assetProfile", "formatted": "false"},
                timeout=6,
            )
            results = (payload.get("quoteSummary") or {}).get("result") or []
            if not results or not isinstance(results[0], dict):
                return symbol, {}
            merged = {}
            for module in ("defaultKeyStatistics", "financialData", "summaryDetail", "assetProfile"):
                data = results[0].get(module)
                if isinstance(data, dict):
                    merged.update({k: v for k, v in data.items() if v is not None})
            return symbol, merged
        except Exception:
            logger.debug("Yahoo Finance %s summary unavailable for %s", asset_class, symbol, exc_info=True)
            return symbol, {}

    with ThreadPoolExecutor(max_workers=min(10, max(1, len(symbols)))) as pool:
        summaries = dict(pool.map(_fetch_summary, symbols))

    def usable_price(info: dict) -> float | None:
        return (_positive_number(info.get("regularMarketPrice"))
                or _positive_number(info.get("currentPrice"))
                or _positive_number(info.get("previousClose")))

    missing_price = tuple(sym for sym in symbols if usable_price(quotes.get(sym, {})) is None)
    public_quotes = get_yahoo_quotes(missing_price) if missing_price else {}
    public_quotes = {sym: quote for sym, quote in public_quotes.items() if quote["currency"].upper() == "USD"}
    if public_quotes:
        logger.info("Yahoo Finance %s quotes: %d of %d symbols via public spark", asset_class, len(public_quotes), len(symbols))

    def base_info(sym: str) -> dict:
        return {**quotes.get(sym, {}), **summaries.get(sym, {})}

    priced = [sym for sym in symbols if usable_price(base_info(sym)) is not None or sym in public_quotes]
    chart_symbols = [sym for sym in priced if _missing_dividend(base_info(sym)) or (
        _positive_number(base_info(sym).get("averageDailyVolume3Month")) is None
        and _positive_number(base_info(sym).get("averageVolume")) is None)]
    statement_symbols = [sym for sym in priced if _missing_statement(base_info(sym))]
    chart_stats: dict[str, dict] = {}
    nasdaq_info: dict[str, dict] = {}
    jobs = len(chart_symbols) + len(statement_symbols)
    if jobs:
        with ThreadPoolExecutor(max_workers=min(LIQUIDITY_WORKERS, jobs)) as pool:
            chart_futures = {sym: pool.submit(_fetch_public_chart_stats, sym) for sym in chart_symbols}
            nasdaq_futures = {sym: pool.submit(nasdaq_equity_indicators, sym) for sym in statement_symbols}
            chart_stats = {sym: future.result()[1] for sym, future in chart_futures.items()}
            nasdaq_info = {sym: future.result() for sym, future in nasdaq_futures.items()}

    rows = []
    nasdaq_rows = 0
    for ticker, item in entries:
        sym = item["yahoo_symbol"]
        combined = base_info(sym)
        public_quote = public_quotes.get(sym)
        if public_quote:
            combined.update(regularMarketPrice=public_quote["price"], currency=public_quote["currency"])
            quote_date = public_quote.get("last_quote_date")
            source = "Yahoo Finance · cotação pública"
        else:
            combined["regularMarketPrice"] = usable_price(combined)
            stamp = _positive_number(quotes.get(sym, {}).get("regularMarketTime"))
            quote_date = _quote_date(stamp, quotes.get(sym, {}).get("exchangeTimezoneName")) if stamp is not None else None
            source = default_source
        supplemented = False
        for key, value in (nasdaq_info.get(sym) or {}).items():
            if key in _NASDAQ_INDICATOR_KEYS and combined.get(key) is None and value is not None:
                combined[key] = value
                supplemented = True
        stats = chart_stats.get(sym) or {}
        if stats.get("volume") is not None and _positive_number(combined.get("averageDailyVolume3Month")) is None and _positive_number(combined.get("averageVolume")) is None:
            combined["averageVolume"] = stats["volume"]
        if stats.get("dividend_rate") is not None and _missing_dividend(combined):
            combined["trailingAnnualDividendRate"] = stats["dividend_rate"]
        if supplemented:
            source += " + Nasdaq · indicadores anuais"
            nasdaq_rows += 1
        row = yahoo_equity_screener_row(ticker, item, combined)
        if row is not None:
            row.update(source=source, quote_date=quote_date)
            rows.append(row)
    if not rows:
        raise ValueError(quote_error)
    frame = pd.DataFrame(rows).set_index("ticker")
    frame.attrs["fetched_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if nasdaq_rows:
        frame.attrs["source"] = "Yahoo Finance · cotação com atraso + Nasdaq · indicadores anuais"
    return frame


@cache_data(ttl=900, stale=DAY_SECONDS, cache_if=_us_frame_has_fundamentals, persist=True)
def get_us_market_data() -> pd.DataFrame:
    """Load catalog US equities; ratios and margins stay fractions.

    Authenticated Yahoo quotes and summaries are preferred. When they are
    rejected, prices come from the public spark feed, trailing dividends from
    the public chart, and P/L, P/VP, ROE, margins and EV/EBITDA from Nasdaq's
    latest annual statements. A row says which of those filled it.
    """
    return _fetch_us_class_market_data(
        "acao_us",
        empty_error="Nenhuma ação americana configurada no catálogo.",
        default_source="Yahoo Finance · Ações EUA",
        quote_error="Yahoo Finance não retornou dados para as ações americanas.",
    )


@cache_data(ttl=900, stale=DAY_SECONDS, cache_if=_reit_frame_has_fundamentals, persist=True)
def get_reit_market_data() -> pd.DataFrame:
    """Load catalog US REITs from live Yahoo/Nasdaq feeds; ratios and yields stay fractions."""
    return _fetch_us_class_market_data(
        "reit",
        empty_error="Nenhum REIT americano configurado no catálogo.",
        default_source="Yahoo Finance · REITs EUA",
        quote_error="Yahoo Finance não retornou dados para os REITs americanos.",
    )


def compute_target_upside(current_price, target_price):
    """Return target-price upside in percent, or None for invalid prices."""
    try:
        current, target = float(current_price), float(target_price)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(current) or not math.isfinite(target) or current <= 0 or target <= 0:
        return None
    return (target / current - 1) * 100


@cache_data(
    ttl=3600,
    persist=True,
    cache_if=lambda data: isinstance(data, dict) and "_error" not in data,
)
def get_market_target_data(ticker_b3):
    """Fetch Yahoo Finance's target-price and recommendation data for a ticker."""
    from utils.assets import asset_metadata, is_synthetic_fixed_income, provider_symbol

    if is_synthetic_fixed_income(ticker_b3):
        meta = asset_metadata(ticker_b3)
        return {
            "company_name": meta.get("company") or ticker_b3,
            "currency": meta.get("currency") or "BRL",
            "price": None,
            "regular_price": None,
            "target_low": None,
            "target_mean": None,
            "target_median": None,
            "target_high": None,
            "analyst_count": None,
            "recommendation": None,
            "recommendation_mean": None,
        }
    symbol = provider_symbol(ticker_b3)
    default_currency = "BRL" if symbol.endswith(".SA") else "USD"
    try:
        info = get_yahoo_info(symbol)
        if not info:
            return {"_error": "Yahoo Finance não retornou dados"}
        quote_time = info.get("regularMarketTime")
        return {
            "company_name": info.get("longName") or info.get("shortName"),
            "price_as_of": (datetime.datetime.fromtimestamp(quote_time, datetime.timezone.utc).date().isoformat()
                            if isinstance(quote_time, (int, float)) and not isinstance(quote_time, bool) else None),
            "currency": info.get("currency") or default_currency,
            "price": info.get("currentPrice"),
            "regular_price": info.get("regularMarketPrice"),
            "target_low": info.get("targetLowPrice"),
            "target_mean": info.get("targetMeanPrice"),
            "target_median": info.get("targetMedianPrice"),
            "target_high": info.get("targetHighPrice"),
            "analyst_count": info.get("numberOfAnalystOpinions"),
            "recommendation": info.get("recommendationKey"),
            "recommendation_mean": info.get("recommendationMean"),
        }
    except Exception as exc:
        logger.warning("Market target fetch failed for %s: %s", ticker_b3, exc)
        logger.debug("Market target fetch details", exc_info=True)
        return {"_error": str(exc)}


class _BoundedRequests:
    """Proxy that gives the Fundamentus scraper's untimed GET an explicit timeout."""

    def get(self, url, **kwargs):
        kwargs.setdefault("timeout", _FUNDAMENTUS_TIMEOUT_SECONDS)
        return requests.get(url, **kwargs)


def _resultado_raw():
    """Fundamentus' result table with a bounded request, restoring the scraper module afterwards."""
    import fundamentus.resultado as fzr

    original = fzr.requests
    fzr.requests = _BoundedRequests()
    try:
        return fzr.get_resultado_raw()
    finally:
        fzr.requests = original


@cache_data(ttl=3600, stale=DAY_SECONDS, persist=True)
def get_full_market_data():
    """Fetch an hourly Fundamentus snapshot and retain its successful fetch time."""
    # The installed Fundamentus scraper wraps requests in a non-expiring HTTP
    # cache. Evict its result URL whenever the hourly application cache misses.
    with FUNDAMENTUS_REQUEST_LOCK:
        _clear_fundamentus_http_cache()
        frame = _resultado_raw()
    frame.attrs["fetched_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return frame


@cache_data(ttl=3600, persist=True)
def _liquidity_from_frame(fetched_at) -> pd.Series:
    """Derive liquidity for one Fundamentus snapshot, keyed by its fetch time.

    The key is the source frame's real fetch time, so a refreshed Fundamentus
    snapshot is never answered with an older derived series.
    """
    frame = get_full_market_data()
    liquidity = clean_numeric_column(frame["Liq.2meses"]).astype(float)
    liquidity.attrs["fetched_at"] = frame.attrs.get("fetched_at")
    return liquidity


def get_liquidity_by_ticker() -> pd.Series:
    """Return Fundamentus' two-month average daily traded volume (BRL) indexed by ticker."""
    frame = get_full_market_data()
    return _liquidity_from_frame(frame.attrs.get("fetched_at"))


@cache_data(ttl=86400)
def get_sorted_tickers_by_liquidity(tickers_list):
    try:
        df = get_full_market_data()
        df = df.copy()
        df["_liquidity_sort"] = clean_numeric_column(df["Liq.2meses"])
        df = df.sort_values("_liquidity_sort", ascending=False, na_position="last")
        sorted_all = df.index.tolist()
        sorted_filtered = [t for t in sorted_all if t in tickers_list]
        remaining = [t for t in tickers_list if t not in sorted_filtered]
        return sorted_filtered + remaining
    except Exception:
        logger.warning("get_sorted_tickers_by_liquidity failed, returning unsorted list", exc_info=True)
        return tickers_list


_YF_UNIVERSE_TIMEOUT_SECONDS = 30
_MIN_SESSION_COVERAGE = 0.5


def _change(last, previous):
    try:
        last, previous = float(last), float(previous)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(last) or not math.isfinite(previous) or previous <= 0:
        return None
    return last / previous - 1


def symbol_changes(adjusted: pd.DataFrame, symbol_by_ticker: dict) -> dict:
    """Daily and five-session changes, as fractions, from Yahoo adjusted closes.

    `adjusted` has one column per Yahoo symbol and one row per session, and
    `symbol_by_ticker` maps each reported ticker to its column. Every
    change is measured on the download's own latest sessions, so a stock that
    did not trade on one of them gets None instead of a change over a longer span.
    Rows quoted for under half the symbols (a stray weekend quote) are not sessions,
    and a latest session quoted for under half the tickers (a rate-limited download
    keeps failed symbols as empty columns) raises instead of being cached as a result.
    """
    adjusted = adjusted.dropna(how="all")
    if adjusted.empty:
        raise ValueError("Yahoo Finance não retornou cotações.")
    quoted = adjusted.notna().sum(axis=1)
    adjusted = adjusted[quoted >= _MIN_SESSION_COVERAGE * quoted.max()]
    if adjusted.iloc[-1].notna().sum() < _MIN_SESSION_COVERAGE * len(symbol_by_ticker):
        raise ValueError("Yahoo Finance devolveu cotações para poucas ações.")

    def between(column, back):
        return _change(column.iloc[-1], column.iloc[-1 - back]) if len(column) > back else None

    changes = {}
    for ticker, symbol in symbol_by_ticker.items():
        column = adjusted[symbol] if symbol in adjusted else None
        changes[ticker] = {"day": None, "week": None} if column is None else {"day": between(column, 1), "week": between(column, 5)}
    return {"session": adjusted.index[-1].date().isoformat(), "changes": changes}


def universe_changes(adjusted: pd.DataFrame, tickers) -> dict:
    """B3 universe changes: `symbol_changes` with each ticker quoted as `<ticker>.SA`."""
    return symbol_changes(adjusted, {ticker: f"{ticker}.SA" for ticker in tickers})


# About two months of sessions, mirroring Fundamentus' two-month liquidity window.
TRADED_VALUE_SESSIONS = 42
_MIN_TRADED_VALUE_SESSIONS = 5


def traded_value(close: pd.Series, volume: pd.Series, symbol: str) -> float | None:
    """Average daily traded value in the quote currency, or None when it is not meaningful.

    Equities and ETFs use close x volume. Crypto volume from Yahoo is already in the
    quote currency. Indices, FX and futures have no usable traded value (contract
    multipliers), so they are None, as is anything with fewer than five valid sessions.
    """
    if symbol.startswith("^") or symbol.endswith("=X") or symbol.endswith("=F"):
        return None
    if close is None or volume is None:
        return None
    crypto = "-USD" in symbol
    values = (volume if crypto else close * volume).tail(TRADED_VALUE_SESSIONS)
    valid = volume.tail(TRADED_VALUE_SESSIONS)
    mask = values.notna() & valid.notna() & (valid > 0) & values.map(math.isfinite)
    values = values[mask]
    if len(values) < _MIN_TRADED_VALUE_SESSIONS:
        return None
    return float(values.mean())


def _universe_download_closes(symbols):
    """Adjusted closes for the whole universe.

    The direct pooled chart client fetches every symbol concurrently without the
    Yahoo lock. A replaced ``yf.download`` keeps its exact legacy behavior, and a
    failed direct request falls back to ``yfinance`` inside the direct client.
    """
    if yf.download is not _DEFAULT_YF_DOWNLOAD:
        with YFINANCE_REQUEST_LOCK:
            downloaded = yf.download(symbols, period="15d", interval="1d", auto_adjust=False,
                                     progress=False, timeout=_YF_UNIVERSE_TIMEOUT_SECONDS)
        if downloaded is None or downloaded.empty or "Adj Close" not in downloaded:
            raise ValueError("Yahoo Finance não retornou cotações.")
        return downloaded["Adj Close"]

    try:
        adjusted = yahoo_http.download_close_batch(
            symbols, period="15d", auto_adjust=True,
            max_workers=16, timeout=_YF_UNIVERSE_TIMEOUT_SECONDS,
        )
    except yahoo_http.YahooChartError as exc:
        raise ValueError("Yahoo Finance não retornou cotações.") from exc
    if adjusted is None or adjusted.empty:
        raise ValueError("Yahoo Finance não retornou cotações.")
    return adjusted


@cache_data(ttl=600, stale=QUOTE_STALE_SECONDS, persist=True)
def get_universe_changes(tickers: tuple) -> dict:
    """Fetch one Yahoo pass for the whole universe and return its latest-session changes."""
    adjusted = _universe_download_closes([f"{ticker}.SA" for ticker in tickers])
    result = universe_changes(adjusted, tickers)
    result["fetched_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return result


CLASS_PRICE_PERIOD = "3mo"


@cache_data(ttl=600, stale=QUOTE_STALE_SECONDS, persist=True)
def get_class_changes(asset_class: str) -> dict:
    """One Yahoo pass for a catalog asset class: latest-session changes and traded value.

    Only curated catalog entries that carry a Yahoo symbol are quoted. Synthetic
    accrual instruments (no symbol) are counted in `excluded_synthetic` and user-added
    dynamic assets never appear.
    """
    from utils.assets import ASSET_CLASS_LABELS, EXTRA_ASSETS_BY_TICKER

    if asset_class not in ASSET_CLASS_LABELS:
        raise ValueError("Classe de ativo desconhecida.")
    members = [item for item in EXTRA_ASSETS_BY_TICKER.values() if item["asset_class"] == asset_class]
    quoted = {item["ticker"]: item for item in members if item.get("yahoo_symbol")}
    excluded = len(members) - len(quoted)
    if not quoted:
        return {"asset_class": asset_class, "session": None, "changes": {}, "liquidity": {},
                "currency": {}, "excluded_synthetic": excluded,
                "fetched_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    symbol_by_ticker = {ticker: item["yahoo_symbol"] for ticker, item in quoted.items()}
    symbols = list(dict.fromkeys(symbol_by_ticker.values()))
    try:
        adjusted, close, volume = yahoo_http.download_daily_bars(
            symbols, period=CLASS_PRICE_PERIOD, max_workers=16, timeout=_YF_UNIVERSE_TIMEOUT_SECONDS)
    except yahoo_http.YahooChartError as exc:
        raise ValueError("Yahoo Finance não retornou cotações.") from exc
    result = symbol_changes(adjusted, symbol_by_ticker)
    liquidity = {}
    for ticker, symbol in symbol_by_ticker.items():
        liquidity[ticker] = traded_value(close[symbol], volume[symbol], symbol) if symbol in close and symbol in volume else None
    result.update({
        "asset_class": asset_class,
        "liquidity": liquidity,
        "currency": {ticker: item["currency"] for ticker, item in quoted.items()},
        "excluded_synthetic": excluded,
        "fetched_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    })
    return result
