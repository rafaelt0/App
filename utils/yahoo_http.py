"""Direct, concurrent Yahoo Finance ``v8/finance/chart`` client.

The happy path is lock-free: every symbol is fetched concurrently over the
shared pooled HTTP transport in :mod:`utils.http_client`. Only when the direct
endpoint fails (transport error, HTTP error such as 429, or malformed payload)
does the batch helper fall back to ``yfinance``, under
``utils.market_data.YFINANCE_REQUEST_LOCK``.
"""

from __future__ import annotations

import datetime
import inspect
import logging
import math
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from urllib.parse import quote as url_quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import requests

from utils import http_client

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 8
DEFAULT_WORKERS = 12
# One bounded pool is reused by every batch so worker threads (and the
# thread-local keep-alive sessions they own) survive between calls instead of
# being recreated and leaking sockets per batch.
YAHOO_POOL_WORKERS = 16
_pool_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None
# query2 is Yahoo's primary chart host; query1 is the alternate used only for
# retryable server (5xx) failures.
YAHOO_CHART_URLS = (
    "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}",
    "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
)
_EVENT_GROUPS = ("dividends", "splits")
_INTRADAY_INTERVALS = frozenset({"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"})
_EMPTY_INDEX = pd.DatetimeIndex([], dtype="datetime64[ns]")


class YahooChartError(RuntimeError):
    """The direct Yahoo chart endpoint failed or returned an unusable payload."""


@dataclass(frozen=True)
class ChartSeries:
    """One symbol's daily closes and reported corporate-action dates."""

    symbol: str
    close: pd.Series
    adj_close: pd.Series
    event_dates: list[datetime.date]


def _normalize_symbols(symbols: str | Iterable[str]) -> tuple[list[str], bool]:
    """Return unique, non-empty symbols in input order plus the single flag."""
    if isinstance(symbols, str):
        symbol = symbols.strip()
        return ([symbol] if symbol else []), True
    unique: dict[str, None] = {}
    for item in symbols:
        symbol = str(item).strip()
        if symbol:
            unique.setdefault(symbol, None)
    return list(unique), False


def _epoch_seconds(value: object, *, end_of_day: bool = False) -> int:
    """Convert a date/datetime/ISO string to Yahoo epoch seconds.

    A bare ``date`` (or date-only string) used as an end bound includes that
    whole exchange day; a ``datetime`` end bound is exact.
    """
    if isinstance(value, datetime.datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=datetime.timezone.utc)
        return int(moment.timestamp())
    if isinstance(value, datetime.date):
        moment = datetime.datetime.combine(value, datetime.time.min, tzinfo=datetime.timezone.utc)
        if end_of_day:
            moment += datetime.timedelta(days=1)
        return int(moment.timestamp())

    moment = pd.Timestamp(value)
    if moment.tzinfo is None:
        moment = moment.tz_localize("UTC")
    if end_of_day and moment == moment.normalize():
        moment += pd.Timedelta(days=1)
    return int(moment.timestamp())


def _request_params(start_date, end_date, period, interval) -> dict[str, object]:
    params: dict[str, object] = {
        "interval": interval,
        "events": "div,split",
        "includeAdjustedClose": "true",
        "includePrePost": "false",
    }
    if start_date is not None or end_date is not None:
        if start_date is not None:
            params["period1"] = _epoch_seconds(start_date)
        if end_date is not None:
            params["period2"] = _epoch_seconds(end_date, end_of_day=True)
    elif period:
        params["range"] = str(period)
    return params


def _exchange_zone(name: object) -> datetime.tzinfo:
    if isinstance(name, str) and name:
        try:
            return ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError, OSError):
            pass
    return datetime.timezone.utc


def _numeric_values(values: Sequence[object], length: int) -> list[float]:
    items = list(values)[:length]
    items.extend([None] * (length - len(items)))
    try:
        return pd.to_numeric(pd.Series(items, dtype="object"), errors="coerce").astype("float64").tolist()
    except (TypeError, ValueError) as exc:
        raise YahooChartError("Yahoo chart returned non-numeric values") from exc


def _event_dates(result: Mapping[str, object], zone: datetime.tzinfo) -> list[datetime.date]:
    events = result.get("events")
    if not isinstance(events, Mapping):
        return []
    dates: set[datetime.date] = set()
    for group in _EVENT_GROUPS:
        block = events.get(group)
        if not isinstance(block, Mapping):
            continue
        for raw_key, item in block.items():
            stamp = item.get("date") if isinstance(item, Mapping) else None
            if stamp is None:
                stamp = raw_key
            try:
                numeric = float(stamp)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(numeric):
                continue
            try:
                moment = pd.Timestamp(numeric, unit="s", tz="UTC").tz_convert(zone)
            except (ValueError, OverflowError, OSError):
                continue
            dates.add(moment.date())
    return sorted(dates)


def _parse_chart_payload(payload: object, symbol: str, interval: str) -> ChartSeries:
    if not isinstance(payload, Mapping):
        raise YahooChartError(f"Yahoo chart returned a non-object payload for {symbol}")

    chart = payload.get("chart")
    if not isinstance(chart, Mapping):
        raise YahooChartError(f"Yahoo chart payload is missing 'chart' for {symbol}")
    error = chart.get("error")
    if error:
        raise YahooChartError(f"Yahoo chart error for {symbol}: {error}")

    results = chart.get("result")
    if not isinstance(results, list) or not results or not isinstance(results[0], Mapping):
        raise YahooChartError(f"Yahoo chart returned no result for {symbol}")
    result = results[0]

    timestamps = result.get("timestamp")
    if not isinstance(timestamps, list) or not timestamps:
        raise YahooChartError(f"Yahoo chart returned an empty history for {symbol}")

    indicators = result.get("indicators")
    quote_blocks = indicators.get("quote") if isinstance(indicators, Mapping) else None
    closes = None
    if isinstance(quote_blocks, list) and quote_blocks and isinstance(quote_blocks[0], Mapping):
        closes = quote_blocks[0].get("close")
    if not isinstance(closes, list) or not closes:
        raise YahooChartError(f"Yahoo chart returned no close prices for {symbol}")

    length = len(timestamps)
    stamps = pd.to_numeric(pd.Series(timestamps, dtype="object"), errors="coerce").to_numpy(dtype="float64")
    close_values = _numeric_values(closes, length)
    keep = ~pd.isna(stamps)
    stamps = stamps[keep]
    close_values = [value for value, valid in zip(close_values, keep.tolist()) if valid]
    if not len(stamps):
        raise YahooChartError(f"Yahoo chart returned no usable timestamps for {symbol}")

    adj_values = None
    adj_blocks = indicators.get("adjclose") if isinstance(indicators, Mapping) else None
    adj_declared = isinstance(indicators, Mapping) and "adjclose" in indicators
    if adj_declared:
        raw_adj = None
        if isinstance(adj_blocks, list) and adj_blocks and isinstance(adj_blocks[0], Mapping):
            raw_adj = adj_blocks[0].get("adjclose")
        if isinstance(raw_adj, list) and raw_adj:
            aligned = _numeric_values(raw_adj, length)
            adj_values = [value for value, valid in zip(aligned, keep.tolist()) if valid]
        if adj_values is None or not any(pd.notna(value) for value in adj_values):
            # The response declared an adjusted-close block but carried no
            # usable value. Substituting raw close here would silently feed
            # unadjusted prices into return calculations; fail the symbol so
            # the caller's yfinance fallback can supply real adjusted history.
            raise YahooChartError(f"Yahoo chart returned no adjusted close prices for {symbol}")

    meta = result.get("meta")
    zone = _exchange_zone(meta.get("exchangeTimezoneName") if isinstance(meta, Mapping) else None)

    index = pd.to_datetime(stamps, unit="s", utc=True).tz_convert(zone)
    if interval not in _INTRADAY_INTERVALS:
        index = index.normalize()
    index = index.tz_localize(None)

    close = pd.Series(close_values, index=index, name="Close", dtype="float64")
    close = close.sort_index(kind="mergesort")
    close = close[~close.index.duplicated(keep="last")]
    if close.empty or close.notna().sum() == 0:
        raise YahooChartError(f"Yahoo chart returned no usable close prices for {symbol}")

    if adj_values is None:
        # Indices (^BVSP), FX pairs (BRL=X) and futures (=F) do not carry a
        # corporate-action adjusted series on Yahoo; for equities, omitting
        # adjclose must NOT silently substitute unadjusted raw close prices.
        if symbol.startswith("^") or symbol.endswith("=X") or symbol.endswith("=F"):
            adj_close = close.rename("Adj Close").copy()
        else:
            adj_close = pd.Series(float("nan"), index=close.index, name="Adj Close", dtype="float64")
    else:
        adj_close = pd.Series(adj_values, index=index, name="Adj Close", dtype="float64")
        adj_close = adj_close.sort_index(kind="mergesort")
        adj_close = adj_close[~adj_close.index.duplicated(keep="last")]
        adj_close = adj_close.reindex(close.index)
        if adj_close.isna().all():
            raise YahooChartError(f"Yahoo chart returned no usable adjusted close prices for {symbol}")

    return ChartSeries(
        symbol=symbol,
        close=close,
        adj_close=adj_close,
        event_dates=_event_dates(result, zone),
    )


def fetch_chart_series(
    symbol: str,
    *,
    start_date: datetime.date | datetime.datetime | str | None = None,
    end_date: datetime.date | datetime.datetime | str | None = None,
    period: str | None = None,
    interval: str = "1d",
    timeout: float = DEFAULT_TIMEOUT,
) -> ChartSeries:
    """Fetch one symbol's daily chart history and corporate-action dates.

    ``start_date`` is inclusive. A bare ``date`` ``end_date`` includes that
    whole day; a ``datetime`` end bound is exact. ``period`` (for example
    ``"1y"``) is used only when neither date bound is given.
    """
    symbol = str(symbol).strip()
    if not symbol:
        raise YahooChartError("symbol is empty")
    params = _request_params(start_date, end_date, period, interval)
    last_index = len(YAHOO_CHART_URLS) - 1

    for position, template in enumerate(YAHOO_CHART_URLS):
        url = template.format(symbol=url_quote(symbol, safe=""))
        try:
            response = http_client.http_get(url, params=params, timeout=timeout)
        except requests.HTTPError as exc:
            # http_get raises for non-2xx, so a real 5xx lands here before the
            # returned-status check below can see it.
            status = getattr(getattr(exc, "response", None), "status_code", None)
            error = YahooChartError(f"Yahoo chart request failed for {symbol}: HTTP {status}")
            if isinstance(status, int) and status >= 500 and position < last_index:
                continue
            raise error from exc
        except Exception as exc:
            # A transport timeout/connection error already spent the full
            # timeout budget; hand the symbol to the fallback instead of
            # retrying the alternate host and doubling that latency.
            raise YahooChartError(f"Yahoo chart request failed for {symbol}: {exc}") from exc

        status = getattr(response, "status_code", 200)
        if isinstance(status, int) and status >= 400:
            error = YahooChartError(f"Yahoo chart request failed for {symbol}: HTTP {status}")
            if status >= 500 and position < last_index:
                continue
            raise error

        try:
            payload = response.json()
        except Exception as exc:
            raise YahooChartError(f"Yahoo chart returned malformed JSON for {symbol}") from exc
        return _parse_chart_payload(payload, symbol, interval)

    raise YahooChartError(f"Yahoo chart request failed for {symbol}")


def _bounded_workers(count: int, max_workers: int) -> int:
    try:
        cap = int(max_workers)
    except (TypeError, ValueError):
        cap = DEFAULT_WORKERS
    return max(1, min(cap, count))


def _worker_pool() -> ThreadPoolExecutor:
    """Return the process-wide Yahoo fetch pool, creating it on first use."""
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(
                max_workers=YAHOO_POOL_WORKERS,
                thread_name_prefix="yahoo-http",
            )
        return _pool


def _fetch_many(
    symbols: Sequence[str],
    *,
    start_date,
    end_date,
    period,
    interval: str,
    max_workers: int,
    timeout: float,
) -> tuple[dict[str, ChartSeries], dict[str, Exception]]:
    """Fetch every symbol concurrently; return successes and per-symbol failures.

    Work runs on the shared bounded pool so its threads (and the thread-local
    keep-alive sessions they own) are reused across batches; ``max_workers``
    still limits how many of this batch's requests are in flight at once.
    """
    fetched: dict[str, ChartSeries] = {}
    failed: dict[str, Exception] = {}
    if not symbols:
        return fetched, failed

    pool = _worker_pool()
    limit = _bounded_workers(len(symbols), max_workers)
    queue = iter(symbols)
    pending: dict[Future, str] = {}

    def submit_next() -> None:
        symbol = next(queue, None)
        if symbol is None:
            return
        pending[
            pool.submit(
                fetch_chart_series,
                symbol,
                start_date=start_date,
                end_date=end_date,
                period=period,
                interval=interval,
                timeout=timeout,
            )
        ] = symbol

    for _ in range(limit):
        submit_next()
    while pending:
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            symbol = pending.pop(future)
            try:
                fetched[symbol] = future.result()
            except Exception as exc:  # noqa: BLE001 - every failure must reach fallback
                failed[symbol] = exc
        for _ in range(len(done)):
            submit_next()
    return fetched, failed


def _clean_series(series: pd.Series) -> pd.Series:
    """Normalize a fallback series to a sorted, de-duplicated daily float index."""
    values = pd.to_numeric(series, errors="coerce").astype("float64")
    index = pd.DatetimeIndex(pd.to_datetime(series.index))
    if index.tz is not None:
        index = index.tz_localize(None)
    cleaned = pd.Series(values.to_numpy(), index=index.normalize())
    cleaned = cleaned.sort_index(kind="mergesort")
    return cleaned[~cleaned.index.duplicated(keep="last")]


def _pick_series(source: object, field: str, symbol: str, symbols: Sequence[str]) -> pd.Series | None:
    if isinstance(source, pd.Series):
        if len(symbols) == 1 and field == "Close":
            return source
        return None
    if not isinstance(source, pd.DataFrame):
        return None
    columns = source.columns
    if isinstance(columns, pd.MultiIndex):
        for key in ((field, symbol), (symbol, field)):
            if key in columns:
                return source[key]
        return None
    if field in columns:
        # A flat frame is only unambiguous for a single requested symbol.
        return source[field] if len(symbols) == 1 else None
    if symbol in columns:
        return source[symbol]
    return None


def _series_map(source: object, symbols: Sequence[str], field: str) -> dict[str, pd.Series]:
    mapping: dict[str, pd.Series] = {}
    if source is None:
        return mapping
    for symbol in symbols:
        series = _pick_series(source, field, symbol, symbols)
        if series is not None:
            mapping[symbol] = _clean_series(series)
    return mapping


def _yfinance_bounds(start_date, end_date):
    """Convert our inclusive-date bound to yfinance's exclusive-end convention."""
    end = end_date
    if isinstance(end, datetime.datetime):
        return start_date, end
    if isinstance(end, datetime.date):
        return start_date, end + datetime.timedelta(days=1)
    if isinstance(end, str) and len(end) == 10:
        try:
            parsed = datetime.date.fromisoformat(end)
        except ValueError:
            return start_date, end
        return start_date, parsed + datetime.timedelta(days=1)
    return start_date, end


def _yfinance_event_dates(downloaded: pd.DataFrame, symbol: str) -> list[datetime.date]:
    dates: set[datetime.date] = set()
    for field in ("Dividends", "Stock Splits"):
        series = _pick_series(downloaded, field, symbol, [symbol])
        if series is None:
            continue
        for stamp, value in series.items():
            try:
                amount = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(amount) or amount == 0:
                continue
            dates.add(pd.Timestamp(stamp).date())
    return sorted(dates)


def _default_yfinance_fallback(
    symbols: Sequence[str],
    *,
    start_date,
    end_date,
    period,
    auto_adjust: bool,
    timeout: float,
    actions: bool = False,
) -> tuple[dict[str, pd.Series], dict[str, pd.Series], dict[str, list[datetime.date]]]:
    """Bulk-download through ``yfinance`` under the process-wide request lock."""
    from utils.market_data import YFINANCE_REQUEST_LOCK
    import yfinance as yf

    kwargs: dict[str, object] = {
        "progress": False,
        "timeout": timeout,
        "auto_adjust": auto_adjust,
    }
    start, end = _yfinance_bounds(start_date, end_date)
    if start is not None:
        kwargs["start"] = start
    if end is not None:
        kwargs["end"] = end
    if start is None and end is None and period:
        kwargs["period"] = str(period)
    if actions:
        kwargs["actions"] = True

    with YFINANCE_REQUEST_LOCK:
        downloaded = yf.download(list(symbols), **kwargs)

    if downloaded is None or getattr(downloaded, "empty", True):
        raise YahooChartError("Yahoo Finance fallback returned no data")

    close_map = _series_map(downloaded, symbols, "Close")
    adj_map = _series_map(downloaded, symbols, "Adj Close")
    if not close_map:
        close_map = dict(adj_map)
    if not adj_map:
        adj_map = dict(close_map)
    else:
        adj_map = {symbol: adj_map.get(symbol, series) for symbol, series in close_map.items()}

    events: dict[str, list[datetime.date]] = {}
    if actions:
        for symbol in symbols:
            events[symbol] = _yfinance_event_dates(downloaded, symbol)
    return close_map, adj_map, events


_Fallback = Callable[..., object]


def _fallback_uses_date_names(fallback_fn: _Fallback) -> bool:
    """Prefer our ``start_date``/``end_date`` contract over yfinance's names."""
    try:
        parameters = inspect.signature(fallback_fn).parameters
    except (TypeError, ValueError):
        return True
    if "start_date" in parameters or "end_date" in parameters:
        return True
    return any(param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters.values())


def _fallback_call(
    fallback_fn: _Fallback | None,
    symbols: Sequence[str],
    *,
    start_date,
    end_date,
    period,
    auto_adjust: bool,
    timeout: float,
) -> object:
    if fallback_fn is None:
        return None
    if _fallback_uses_date_names(fallback_fn):
        return fallback_fn(
            list(symbols),
            start_date=start_date,
            end_date=end_date,
            period=period,
            auto_adjust=auto_adjust,
            timeout=timeout,
        )

    # A drop-in ``yf.download`` uses ``start``/``end`` and an exclusive end.
    kwargs: dict[str, object] = {"auto_adjust": auto_adjust, "timeout": timeout}
    start, end = _yfinance_bounds(start_date, end_date)
    if start is not None:
        kwargs["start"] = start
    if end is not None:
        kwargs["end"] = end
    if start is None and end is None and period:
        kwargs["period"] = str(period)
    return fallback_fn(list(symbols), **kwargs)


def _fallback_closes(
    symbols: Sequence[str],
    *,
    start_date,
    end_date,
    period,
    auto_adjust: bool,
    timeout: float,
    fallback_fn: _Fallback | None,
) -> dict[str, pd.Series]:
    if fallback_fn is None:
        close_map, _, _ = _default_yfinance_fallback(
            symbols,
            start_date=start_date,
            end_date=end_date,
            period=period,
            auto_adjust=auto_adjust,
            timeout=timeout,
        )
        return close_map

    result = _fallback_call(
        fallback_fn,
        symbols,
        start_date=start_date,
        end_date=end_date,
        period=period,
        auto_adjust=auto_adjust,
        timeout=timeout,
    )
    if isinstance(result, (tuple, list)) and result:
        result = result[0]
    mapping = _series_map(result, symbols, "Close")
    if not mapping:
        raise YahooChartError("fallback_fn returned no usable close series")
    return mapping


def _fallback_ohlcv(
    symbols: Sequence[str],
    *,
    start_date,
    end_date,
    period,
    timeout: float,
    fallback_fn: _Fallback | None,
) -> tuple[dict[str, pd.Series], dict[str, pd.Series], dict[str, list[datetime.date]]]:
    if fallback_fn is None:
        return _default_yfinance_fallback(
            symbols,
            start_date=start_date,
            end_date=end_date,
            period=period,
            auto_adjust=False,
            timeout=timeout,
            actions=True,
        )

    result = _fallback_call(
        fallback_fn,
        symbols,
        start_date=start_date,
        end_date=end_date,
        period=period,
        auto_adjust=False,
        timeout=timeout,
    )
    raw_events: object = {}
    if isinstance(result, (tuple, list)):
        close_source = result[0] if len(result) > 0 else None
        adj_source = result[1] if len(result) > 1 else None
        raw_events = result[2] if len(result) > 2 else {}
    else:
        close_source = result
        adj_source = result

    close_map = _series_map(close_source, symbols, "Close")
    adj_map = _series_map(adj_source, symbols, "Adj Close")
    if not close_map:
        close_map = dict(adj_map)
    if not adj_map:
        adj_map = dict(close_map)
    else:
        adj_map = {symbol: adj_map.get(symbol, series) for symbol, series in close_map.items()}
    if not close_map:
        raise YahooChartError("fallback_fn returned no usable close series")

    events: dict[str, list[datetime.date]] = {}
    if isinstance(raw_events, Mapping):
        for symbol in symbols:
            values = raw_events.get(symbol) or ()
            dates: set[datetime.date] = set()
            for value in values:
                dates.add(pd.Timestamp(value).date())
            events[symbol] = sorted(dates)
    return close_map, adj_map, events


def _build_frame(series_map: Mapping[str, pd.Series], symbols: Sequence[str]) -> pd.DataFrame:
    if not series_map:
        return pd.DataFrame(index=_EMPTY_INDEX, columns=list(symbols), dtype="float64")
    frame = pd.concat({symbol: series for symbol, series in series_map.items()}, axis=1)
    frame = frame.reindex(columns=list(symbols)).sort_index()
    return frame.astype("float64")


def _orient(frame: pd.DataFrame, symbols: Sequence[str], single: bool, name: str = "Close"):
    if single and symbols:
        return frame[symbols[0]].rename(name)
    return frame


def download_close_batch(
    symbols: str | Iterable[str],
    *,
    start_date: datetime.date | datetime.datetime | str | None = None,
    end_date: datetime.date | datetime.datetime | str | None = None,
    period: str | None = None,
    auto_adjust: bool = True,
    max_workers: int = DEFAULT_WORKERS,
    timeout: float = DEFAULT_TIMEOUT,
    fallback_fn: _Fallback | None = None,
) -> pd.DataFrame | pd.Series:
    """Concurrently download one aligned close-price column per symbol.

    Mirrors ``yf.download(...)[``Close``]``: with ``auto_adjust=True`` the
    values come from Yahoo's adjusted close, otherwise from the raw close.
    A single string symbol returns a :class:`pandas.Series` named ``Close``.

    Failed symbols are retried through ``fallback_fn`` (or ``yf.download``
    under ``YFINANCE_REQUEST_LOCK``) without re-downloading the successes.
    A custom ``fallback_fn`` is called as
    ``fallback_fn(symbols, *, start_date, end_date, period, auto_adjust,
    timeout)`` and returns a yfinance-style close frame/series for that subset.
    A ``yf.download``-compatible callable (``start``/``end`` keywords) is also
    accepted.
    """
    symbols, single = _normalize_symbols(symbols)
    if not symbols:
        return pd.Series(dtype="float64", name="Close") if single else _build_frame({}, symbols)

    fetched, failed = _fetch_many(
        symbols,
        start_date=start_date,
        end_date=end_date,
        period=period,
        interval="1d",
        max_workers=max_workers,
        timeout=timeout,
    )
    for symbol, exc in failed.items():
        logger.debug("Direct Yahoo chart fetch failed for %s: %s", symbol, exc)

    series_map = {
        symbol: (chart.adj_close if auto_adjust else chart.close)
        for symbol, chart in fetched.items()
    }
    missing = [symbol for symbol in symbols if symbol not in series_map]
    if missing:
        try:
            series_map.update(
                _fallback_closes(
                    missing,
                    start_date=start_date,
                    end_date=end_date,
                    period=period,
                    auto_adjust=auto_adjust,
                    timeout=timeout,
                    fallback_fn=fallback_fn,
                )
            )
        except Exception:
            if not series_map:
                raise
            logger.warning(
                "Yahoo Finance fallback failed for %s; keeping direct results",
                ", ".join(missing),
                exc_info=True,
            )

    frame = _build_frame(series_map, symbols)
    return _orient(frame, symbols, single)


def download_ohlcv_with_events(
    symbols: str | Iterable[str],
    *,
    start_date: datetime.date | datetime.datetime | str | None,
    end_date: datetime.date | datetime.datetime | str | None = None,
    period: str | None = None,
    max_workers: int = DEFAULT_WORKERS,
    timeout: float = DEFAULT_TIMEOUT,
    fallback_fn: _Fallback | None = None,
) -> tuple[pd.DataFrame | pd.Series, pd.DataFrame | pd.Series, dict[str, list[datetime.date]]]:
    """Download raw close, adjusted close, and corporate-action dates per symbol.

    One concurrent pass yields everything an incremental OHLCV store needs:
    unadjusted ``close`` for cotas/purchase estimates, ``adj_close`` for
    returns, and the dividend/split dates that trigger a full resync.
    """
    symbols, single = _normalize_symbols(symbols)
    if not symbols:
        empty = _build_frame({}, symbols)
        return _orient(empty, symbols, single), _orient(empty.copy(), symbols, single), {}

    fetched, failed = _fetch_many(
        symbols,
        start_date=start_date,
        end_date=end_date,
        period=period,
        interval="1d",
        max_workers=max_workers,
        timeout=timeout,
    )
    for symbol, exc in failed.items():
        logger.debug("Direct Yahoo chart fetch failed for %s: %s", symbol, exc)

    close_map = {symbol: chart.close for symbol, chart in fetched.items()}
    adj_map = {symbol: chart.adj_close for symbol, chart in fetched.items()}
    events = {symbol: list(chart.event_dates) for symbol, chart in fetched.items()}

    missing = [symbol for symbol in symbols if symbol not in close_map]
    if missing:
        try:
            fallback_close, fallback_adj, fallback_events = _fallback_ohlcv(
                missing,
                start_date=start_date,
                end_date=end_date,
                period=period,
                timeout=timeout,
                fallback_fn=fallback_fn,
            )
        except Exception:
            if not close_map:
                raise
            logger.warning(
                "Yahoo Finance fallback failed for %s; keeping direct results",
                ", ".join(missing),
                exc_info=True,
            )
        else:
            for symbol in missing:
                if symbol in fallback_close:
                    close_map[symbol] = fallback_close[symbol]
                    adj_map[symbol] = fallback_adj.get(symbol, fallback_close[symbol])
                elif symbol in fallback_adj:
                    close_map[symbol] = fallback_adj[symbol]
                    adj_map[symbol] = fallback_adj[symbol]
            events.update(fallback_events)

    close_frame = _build_frame(close_map, symbols)
    adj_frame = _build_frame(adj_map, symbols)
    events_by_symbol = {symbol: events.get(symbol, []) for symbol in symbols}
    return (
        _orient(close_frame, symbols, single, "Close"),
        _orient(adj_frame, symbols, single, "Adj Close"),
        events_by_symbol,
    )
