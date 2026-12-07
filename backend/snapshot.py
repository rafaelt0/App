"""Versioned, typed snapshots of the shared market caches.

A snapshot travels over plain HTTP from a public release, so it is treated as
untrusted input: the codec only builds JSON primitives and known pandas
objects, and ``pickle`` is never used anywhere in this module.
"""

import datetime
import gzip
import io
import json
import logging
import math
import numbers
import os
import tempfile
import threading
import time
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from backend.news import _market_headlines
from utils.home_data import get_sector_peers
from utils.market_data import (
    get_fii_market_data,
    get_full_market_data,
    get_listed_stocks,
    get_universe_changes,
    get_us_market_data,
)
# The window constants are private in the strip, but they are exactly the
# arguments that key its caches, so importing them keeps both sides in sync.
from utils.market_strip import (
    IPCA_SERIES,
    SELIC_SERIES,
    _IPCA_WINDOW_DAYS,
    _SELIC_WINDOW_DAYS,
    get_focus_annual,
    get_focus_inflation_12m,
    get_macro_series,
    get_market_quotes,
    get_tesouro_rates,
)
from utils.portfolio_data import get_benchmark_prices, get_selic_rate
from utils.treasury_data import _BUY as _TREASURY_BUY, _DATE as _TREASURY_DATE, _MARK as _TREASURY_MARK, get_treasury_history

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
MAX_SNAPSHOT_AGE_SECONDS = 72 * 3600
DEFAULT_SNAPSHOT_URL = "https://github.com/rafaelt0/App/releases/download/cache-snapshot/market-cache.json.gz"
DEFAULT_SNAPSHOT_TIMEOUT = 5.0
# Default Portfolio lookback, identical to backend.warmup.BENCHMARK_LOOKBACK_DAYS.
BENCHMARK_LOOKBACK_DAYS = 730

_TYPE = "__type__"
_MAX_SNAPSHOT_BYTES = 16 * 1024 * 1024
_MAX_DECOMPRESSED_BYTES = 64 * 1024 * 1024
_DECOMPRESS_CHUNK_BYTES = 64 * 1024
_USER_AGENT = "B3Lab-snapshot/1 (+https://github.com/rafaelt0/App)"


# --- Safe typed codec ------------------------------------------------------


def _encode_float(value: float) -> float | dict:
    if math.isfinite(value):
        return value
    if math.isnan(value):
        return {_TYPE: "float", "value": "nan"}
    return {_TYPE: "float", "value": "inf" if value > 0 else "-inf"}


def _encode_dict(value: dict) -> dict:
    if _TYPE not in value and all(isinstance(key, str) for key in value):
        return {key: encode_value(item) for key, item in value.items()}
    return {_TYPE: "dict", "items": [[encode_value(key), encode_value(item)] for key, item in value.items()]}


def _encode_index(index: pd.Index) -> dict:
    payload: dict[str, Any] = {_TYPE: "index", "name": encode_value(index.name)}
    if isinstance(index, pd.RangeIndex):
        payload.update(kind="range", start=index.start, stop=index.stop, step=index.step)
    elif isinstance(index, pd.DatetimeIndex):
        payload.update(kind="datetime", dtype=str(index.dtype),
                       freq=index.freqstr,
                       values=[encode_value(item) for item in index.tolist()])
    else:
        payload.update(kind="values", dtype=str(index.dtype),
                       values=[encode_value(item) for item in index.tolist()])
    return payload


def _encode_frame(frame: pd.DataFrame) -> dict:
    return {
        _TYPE: "dataframe",
        "columns": _encode_index(frame.columns),
        "index": _encode_index(frame.index),
        "dtypes": [str(dtype) for dtype in frame.dtypes],
        "values": [[encode_value(item) for item in frame.iloc[:, position].tolist()]
                   for position in range(frame.shape[1])],
        "attrs": encode_value(dict(frame.attrs)),
    }


def _encode_series(series: pd.Series) -> dict:
    return {
        _TYPE: "series",
        "name": encode_value(series.name),
        "index": _encode_index(series.index),
        "dtype": str(series.dtype),
        "values": [encode_value(item) for item in series.tolist()],
        "attrs": encode_value(dict(series.attrs)),
    }


def _timezone_name(value: datetime.datetime) -> str | None:
    return str(value.tzinfo) if value.utcoffset() is not None else None


def encode_value(value: Any) -> Any:
    """Encode a supported value as strict JSON primitives (``NaN`` stays tagged)."""
    if value is None:
        return None
    if value is pd.NaT:
        return {_TYPE: "nat"}
    if value is pd.NA:
        return {_TYPE: "na"}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _encode_float(float(value))
    if isinstance(value, str):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return {_TYPE: "timestamp", "value": value.isoformat(), "tz": _timezone_name(value)}
    if isinstance(value, datetime.datetime):
        return {_TYPE: "datetime", "value": value.isoformat(), "tz": _timezone_name(value)}
    if isinstance(value, datetime.date):
        return {_TYPE: "date", "value": value.isoformat()}
    if isinstance(value, pd.DataFrame):
        return _encode_frame(value)
    if isinstance(value, pd.Series):
        return _encode_series(value)
    if isinstance(value, pd.Index):
        return _encode_index(value)
    if isinstance(value, dict):
        return _encode_dict(value)
    if isinstance(value, tuple):
        return {_TYPE: "tuple", "items": [encode_value(item) for item in value]}
    if isinstance(value, list):
        return [encode_value(item) for item in value]
    raise TypeError(f"Unsupported snapshot value: {type(value).__name__}")


def _decode_series(payload: dict) -> pd.Series:
    series = _build_series(
        [decode_value(item) for item in payload.get("values", [])],
        payload["dtype"],
        index=_decode_index(payload["index"]),
        name=decode_value(payload.get("name")),
    )
    series.attrs = decode_value(payload.get("attrs") or {})
    return series


def _decode_frame(payload: dict) -> pd.DataFrame:
    columns = _decode_index(payload["columns"])
    index = _decode_index(payload["index"])
    dtypes = payload["dtypes"]
    values = payload["values"]
    if not (len(columns) == len(dtypes) == len(values)):
        raise ValueError("Malformed DataFrame payload")

    series = [
        _build_series([decode_value(item) for item in column], dtype, index=index)
        for column, dtype in zip(values, dtypes)
    ]
    frame = pd.concat(series, axis=1) if series else pd.DataFrame(index=index)
    frame.columns = columns
    frame.attrs = decode_value(payload.get("attrs") or {})
    return frame


def _decode_index(payload: dict) -> pd.Index:
    if not isinstance(payload, dict) or payload.get(_TYPE) != "index":
        raise ValueError("Malformed index payload")
    name = decode_value(payload.get("name"))
    kind = payload.get("kind")
    if kind == "range":
        return pd.RangeIndex(payload["start"], payload["stop"], payload["step"], name=name)

    values = [decode_value(item) for item in payload.get("values", [])]
    if kind == "datetime":
        dtype = payload.get("dtype")
        freq = payload.get("freq")
        try:
            return pd.DatetimeIndex(values, dtype=dtype, freq=freq, name=name)
        except (TypeError, ValueError):
            try:
                return pd.DatetimeIndex(values, dtype=dtype, name=name)
            except (TypeError, ValueError):
                return pd.DatetimeIndex(values, name=name)
    try:
        return pd.Index(values, dtype=payload.get("dtype"), name=name)
    except (TypeError, ValueError):
        return pd.Index(values, name=name)


def _build_series(values: list, dtype: str, *, index: pd.Index, name: Any = None) -> pd.Series:
    try:
        return pd.Series(values, dtype=dtype, index=index, name=name)
    except (TypeError, ValueError):
        return pd.Series(values, dtype=object, index=index, name=name)


def _decode_timezone(name: str | None) -> datetime.tzinfo | None:
    if not name:
        return None
    try:
        return ZoneInfo(name)
    except (KeyError, ValueError, OSError):
        return None


def decode_value(payload: Any) -> Any:
    """Rebuild a typed value from :func:`encode_value` output."""
    if payload is None or isinstance(payload, (bool, int, float, str)):
        return payload
    if isinstance(payload, list):
        return [decode_value(item) for item in payload]
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported snapshot payload: {type(payload).__name__}")

    kind = payload.get(_TYPE)
    if kind is None:
        return {key: decode_value(item) for key, item in payload.items()}
    if kind == "dict":
        return {decode_value(key): decode_value(item) for key, item in payload["items"]}
    if kind == "tuple":
        return tuple(decode_value(item) for item in payload["items"])
    if kind == "float":
        token = payload.get("value")
        if token in ("nan", "inf", "-inf"):
            return {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}[token]
        raise ValueError(f"Malformed float payload: {token!r}")
    if kind == "date":
        return datetime.date.fromisoformat(payload["value"])
    if kind == "datetime":
        value = datetime.datetime.fromisoformat(payload["value"])
        zone = _decode_timezone(payload.get("tz"))
        return value.astimezone(zone) if zone is not None and value.tzinfo is not None else value
    if kind == "timestamp":
        value = pd.Timestamp(payload["value"])
        name = payload.get("tz")
        if name and value.tz is not None:
            try:
                return value.tz_convert(name)
            except Exception:
                return value
        return value
    if kind == "nat":
        return pd.NaT
    if kind == "na":
        return pd.NA
    if kind == "series":
        return _decode_series(payload)
    if kind == "dataframe":
        return _decode_frame(payload)
    if kind == "index":
        return _decode_index(payload)
    raise ValueError(f"Unknown snapshot type tag: {kind!r}")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {token}")


def dumps_snapshot(payload: dict) -> bytes:
    """Serialize ``payload`` as compact UTF-8 JSON compressed with gzip."""
    try:
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Snapshot payload is not strict JSON") from exc
    return gzip.compress(text.encode("utf-8"), mtime=0)


def _decompress_bounded(raw: bytes, *, max_compressed: int | None = None,
                        max_decompressed: int | None = None) -> bytes:
    """Decompress gzip bytes while enforcing both compressed and expanded caps."""
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise TypeError("Snapshot payload must be bytes")
    compressed_limit = _MAX_SNAPSHOT_BYTES if max_compressed is None else max_compressed
    decompressed_limit = _MAX_DECOMPRESSED_BYTES if max_decompressed is None else max_decompressed
    if len(raw) > compressed_limit:
        raise ValueError("Compressed snapshot exceeds size limit")
    chunks: list[bytes] = []
    total = 0
    with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as stream:
        while True:
            chunk = stream.read(_DECOMPRESS_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > decompressed_limit:
                raise ValueError("Decompressed snapshot exceeds size limit")
            chunks.append(chunk)
    return b"".join(chunks)


def loads_snapshot(raw: bytes) -> dict | None:
    """Decode a snapshot envelope, returning ``None`` for anything unusable."""
    try:
        expanded = _decompress_bounded(raw)
        payload = json.loads(expanded.decode("utf-8"), parse_constant=_reject_json_constant)
    except (OSError, EOFError, zlib.error, RecursionError, TypeError, UnicodeDecodeError, ValueError) as exc:
        logger.warning("Ignoring snapshot: %s", exc)
        return None
    if not isinstance(payload, dict):
        logger.warning("Ignoring snapshot: the top-level value is not an object")
        return None
    if payload.get("schema_version") != SCHEMA_VERSION:
        logger.warning("Ignoring snapshot schema %r (expected %d)",
                       payload.get("schema_version"), SCHEMA_VERSION)
        return None
    if not isinstance(payload.get("entries"), dict):
        logger.warning("Ignoring snapshot: entries are missing")
        return None
    return payload


# --- Dataset registry ------------------------------------------------------


def _no_args(_day: datetime.date) -> tuple:
    return ()


def _selic_args(day: datetime.date) -> tuple:
    return (SELIC_SERIES, day, _SELIC_WINDOW_DAYS)


def _ipca_args(day: datetime.date) -> tuple:
    return (IPCA_SERIES, day, _IPCA_WINDOW_DAYS)


def _benchmark_args(day: datetime.date) -> tuple:
    return (day - datetime.timedelta(days=BENCHMARK_LOOKBACK_DAYS),)


def _is_nonempty_frame(value: Any) -> bool:
    return isinstance(value, pd.DataFrame) and not value.empty


def _has_frame_columns(required: set[str]) -> Callable[[Any], bool]:
    def _check(value: Any) -> bool:
        return isinstance(value, pd.DataFrame) and not value.empty and required.issubset(value.columns)
    return _check


_is_treasury_frame = _has_frame_columns({"ticker", _TREASURY_DATE, _TREASURY_MARK, _TREASURY_BUY})
_is_fii_frame = _has_frame_columns({"price", "pvp", "dy", "liq2m"})
_is_us_frame = _is_nonempty_frame
_is_liquidity_frame = _has_frame_columns({"Liq.2meses"})


def _is_quotes_tuple(value: Any) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], list)
        and isinstance(value[1], list)
        and len(value[0]) > 0
        and all(isinstance(item, dict) for item in value[0])
    )


def _is_macro_rows(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) > 0
        and all(isinstance(row, dict) and "data" in row and "valor" in row for row in value)
    )


def _is_focus_rows(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) > 0
        and all(isinstance(row, dict) and "Data" in row and "Mediana" in row for row in value)
    )


def _is_tesouro_lines(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) > 0
        and isinstance(value[0], str)
        and value[0].startswith("Tipo Titulo;")
        and all(isinstance(line, str) for line in value)
    )


def _is_headlines(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and value.get("ok") is True
        and isinstance(value.get("articles"), list)
        and all(isinstance(item, dict) for item in value["articles"])
    )


def _is_selic_rate(value: Any) -> bool:
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def _is_benchmark_series(value: Any) -> bool:
    return isinstance(value, pd.Series) and not value.empty and isinstance(value.index, pd.DatetimeIndex)


def _is_universe_payload(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    changes = value.get("changes")
    if not isinstance(changes, dict) or not changes:
        return False
    return all(
        isinstance(entry, dict) and "day" in entry and "week" in entry
        for entry in changes.values()
    )


def _universe_args(_day: datetime.date) -> tuple:
    found = get_listed_stocks.peek()
    if found is None:
        raise LookupError("listed stocks are not cached")
    return (tuple(found[0]["Ticker"]),)


def _hydrate_universe(value: Any, _day: datetime.date, saved_args: Any = None) -> tuple[tuple, Any] | None:
    if not _is_universe_payload(value):
        logger.warning("Snapshot universe changes are malformed; skipped")
        return None
    changes = value["changes"]
    try:
        current = tuple(get_listed_stocks()["Ticker"])
    except Exception:
        logger.warning("Could not load bundled B3 listing to verify snapshot universe; skipped", exc_info=True)
        return None
    current_set = set(current)
    if isinstance(saved_args, (list, tuple)) and len(saved_args) == 1 and isinstance(saved_args[0], (list, tuple)):
        saved_tickers = tuple(saved_args[0])
        if set(saved_tickers) != current_set:
            logger.warning("Snapshot universe listing does not match current B3 listing; skipped")
            return None
        if not set(changes).issubset(current_set):
            logger.warning("Snapshot universe changes contain unlisted tickers; skipped")
            return None
    elif set(changes) != current_set:
        logger.warning("Snapshot universe changes do not match current B3 listing; skipped")
        return None
    return (current,), value


def _hydrate_focus_annual(indicator: str) -> Callable[[Any, datetime.date, Any], tuple[tuple, Any] | None]:
    def _hydrate(value: Any, day: datetime.date, saved_args: Any = None) -> tuple[tuple, Any] | None:
        if not _is_focus_rows(value):
            logger.warning("Snapshot Focus %s rows are malformed; skipped", indicator)
            return None
        if not (isinstance(saved_args, (list, tuple)) and len(saved_args) == 2):
            logger.warning("Snapshot Focus %s is missing reference year metadata; skipped", indicator)
            return None
        saved_indicator, saved_year = saved_args
        if saved_indicator != indicator or saved_year != day.year:
            logger.warning("Snapshot Focus %s reference year %r does not match %d; skipped",
                           indicator, saved_year, day.year)
            return None
        return (indicator, day.year), value

    return _hydrate


def _hydrate_benchmark(value: Any, day: datetime.date, _saved_args: Any = None) -> tuple[tuple, Any] | None:
    if not _is_benchmark_series(value):
        logger.warning("Snapshot benchmark series is malformed; skipped")
        return None
    start = day - datetime.timedelta(days=BENCHMARK_LOOKBACK_DAYS)
    cutoff = pd.Timestamp(start)
    if value.index.tz is not None:
        cutoff = cutoff.tz_localize(value.index.tz)
    sliced = value.loc[value.index >= cutoff].copy()
    if sliced.empty:
        logger.warning("Snapshot benchmark series has no rows on or after %s; skipped", start)
        return None
    sliced.attrs = dict(value.attrs)
    return (start,), sliced


@dataclass(frozen=True)
class Dataset:
    """One warm-up cache entry that a snapshot can export and hydrate."""

    key: str
    cache: Callable[..., Any]
    args: Callable[[datetime.date], tuple] = _no_args
    hydrate: Callable[[Any, datetime.date, Any], tuple[tuple, Any] | None] | None = None
    validate: Callable[[Any], bool] | None = None


DATASETS = (
    Dataset("market_strip.quotes", get_market_quotes, validate=_is_quotes_tuple),
    Dataset("market_strip.macro_selic", get_macro_series, _selic_args, validate=_is_macro_rows),
    Dataset("market_strip.macro_ipca", get_macro_series, _ipca_args, validate=_is_macro_rows),
    Dataset("market_strip.focus_ipca", get_focus_annual, lambda day: ("IPCA", day.year),
            _hydrate_focus_annual("IPCA"), validate=_is_focus_rows),
    Dataset("market_strip.focus_selic", get_focus_annual, lambda day: ("Selic", day.year),
            _hydrate_focus_annual("Selic"), validate=_is_focus_rows),
    Dataset("market_strip.focus_inflation_12m", get_focus_inflation_12m, validate=_is_focus_rows),
    Dataset("market_strip.tesouro_rates", get_tesouro_rates, validate=_is_tesouro_lines),
    Dataset("universe_changes", get_universe_changes, _universe_args, _hydrate_universe,
            validate=_is_universe_payload),
    Dataset("us_equities", get_us_market_data, validate=_is_us_frame),
    Dataset("liquidity", get_full_market_data, validate=_is_liquidity_frame),
    Dataset("fiis", get_fii_market_data, validate=_is_fii_frame),
    Dataset("headlines", _market_headlines, validate=_is_headlines),
    Dataset("treasury", get_treasury_history, validate=_is_treasury_frame),
    Dataset("selic", get_selic_rate, validate=_is_selic_rate),
    Dataset("benchmark", get_benchmark_prices, _benchmark_args, _hydrate_benchmark,
            validate=_is_benchmark_series),
    Dataset("sector_peers", get_sector_peers, validate=_is_nonempty_frame),
)


# --- Export and hydration --------------------------------------------------


def export_snapshot_bytes(*, today: datetime.date | None = None) -> tuple[bytes, dict]:
    """Pack every populated warm-up cache without triggering a provider call."""
    day = today or datetime.date.today()
    entries: dict[str, dict] = {}
    exported: list[str] = []
    missing: list[str] = []

    for dataset in DATASETS:
        try:
            args = dataset.args(day)
            found = dataset.cache.peek(*args)
        except Exception:
            logger.warning("Snapshot export could not inspect %s", dataset.key, exc_info=True)
            missing.append(dataset.key)
            continue
        if found is None:
            missing.append(dataset.key)
            continue
        value, fetched_at = found
        if dataset.validate is not None and not dataset.validate(value):
            logger.warning("Snapshot export skipped unusable %s entry", dataset.key)
            missing.append(dataset.key)
            continue
        try:
            entries[dataset.key] = {
                "fetched_at": float(fetched_at),
                "args": encode_value(list(args)),
                "data": encode_value(value),
            }
        except Exception:
            logger.warning("Snapshot export could not encode %s", dataset.key, exc_info=True)
            missing.append(dataset.key)
            continue
        exported.append(dataset.key)

    payload = {"schema_version": SCHEMA_VERSION, "generated_at": time.time(), "entries": entries}
    raw = dumps_snapshot(payload)
    return raw, {"exported": exported, "missing": missing, "size_bytes": len(raw)}


def hydrate_snapshot_bytes(raw: bytes, *, max_age: float = MAX_SNAPSHOT_AGE_SECONDS,
                           today: datetime.date | None = None,
                           cancel: threading.Event | None = None) -> dict:
    """Seed every known dataset from a snapshot, skipping bad entries safely."""
    if cancel is not None and cancel.is_set():
        return {"hydrated": 0, "skipped": 0, "keys": [], "error": "cancelled"}
    day = today or datetime.date.today()
    payload = loads_snapshot(raw)
    if payload is None:
        return {"hydrated": 0, "skipped": 0, "keys": [], "error": "invalid snapshot"}

    registry = {dataset.key: dataset for dataset in DATASETS}
    hydrated = skipped = 0
    keys: list[str] = []
    for key, entry in payload["entries"].items():
        if cancel is not None and cancel.is_set():
            break
        dataset = registry.get(key)
        if dataset is None:
            logger.warning("Snapshot dataset %r is unknown; skipped", key)
            skipped += 1
            continue
        try:
            if not isinstance(entry, dict):
                raise ValueError("entry is not an object")
            fetched_at = float(entry["fetched_at"])
            saved_args = decode_value(entry["args"]) if "args" in entry else None
            value = decode_value(entry["data"])
            target = dataset.hydrate(value, day, saved_args) if dataset.hydrate else (dataset.args(day), value)
            if target is None:
                skipped += 1
                continue
            args, value = target
            if dataset.validate is not None and not dataset.validate(value):
                logger.warning("Snapshot dataset %r failed contract validation; skipped", key)
                skipped += 1
                continue
            if cancel is not None and cancel.is_set():
                break
            if dataset.cache.seed(value, fetched_at=fetched_at, max_age=max_age, args=args, cancel=cancel):
                hydrated += 1
                keys.append(key)
            else:
                logger.warning("Snapshot dataset %r was rejected as expired or invalid; skipped", key)
                skipped += 1
        except Exception:
            logger.warning("Snapshot dataset %r could not be hydrated; skipped", key, exc_info=True)
            skipped += 1
    return {"hydrated": hydrated, "skipped": skipped, "keys": keys, "error": None}


def save_snapshot_file(path: str | Path, *, today: datetime.date | None = None,
                       skip_empty: bool = False) -> dict:
    """Write the current snapshot atomically, creating parent directories."""
    raw, summary = export_snapshot_bytes(today=today)
    if skip_empty and not summary["exported"]:
        summary["written"] = False
        return summary
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    summary["written"] = True
    return summary


def hydrate_from_file(path: str | Path, *, max_age: float = MAX_SNAPSHOT_AGE_SECONDS,
                      cancel: threading.Event | None = None) -> dict | None:
    """Hydrate from a local snapshot file; ``None`` when the file is absent or oversized."""
    source = Path(path)
    if not source.is_file():
        return None
    try:
        with source.open("rb") as handle:
            raw = handle.read(_MAX_SNAPSHOT_BYTES + 1)
    except OSError as exc:
        logger.warning("Snapshot file %s could not be read: %s", source, exc)
        return None
    if len(raw) > _MAX_SNAPSHOT_BYTES:
        logger.warning("Snapshot file %s exceeds the size limit; ignored", source)
        return None
    return hydrate_snapshot_bytes(raw, max_age=max_age, cancel=cancel)


def hydrate_from_url(url: str, *, timeout: float = DEFAULT_SNAPSHOT_TIMEOUT,
                     max_age: float = MAX_SNAPSHOT_AGE_SECONDS,
                     cancel: threading.Event | None = None) -> dict | None:
    """Download and hydrate a snapshot, returning ``None`` on any failure."""
    if cancel is not None and cancel.is_set():
        return None
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(_MAX_SNAPSHOT_BYTES + 1)
    except Exception as exc:
        logger.warning("Snapshot download from %s failed: %s", url, exc)
        return None
    if len(raw) > _MAX_SNAPSHOT_BYTES:
        logger.warning("Snapshot download from %s exceeds the size limit; ignored", url)
        return None
    return hydrate_snapshot_bytes(raw, max_age=max_age, cancel=cancel)


def hydrate_configured(*, cancel: threading.Event | None = None) -> dict:
    """Hydrate from the configured local file, falling back to the configured URL."""
    path = os.environ.get("B3LAB_SNAPSHOT_PATH", "").strip()
    if path:
        summary = hydrate_from_file(path, cancel=cancel)
        if summary is not None and summary.get("error") is None and summary.get("hydrated", 0) > 0:
            return summary
    if cancel is not None and cancel.is_set():
        return {"hydrated": 0, "skipped": 0, "keys": [], "error": "cancelled"}
    url = os.environ.get("B3LAB_SNAPSHOT_URL", "").strip()
    if not url:
        return {"hydrated": 0, "skipped": 0, "keys": [], "error": None}
    summary = hydrate_from_url(url, timeout=_configured_timeout(), cancel=cancel)
    return summary if summary is not None else {
        "hydrated": 0, "skipped": 0, "keys": [], "error": "snapshot unavailable",
    }


def _configured_timeout() -> float:
    try:
        timeout = float(os.environ.get("B3LAB_SNAPSHOT_TIMEOUT", ""))
    except (TypeError, ValueError):
        return DEFAULT_SNAPSHOT_TIMEOUT
    return timeout if math.isfinite(timeout) and timeout > 0 else DEFAULT_SNAPSHOT_TIMEOUT
