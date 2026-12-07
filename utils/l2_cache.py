"""Dedicated WAL-mode SQLite L2 cache and incremental daily OHLCV store.

This database is intentionally separate from ``b3_data.db`` (watchlists and saved
portfolios). It can be disabled with ``B3LAB_CACHE_DB=off`` and is configured by
``B3LAB_CACHE_DB`` or, by default, lives beside the application database as
``b3_cache.db``.

Two independent primitives are exposed:

* :func:`kv_get` / :func:`kv_put` persist arbitrary picklable values (DataFrames,
  dicts, ...) in a bounded key-value table. ``utils.cache.cache_data`` opts into
  this store with ``persist=True``.
* :func:`get_ohlcv_incremental` stores daily close / adjusted-close pairs and
  only downloads the missing tail, promoting to a full-window resync whenever
  Yahoo reports a dividend or split after the last full sync.
* :func:`invalidate_ohlcv` drops stored OHLCV rows and coverage metadata for
  explicit refreshes, either per symbol or for the whole store.
"""

from __future__ import annotations

import atexit
import datetime
import logging
import numbers
import os
import pickle
import sqlite3
import threading
import time
import zlib
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager

logger = logging.getLogger(__name__)

DEFAULT_DB_NAME = "b3_cache.db"
MAX_KV_ROWS = 2000
# Coverage metadata is bounded so the daily store cannot grow without limit.
MAX_OHLCV_SYMBOLS = 500
# A fetched range may only extend stored coverage when it touches the existing
# window within this margin (plus ``overlap_days`` on delta refreshes).
_OHLCV_CONTIGUITY_DAYS = 7
_PRUNE_EVERY = 64
_DISABLED_VALUES = frozenset({"off", "0", "false", "none"})

_local = threading.local()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS kv_cache (
    namespace  TEXT NOT NULL,
    key        BLOB NOT NULL,
    payload    BLOB NOT NULL,
    fetched_at REAL NOT NULL,
    max_age    REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (namespace, key)
);
CREATE INDEX IF NOT EXISTS kv_cache_updated_idx ON kv_cache(updated_at);
CREATE TABLE IF NOT EXISTS ohlcv_daily (
    symbol     TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    close      REAL,
    adj_close  REAL,
    PRIMARY KEY (symbol, trade_date)
);
CREATE TABLE IF NOT EXISTS ohlcv_blobs (
    symbol         TEXT PRIMARY KEY,
    dates_blob     BLOB NOT NULL,
    close_blob     BLOB NOT NULL,
    adj_close_blob BLOB NOT NULL,
    row_count      INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS ohlcv_meta (
    symbol            TEXT PRIMARY KEY,
    min_date          TEXT NOT NULL,
    max_date          TEXT NOT NULL,
    last_synced_at    REAL NOT NULL,
    last_full_sync_at REAL NOT NULL
);
"""


# ── Location and connections ──────────────────────────────────────────────────


def _default_path() -> str:
    """Default cache file, kept beside ``b3_data.db`` and never sharing it."""
    app_db = os.environ.get("B3LAB_DB")
    if app_db and app_db != ":memory:":
        base = os.path.dirname(os.path.abspath(os.path.expanduser(app_db)))
    else:
        base = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    return os.path.join(base, DEFAULT_DB_NAME)


def database_path() -> str | None:
    """Current cache path, or ``None`` when L2 persistence is disabled.

    The environment is read on every call so tests and long-lived processes can
    switch databases (or disable L2) without stale module-level state.

    A path that resolves to the application database (``utils.db._DB``) is
    rejected before WAL mode or schema creation can touch the owner data.
    """
    raw = os.environ.get("B3LAB_CACHE_DB")
    if raw is not None:
        value = raw.strip()
        if value.lower() in _DISABLED_VALUES:
            return None
        if value:
            expanded = os.path.expanduser(value)
            if expanded == ":memory:":
                return expanded
            candidate = os.path.abspath(expanded)
        else:
            candidate = _default_path()
    else:
        candidate = _default_path()
    if _shares_owner_database(candidate):
        return None
    return candidate


def _resolved_path(path: str) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(os.path.expanduser(path))))


def _owner_database_path() -> str | None:
    """Absolute path of the application database, or ``None`` when unknown."""
    try:
        from utils import db as app_db
    except Exception:  # pragma: no cover - import guard for unusual deployments
        return None
    raw = getattr(app_db, "_DB", None)
    if raw is None:
        return None
    try:
        text = os.fsdecode(raw)
    except TypeError:
        return None
    if text == ":memory:":
        return None
    return _resolved_path(text)


_owner_guard_warned: set[str] = set()


def _shares_owner_database(candidate: str) -> bool:
    """True when ``candidate`` points at the application SQLite database."""
    if candidate == ":memory:":
        return False
    owner = _owner_database_path()
    if owner is None:
        return False
    resolved = _resolved_path(candidate)
    same_target = resolved == owner
    if not same_target:
        try:
            same_target = (
                os.path.exists(resolved)
                and os.path.exists(owner)
                and os.path.samefile(resolved, owner)
            )
        except OSError:
            same_target = False
    if not same_target:
        return False
    if resolved not in _owner_guard_warned:
        _owner_guard_warned.add(resolved)
        logger.warning(
            "B3LAB_CACHE_DB resolves to the application database (%s); "
            "disabling the L2 cache so owner data is never rewritten",
            candidate,
        )
    return True


def _connections() -> dict[str, sqlite3.Connection]:
    conns = getattr(_local, "connections", None)
    if conns is None:
        conns = {}
        _local.connections = conns
    return conns


def _connect(path: str) -> sqlite3.Connection:
    if path != ":memory:":
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10, check_same_thread=False)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.executescript(_SCHEMA)
        conn.commit()
    except Exception:
        conn.close()
        raise
    return conn


@contextmanager
def _connection():
    path = database_path()
    if path is None:
        yield None
        return
    conns = _connections()
    conn = conns.get(path)
    if conn is None:
        conn = _connect(path)
        conns[path] = conn
    yield conn


def close_connections() -> None:
    """Close every pooled connection owned by the calling thread."""
    conns = getattr(_local, "connections", None)
    if not conns:
        return
    for conn in list(conns.values()):
        try:
            conn.close()
        except Exception:
            pass
    conns.clear()


atexit.register(close_connections)


# ── Serialization ─────────────────────────────────────────────────────────────


def _serialize(value: object) -> bytes:
    return zlib.compress(pickle.dumps(value, protocol=5), level=1)


def _deserialize(payload: bytes) -> object:
    return pickle.loads(zlib.decompress(payload))


# ── Key-value cache ───────────────────────────────────────────────────────────


def _delete_kv_entry(namespace: str, key: bytes) -> None:
    try:
        with _connection() as conn:
            if conn is None:
                return
            with conn:
                conn.execute(
                    "DELETE FROM kv_cache WHERE namespace = ? AND key = ?",
                    (namespace, sqlite3.Binary(key)),
                )
    except Exception:
        pass


def kv_get(namespace: str, key: bytes) -> tuple[object, float] | None:
    """Return ``(value, fetched_at)`` for a live entry, else ``None``."""
    if database_path() is None:
        return None
    try:
        with _connection() as conn:
            if conn is None:
                return None
            row = conn.execute(
                "SELECT payload, fetched_at, max_age FROM kv_cache "
                "WHERE namespace = ? AND key = ?",
                (namespace, sqlite3.Binary(key)),
            ).fetchone()
    except Exception:
        logger.warning("L2 kv_get failed for %s", namespace, exc_info=True)
        return None
    if row is None:
        return None

    payload, fetched_at, max_age = row
    try:
        value = _deserialize(payload)
        stored_at = float(fetched_at)
        alive = time.time() - stored_at <= float(max_age)
    except Exception:
        logger.debug("Discarding corrupt L2 entry %s/%r", namespace, key, exc_info=True)
        alive = False
        value = None
        stored_at = 0.0

    if alive:
        return value, stored_at
    _delete_kv_entry(namespace, key)
    return None


def _prune(conn: sqlite3.Connection, now: float) -> None:
    counter = getattr(_local, "kv_put_count", 0) + 1
    _local.kv_put_count = counter
    if counter % _PRUNE_EVERY == 0:
        conn.execute("DELETE FROM kv_cache WHERE fetched_at + max_age < ?", (now,))

    total = conn.execute("SELECT COUNT(*) FROM kv_cache").fetchone()[0]
    cap = int(MAX_KV_ROWS)
    if total > cap:
        conn.execute(
            "DELETE FROM kv_cache WHERE rowid IN ("
            "SELECT rowid FROM kv_cache ORDER BY updated_at ASC, rowid ASC LIMIT ?"
            ")",
            (total - cap,),
        )


def kv_put(
    namespace: str,
    key: bytes,
    value: object,
    fetched_at: float,
    max_age: float,
) -> None:
    """Upsert an entry, periodically pruning expired rows and bounding the table."""
    if database_path() is None:
        return
    try:
        payload = _serialize(value)
        now = time.time()
        with _connection() as conn:
            if conn is None:
                return
            with conn:
                conn.execute(
                    """
                    INSERT INTO kv_cache
                        (namespace, key, payload, fetched_at, max_age, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(namespace, key) DO UPDATE SET
                        payload = excluded.payload,
                        fetched_at = excluded.fetched_at,
                        max_age = excluded.max_age,
                        updated_at = excluded.updated_at
                    """,
                    (
                        namespace,
                        sqlite3.Binary(key),
                        payload,
                        float(fetched_at),
                        float(max_age),
                        now,
                    ),
                )
                _prune(conn, now)
    except Exception:
        logger.warning("L2 kv_put failed for %s", namespace, exc_info=True)


def kv_delete(namespace: str, key: bytes | None = None) -> None:
    """Delete one key, or every key in ``namespace`` when ``key`` is omitted."""
    if database_path() is None:
        return
    try:
        with _connection() as conn:
            if conn is None:
                return
            with conn:
                if key is None:
                    conn.execute("DELETE FROM kv_cache WHERE namespace = ?", (namespace,))
                else:
                    conn.execute(
                        "DELETE FROM kv_cache WHERE namespace = ? AND key = ?",
                        (namespace, sqlite3.Binary(key)),
                    )
    except Exception:
        logger.warning("L2 kv_delete failed for %s", namespace, exc_info=True)


def kv_clear_all() -> None:
    """Clear the key-value cache without touching OHLCV history."""
    if database_path() is None:
        return
    try:
        with _connection() as conn:
            if conn is None:
                return
            with conn:
                conn.execute("DELETE FROM kv_cache")
    except Exception:
        logger.warning("L2 kv_clear_all failed", exc_info=True)


# ── Incremental daily OHLCV ───────────────────────────────────────────────────

# One lock per symbol so overlapping refreshes (warm-up, two tabs, a retry)
# serialize their fetch/compare/write sequence instead of interleaving.
_locks_guard = threading.Lock()
_symbol_lock_registry: dict[str, threading.Lock] = {}


def _symbol_lock(symbol: str) -> threading.Lock:
    """Return the process-wide refresh lock for ``symbol``, creating it lazily."""
    with _locks_guard:
        lock = _symbol_lock_registry.get(symbol)
        if lock is None:
            lock = threading.Lock()
            _symbol_lock_registry[symbol] = lock
        return lock


@contextmanager
def _symbol_locks(symbols):
    """Hold several symbol locks, acquired in sorted order to avoid deadlocks."""
    with ExitStack() as stack:
        for symbol in sorted(set(symbols)):
            stack.enter_context(_symbol_lock(symbol))
        yield


def _normalize_symbols(symbols: str | Iterable[str]) -> tuple[list[str], bool]:
    if isinstance(symbols, str):
        symbol = symbols.strip()
        return ([symbol] if symbol else []), True
    unique: dict[str, None] = {}
    for item in symbols:
        symbol = str(item).strip()
        if symbol:
            unique.setdefault(symbol, None)
    return list(unique), False


def _as_date(value: object, *, default: datetime.date | None = None) -> datetime.date:
    if value is None:
        if default is None:
            raise ValueError("a date is required")
        return default
    if isinstance(value, datetime.datetime):
        return value.date()
    if isinstance(value, datetime.date):
        return value
    try:
        return datetime.date.fromisoformat(str(value).strip()[:10])
    except ValueError:
        import pandas as pd

        stamp = pd.Timestamp(value)
        return stamp.date()


def _today() -> datetime.date:
    return datetime.datetime.fromtimestamp(time.time()).date()


def _local_date(epoch: float) -> datetime.date:
    return datetime.datetime.fromtimestamp(float(epoch)).date()


def _parse_stored_date(value: object) -> datetime.date:
    if isinstance(value, datetime.date):
        return value
    return datetime.date.fromisoformat(str(value)[:10])


def _default_fetcher():
    from utils import yahoo_http

    return yahoo_http.download_ohlcv_with_events


def _call_fetcher(fetcher, symbols, start, end):
    return fetcher(list(symbols), start_date=start, end_date=end)


def _extract_column(data, symbol: str, field: str, symbols: list[str]):
    import pandas as pd

    if data is None:
        return None
    if isinstance(data, pd.Series):
        if len(symbols) == 1:
            return data
        return data if data.name == symbol else None
    if not isinstance(data, pd.DataFrame):
        return None

    columns = data.columns
    if isinstance(columns, pd.MultiIndex):
        for key in ((field, symbol), (symbol, field)):
            if key in columns:
                return data[key]
    if symbol in columns:
        return data[symbol]
    if len(symbols) == 1:
        if field in columns:
            return data[field]
        if len(columns) == 1:
            return data.iloc[:, 0]
    return None


def _orient(data, symbols: list[str], single: bool, field: str):
    import pandas as pd

    if not single or not symbols:
        return data
    series = _extract_column(data, symbols[0], field, symbols)
    if series is None:
        return pd.Series(dtype="float64", name=field)
    return series.rename(field)


def _series_points(series, start: datetime.date, end: datetime.date) -> dict[datetime.date, float | None]:
    import pandas as pd

    index = pd.DatetimeIndex(pd.to_datetime(series.index))
    if index.tz is not None:
        index = index.tz_localize(None)
    points: dict[datetime.date, float | None] = {}
    for stamp, value in zip(index, series.to_numpy()):
        if pd.isna(stamp):
            continue
        day = stamp.date()
        if day < start or day > end:
            continue
        points[day] = None if pd.isna(value) else float(value)
    return points


def _symbol_points(
    close_data,
    adj_data,
    symbol: str,
    symbols: list[str],
    start: datetime.date,
    end: datetime.date,
) -> dict[datetime.date, tuple[float, float]]:
    """Return ``{day: (close, adj_close)}`` for one symbol, dropping all-null bars.

    Each column keeps its own ``None`` when missing so SQL ``COALESCE`` can
    preserve a previously stored adjusted or raw price without mixing price
    bases. A day where both are null is dropped entirely.
    """
    close_series = _extract_column(close_data, symbol, "Close", symbols)
    adj_series = _extract_column(adj_data, symbol, "Adj Close", symbols)
    if close_series is None and adj_series is None:
        return {}
    close = _series_points(close_series, start, end) if close_series is not None else {}
    adj = _series_points(adj_series, start, end) if adj_series is not None else {}
    points: dict[datetime.date, tuple[float | None, float | None]] = {}
    for day in set(close) | set(adj):
        close_value = close.get(day)
        adj_value = adj.get(day)
        if close_value is None and adj_value is None:
            continue
        points[day] = (close_value, adj_value)
    return points


def _read_meta(conn: sqlite3.Connection, symbol: str):
    return conn.execute(
        "SELECT min_date, max_date, last_synced_at, last_full_sync_at "
        "FROM ohlcv_meta WHERE symbol = ?",
        (symbol,),
    ).fetchone()


def _upsert_meta(
    conn: sqlite3.Connection,
    symbol: str,
    min_date: str,
    max_date: str,
    synced_at: float,
    last_full_sync_at: float,
) -> None:
    conn.execute(
        """
        INSERT INTO ohlcv_meta
            (symbol, min_date, max_date, last_synced_at, last_full_sync_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(symbol) DO UPDATE SET
            min_date = excluded.min_date,
            max_date = excluded.max_date,
            last_synced_at = excluded.last_synced_at,
            last_full_sync_at = excluded.last_full_sync_at
        """,
        (symbol, min_date, max_date, synced_at, last_full_sync_at),
    )


_EPOCH_DATE = datetime.date(1970, 1, 1)


def _date_to_epoch_day(day: datetime.date) -> int:
    return (day - _EPOCH_DATE).days


def _epoch_day_to_date(epoch_day: int) -> datetime.date:
    return _EPOCH_DATE + datetime.timedelta(days=int(epoch_day))


def _points_to_arrays(points: dict[datetime.date, tuple[float | None, float | None]]):
    """Pack sorted ``{day: (close, adj_close)}`` into contiguous little-endian NumPy arrays."""
    import numpy as np

    ordered = sorted(points.items())
    count = len(ordered)
    days = np.empty(count, dtype="<i8")
    closes = np.empty(count, dtype="<f8")
    adjs = np.empty(count, dtype="<f8")
    for idx, (day, (close_val, adj_val)) in enumerate(ordered):
        days[idx] = (day - _EPOCH_DATE).days
        closes[idx] = np.nan if close_val is None else float(close_val)
        adjs[idx] = np.nan if adj_val is None else float(adj_val)
    return days, closes, adjs


def _write_blob(conn: sqlite3.Connection, symbol: str, days, closes, adjs) -> None:
    """Persist one symbol's columnar binary OHLCV arrays in a single row."""
    import numpy as np

    days_arr = np.ascontiguousarray(days, dtype="<i8")
    close_arr = np.ascontiguousarray(closes, dtype="<f8")
    adj_arr = np.ascontiguousarray(adjs, dtype="<f8")
    conn.execute(
        """
        INSERT INTO ohlcv_blobs (symbol, dates_blob, close_blob, adj_close_blob, row_count)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(symbol) DO UPDATE SET
            dates_blob = excluded.dates_blob,
            close_blob = excluded.close_blob,
            adj_close_blob = excluded.adj_close_blob,
            row_count = excluded.row_count
        """,
        (
            symbol,
            sqlite3.Binary(days_arr.tobytes()),
            sqlite3.Binary(close_arr.tobytes()),
            sqlite3.Binary(adj_arr.tobytes()),
            int(len(days_arr)),
        ),
    )


def _read_blob_full(conn: sqlite3.Connection, symbol: str):
    """Return ``(days, closes, adjs)`` NumPy arrays for ``symbol``, migrating legacy rows if needed."""
    import numpy as np

    row = conn.execute(
        "SELECT dates_blob, close_blob, adj_close_blob FROM ohlcv_blobs WHERE symbol = ?",
        (symbol,),
    ).fetchone()
    if row is not None:
        return (
            np.frombuffer(row[0], dtype="<i8"),
            np.frombuffer(row[1], dtype="<f8"),
            np.frombuffer(row[2], dtype="<f8"),
        )
    # Automatic one-time migration from legacy row-based ohlcv_daily.
    legacy = conn.execute(
        "SELECT trade_date, close, adj_close FROM ohlcv_daily "
        "WHERE symbol = ? ORDER BY trade_date ASC",
        (symbol,),
    ).fetchall()
    if not legacy:
        return None
    count = len(legacy)
    days = np.empty(count, dtype="<i8")
    closes = np.empty(count, dtype="<f8")
    adjs = np.empty(count, dtype="<f8")
    for idx, (trade_date, close_val, adj_val) in enumerate(legacy):
        days[idx] = (_parse_stored_date(trade_date) - _EPOCH_DATE).days
        closes[idx] = np.nan if close_val is None else float(close_val)
        adjs[idx] = np.nan if adj_val is None else float(adj_val)
    return days, closes, adjs


def _migrate_legacy_symbols(conn: sqlite3.Connection, symbols: list[str]) -> None:
    """Migrate any symbols still living in legacy ``ohlcv_daily`` into ``ohlcv_blobs``."""
    if not symbols:
        return
    import numpy as np

    placeholders = ", ".join("?" for _ in symbols)
    has_legacy = conn.execute(
        f"SELECT DISTINCT symbol FROM ohlcv_daily WHERE symbol IN ({placeholders})",
        symbols,
    ).fetchall()
    if not has_legacy:
        return
    for (symbol,) in has_legacy:
        with _symbol_lock(symbol):
            conn.execute("BEGIN IMMEDIATE")
            try:
                legacy = conn.execute(
                    "SELECT trade_date, close, adj_close FROM ohlcv_daily "
                    "WHERE symbol = ? ORDER BY trade_date ASC",
                    (symbol,),
                ).fetchall()
                if legacy:
                    count = len(legacy)
                    days = np.empty(count, dtype="<i8")
                    closes = np.empty(count, dtype="<f8")
                    adjs = np.empty(count, dtype="<f8")
                    for idx, (trade_date, close_val, adj_val) in enumerate(legacy):
                        days[idx] = (_parse_stored_date(trade_date) - _EPOCH_DATE).days
                        closes[idx] = np.nan if close_val is None else float(close_val)
                        adjs[idx] = np.nan if adj_val is None else float(adj_val)
                    existing = conn.execute(
                        "SELECT dates_blob, close_blob, adj_close_blob FROM ohlcv_blobs WHERE symbol = ?",
                        (symbol,),
                    ).fetchone()
                    if existing is not None:
                        days, closes, adjs = _merge_blobs(
                            days,
                            closes,
                            adjs,
                            np.frombuffer(existing[0], dtype="<i8"),
                            np.frombuffer(existing[1], dtype="<f8"),
                            np.frombuffer(existing[2], dtype="<f8"),
                        )
                    _write_blob(conn, symbol, days, closes, adjs)
                    conn.execute("DELETE FROM ohlcv_daily WHERE symbol = ?", (symbol,))
                conn.commit()
            except BaseException:
                conn.rollback()
                raise


def _merge_blobs(old_days, old_close, old_adj, new_days, new_close, new_adj):
    """Merge delta arrays into existing columnar arrays with COALESCE semantics."""
    import numpy as np

    merged_days = np.union1d(old_days, new_days)
    merged_close = np.full(len(merged_days), np.nan, dtype="<f8")
    merged_adj = np.full(len(merged_days), np.nan, dtype="<f8")

    old_pos = np.searchsorted(merged_days, old_days)
    merged_close[old_pos] = old_close
    merged_adj[old_pos] = old_adj

    new_pos = np.searchsorted(merged_days, new_days)
    valid_close = ~np.isnan(new_close)
    if valid_close.any():
        merged_close[new_pos[valid_close]] = new_close[valid_close]
    valid_adj = ~np.isnan(new_adj)
    if valid_adj.any():
        merged_adj[new_pos[valid_adj]] = new_adj[valid_adj]
    return merged_days, merged_close, merged_adj


def _contiguous(
    existing_min: str,
    existing_max: str,
    window_start: datetime.date,
    window_end: datetime.date,
    tolerance_days: int,
) -> bool:
    """True when ``[window_start, window_end]`` touches the stored coverage."""
    tolerance = datetime.timedelta(days=int(tolerance_days))
    try:
        minimum = _parse_stored_date(existing_min)
        maximum = _parse_stored_date(existing_max)
    except (TypeError, ValueError):
        return False
    return window_start <= maximum + tolerance and window_end >= minimum - tolerance


def _data_contiguous(
    existing_min: str,
    existing_max: str,
    data_min: str,
    data_max: str,
    tolerance_days: int,
) -> bool:
    """True when the bars actually received touch the stored coverage."""
    tolerance = datetime.timedelta(days=int(tolerance_days))
    try:
        minimum = _parse_stored_date(existing_min)
        maximum = _parse_stored_date(existing_max)
        first = _parse_stored_date(data_min)
        last = _parse_stored_date(data_max)
    except (TypeError, ValueError):
        return False
    return first <= maximum + tolerance and last >= minimum - tolerance


def _store_delta(
    conn: sqlite3.Connection,
    symbol: str,
    points: dict[datetime.date, tuple[float, float]],
    window_start: datetime.date,
    window_end: datetime.date,
    synced_at: float,
    tolerance_days: int,
) -> None:
    """Upsert a symbol's delta window inside the caller's transaction.

    Coverage is only widened when the received bars are contiguous with the
    stored window; a disjoint response is kept but never merges two ranges into
    a fake ``[min_date, max_date]`` claim.
    """
    if not points:
        return
    new_days, new_close, new_adj = _points_to_arrays(points)
    first_iso = _epoch_day_to_date(int(new_days[0])).isoformat()
    last_iso = _epoch_day_to_date(int(new_days[-1])).isoformat()

    existing_blob = _read_blob_full(conn, symbol)
    if existing_blob is None:
        _write_blob(conn, symbol, new_days, new_close, new_adj)
    else:
        merged = _merge_blobs(*existing_blob, new_days, new_close, new_adj)
        _write_blob(conn, symbol, *merged)
    conn.execute("DELETE FROM ohlcv_daily WHERE symbol = ?", (symbol,))

    existing = _read_meta(conn, symbol)
    if existing is None:
        _upsert_meta(conn, symbol, first_iso, last_iso, synced_at, synced_at)
        return
    minimum, maximum, prev_synced, last_full = existing
    if _contiguous(minimum, maximum, window_start, window_end, tolerance_days) and _data_contiguous(
        minimum, maximum, first_iso, last_iso, tolerance_days
    ):
        new_min = min(minimum, first_iso)
        new_max = max(maximum, last_iso)
        new_synced = synced_at
    else:
        # Disjoint bars are stored without merging coverage or advancing
        # ``last_synced_at``, so a subsequent request ending today still retries.
        new_min, new_max = minimum, maximum
        new_synced = prev_synced
    _upsert_meta(conn, symbol, new_min, new_max, new_synced, last_full)


def _store_full(
    conn: sqlite3.Connection,
    symbol: str,
    points: dict[datetime.date, tuple[float | None, float | None]],
    cover_start: datetime.date,
    cover_end: datetime.date,
    synced_at: float,
    tolerance_days: int = 14,
) -> bool:
    """Replace every stored bar for ``symbol`` inside the caller's transaction.

    The blob replacement and coverage metadata commit together, so a reader can
    never observe a mix of old and new adjustment bases. If an overlapping
    resync omits retained history on either end (starts later than
    ``existing_min`` or ends earlier than ``min(existing_max, cover_end)``),
    refuse to wipe earlier bars and return ``False``.
    """
    import numpy as np

    if not points:
        return False
    new_days, new_close, new_adj = _points_to_arrays(points)
    first_day = _epoch_day_to_date(int(new_days[0]))
    last_day = _epoch_day_to_date(int(new_days[-1]))
    first_iso = first_day.isoformat()
    last_iso = last_day.isoformat()

    existing = _read_meta(conn, symbol)
    if existing is not None:
        existing_min = _parse_stored_date(existing[0])
        existing_max = _parse_stored_date(existing[1])
        overlapping = cover_end >= existing_min
        existing_blob = _read_blob_full(conn, symbol)
        had_adj = bool(existing_blob is not None and len(existing_blob[2]) and (~np.isnan(existing_blob[2])).any())
        has_adj = bool((~np.isnan(new_adj)).any())
        if had_adj and not has_adj:
            logger.warning(
                "Skipping full resync for %s with no adjusted close values (preserving stored adjusted history)",
                symbol,
            )
            return False
        if overlapping:
            if existing_blob is not None and len(existing_blob[0]):
                stored_first = _epoch_day_to_date(int(existing_blob[0][0]))
                stored_last = _epoch_day_to_date(int(existing_blob[0][-1]))
            else:
                stored_first = existing_min
                stored_last = existing_max
            if first_day > stored_first or last_day < min(stored_last, cover_end):
                logger.warning(
                    "Skipping truncated full resync for %s (received %s..%s vs stored %s..%s)",
                    symbol,
                    first_iso,
                    last_iso,
                    stored_first.isoformat(),
                    stored_last.isoformat(),
                )
                return False
    _write_blob(conn, symbol, new_days, new_close, new_adj)
    conn.execute("DELETE FROM ohlcv_daily WHERE symbol = ?", (symbol,))
    # Never claim coverage earlier than the first real bar unless the first bar
    # already reaches ``cover_start`` (e.g., weekend/holiday padding at start).
    claimed_min = (
        cover_start.isoformat()
        if first_day <= cover_start + datetime.timedelta(days=4)
        else first_iso
    )
    _upsert_meta(conn, symbol, claimed_min, last_iso, synced_at, synced_at)
    return True


def _prune_ohlcv(conn: sqlite3.Connection, protected: Iterable[str] = ()) -> None:
    """Bound ``ohlcv_meta`` and delete the stored bars of evicted symbols."""
    cap = int(MAX_OHLCV_SYMBOLS)
    if cap <= 0:
        return
    keep = set(protected)
    rows = conn.execute(
        "SELECT symbol FROM ohlcv_meta ORDER BY last_synced_at ASC, rowid ASC"
    ).fetchall()
    excess = len(rows) - cap
    if excess <= 0:
        return
    victims = [row[0] for row in rows if row[0] not in keep][:excess]
    if not victims:
        return
    placeholders = ", ".join("?" for _ in victims)
    conn.execute(f"DELETE FROM ohlcv_blobs WHERE symbol IN ({placeholders})", victims)
    conn.execute(f"DELETE FROM ohlcv_daily WHERE symbol IN ({placeholders})", victims)
    conn.execute(f"DELETE FROM ohlcv_meta WHERE symbol IN ({placeholders})", victims)


def _last_full_date(meta) -> datetime.date | None:
    if meta is None:
        return None
    try:
        return _local_date(meta[4])
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _meta_min_date(meta, default: datetime.date) -> datetime.date:
    if meta is None:
        return default
    try:
        return _parse_stored_date(meta[1])
    except (TypeError, ValueError):
        return default


def _read_metas(symbols: list[str]) -> dict[str, tuple]:
    if not symbols:
        return {}
    placeholders = ", ".join("?" for _ in symbols)
    with _connection() as conn:
        if conn is None:
            return {}
        rows = conn.execute(
            "SELECT symbol, min_date, max_date, last_synced_at, last_full_sync_at "
            f"FROM ohlcv_meta WHERE symbol IN ({placeholders})",
            symbols,
        ).fetchall()
    return {row[0]: row for row in rows}


def _load_ohlcv(
    symbols: list[str],
    start: datetime.date,
    end: datetime.date,
    auto_adjust: bool,
):
    """Read one price column from columnar binary blobs into a float64 frame.

    All requested symbols are fetched in one SQLite primary-key query, decoded
    zero-copy via ``np.frombuffer``, and sliced with ``np.searchsorted``. When
    every symbol shares the same trading-day axis (the normal case for B3
    portfolios), the DataFrame is built directly without index alignment.
    Legacy ``ohlcv_daily`` rows are migrated automatically on first access.
    """
    import numpy as np
    import pandas as pd

    if not symbols:
        return pd.DataFrame(index=pd.DatetimeIndex([]), columns=[], dtype="float64")

    blob_col = "adj_close_blob" if auto_adjust else "close_blob"
    start_day = _date_to_epoch_day(start)
    end_day = _date_to_epoch_day(end)
    placeholders = ", ".join("?" for _ in symbols)

    with _connection() as conn:
        if conn is None:
            return pd.DataFrame(
                index=pd.DatetimeIndex([]), columns=list(symbols), dtype="float64"
            )
        rows = conn.execute(
            f"SELECT symbol, dates_blob, {blob_col} FROM ohlcv_blobs "
            f"WHERE symbol IN ({placeholders})",
            symbols,
        ).fetchall()
        found_map = {row[0]: (row[1], row[2]) for row in rows}
        missing = [s for s in symbols if s not in found_map]
        if missing:
            _migrate_legacy_symbols(conn, missing)
            m_placeholders = ", ".join("?" for _ in missing)
            migrated_rows = conn.execute(
                f"SELECT symbol, dates_blob, {blob_col} FROM ohlcv_blobs "
                f"WHERE symbol IN ({m_placeholders})",
                missing,
            ).fetchall()
            for row in migrated_rows:
                found_map[row[0]] = (row[1], row[2])

    sliced: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for symbol in symbols:
        pair = found_map.get(symbol)
        if pair is None:
            continue
        days = np.frombuffer(pair[0], dtype="<i8")
        vals = np.frombuffer(pair[1], dtype="<f8")
        if not len(days):
            continue
        lo = int(np.searchsorted(days, start_day, side="left"))
        hi = int(np.searchsorted(days, end_day, side="right"))
        if lo < hi:
            sliced[symbol] = (days[lo:hi], vals[lo:hi])

    if not sliced:
        return pd.DataFrame(
            index=pd.DatetimeIndex([]), columns=list(symbols), dtype="float64"
        )

    present = [s for s in symbols if s in sliced]
    first_days = sliced[present[0]][0]
    same_axis = all(
        len(sliced[s][0]) == len(first_days) and np.array_equal(sliced[s][0], first_days)
        for s in present[1:]
    )

    if same_axis:
        all_days = first_days
        matrix = np.full((len(all_days), len(symbols)), np.nan, dtype="float64")
        for col_idx, symbol in enumerate(symbols):
            pair = sliced.get(symbol)
            if pair is not None:
                matrix[:, col_idx] = pair[1]
    else:
        all_days = np.unique(np.concatenate([sliced[s][0] for s in present]))
        matrix = np.full((len(all_days), len(symbols)), np.nan, dtype="float64")
        for col_idx, symbol in enumerate(symbols):
            pair = sliced.get(symbol)
            if pair is not None:
                pos = np.searchsorted(all_days, pair[0])
                matrix[pos, col_idx] = pair[1]

    index = pd.DatetimeIndex(all_days.astype("datetime64[D]").astype("datetime64[ns]"))
    return pd.DataFrame(matrix, index=index, columns=list(symbols), copy=False)


def _event_date(value: object) -> datetime.date | None:
    if isinstance(value, datetime.datetime):
        return value.date()
    if isinstance(value, datetime.date):
        return value
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return datetime.datetime.fromtimestamp(float(value)).date()
    try:
        import pandas as pd

        return pd.Timestamp(value).date()
    except Exception:
        return None


def _has_event_since(event_values, threshold: datetime.date) -> bool:
    for value in event_values or ():
        day = _event_date(value)
        if day is not None and day >= threshold:
            return True
    return False


def _classify_refresh(
    meta,
    start: datetime.date,
    end: datetime.date,
    now: float,
    fresh_window: float,
    full_window: float,
    overlap_days: int,
) -> tuple[str, datetime.date] | None:
    """Classify one symbol as fresh (``None``), ``delta`` or ``full``.

    The returned date is the first day a refresh must fetch. A full resync always
    starts at ``min(existing_min_date, requested_start)`` so every retained bar
    is replaced with the same corporate-action basis, never just the tail.
    """
    if meta is None:
        return "full", start
    try:
        minimum = _parse_stored_date(meta[1])
        maximum = _parse_stored_date(meta[2])
        last_synced = float(meta[3])
        last_full = float(meta[4])
    except (TypeError, ValueError):
        return "full", start

    covered_start = minimum <= start
    covered_end = maximum >= end
    full_fresh = (now - last_full) < full_window
    recently_synced = (now - last_synced) < fresh_window
    fresh_window_hit = covered_end or (end >= _today() and recently_synced)

    if covered_start and fresh_window_hit and full_fresh:
        return None
    if covered_start and full_fresh:
        return "delta", maximum - datetime.timedelta(days=int(overlap_days))
    return "full", min(minimum, start)


def _fallback_series(
    close_data,
    adj_data,
    symbol: str,
    symbols: list[str],
    start: datetime.date,
    end: datetime.date,
    auto_adjust: bool,
):
    """Freshly fetched column for a symbol whose rows could not be persisted."""
    import numpy as np
    import pandas as pd

    points = _symbol_points(close_data, adj_data, symbol, symbols, start, end)
    if not points:
        return None
    days = sorted(points)
    index = pd.DatetimeIndex(days)
    values = np.array(
        [
            float("nan")
            if (points[day][1] if auto_adjust else points[day][0]) is None
            else (points[day][1] if auto_adjust else points[day][0])
            for day in days
        ],
        dtype="float64",
    )
    return pd.Series(values, index=index, name="Adj Close" if auto_adjust else "Close")


def _merge_fallback(frame, fallbacks: dict, symbols: list[str], replace_symbols: set[str] | None = None):
    """Overlay fresh fetch results so a failed write never serves stale rows.

    Symbols in ``replace_symbols`` came from a full resync (possibly on a new
    corporate-action adjustment basis) and must never be blended with older
    stored bars.
    """
    if not fallbacks:
        return frame
    replace = replace_symbols or set()
    index = frame.index
    for series in fallbacks.values():
        index = index.union(series.index)
    merged = frame.reindex(index=index)
    for symbol, series in fallbacks.items():
        fresh = series.reindex(index).astype("float64")
        if symbol in replace:
            merged[symbol] = fresh
        else:
            # Keep stored bars outside the freshly fetched delta window; only the
            # days we actually re-downloaded replace the disk copy.
            merged[symbol] = fresh.combine_first(merged[symbol])
    return merged.reindex(columns=list(symbols))


def _write_symbol(operation) -> None:
    """Run one symbol's write in a single SQLite transaction."""
    with _connection() as conn:
        if conn is None:
            raise RuntimeError("L2 OHLCV store is disabled")
        with conn:
            operation(conn)


def get_ohlcv_incremental(
    symbols: str | Iterable[str],
    *,
    start_date: datetime.date | datetime.datetime | str | None,
    end_date: datetime.date | datetime.datetime | str | None = None,
    auto_adjust: bool = True,
    fresh_ttl: float = 900,
    full_resync_days: float = 7,
    overlap_days: int = 5,
    fetcher=None,
    _allow_eviction_retry: bool = True,
):
    """Return daily closes, fetching only missing days and resyncing after events.

    With L2 disabled the fetcher is called untouched. With L2 enabled each symbol
    is classified as fresh (zero network), delta (fetch the short overlap tail),
    or full (cold / partial coverage / periodic reconciliation). A dividend or
    split reported after the last full sync promotes that symbol to a full-window
    resync so adjusted history never drifts.

    Refreshes for one symbol serialize on a per-symbol lock. A delta is only
    committed after its corporate-action dates are checked, and a promoted
    resync replaces every retained row for the symbol in one transaction; if the
    resync fetch fails the previous rows and metadata are left untouched.
    """
    if fetcher is None:
        fetcher = _default_fetcher()

    if database_path() is None:
        close, adj, _ = fetcher(symbols, start_date=start_date, end_date=end_date)
        return adj if auto_adjust else close

    symbol_list, single = _normalize_symbols(symbols)
    if not symbol_list:
        import pandas as pd

        return pd.Series(dtype="float64") if single else pd.DataFrame()

    start = _as_date(start_date)
    end = _as_date(end_date, default=_today())
    now = time.time()
    fresh_window = float(fresh_ttl)
    full_window = float(full_resync_days) * 86400.0
    tolerance_days = int(overlap_days) + _OHLCV_CONTIGUITY_DAYS

    try:
        metas = _read_metas(symbol_list)
    except Exception:
        logger.warning("L2 OHLCV metadata read failed; fetching directly", exc_info=True)
        close, adj, _ = _call_fetcher(fetcher, symbol_list, start, end)
        return _orient(adj if auto_adjust else close, symbol_list, single,
                       "Adj Close" if auto_adjust else "Close")

    plan: dict[str, tuple[str, datetime.date]] = {}
    for symbol in symbol_list:
        classified = _classify_refresh(
            metas.get(symbol), start, end, now, fresh_window, full_window, overlap_days
        )
        if classified is not None:
            plan[symbol] = classified

    fallbacks: dict[str, object] = {}
    replace_fallbacks: set[str] = set()
    fetched_symbols: set[str] = set()
    fetch_errors: list[BaseException] = []

    if plan:
        with _symbol_locks(plan):
            # Re-read under the locks: a concurrent refresh may have just stored
            # the same symbols, which turns this plan into a pure cache hit.
            try:
                latched = _read_metas(list(plan))
            except Exception:
                logger.warning(
                    "L2 OHLCV metadata re-read failed; using the pre-lock snapshot",
                    exc_info=True,
                )
                latched = metas

            delta_plan: dict[str, datetime.date] = {}
            full_plan: dict[str, datetime.date] = {}
            for symbol in plan:
                classified = _classify_refresh(
                    latched.get(symbol), start, end, time.time(),
                    fresh_window, full_window, overlap_days,
                )
                if classified is None:
                    continue
                action, window_start = classified
                if action == "delta":
                    delta_plan[symbol] = window_start
                else:
                    full_plan[symbol] = window_start

            promoted: dict[str, datetime.date] = {}
            if delta_plan:
                delta_symbols = sorted(delta_plan)
                delta_start = min(delta_plan.values())
                try:
                    close_data, adj_data, events = _call_fetcher(
                        fetcher, delta_symbols, delta_start, end
                    )
                except Exception as exc:
                    fetch_errors.append(exc)
                    logger.warning(
                        "L2 OHLCV delta fetch failed; serving stored rows", exc_info=True
                    )
                else:
                    events = events or {}
                    synced_at = time.time()
                    for symbol in delta_symbols:
                        window_start = delta_plan[symbol]
                        points = _symbol_points(
                            close_data, adj_data, symbol, delta_symbols, window_start, end
                        )
                        if not points:
                            # Failed / all-null column: keep stored prices and
                            # never advance this symbol's coverage.
                            continue
                        fetched_symbols.add(symbol)
                        threshold = _last_full_date(latched.get(symbol))
                        if threshold is not None and _has_event_since(
                            events.get(symbol), threshold
                        ):
                            # Do not commit the delta: the whole retained range
                            # must be refetched on the new adjustment basis.
                            promoted[symbol] = min(
                                _meta_min_date(latched.get(symbol), start), start
                            )
                            continue
                        try:
                            _write_symbol(
                                lambda conn, symbol=symbol, points=points,
                                window_start=window_start, synced_at=synced_at: _store_delta(
                                    conn, symbol, points, window_start, end,
                                    synced_at, tolerance_days,
                                )
                            )
                        except Exception:
                            logger.warning(
                                "L2 OHLCV delta write failed for %s; using fetched rows",
                                symbol,
                                exc_info=True,
                            )
                            series = _fallback_series(
                                close_data, adj_data, symbol, delta_symbols,
                                window_start, end, auto_adjust,
                            )
                            if series is not None:
                                fallbacks[symbol] = series

            full_plan.update(promoted)
            if full_plan:
                full_symbols = sorted(full_plan)
                fetch_start = min(full_plan.values())
                try:
                    close_data, adj_data, _ = _call_fetcher(
                        fetcher, full_symbols, fetch_start, end
                    )
                except Exception as exc:
                    fetch_errors.append(exc)
                    logger.warning(
                        "L2 OHLCV resync fetch failed; leaving stored rows untouched",
                        exc_info=True,
                    )
                else:
                    synced_at = time.time()
                    for symbol in full_symbols:
                        cover_start = full_plan[symbol]
                        points = _symbol_points(
                            close_data, adj_data, symbol, full_symbols, cover_start, end
                        )
                        if not points:
                            continue
                        fetched_symbols.add(symbol)
                        try:
                            _write_symbol(
                                lambda conn, symbol=symbol, points=points,
                                cover_start=cover_start, synced_at=synced_at: _store_full(
                                    conn, symbol, points, cover_start, end, synced_at,
                                    tolerance_days=tolerance_days,
                                )
                            )
                        except Exception:
                            logger.warning(
                                "L2 OHLCV resync write failed for %s; using fetched rows",
                                symbol,
                                exc_info=True,
                            )
                            series = _fallback_series(
                                close_data, adj_data, symbol, full_symbols,
                                cover_start, end, auto_adjust,
                            )
                            if series is not None:
                                fallbacks[symbol] = series
                                replace_fallbacks.add(symbol)

            try:
                _write_symbol(lambda conn: _prune_ohlcv(conn, protected=symbol_list))
            except Exception:
                logger.warning("L2 OHLCV retention pruning failed", exc_info=True)

    try:
        frame = _load_ohlcv(symbol_list, start, end, auto_adjust)
    except Exception:
        logger.warning("L2 OHLCV read failed; fetching directly", exc_info=True)
        close, adj, _ = _call_fetcher(fetcher, symbol_list, start, end)
        return _orient(adj if auto_adjust else close, symbol_list, single,
                       "Adj Close" if auto_adjust else "Close")

    if fallbacks:
        frame = _merge_fallback(frame, fallbacks, symbol_list, replace_symbols=replace_fallbacks)

    # If a symbol classified as a cache hit vanished between classify and read
    # (due to a concurrent ``invalidate_ohlcv`` or retention pruning in another
    # batch), retry once so the caller gets fresh data instead of an all-NaN column.
    if _allow_eviction_retry:
        import numpy as np

        if frame.empty:
            vanished = [
                s for s in symbol_list
                if s not in fetched_symbols and s not in fallbacks
            ]
        else:
            all_nan = np.isnan(frame.to_numpy(dtype="float64", copy=False)).all(axis=0)
            col_pos = {col: idx for idx, col in enumerate(frame.columns)}
            vanished = [
                s for s in symbol_list
                if s not in fetched_symbols
                and s not in fallbacks
                and (s not in col_pos or bool(all_nan[col_pos[s]]))
            ]
        if vanished:
            try:
                remaining_meta = _read_metas(vanished)
            except Exception:
                remaining_meta = {}
            if any(s not in remaining_meta for s in vanished):
                return get_ohlcv_incremental(
                    symbol_list[0] if single else symbol_list,
                    start_date=start_date,
                    end_date=end_date,
                    auto_adjust=auto_adjust,
                    fresh_ttl=fresh_ttl,
                    full_resync_days=full_resync_days,
                    overlap_days=overlap_days,
                    fetcher=fetcher,
                    _allow_eviction_retry=False,
                )

    if frame.empty and fetch_errors:
        raise fetch_errors[0]

    if single:
        return frame[symbol_list[0]].rename("Adj Close" if auto_adjust else "Close")
    return frame


def invalidate_ohlcv(symbols: str | Iterable[str] | None = None) -> None:
    """Drop stored OHLCV rows and coverage metadata for an explicit refresh.

    ``symbols=None`` clears the whole store; a symbol sequence clears only those
    symbols. Stored rows and metadata are deleted in one transaction while the
    affected per-symbol refresh locks are held.
    """
    if database_path() is None:
        return

    if symbols is None:
        with _locks_guard:
            names = sorted(_symbol_lock_registry)
        with _symbol_locks(names):
            _delete_ohlcv(None)
        return

    names, _ = _normalize_symbols(symbols)
    if not names:
        return
    with _symbol_locks(names):
        _delete_ohlcv(names)


def _delete_ohlcv(symbols: list[str] | None) -> None:
    try:
        with _connection() as conn:
            if conn is None:
                return
            with conn:
                if symbols is None:
                    conn.execute("DELETE FROM ohlcv_blobs")
                    conn.execute("DELETE FROM ohlcv_daily")
                    conn.execute("DELETE FROM ohlcv_meta")
                    return
                placeholders = ", ".join("?" for _ in symbols)
                conn.execute(
                    f"DELETE FROM ohlcv_blobs WHERE symbol IN ({placeholders})", symbols
                )
                conn.execute(
                    f"DELETE FROM ohlcv_daily WHERE symbol IN ({placeholders})", symbols
                )
                conn.execute(
                    f"DELETE FROM ohlcv_meta WHERE symbol IN ({placeholders})", symbols
                )
    except Exception:
        logger.warning("L2 OHLCV invalidation failed", exc_info=True)
