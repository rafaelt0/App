"""Deterministic tests for the dedicated WAL L2 cache and incremental OHLCV store."""

from __future__ import annotations

import datetime
import sqlite3
import threading
import time

import numpy as np
import pandas as pd
import pytest

from utils import cache, db, l2_cache

D1 = datetime.date(2023, 11, 1)
D2 = datetime.date(2023, 11, 10)
EPOCH = datetime.datetime(2023, 11, 1, 12, tzinfo=datetime.timezone.utc).timestamp()


@pytest.fixture(autouse=True)
def reset_l2_connections():
    l2_cache.close_connections()
    yield
    l2_cache.close_connections()


@pytest.fixture
def wall_clock(monkeypatch):
    now = [EPOCH]
    monkeypatch.setattr(cache.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(cache.time, "time", lambda: now[0])
    return now


def _series(start, end, base):
    days = [start + datetime.timedelta(days=offset) for offset in range((end - start).days + 1)]
    return pd.Series(
        [base + offset for offset in range(len(days))],
        index=pd.DatetimeIndex(days),
        dtype="float64",
    )


class FakeOHLCV:
    """Small deterministic stand-in for ``download_ohlcv_with_events``."""

    def __init__(self, close, adj=None, events=None):
        self.close = {symbol: series.copy() for symbol, series in close.items()}
        self.adj = {
            symbol: series.copy()
            for symbol, series in (adj if adj is not None else close).items()
        }
        self.events = {symbol: list(values) for symbol, values in (events or {}).items()}
        self.calls = []

    def __call__(self, symbols, *, start_date, end_date=None, **kwargs):
        single = isinstance(symbols, str)
        symbols = [symbols] if single else list(symbols)
        start = _date(start_date)
        end = _date(end_date)
        self.calls.append((list(symbols), start, end))

        close_map = {}
        adj_map = {}
        for symbol in symbols:
            close_series = self.close.get(symbol)
            adj_series = self.adj.get(symbol, close_series)
            if close_series is not None:
                sliced = _slice(close_series, start, end)
                if len(sliced):
                    close_map[symbol] = sliced
            if adj_series is not None:
                sliced = _slice(adj_series, start, end)
                if len(sliced):
                    adj_map[symbol] = sliced

        events = {
            symbol: [event for event in self.events.get(symbol, []) if start <= event <= end]
            for symbol in symbols
        }
        close_frame = _frame(close_map, symbols)
        adj_frame = _frame(adj_map, symbols)
        if single and symbols:
            return (
                close_frame[symbols[0]].rename("Close"),
                adj_frame[symbols[0]].rename("Adj Close"),
                events,
            )
        return close_frame, adj_frame, events


def _date(value):
    if value is None:
        return datetime.date.today()
    if isinstance(value, datetime.datetime):
        return value.date()
    if isinstance(value, datetime.date):
        return value
    return datetime.date.fromisoformat(str(value)[:10])


def _slice(series, start, end):
    return series[[start <= stamp.date() <= end for stamp in pd.DatetimeIndex(series.index)]]


def _frame(mapping, symbols):
    if not mapping:
        return pd.DataFrame(index=pd.DatetimeIndex([]), columns=list(symbols), dtype="float64")
    frame = pd.concat(mapping, axis=1).reindex(columns=list(symbols))
    return frame.sort_index().astype("float64")


def _join_refreshes():
    for thread in threading.enumerate():
        if thread.name.startswith("refresh-"):
            thread.join(5)


def test_disabled_l2_passes_through_and_creates_no_files(monkeypatch, tmp_path):
    target = tmp_path / "cache.db"
    monkeypatch.setattr(l2_cache, "_default_path", lambda: str(target))
    monkeypatch.setenv("B3LAB_CACHE_DB", "NONE")

    assert l2_cache.database_path() is None
    l2_cache.kv_put("ns", b"key", {"value": 1}, time.time(), 3600)
    assert l2_cache.kv_get("ns", b"key") is None
    l2_cache.kv_delete("ns")
    l2_cache.kv_clear_all()

    calls = []

    @cache.cache_data(ttl=10, persist=True, namespace="disabled-l2")
    def load():
        calls.append(None)
        return len(calls)

    assert load() == 1
    load.clear()
    assert load() == 2
    assert len(calls) == 2

    fake = FakeOHLCV({"PETR4": _series(D1, D2, 10.0)})
    result = l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=D1, end_date=D2, fetcher=fake
    )
    pd.testing.assert_series_equal(result, fake.adj["PETR4"].rename("Adj Close"))
    assert len(fake.calls) == 1
    assert not target.exists()


def test_kv_roundtrip_compresses_dataframes_and_expires(monkeypatch, tmp_path, wall_clock):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    payload = {
        "frame": pd.DataFrame({"close": [1.0, 2.0]}),
        "labels": ["PETR4", "VALE3"],
    }
    fetched_at = wall_clock[0] - 5
    l2_cache.kv_put("prices", b"key", payload, fetched_at, max_age=10)

    found = l2_cache.kv_get("prices", b"key")
    assert found is not None
    value, stored_at = found
    assert stored_at == fetched_at
    pd.testing.assert_frame_equal(value["frame"], payload["frame"])
    assert value["labels"] == payload["labels"]

    wall_clock[0] += 6  # total age 11, just past max_age
    assert l2_cache.kv_get("prices", b"key") is None


def test_database_path_follows_env_changes_without_stale_connections(monkeypatch, tmp_path):
    first = tmp_path / "first.db"
    second = tmp_path / "second.db"

    monkeypatch.setenv("B3LAB_CACHE_DB", str(first))
    l2_cache.kv_put("ns", b"key", "first", time.time(), 3600)

    monkeypatch.setenv("B3LAB_CACHE_DB", str(second))
    assert l2_cache.kv_get("ns", b"key") is None
    l2_cache.kv_put("ns", b"key", "second", time.time(), 3600)

    monkeypatch.setenv("B3LAB_CACHE_DB", str(first))
    assert l2_cache.kv_get("ns", b"key")[0] == "first"
    assert first.exists() and second.exists()


def test_kv_delete_and_clear_all(monkeypatch, tmp_path):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    now = time.time()
    l2_cache.kv_put("ns", b"one", 1, now, 3600)
    l2_cache.kv_put("ns", b"two", 2, now, 3600)

    l2_cache.kv_delete("ns", b"one")
    assert l2_cache.kv_get("ns", b"one") is None
    assert l2_cache.kv_get("ns", b"two")[0] == 2

    l2_cache.kv_delete("ns")
    assert l2_cache.kv_get("ns", b"two") is None

    l2_cache.kv_put("other", b"key", 3, now, 3600)
    l2_cache.kv_clear_all()
    assert l2_cache.kv_get("other", b"key") is None


def test_kv_cache_caps_rows_by_oldest_update(monkeypatch, tmp_path):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    monkeypatch.setattr(l2_cache, "MAX_KV_ROWS", 5)
    now = time.time()
    for index in range(8):
        l2_cache.kv_put("ns", str(index).encode(), index, now, 3600)

    with sqlite3.connect(tmp_path / "cache.db") as conn:
        count = conn.execute("SELECT COUNT(*) FROM kv_cache").fetchone()[0]
    assert count == 5
    assert l2_cache.kv_get("ns", b"7")[0] == 7
    assert l2_cache.kv_get("ns", b"0") is None


def test_persisted_cache_hydrates_after_l1_clear(monkeypatch, tmp_path, wall_clock):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    calls = []

    @cache.cache_data(ttl=10, stale=100, persist=True, namespace="persist-test")
    def load(key="PETR4"):
        calls.append(key)
        return {"key": key, "calls": len(calls)}

    assert load() == {"key": "PETR4", "calls": 1}
    load.clear()  # simulated process restart: L1 is gone, L2 is not
    assert load() == {"key": "PETR4", "calls": 1}
    assert calls == ["PETR4"]

    metadata = load.freshness()
    assert metadata["stale"] is False
    assert metadata["age_seconds"] == pytest.approx(0)
    assert metadata["fetched_at"] == datetime.datetime.fromtimestamp(
        wall_clock[0], datetime.timezone.utc
    ).isoformat()


def test_clear_include_l2_removes_the_persisted_entry(monkeypatch, tmp_path):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    calls = []

    @cache.cache_data(ttl=10, persist=True, namespace="explicit-l2-clear")
    def load():
        calls.append(None)
        return len(calls)

    assert load() == 1
    load.clear()  # L1 only
    assert load() == 1
    load.clear(include_l2=True)
    assert load() == 2
    assert len(calls) == 2


def test_persisted_cache_serves_stale_immediately_and_revalidates(
    monkeypatch, tmp_path, wall_clock
):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    gate = threading.Event()
    gate.set()
    calls = []

    @cache.cache_data(ttl=10, stale=100, persist=True, namespace="swr-test")
    def load():
        calls.append(None)
        if len(calls) > 1:
            gate.wait(5)
        return len(calls)

    assert load() == 1
    gate.clear()
    load.clear()
    wall_clock[0] += 50  # ttl < age < ttl + stale

    assert load() == 1, "the persisted stale entry must answer immediately"
    assert load() == 1, "concurrent stale reads share one background refresh"
    metadata = load.freshness()
    assert metadata["stale"] is True
    assert metadata["age_seconds"] == pytest.approx(50)

    gate.set()
    _join_refreshes()
    assert load() == 2
    assert len(calls) == 2


def test_ohlcv_cold_fetch_persists_both_columns_and_repeats_with_zero_network(
    monkeypatch, tmp_path, wall_clock
):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    close = {"PETR4": _series(D1, D2, 10.0)}
    adj = {"PETR4": _series(D1, D2, 7.0)}
    fake = FakeOHLCV(close, adj)

    adjusted = l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=D1, end_date=D2, fetcher=fake
    )
    pd.testing.assert_series_equal(adjusted, adj["PETR4"].rename("Adj Close"))

    raw = l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=D1, end_date=D2, auto_adjust=False, fetcher=fake
    )
    pd.testing.assert_series_equal(raw, close["PETR4"].rename("Close"))
    assert len(fake.calls) == 1

    rows = _rows(tmp_path / "cache.db", "PETR4")
    assert rows[0] == ("PETR4", D1.isoformat(), 10.0, 7.0)
    assert rows[-1][1] == D2.isoformat()

    repeat = l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=D1, end_date=D2, fetcher=fake
    )
    assert repeat.equals(adjusted)
    assert len(fake.calls) == 1


def test_ohlcv_returns_aligned_frame_for_a_symbol_sequence(monkeypatch, tmp_path, wall_clock):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    close = {
        "PETR4": _series(D1, D2, 10.0),
        "VALE3": _series(D1, D2, 20.0),
    }
    fake = FakeOHLCV(close)

    frame = l2_cache.get_ohlcv_incremental(
        ["PETR4", "VALE3"], start_date=D1, end_date=D2, fetcher=fake
    )

    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == ["PETR4", "VALE3"]
    expected = pd.concat(
        {"PETR4": close["PETR4"], "VALE3": close["VALE3"]}, axis=1
    ).astype("float64")
    pd.testing.assert_frame_equal(frame, expected)


def test_ohlcv_stale_request_fetches_only_the_overlap_delta(monkeypatch, tmp_path, wall_clock):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    d3 = D2 + datetime.timedelta(days=2)
    close = {"PETR4": _series(D1, d3, 10.0)}
    adj = {"PETR4": _series(D1, d3, 7.0)}
    fake = FakeOHLCV(close, adj)

    l2_cache.get_ohlcv_incremental("PETR4", start_date=D1, end_date=D2, fetcher=fake)
    wall_clock[0] += 901

    result = l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=D1, end_date=d3, fetcher=fake
    )
    assert len(fake.calls) == 2
    assert fake.calls[1] == (["PETR4"], D2 - datetime.timedelta(days=5), d3)
    assert result.index[-1] == pd.Timestamp(d3)
    pd.testing.assert_series_equal(result, adj["PETR4"].rename("Adj Close"))


def test_ohlcv_event_after_full_sync_promotes_to_full_resync(
    monkeypatch, tmp_path, wall_clock
):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    d3 = D2 + datetime.timedelta(days=2)
    fake = FakeOHLCV(
        {"PETR4": _series(D1, d3, 10.0)},
        {"PETR4": _series(D1, d3, 7.0)},
    )

    l2_cache.get_ohlcv_incremental("PETR4", start_date=D1, end_date=D2, fetcher=fake)

    # The delta response reports a corporate action after the last full sync and
    # carries a new adjustment factor for the whole history.
    fake.adj["PETR4"] = _series(D1, d3, 70.0)
    fake.events["PETR4"] = [D2 + datetime.timedelta(days=1)]
    wall_clock[0] += 901

    result = l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=D1, end_date=d3, fetcher=fake
    )

    assert len(fake.calls) == 3
    assert fake.calls[1] == (["PETR4"], D2 - datetime.timedelta(days=5), d3)
    assert fake.calls[2] == (["PETR4"], D1, d3)
    pd.testing.assert_series_equal(result, fake.adj["PETR4"].rename("Adj Close"))


def test_ohlcv_full_resync_after_reconciliation_window(monkeypatch, tmp_path, wall_clock):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    fake = FakeOHLCV(
        {"PETR4": _series(D1, D2, 10.0)},
        {"PETR4": _series(D1, D2, 7.0)},
    )

    l2_cache.get_ohlcv_incremental("PETR4", start_date=D1, end_date=D2, fetcher=fake)
    wall_clock[0] += 8 * 86400

    l2_cache.get_ohlcv_incremental("PETR4", start_date=D1, end_date=D2, fetcher=fake)

    assert len(fake.calls) == 2
    assert fake.calls[1] == (["PETR4"], D1, D2)


def test_ohlcv_recent_sync_is_fresh_even_when_the_last_bar_lags_today(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    today = datetime.date.today()
    start = today - datetime.timedelta(days=10)
    data_end = today - datetime.timedelta(days=1)
    fake = FakeOHLCV({"PETR4": _series(start, data_end, 10.0)})

    first = l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=start, end_date=today, fetcher=fake
    )
    second = l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=start, end_date=today, fetcher=fake
    )

    assert len(fake.calls) == 1, "a recent sync must not refetch just because today has no bar"
    pd.testing.assert_series_equal(second, first)


# ── Review regressions: atomic resync, partial failures, coverage ────────────


def _rows(path, symbol=None):
    query = "SELECT symbol, dates_blob, close_blob, adj_close_blob FROM ohlcv_blobs"
    params = ()
    if symbol is not None:
        query += " WHERE symbol = ?"
        params = (symbol,)
    query += " ORDER BY symbol"
    out = []
    with sqlite3.connect(path) as conn:
        for sym, d_blob, c_blob, a_blob in conn.execute(query, params).fetchall():
            days = np.frombuffer(d_blob, dtype="<i8")
            closes = np.frombuffer(c_blob, dtype="<f8")
            adjs = np.frombuffer(a_blob, dtype="<f8")
            for day, c, a in zip(days, closes, adjs):
                iso = (datetime.date(1970, 1, 1) + datetime.timedelta(days=int(day))).isoformat()
                out.append((
                    sym,
                    iso,
                    None if np.isnan(c) else float(c),
                    None if np.isnan(a) else float(a),
                ))
    return out


def _meta(path, symbol):
    with sqlite3.connect(path) as conn:
        return conn.execute(
            "SELECT min_date, max_date, last_synced_at, last_full_sync_at "
            "FROM ohlcv_meta WHERE symbol = ?",
            (symbol,),
        ).fetchone()


def test_corporate_action_resync_replaces_the_entire_retained_range(
    monkeypatch, tmp_path, wall_clock
):
    path = tmp_path / "cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(path))
    d3 = D2 + datetime.timedelta(days=2)
    fake = FakeOHLCV(
        {"PETR4": _series(D1, D2, 10.0)},
        {"PETR4": _series(D1, D2, 7.0)},
    )
    l2_cache.get_ohlcv_incremental("PETR4", start_date=D1, end_date=D2, fetcher=fake)

    # A short request that starts two days after the retained minimum still
    # carries a corporate action and a whole-history adjustment basis.
    short_start = D1 + datetime.timedelta(days=2)
    fake.close["PETR4"] = _series(D1, d3, 10.0)
    fake.adj["PETR4"] = _series(D1, d3, 70.0)
    fake.events["PETR4"] = [D2 + datetime.timedelta(days=1)]
    wall_clock[0] += 901

    result = l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=short_start, end_date=d3, fetcher=fake
    )

    assert len(fake.calls) == 3
    assert fake.calls[1] == (["PETR4"], D2 - datetime.timedelta(days=5), d3)
    assert fake.calls[2] == (["PETR4"], D1, d3), "resync must fetch the whole retained range"

    expected = _series(D1, d3, 70.0)
    expected_close = _series(D1, d3, 10.0)
    stored = _rows(path, "PETR4")
    assert [row[1] for row in stored] == [
        day.date().isoformat() for day in expected.index
    ]
    for row, close_value, adj_value in zip(stored, expected_close, expected):
        assert row[2] == pytest.approx(close_value)
        assert row[3] == pytest.approx(adj_value), (
            "no mixed old/new adjustment basis may survive the resync"
        )
    assert _meta(path, "PETR4")[:2] == (D1.isoformat(), d3.isoformat())

    sliced = expected[[day.date() >= short_start for day in expected.index]]
    pd.testing.assert_series_equal(result, sliced.rename("Adj Close"))


def test_failed_resync_leaves_previous_rows_and_metadata_intact(
    monkeypatch, tmp_path, wall_clock
):
    path = tmp_path / "cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(path))
    d3 = D2 + datetime.timedelta(days=2)
    close = {"PETR4": _series(D1, D2, 10.0)}
    adj = {"PETR4": _series(D1, D2, 7.0)}
    fake = FakeOHLCV(close, adj)
    l2_cache.get_ohlcv_incremental("PETR4", start_date=D1, end_date=D2, fetcher=fake)

    before_rows = _rows(path, "PETR4")
    before_meta = _meta(path, "PETR4")

    fake.adj["PETR4"] = _series(D1, d3, 70.0)
    fake.events["PETR4"] = [D2 + datetime.timedelta(days=1)]
    wall_clock[0] += 901

    attempts = []

    def flaky(symbols, *, start_date, end_date=None, **kwargs):
        names = [symbols] if isinstance(symbols, str) else list(symbols)
        start = _date(start_date)
        attempts.append((names, start, _date(end_date)))
        if len(attempts) > 1 and start == D1:
            raise RuntimeError("provider down")
        return fake(symbols, start_date=start_date, end_date=end_date, **kwargs)

    result = l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=D1, end_date=d3, fetcher=flaky
    )

    assert len(attempts) == 2
    assert attempts[0][1] == D2 - datetime.timedelta(days=5)
    assert attempts[1][1] == D1, "the promoted resync starts at the retained minimum"
    assert _rows(path, "PETR4") == before_rows, "the delta must never commit before the resync"
    assert _meta(path, "PETR4") == before_meta
    pd.testing.assert_series_equal(result, adj["PETR4"].rename("Adj Close"))


def test_all_null_delta_does_not_erase_bars_or_advance_coverage(
    monkeypatch, tmp_path, wall_clock
):
    path = tmp_path / "cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(path))
    d3 = D2 + datetime.timedelta(days=2)
    adj = {"PETR4": _series(D1, D2, 7.0)}
    fake = FakeOHLCV({"PETR4": _series(D1, D2, 10.0)}, adj)
    first = l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=D1, end_date=D2, fetcher=fake
    )

    before_rows = _rows(path, "PETR4")
    before_meta = _meta(path, "PETR4")

    days = [D1 + datetime.timedelta(days=offset) for offset in range((d3 - D1).days + 1)]
    empty = pd.Series([np.nan] * len(days), index=pd.DatetimeIndex(days), dtype="float64")
    fake.close["PETR4"] = empty
    fake.adj["PETR4"] = empty
    wall_clock[0] += 901

    result = l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=D1, end_date=d3, fetcher=fake
    )

    assert _rows(path, "PETR4") == before_rows
    assert _meta(path, "PETR4") == before_meta
    pd.testing.assert_series_equal(result, first)


def test_partial_batch_failure_keeps_the_failed_symbol_untouched(
    monkeypatch, tmp_path, wall_clock
):
    path = tmp_path / "cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(path))
    d3 = D2 + datetime.timedelta(days=2)
    fake = FakeOHLCV(
        {"PETR4": _series(D1, D2, 10.0), "VALE3": _series(D1, D2, 20.0)}
    )
    l2_cache.get_ohlcv_incremental(
        ["PETR4", "VALE3"], start_date=D1, end_date=D2, fetcher=fake
    )

    vale_rows = _rows(path, "VALE3")
    vale_meta = _meta(path, "VALE3")

    fake.close["PETR4"] = _series(D1, d3, 11.0)
    fake.adj["PETR4"] = _series(D1, d3, 8.0)
    days = [D1 + datetime.timedelta(days=offset) for offset in range((d3 - D1).days + 1)]
    empty = pd.Series([np.nan] * len(days), index=pd.DatetimeIndex(days), dtype="float64")
    fake.close["VALE3"] = empty
    fake.adj["VALE3"] = empty
    wall_clock[0] += 901

    frame = l2_cache.get_ohlcv_incremental(
        ["PETR4", "VALE3"], start_date=D1, end_date=d3, fetcher=fake
    )

    assert _rows(path, "VALE3") == vale_rows
    assert _meta(path, "VALE3") == vale_meta
    assert _meta(path, "PETR4")[1] == d3.isoformat()
    assert frame["PETR4"].dropna().iloc[-1] == pytest.approx(19.0)
    assert frame["VALE3"].dropna().iloc[-1] == pytest.approx(29.0)
def test_disjoint_delta_bars_never_widen_coverage(monkeypatch, tmp_path, wall_clock):
    path = tmp_path / "cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(path))
    fake = FakeOHLCV({"PETR4": _series(D1, D2, 10.0)}, {"PETR4": _series(D1, D2, 7.0)})
    l2_cache.get_ohlcv_incremental("PETR4", start_date=D1, end_date=D2, fetcher=fake)

    before_meta = _meta(path, "PETR4")

    # The provider answers the overlapping delta request with bars that only
    # exist far beyond the retained range, leaving an unfetched gap.
    far_start = D2 + datetime.timedelta(days=30)
    far_end = D2 + datetime.timedelta(days=45)
    fake.close["PETR4"] = _series(far_start, far_end, 10.0)
    fake.adj["PETR4"] = _series(far_start, far_end, 7.0)
    fake.events["PETR4"] = []
    wall_clock[0] += 901

    l2_cache.get_ohlcv_incremental("PETR4", start_date=D1, end_date=far_end, fetcher=fake)

    after = _meta(path, "PETR4")
    assert (after[0], after[1]) == (before_meta[0], before_meta[1]), (
        "coverage must not span the unfetched gap"
    )


def test_earlier_disjoint_request_replaces_coverage_without_a_gap(
    monkeypatch, tmp_path, wall_clock
):
    path = tmp_path / "cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(path))
    fake = FakeOHLCV({"PETR4": _series(D1, D2, 10.0)}, {"PETR4": _series(D1, D2, 7.0)})
    l2_cache.get_ohlcv_incremental("PETR4", start_date=D1, end_date=D2, fetcher=fake)

    early_start = D1 - datetime.timedelta(days=60)
    early_end = D1 - datetime.timedelta(days=30)
    fake.close["PETR4"] = _series(early_start, D2, 10.0)
    fake.adj["PETR4"] = _series(early_start, D2, 7.0)
    wall_clock[0] += 8 * 86400

    l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=early_start, end_date=early_end, fetcher=fake
    )

    assert fake.calls[1] == (["PETR4"], early_start, early_end)
    assert _meta(path, "PETR4")[:2] == (early_start.isoformat(), early_end.isoformat())
    stored = _rows(path, "PETR4")
    assert stored and all(row[1] <= early_end.isoformat() for row in stored), (
        "a clean replacement must not keep rows beyond the replaced window"
    )


def test_cache_db_pointing_at_the_owner_database_is_rejected(
    monkeypatch, tmp_path
):
    owner = tmp_path / "b3_data.db"
    monkeypatch.setattr(db, "_DB", str(owner))
    monkeypatch.setenv("B3LAB_CACHE_DB", str(owner))

    assert l2_cache.database_path() is None

    l2_cache.kv_put("ns", b"key", "value", time.time(), 3600)
    assert l2_cache.kv_get("ns", b"key") is None
    assert not owner.exists(), "the owner database must never be created or opened as L2"

    sibling = tmp_path / "cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(sibling))
    assert l2_cache.database_path() == str(sibling)


def test_clear_include_l2_during_an_in_flight_write_does_not_repopulate(
    monkeypatch, tmp_path
):
    path = tmp_path / "cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(path))
    calls = []
    entered = threading.Event()
    release = threading.Event()
    real_put = l2_cache.kv_put

    def slow_put(namespace, key, value, fetched_at, max_age):
        entered.set()
        release.wait(5)
        real_put(namespace, key, value, fetched_at, max_age)

    monkeypatch.setattr(l2_cache, "kv_put", slow_put)

    @cache.cache_data(ttl=10, persist=True, namespace="clear-race")
    def load():
        calls.append(None)
        return {"calls": len(calls)}

    worker = threading.Thread(target=load)
    worker.start()
    assert entered.wait(5), "the compute must reach its persistent write"

    cleared = threading.Event()

    def clear():
        load.clear(include_l2=True)
        cleared.set()

    clearer = threading.Thread(target=clear)
    clearer.start()
    # In the racy order the clear finishes while the paused write is waiting,
    # then the write inserts behind it. In the guarded order the clear waits.
    cleared.wait(0.2)
    release.set()
    worker.join(5)
    clearer.join(5)

    with sqlite3.connect(path) as conn:
        stored = conn.execute(
            "SELECT COUNT(*) FROM kv_cache WHERE namespace = ?", ("clear-race",)
        ).fetchone()[0]
    assert stored == 0, "an in-flight compute must not repopulate L2 after the clear"

    assert load()["calls"] == 2
    assert len(calls) == 2


def test_l2_hydration_outside_the_serving_window_is_not_a_normal_hit(
    monkeypatch, tmp_path, wall_clock
):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    calls = []

    @cache.cache_data(ttl=10, stale=0, persist=True, namespace="hydration-window")
    def load():
        calls.append(None)
        return len(calls)

    assert load() == 1
    load.clear()  # simulated restart: L1 is gone, the L2 disk entry is not
    wall_clock[0] += 100

    assert load() == 2, "L2 disk retention must not extend the ttl + stale serving window"
    assert len(calls) == 2


def test_l2_hydration_outside_the_serving_window_backs_only_an_error_fallback(
    monkeypatch, tmp_path, wall_clock
):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    attempts = []

    @cache.cache_data(
        ttl=10, stale=0, error_stale=200, persist=True, namespace="hydration-fallback"
    )
    def load():
        attempts.append(None)
        if len(attempts) > 1:
            raise RuntimeError("provider down")
        return "snapshot"

    assert load() == "snapshot"
    load.clear()
    wall_clock[0] += 100  # outside ttl + stale, inside ttl + stale + error_stale

    assert load() == "snapshot"
    assert len(attempts) == 2
    metadata = load.freshness()
    assert metadata["stale"] is True
    assert "provider down" in metadata["error"]

    load.clear()
    wall_clock[0] += 300  # 400s old, now past the fallback ceiling
    with pytest.raises(RuntimeError, match="provider down"):
        load()


def test_invalidate_ohlcv_clears_selected_symbols_or_the_whole_store(
    monkeypatch, tmp_path, wall_clock
):
    path = tmp_path / "cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(path))
    fake = FakeOHLCV(
        {"PETR4": _series(D1, D2, 10.0), "VALE3": _series(D1, D2, 20.0)}
    )
    l2_cache.get_ohlcv_incremental(
        ["PETR4", "VALE3"], start_date=D1, end_date=D2, fetcher=fake
    )

    l2_cache.invalidate_ohlcv(["PETR4"])
    assert _rows(path, "PETR4") == []
    assert _meta(path, "PETR4") is None
    assert _meta(path, "VALE3") is not None

    before = len(fake.calls)
    l2_cache.get_ohlcv_incremental(
        ["PETR4", "VALE3"], start_date=D1, end_date=D2, fetcher=fake
    )
    assert len(fake.calls) == before + 1, "only the invalidated symbol refetches"

    l2_cache.invalidate_ohlcv()
    assert _rows(path) == []
    assert _meta(path, "PETR4") is None and _meta(path, "VALE3") is None


def test_ohlcv_retention_prunes_oldest_symbols_with_their_rows(
    monkeypatch, tmp_path, wall_clock
):
    path = tmp_path / "cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(path))
    monkeypatch.setattr(l2_cache, "MAX_OHLCV_SYMBOLS", 2)
    fake = FakeOHLCV(
        {
            "PETR4": _series(D1, D2, 10.0),
            "VALE3": _series(D1, D2, 20.0),
            "ITUB4": _series(D1, D2, 30.0),
        }
    )

    for symbol in ("PETR4", "VALE3", "ITUB4"):
        wall_clock[0] += 1
        l2_cache.get_ohlcv_incremental(symbol, start_date=D1, end_date=D2, fetcher=fake)

    assert _meta(path, "PETR4") is None
    assert _rows(path, "PETR4") == []
    assert _meta(path, "VALE3") is not None
    assert _meta(path, "ITUB4") is not None


def test_resync_write_failure_rolls_back_rows_and_metadata(
    monkeypatch, tmp_path, wall_clock
):
    path = tmp_path / "cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(path))
    d3 = D2 + datetime.timedelta(days=2)
    fake = FakeOHLCV({"PETR4": _series(D1, D2, 10.0)}, {"PETR4": _series(D1, D2, 7.0)})
    l2_cache.get_ohlcv_incremental("PETR4", start_date=D1, end_date=D2, fetcher=fake)

    before_rows = _rows(path, "PETR4")
    before_meta = _meta(path, "PETR4")

    fake.adj["PETR4"] = _series(D1, d3, 70.0)
    fake.events["PETR4"] = [D2 + datetime.timedelta(days=1)]
    wall_clock[0] += 901

    def broken_meta(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(l2_cache, "_upsert_meta", broken_meta)

    result = l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=D1, end_date=d3, fetcher=fake
    )

    assert _rows(path, "PETR4") == before_rows, "the delete + insert must roll back together"
    assert _meta(path, "PETR4") == before_meta
    pd.testing.assert_series_equal(
        result, fake.adj["PETR4"].rename("Adj Close"), check_freq=False
    )


def test_ohlcv_write_failure_returns_fresh_rows_instead_of_stale_disk_rows(
    monkeypatch, tmp_path, wall_clock
):
    path = tmp_path / "cache.db"
    monkeypatch.setenv("B3LAB_CACHE_DB", str(path))
    d3 = D2 + datetime.timedelta(days=2)
    cold_adj = _series(D1, D2, 7.0)
    fake = FakeOHLCV({"PETR4": _series(D1, D2, 10.0)}, {"PETR4": cold_adj})
    l2_cache.get_ohlcv_incremental("PETR4", start_date=D1, end_date=D2, fetcher=fake)

    fake.close["PETR4"] = _series(D1, d3, 11.0)
    fake.adj["PETR4"] = _series(D1, d3, 8.0)
    wall_clock[0] += 901

    def broken(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(l2_cache, "_store_delta", broken)

    result = l2_cache.get_ohlcv_incremental(
        "PETR4", start_date=D1, end_date=d3, fetcher=fake
    )

    assert _rows(path, "PETR4")[-1][1] == D2.isoformat(), "the write was rejected"
    # The fresh delta window is served from the in-memory copy; the untouched
    # history before it still comes from disk.
    delta_start = D2 - datetime.timedelta(days=5)
    in_window = result.index >= pd.Timestamp(delta_start)
    pd.testing.assert_series_equal(
        result[in_window],
        fake.adj["PETR4"][fake.adj["PETR4"].index >= pd.Timestamp(delta_start)].rename("Adj Close"),
        check_freq=False,
    )
    pd.testing.assert_series_equal(
        result[~in_window],
        cold_adj[cold_adj.index < pd.Timestamp(delta_start)].rename("Adj Close"),
        check_freq=False,
    )


def test_l2_truncated_resync_does_not_wipe_earlier_history(tmp_path, monkeypatch):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    start = datetime.date(2025, 1, 2)
    end = datetime.date(2025, 1, 31)
    days = pd.date_range(start, end, freq="B")
    initial = pd.DataFrame({"PETR4.SA": [100.0] * len(days)}, index=days)

    calls = []

    def fetcher(symbols, *, start_date, end_date):
        calls.append((tuple(symbols), start_date, end_date))
        if len(calls) == 1:
            return initial, initial, {}
        if len(calls) == 2:
            # Delta reports a split event on/after last_full_sync_at, promoting to full resync
            tail = days[-3:]
            df = pd.DataFrame({"PETR4.SA": [50.0] * len(tail)}, index=tail)
            return df, df, {"PETR4.SA": [datetime.date.today()]}
        # Truncated resync returns only the last 2 bars instead of the full retained range
        trunc = days[-2:]
        df = pd.DataFrame({"PETR4.SA": [50.0, 50.0]}, index=trunc)
        return df, df, {}

    first = l2_cache.get_ohlcv_incremental(
        ["PETR4.SA"], start_date=start, end_date=end, fresh_ttl=0, fetcher=fetcher
    )
    assert len(first) == len(days)

    # Trigger delta -> promoted full resync (truncated) -> earlier bars must NOT be deleted
    second = l2_cache.get_ohlcv_incremental(
        ["PETR4.SA"], start_date=start, end_date=end + datetime.timedelta(days=3), fresh_ttl=0, fetcher=fetcher
    )
    assert len(calls) == 3
    assert len(second) == len(days)
    assert float(second.iloc[0, 0]) == 100.0


def test_l2_missing_adj_close_does_not_overwrite_stored_adj_close_with_raw(tmp_path, monkeypatch):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    day = pd.Timestamp("2025-02-03")
    raw_initial = pd.DataFrame({"PETR4.SA": [101.0]}, index=[day])
    adj_initial = pd.DataFrame({"PETR4.SA": [51.0]}, index=[day])
    adj_missing = pd.DataFrame({"PETR4.SA": [float("nan")]}, index=[day])

    step = {"n": 0}

    def fetcher(symbols, *, start_date, end_date):
        step["n"] += 1
        if step["n"] == 1:
            return raw_initial, adj_initial, {}
        return raw_initial, adj_missing, {}

    r1 = l2_cache.get_ohlcv_incremental(
        ["PETR4.SA"], start_date=day.date(), end_date=day.date(), fresh_ttl=0, auto_adjust=True, fetcher=fetcher
    )
    assert float(r1.iloc[0, 0]) == 51.0

    r2 = l2_cache.get_ohlcv_incremental(
        ["PETR4.SA"], start_date=day.date(), end_date=day.date() + datetime.timedelta(days=1),
        fresh_ttl=0, auto_adjust=True, fetcher=fetcher,
    )
    assert float(r2.loc[day, "PETR4.SA"]) == 51.0


def test_l2_hard_link_to_owner_db_is_rejected(tmp_path, monkeypatch):
    import os
    from utils import db as app_db

    owner = tmp_path / "b3_data.db"
    owner.write_text("", encoding="utf-8")
    link = tmp_path / "alias_cache.db"
    os.link(owner, link)
    monkeypatch.setattr(app_db, "_DB", str(owner))
    monkeypatch.setenv("B3LAB_CACHE_DB", str(link))
    assert l2_cache.database_path() is None


def test_l2_retention_pruning_does_not_evict_active_batch_symbol(tmp_path, monkeypatch):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    monkeypatch.setattr(l2_cache, "MAX_OHLCV_SYMBOLS", 1)
    day = pd.Timestamp("2025-02-03")

    def fetcher(symbols, *, start_date, end_date):
        data = {s: [10.0] for s in symbols}
        df = pd.DataFrame(data, index=[day])
        return df, df, {}

    # Seed SYM1
    l2_cache.get_ohlcv_incremental(["SYM1"], start_date=day.date(), end_date=day.date(), fetcher=fetcher)
    # Request SYM1 (hit) + SYM2 (miss) together: pruning must not evict SYM1 before loading
    combined = l2_cache.get_ohlcv_incremental(
        ["SYM1", "SYM2"], start_date=day.date(), end_date=day.date(), fetcher=fetcher
    )
    assert float(combined.loc[day, "SYM1"]) == 10.0
    assert float(combined.loc[day, "SYM2"]) == 10.0
