"""Deterministic, offline tests for the typed market-cache snapshot codec."""

import datetime
import gzip
import json
import math
import time
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend import snapshot
from backend.news import _market_headlines
from utils import cache
from utils import market_strip as strip
from utils.home_data import get_sector_peers
from utils.market_data import (
    get_fii_market_data,
    get_full_market_data,
    get_listed_stocks,
    get_universe_changes,
    get_us_market_data,
)
from utils.portfolio_data import get_benchmark_prices, get_selic_rate
from utils.treasury_data import get_treasury_history

TODAY = datetime.date(2026, 12, 4)
MONDAY = datetime.date(2026, 12, 7)
DATASET_KEYS = [
    "market_strip.quotes",
    "market_strip.macro_selic",
    "market_strip.macro_ipca",
    "market_strip.focus_ipca",
    "market_strip.focus_selic",
    "market_strip.focus_inflation_12m",
    "market_strip.tesouro_rates",
    "universe_changes",
    "us_equities",
    "liquidity",
    "fiis",
    "headlines",
    "treasury",
    "selic",
    "benchmark",
    "sector_peers",
]


@pytest.fixture(autouse=True)
def isolated_caches(monkeypatch):
    for name in ("B3LAB_SNAPSHOT_PATH", "B3LAB_SNAPSHOT_URL", "B3LAB_SNAPSHOT_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    cache.clear_all()
    yield
    cache.clear_all()


def timestamp():
    return time.time() - 120


def dataset_for(key):
    return next(dataset for dataset in snapshot.DATASETS if dataset.key == key)


def cache_args(dataset, day, value=None):
    if dataset.key == "universe_changes":
        changes = (value or sample_values()["universe_changes"])["changes"]
        return (tuple(changes),)
    return dataset.args(day)


def sample_values():
    benchmark_index = pd.DatetimeIndex(
        list(pd.bdate_range("2023-01-02", periods=1000)), name="Date"
    )
    benchmark = pd.Series(np.linspace(100_000.0, 180_000.0, len(benchmark_index)),
                          index=benchmark_index, name="^BVSP")
    benchmark.attrs["source"] = "Yahoo Finance"

    liquidity = pd.DataFrame(
        {
            "Liq.2meses": [1_500_000.0, np.nan],
            "Papel": ["PETR4", "VALE3"],
            "Atualizado": pd.to_datetime(["2026-12-03", "2026-12-04"]),
            "Ativo": [True, False],
            "Nome": ["Petrobras", None],
            "Nota": ["alta", None],
            "Fechamento": pd.to_datetime(["2026-12-03", None]),
        },
        index=pd.DatetimeIndex(["2026-12-03", "2026-12-04"], name="data"),
    )
    liquidity["Ativo"] = liquidity["Ativo"].astype("bool")
    liquidity["Nome"] = liquidity["Nome"].astype("string")
    liquidity.attrs["fetched_at"] = "2026-12-04T18:00:00+00:00"

    fiis = pd.DataFrame(
        {"price": [100.0, 95.5], "pvp": [0.9, np.nan], "dy": [0.08, 0.07],
         "liq2m": [500_000.0, 250_000.0]},
        index=pd.Index(["HGLG11", "KNRI11"], name="ticker"),
    )
    fiis.attrs["fetched_at"] = "2026-12-04T18:00:00+00:00"

    treasury = pd.DataFrame(
        {
            "Tipo Titulo": ["Tesouro IPCA+", "Tesouro IPCA+"],
            "Data Vencimento": ["15/05/2035", "15/05/2045"],
            "Data Base": pd.to_datetime(["2026-12-04", "2026-12-04"]),
            "Taxa Compra Manha": [7.1, 7.2],
            "Taxa Venda Manha": [7.15, 7.25],
            "PU Base Manha": [1_005.0, 995.0],
            "PU Compra Manha": [1_000.0, np.nan],
            "ticker": ["NTNB2035", "NTNB2045"],
        }
    )

    sector_peers = pd.DataFrame(
        {"setor": ["Petróleo", "Mineração"], "pl": [4.5, 6.1], "roe": [0.30, 0.25]},
        index=pd.Index(["PETR4", "VALE3"], name="ticker"),
    )

    us_equities = pd.DataFrame(
        {"pl": [10.5, np.nan], "roe": [0.22, 0.18], "dy": [0.05, np.nan]},
        index=pd.Index(["AAPL", "MSFT"], name="ticker"),
    )

    return {
        "market_strip.quotes": (
            [{"key": "ibov", "label": "Ibovespa", "value": 123_456.0,
              "change": 0.0123, "change_note": "dia", "note": None}],
            ["Small Cap", "IFIX"],
        ),
        "market_strip.macro_selic": [
            {"data": "01/12/2026", "valor": "15.00"},
            {"data": "02/12/2026", "valor": "15.00"},
        ],
        "market_strip.macro_ipca": [{"data": "01/12/2026", "valor": "4.50"}],
        "market_strip.focus_ipca": [
            {"Data": "2026-12-01", "Mediana": "4.50", "Indicador": "IPCA"},
        ],
        "market_strip.focus_selic": [
            {"Data": "2026-12-01", "Mediana": "14.75", "Indicador": "Selic"},
        ],
        "market_strip.focus_inflation_12m": [
            {"Data": "2026-12-01", "Mediana": "4.20", "Indicador": "IPCA"},
        ],
        "market_strip.tesouro_rates": [
            "Tipo Titulo;Data Vencimento;Data Base;Taxa Compra Manha",
            "Tesouro IPCA+;15/05/2035;01/12/2026;7,10",
        ],
        "universe_changes": {
            "session": "2026-12-04",
            "changes": {"PETR4": {"day": 0.01, "week": -0.02},
                        "VALE3": {"day": None, "week": 0.03}},
            "fetched_at": "2026-12-04T18:00:00+00:00",
        },
        "us_equities": us_equities,
        "liquidity": liquidity,
        "fiis": fiis,
        "headlines": {
            "ok": True,
            "as_of": "2026-12-04T18:00:00+00:00",
            "window_hours": 48,
            "articles": [
                {"id": "abc", "title": "Ibovespa sobe", "link": "https://example.com",
                 "provider": "Fonte", "published": "2026-12-04T17:00:00+00:00",
                 "importance_rank": 2, "importance_label": "Alta"},
            ],
        },
        "treasury": treasury,
        "selic": 0.000_554,
        "benchmark": benchmark,
        "sector_peers": sector_peers,
    }


def seed_all(day):
    values = sample_values()
    tickers = tuple(values["universe_changes"]["changes"])
    fetched = timestamp()
    assert get_listed_stocks.seed(pd.DataFrame({"Ticker": list(tickers)}), fetched_at=fetched)
    for dataset in snapshot.DATASETS:
        args = cache_args(dataset, day, values[dataset.key])
        assert dataset.cache.seed(values[dataset.key], fetched_at=fetched, args=args)
    return values, fetched


def single_entry_snapshot(key, value, *, fetched=None):
    return snapshot.dumps_snapshot({
        "schema_version": snapshot.SCHEMA_VERSION,
        "generated_at": time.time(),
        "entries": {
            key: {"fetched_at": timestamp() if fetched is None else fetched,
                  "data": snapshot.encode_value(value)},
        },
    })


def wait_for_no_refresh_threads():
    import threading
    for thread in threading.enumerate():
        if thread.name.startswith("refresh-"):
            thread.join(5)


# --- Codec -----------------------------------------------------------------

def test_module_constants_match_the_plan():
    assert snapshot.SCHEMA_VERSION == 1
    assert snapshot.MAX_SNAPSHOT_AGE_SECONDS == 259200
    assert snapshot.DEFAULT_SNAPSHOT_URL == (
        "https://github.com/rafaelt0/App/releases/download/cache-snapshot/market-cache.json.gz"
    )
    assert snapshot.DEFAULT_SNAPSHOT_TIMEOUT == 5.0
    assert snapshot.BENCHMARK_LOOKBACK_DAYS == 730


def test_primitives_and_non_finite_floats_round_trip_as_strict_json():
    values = [None, True, False, 0, -12, 3.5, math.nan, math.inf, -math.inf, "texto", "ação"]
    encoded = snapshot.encode_value(values)
    text = json.dumps(encoded, allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text

    decoded = snapshot.decode_value(json.loads(text))
    assert decoded[:6] == values[:6]
    assert type(decoded[3]) is int and type(decoded[4]) is int
    assert type(decoded[5]) is float
    assert math.isnan(decoded[6])
    assert decoded[7] == math.inf
    assert decoded[8] == -math.inf
    assert decoded[9:] == values[9:]


def test_dates_datetimes_and_timestamps_round_trip():
    aware = datetime.datetime(2026, 12, 4, 18, 30, tzinfo=datetime.timezone(datetime.timedelta(hours=-3)))
    stamp = pd.Timestamp("2026-12-04 18:30:00.123456789", tz="America/Sao_Paulo")
    utc = pd.Timestamp("2026-12-04 21:30:00", tz="UTC")
    values = [datetime.date(2026, 12, 4), datetime.datetime(2026, 12, 4, 18, 30), aware, stamp, utc]

    decoded = snapshot.decode_value(snapshot.encode_value(values))

    assert decoded[0] == values[0] and type(decoded[0]) is datetime.date
    assert decoded[1] == values[1] and type(decoded[1]) is datetime.datetime
    assert decoded[2] == aware and decoded[2].utcoffset() == aware.utcoffset()
    assert decoded[3] == stamp
    assert decoded[3].tz == stamp.tz
    assert decoded[4] == utc and decoded[4].tz == utc.tz


def test_numpy_scalars_become_python_values():
    decoded = snapshot.decode_value(
        snapshot.encode_value([np.float32(1.5), np.float64(math.nan), np.int64(7), np.bool_(True)])
    )
    assert type(decoded[0]) is float and decoded[0] == 1.5
    assert type(decoded[1]) is float and math.isnan(decoded[1])
    assert type(decoded[2]) is int and decoded[2] == 7
    assert decoded[3] is True


def test_tuple_and_type_tag_dict_round_trip():
    value = (
        ["PETR4", 1, None],
        ["Small Cap"],
        {"__type__": "user data", "nested": {"__type__": "date"}},
    )
    restored = snapshot.decode_value(snapshot.encode_value(value))

    assert isinstance(restored, tuple)
    assert restored == value
    assert isinstance(restored[0], list)


def test_plain_dicts_stay_plain_json_objects_and_tag_collisions_are_escaped():
    assert snapshot.encode_value({"a": 1, "b": [None]}) == {"a": 1, "b": [None]}
    escaped = snapshot.encode_value({"__type__": "user"})
    assert escaped["__type__"] == "dict"
    assert snapshot.decode_value(escaped) == {"__type__": "user"}


def test_dataframe_round_trip_preserves_datetime_index_dtypes_nan_and_attrs():
    frame = sample_values()["liquidity"]
    restored = snapshot.decode_value(snapshot.encode_value(frame))

    pd.testing.assert_frame_equal(restored, frame)
    assert restored.attrs == frame.attrs
    assert restored.columns.name == frame.columns.name
    assert str(restored["Fechamento"].dtype) == "datetime64[ns]"
    assert str(restored["Ativo"].dtype) == "bool"
    assert str(restored["Nome"].dtype) == "string"
    assert str(restored["Nota"].dtype) == "object"
    assert restored["Nome"].isna().sum() == 1
    assert restored["Nota"].iloc[1] is None


def test_dataframe_round_trip_preserves_string_index_and_columns_name():
    frame = pd.DataFrame(
        {"price": [100.0, np.nan], "ticker": ["HGLG11", "KNRI11"]},
        index=pd.Index(["HGLG11", "KNRI11"], name="ticker"),
    )
    frame.columns.name = "fields"
    frame.attrs["fetched_at"] = "2026-12-04T18:00:00+00:00"

    restored = snapshot.decode_value(snapshot.encode_value(frame))

    pd.testing.assert_frame_equal(restored, frame)
    assert restored.index.name == "ticker"
    assert restored.columns.name == "fields"
    assert restored.attrs == frame.attrs


def test_dataframe_round_trip_preserves_range_index_and_empty_frames():
    frame = pd.DataFrame({"value": pd.Series([1, 2], dtype="int64")})
    restored = snapshot.decode_value(snapshot.encode_value(frame))
    pd.testing.assert_frame_equal(restored, frame)
    assert isinstance(restored.index, pd.RangeIndex)

    empty = pd.DataFrame({"value": pd.Series([], dtype="float64")})
    restored_empty = snapshot.decode_value(snapshot.encode_value(empty))
    pd.testing.assert_frame_equal(restored_empty, empty)


def test_dataframe_with_date_object_index_round_trips():
    frame = pd.DataFrame(
        {"value": [1.0, np.nan]},
        index=pd.Index([datetime.date(2026, 12, 1), datetime.date(2026, 12, 2)], name="day"),
    )
    restored = snapshot.decode_value(snapshot.encode_value(frame))

    pd.testing.assert_frame_equal(restored, frame)
    assert restored.index[0] == datetime.date(2026, 12, 1)


def test_series_round_trip_preserves_index_name_dtype_nan_and_attrs():
    index = pd.DatetimeIndex([pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")], name="date")
    series = pd.Series([100.0, np.nan], index=index, name="close")
    series.attrs["fetched_at"] = "2026-12-04T18:00:00+00:00"

    restored = snapshot.decode_value(snapshot.encode_value(series))

    pd.testing.assert_series_equal(restored, series)
    assert restored.name == "close"
    assert restored.index.name == "date"
    assert restored.attrs == series.attrs


def test_series_round_trip_preserves_nat_and_none_values():
    dated = pd.Series([pd.Timestamp("2026-12-01"), pd.NaT], name="when")
    sparse = pd.Series(["ok", None], dtype=object, name="note")

    for series in (dated, sparse):
        restored = snapshot.decode_value(snapshot.encode_value(series))
        pd.testing.assert_series_equal(restored, series)


def test_dumps_and_loads_snapshot_round_trip():
    payload = {
        "schema_version": snapshot.SCHEMA_VERSION,
        "generated_at": 1_700_000_000.5,
        "entries": {"selic": {"fetched_at": 1_700_000_000.0, "data": snapshot.encode_value(0.1)}},
    }
    raw = snapshot.dumps_snapshot(payload)

    assert isinstance(raw, bytes)
    assert gzip.decompress(raw).startswith(b"{")
    assert snapshot.loads_snapshot(raw) == payload


@pytest.mark.parametrize("raw", [
    b"not gzip at all",
    gzip.compress(b"{not json"),
    gzip.compress(json.dumps({"schema_version": 99, "entries": {}}).encode()),
    gzip.compress(b"[]"),
    gzip.compress(b'{"schema_version":1}'),
])
def test_loads_snapshot_rejects_invalid_payloads(raw):
    assert snapshot.loads_snapshot(raw) is None


# --- Registry --------------------------------------------------------------

def test_registry_covers_every_warmup_dataset():
    assert [dataset.key for dataset in snapshot.DATASETS] == DATASET_KEYS
    assert len(snapshot.DATASETS) == len(set(DATASET_KEYS))


def test_registry_maps_each_key_to_its_real_cache_function():
    assert dataset_for("market_strip.quotes").cache is strip.get_market_quotes
    assert dataset_for("market_strip.macro_selic").cache is strip.get_macro_series
    assert dataset_for("market_strip.macro_ipca").cache is strip.get_macro_series
    assert dataset_for("market_strip.focus_ipca").cache is strip.get_focus_annual
    assert dataset_for("market_strip.focus_selic").cache is strip.get_focus_annual
    assert dataset_for("market_strip.focus_inflation_12m").cache is strip.get_focus_inflation_12m
    assert dataset_for("market_strip.tesouro_rates").cache is strip.get_tesouro_rates
    assert dataset_for("universe_changes").cache is get_universe_changes
    assert dataset_for("us_equities").cache is get_us_market_data
    assert dataset_for("liquidity").cache is get_full_market_data
    assert dataset_for("fiis").cache is get_fii_market_data
    assert dataset_for("headlines").cache is _market_headlines
    assert dataset_for("treasury").cache is get_treasury_history
    assert dataset_for("selic").cache is get_selic_rate
    assert dataset_for("benchmark").cache is get_benchmark_prices
    assert dataset_for("sector_peers").cache is get_sector_peers


def test_macro_registry_reuses_the_exact_strip_cache_keys():
    registered = {
        (dataset.cache, dataset.args(TODAY))
        for dataset in snapshot.DATASETS
        if dataset.key.startswith("market_strip.")
    }
    expected = set(strip._macro_snapshots(TODAY)) | {(strip.get_market_quotes, ())}
    assert expected <= registered
    assert len(registered) == 7


def test_benchmark_args_use_the_default_lookback():
    dataset = dataset_for("benchmark")
    assert dataset.args(TODAY) == (TODAY - datetime.timedelta(days=730),)


def test_universe_args_follow_the_listed_tickers():
    assert get_listed_stocks.seed(pd.DataFrame({"Ticker": ["PETR4", "VALE3"]}),
                                  fetched_at=timestamp())
    dataset = dataset_for("universe_changes")
    assert dataset.args(TODAY) == (("PETR4", "VALE3"),)


# --- Export & hydrate ------------------------------------------------------

def test_full_export_and_hydrate_round_trip_preserves_every_dataset(monkeypatch):
    values, fetched = seed_all(TODAY)
    tickers = tuple(values["universe_changes"]["changes"])
    raw, summary = snapshot.export_snapshot_bytes(today=TODAY)

    assert summary["missing"] == []
    assert summary["exported"] == DATASET_KEYS
    assert summary["size_bytes"] == len(raw)

    cache.clear_all()
    monkeypatch.setattr(snapshot, "get_listed_stocks", lambda: pd.DataFrame({"Ticker": list(tickers)}))
    result = snapshot.hydrate_snapshot_bytes(raw, today=TODAY)

    assert result == {"hydrated": len(DATASET_KEYS), "skipped": 0,
                      "keys": DATASET_KEYS, "error": None}
    for dataset in snapshot.DATASETS:
        args = cache_args(dataset, TODAY, values[dataset.key])
        found = dataset.cache.peek(*args)
        assert found is not None, dataset.key
        value, stamp = found
        assert stamp == fetched, dataset.key

        expected = values[dataset.key]
        if dataset.key == "benchmark":
            start = TODAY - datetime.timedelta(days=snapshot.BENCHMARK_LOOKBACK_DAYS)
            expected = expected.loc[expected.index >= pd.Timestamp(start)]
        if isinstance(expected, pd.DataFrame):
            pd.testing.assert_frame_equal(value, expected)
            assert value.attrs == expected.attrs
        elif isinstance(expected, pd.Series):
            pd.testing.assert_series_equal(value, expected)
            assert value.attrs == expected.attrs
        elif isinstance(expected, tuple):
            assert isinstance(value, tuple)
            assert value == expected
        else:
            assert value == expected
    wait_for_no_refresh_threads()


def test_export_envelope_is_versioned_and_records_entry_metadata():
    get_selic_rate.seed(0.000_554, fetched_at=timestamp())
    dataset = dataset_for("benchmark")
    fetched = timestamp()
    series = sample_values()["benchmark"]
    assert get_benchmark_prices.seed(series, fetched_at=fetched, args=dataset.args(TODAY))

    raw, _ = snapshot.export_snapshot_bytes(today=TODAY)
    payload = snapshot.loads_snapshot(raw)

    assert payload["schema_version"] == snapshot.SCHEMA_VERSION
    assert payload["generated_at"] > 0
    entry = payload["entries"]["benchmark"]
    assert entry["fetched_at"] == fetched
    assert snapshot.decode_value(entry["args"]) == [TODAY - datetime.timedelta(days=730)]
    assert "selic" in payload["entries"]


def test_partial_export_only_includes_populated_datasets():
    assert get_selic_rate.seed(0.000_554, fetched_at=timestamp())
    assert _market_headlines.seed(sample_values()["headlines"], fetched_at=timestamp())

    raw, summary = snapshot.export_snapshot_bytes(today=TODAY)

    assert summary["exported"] == ["headlines", "selic"]
    assert set(summary["missing"]) == set(DATASET_KEYS) - {"headlines", "selic"}

    cache.clear_all()
    result = snapshot.hydrate_snapshot_bytes(raw, today=TODAY)

    assert result == {"hydrated": 2, "skipped": 0, "keys": ["headlines", "selic"], "error": None}
    assert get_selic_rate.peek()[0] == 0.000_554
    assert _market_headlines.peek()[0] == sample_values()["headlines"]


def test_export_with_empty_caches_returns_a_valid_empty_snapshot():
    raw, summary = snapshot.export_snapshot_bytes(today=TODAY)

    assert summary["exported"] == []
    assert summary["missing"] == DATASET_KEYS
    assert snapshot.loads_snapshot(raw)["entries"] == {}


def test_macro_and_focus_rekey_to_the_hydration_day():
    export_day = datetime.date(2026, 12, 4)
    hydrate_day = datetime.date(2026, 12, 7)
    values = sample_values()
    keys = ["market_strip.macro_selic", "market_strip.macro_ipca",
            "market_strip.focus_ipca", "market_strip.focus_selic",
            "market_strip.focus_inflation_12m", "market_strip.tesouro_rates"]
    fetched = timestamp()
    for key in keys:
        dataset = dataset_for(key)
        assert dataset.cache.seed(values[key], fetched_at=fetched, args=dataset.args(export_day))

    raw, summary = snapshot.export_snapshot_bytes(today=export_day)
    assert summary["exported"] == keys

    cache.clear_all()
    result = snapshot.hydrate_snapshot_bytes(raw, today=hydrate_day)

    assert result["hydrated"] == len(keys) and result["skipped"] == 0
    for key in keys:
        dataset = dataset_for(key)
        found = dataset.cache.peek(*dataset.args(hydrate_day))
        assert found is not None, key
        assert found[0] == values[key]
        assert found[1] == fetched


def test_focus_skips_when_reference_year_changes():
    export_day = datetime.date(2026, 12, 31)
    hydrate_day = datetime.date(2027, 1, 1)
    value = sample_values()["market_strip.focus_ipca"]
    dataset = dataset_for("market_strip.focus_ipca")
    fetched = timestamp()
    assert dataset.cache.seed(value, fetched_at=fetched, args=dataset.args(export_day))

    raw, _ = snapshot.export_snapshot_bytes(today=export_day)
    cache.clear_all()
    result = snapshot.hydrate_snapshot_bytes(raw, today=hydrate_day)

    assert result["hydrated"] == 0
    assert result["skipped"] == 1
    assert dataset.cache.peek("IPCA", 2027) is None
    assert dataset.cache.peek("IPCA", 2026) is None


def test_benchmark_rekeys_and_slices_to_the_current_lookback():
    export_day = datetime.date(2026, 12, 4)
    hydrate_day = datetime.date(2026, 12, 7)
    series = sample_values()["benchmark"]
    fetched = timestamp()
    assert get_benchmark_prices.seed(series, fetched_at=fetched,
                                     args=(export_day - datetime.timedelta(days=730),))

    raw, summary = snapshot.export_snapshot_bytes(today=export_day)
    assert "benchmark" in summary["exported"]

    cache.clear_all()
    result = snapshot.hydrate_snapshot_bytes(raw, today=hydrate_day)

    assert result["hydrated"] == 1
    start = hydrate_day - datetime.timedelta(days=730)
    found = get_benchmark_prices.peek(start)
    assert found is not None
    value, stamp = found
    assert stamp == fetched
    expected = series.loc[series.index >= pd.Timestamp(start)]
    pd.testing.assert_series_equal(value, expected)
    assert value.attrs == series.attrs
    assert value.index[0] >= pd.Timestamp(start)


def test_universe_hydration_skips_when_the_listing_changed():
    value = sample_values()["universe_changes"]
    assert get_listed_stocks.seed(pd.DataFrame({"Ticker": ["PETR4", "VALE3"]}),
                                  fetched_at=timestamp())
    assert get_universe_changes.seed(value, fetched_at=timestamp(),
                                     args=(("PETR4", "VALE3"),))
    raw, _ = snapshot.export_snapshot_bytes(today=TODAY)

    cache.clear_all()
    assert get_listed_stocks.seed(pd.DataFrame({"Ticker": ["PETR4", "VALE3", "ITUB4"]}),
                                  fetched_at=timestamp())
    result = snapshot.hydrate_snapshot_bytes(raw, today=TODAY)

    assert result["hydrated"] == 0
    assert result["skipped"] == 1
    assert get_universe_changes.peek(("PETR4", "VALE3")) is None


def test_hydration_skips_unknown_and_malformed_entries():
    entry = {"fetched_at": timestamp(), "data": snapshot.encode_value(0.000_554)}
    raw = snapshot.dumps_snapshot({
        "schema_version": snapshot.SCHEMA_VERSION,
        "generated_at": time.time(),
        "entries": {
            "selic": entry,
            "unknown.dataset": entry,
            "headlines": {"fetched_at": "soon", "data": snapshot.encode_value({})},
            "treasury": {"fetched_at": timestamp()},
            "fiis": "not-an-object",
            "benchmark": {"fetched_at": timestamp(), "data": {"__type__": "bogus"}},
        },
    })

    result = snapshot.hydrate_snapshot_bytes(raw, today=TODAY)

    assert result["hydrated"] == 1
    assert result["skipped"] == 5
    assert result["keys"] == ["selic"]
    assert result["error"] is None
    assert get_selic_rate.peek()[0] == 0.000_554


def test_hydration_rejects_entries_older_than_the_max_age():
    raw = single_entry_snapshot("selic", 0.1, fetched=time.time() - 73 * 3600)

    result = snapshot.hydrate_snapshot_bytes(raw, today=TODAY)

    assert result == {"hydrated": 0, "skipped": 1, "keys": [], "error": None}
    assert get_selic_rate.peek() is None


def test_hydration_respects_a_custom_max_age():
    raw = single_entry_snapshot("selic", 0.1, fetched=time.time() - 120)

    assert snapshot.hydrate_snapshot_bytes(raw, max_age=60, today=TODAY)["skipped"] == 1
    assert get_selic_rate.peek() is None
    assert snapshot.hydrate_snapshot_bytes(raw, max_age=600, today=TODAY)["hydrated"] == 1


@pytest.mark.parametrize("raw", [
    b"corrupt",
    gzip.compress(b"{invalid"),
    gzip.compress(json.dumps({"schema_version": 2, "entries": {}}).encode()),
    gzip.compress(b"{}"),
])
def test_hydration_returns_an_error_without_raising_on_invalid_bytes(raw):
    result = snapshot.hydrate_snapshot_bytes(raw, today=TODAY)

    assert result["hydrated"] == 0
    assert result["skipped"] == 0
    assert result["error"]


# --- Files -----------------------------------------------------------------

def test_save_snapshot_file_is_atomic_and_reloads(tmp_path):
    assert get_selic_rate.seed(0.000_554, fetched_at=timestamp())
    path = tmp_path / "nested" / "market-cache.json.gz"

    summary = snapshot.save_snapshot_file(path, today=TODAY)

    assert path.is_file()
    assert summary["exported"] == ["selic"]
    assert [child.name for child in path.parent.iterdir()] == [path.name]

    cache.clear_all()
    result = snapshot.hydrate_from_file(path)

    assert result["hydrated"] == 1
    assert get_selic_rate.peek()[0] == 0.000_554


def test_hydrate_from_missing_file_returns_none(tmp_path):
    assert snapshot.hydrate_from_file(tmp_path / "absent" / "market-cache.json.gz") is None


# --- HTTP ------------------------------------------------------------------

class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def read(self, size=-1):
        return self.body if size is None or size < 0 else self.body[:size]


def install_urlopen(monkeypatch, body):
    calls = []

    def opener(request, timeout):
        calls.append({"request": request, "timeout": timeout})
        return FakeResponse(body)

    monkeypatch.setattr(snapshot.urllib.request, "urlopen", opener)
    return calls


def test_hydrate_from_url_downloads_with_timeout_and_user_agent(monkeypatch):
    raw = single_entry_snapshot("selic", 0.000_554)
    calls = install_urlopen(monkeypatch, raw)

    result = snapshot.hydrate_from_url("https://example.com/market-cache.json.gz", timeout=1.5)

    assert result["hydrated"] == 1
    assert get_selic_rate.peek()[0] == 0.000_554
    assert calls[0]["timeout"] == 1.5
    assert any("B3Lab" in value for value in calls[0]["request"].headers.values())


@pytest.mark.parametrize("error", [
    urllib.error.HTTPError("https://example.com", 404, "Not Found", {}, None),
    urllib.error.HTTPError("https://example.com", 500, "Server Error", {}, None),
    TimeoutError("timed out"),
    OSError("connection reset"),
])
def test_hydrate_from_url_never_raises_on_network_errors(monkeypatch, error):
    def failing(request, timeout):
        raise error

    monkeypatch.setattr(snapshot.urllib.request, "urlopen", failing)

    assert snapshot.hydrate_from_url("https://example.com/market-cache.json.gz") is None


def test_hydrate_from_url_rejects_oversized_bodies(monkeypatch):
    monkeypatch.setattr(snapshot, "_MAX_SNAPSHOT_BYTES", 16)
    install_urlopen(monkeypatch, b"x" * 17)

    assert snapshot.hydrate_from_url("https://example.com/market-cache.json.gz") is None


# --- Configured hydration --------------------------------------------------

def test_hydrate_configured_prefers_an_existing_local_file(monkeypatch, tmp_path):
    assert get_selic_rate.seed(0.000_554, fetched_at=timestamp())
    path = tmp_path / "market-cache.json.gz"
    snapshot.save_snapshot_file(path)
    cache.clear_all()

    calls = install_urlopen(monkeypatch, b"unused")
    monkeypatch.setenv("B3LAB_SNAPSHOT_PATH", str(path))
    monkeypatch.setenv("B3LAB_SNAPSHOT_URL", "https://example.com/market-cache.json.gz")

    result = snapshot.hydrate_configured()

    assert result["hydrated"] == 1
    assert calls == []
    assert get_selic_rate.peek()[0] == 0.000_554


def test_hydrate_configured_falls_back_to_the_url_when_the_file_is_missing(monkeypatch, tmp_path):
    calls = install_urlopen(monkeypatch, single_entry_snapshot("selic", 0.000_554))
    monkeypatch.setenv("B3LAB_SNAPSHOT_PATH", str(tmp_path / "absent.json.gz"))
    monkeypatch.setenv("B3LAB_SNAPSHOT_URL", "https://example.com/market-cache.json.gz")
    monkeypatch.setenv("B3LAB_SNAPSHOT_TIMEOUT", "1.25")

    result = snapshot.hydrate_configured()

    assert result["hydrated"] == 1
    assert calls[0]["timeout"] == 1.25


def test_hydrate_configured_falls_back_to_the_url_when_the_file_is_corrupt(monkeypatch, tmp_path):
    path = tmp_path / "market-cache.json.gz"
    path.write_bytes(b"corrupt")
    calls = install_urlopen(monkeypatch, single_entry_snapshot("selic", 0.000_554))
    monkeypatch.setenv("B3LAB_SNAPSHOT_PATH", str(path))
    monkeypatch.setenv("B3LAB_SNAPSHOT_URL", "https://example.com/market-cache.json.gz")

    result = snapshot.hydrate_configured()

    assert result["hydrated"] == 1
    assert len(calls) == 1


def test_hydrate_configured_without_configuration_is_a_noop(monkeypatch):
    def unexpected(request, timeout):
        raise AssertionError("no network expected")

    monkeypatch.setattr(snapshot.urllib.request, "urlopen", unexpected)

    result = snapshot.hydrate_configured()

    assert result == {"hydrated": 0, "skipped": 0, "keys": [], "error": None}


@pytest.mark.parametrize("configured, expected", [("banana", 5.0), ("-1", 5.0), ("0", 5.0)])
def test_hydrate_configured_ignores_invalid_timeouts(monkeypatch, configured, expected):
    calls = install_urlopen(monkeypatch, single_entry_snapshot("selic", 0.000_554))
    monkeypatch.setenv("B3LAB_SNAPSHOT_URL", "https://example.com/market-cache.json.gz")
    monkeypatch.setenv("B3LAB_SNAPSHOT_TIMEOUT", configured)

    assert snapshot.hydrate_configured()["hydrated"] == 1
    assert calls[0]["timeout"] == expected


def test_snapshot_module_never_imports_or_calls_pickle():
    source = Path(snapshot.__file__).read_text(encoding="utf-8")
    assert "import pickle" not in source
    assert "from pickle" not in source
    assert "pickle." not in source


def test_loads_snapshot_rejects_decompression_bomb(monkeypatch):
    monkeypatch.setattr(snapshot, "_MAX_DECOMPRESSED_BYTES", 1024)
    valid_json = ('{"schema_version":1,"entries":{},"pad":"' + ("a" * 4096) + '"}').encode("utf-8")
    bomb = gzip.compress(valid_json)
    assert len(bomb) < 1024

    def must_not_parse(*_args, **_kwargs):
        raise AssertionError("json.loads must not run after decompression cap is exceeded")

    monkeypatch.setattr(snapshot.json, "loads", must_not_parse)
    with pytest.raises(ValueError, match="Decompressed snapshot exceeds size limit"):
        snapshot._decompress_bounded(bomb)
    assert snapshot.loads_snapshot(bomb) is None


def test_loads_snapshot_catches_raw_zlib_error(monkeypatch):
    def boom(*_args, **_kwargs):
        raise snapshot.zlib.error("corrupt deflate stream")

    monkeypatch.setattr(snapshot, "_decompress_bounded", boom)
    assert snapshot.loads_snapshot(b"anything") is None


def test_hydrate_from_file_rejects_oversized_local_file(monkeypatch, tmp_path):
    monkeypatch.setattr(snapshot, "_MAX_SNAPSHOT_BYTES", 64)
    big = tmp_path / "big.json.gz"
    big.write_bytes(b"x" * 128)
    assert snapshot.hydrate_from_file(big) is None


def test_contract_validation_rejects_wrong_shape_and_empty_failure_placeholders():
    # Wrong shape on hydrate: dict encoded for numeric selic rate
    raw = snapshot.dumps_snapshot({
        "schema_version": snapshot.SCHEMA_VERSION,
        "generated_at": timestamp(),
        "entries": {
            "selic": {"fetched_at": timestamp(), "args": [], "data": {"unexpected": 1}},
        },
    })
    result = snapshot.hydrate_snapshot_bytes(raw, today=TODAY)
    assert result["hydrated"] == 0
    assert result["skipped"] == 1
    assert get_selic_rate.peek() is None

    # Nonempty treasury frame missing only the required 'ticker' column is rejected on hydrate
    bad_treasury = sample_values()["treasury"].drop(columns=["ticker"])
    raw_bad_treasury = snapshot.dumps_snapshot({
        "schema_version": snapshot.SCHEMA_VERSION,
        "generated_at": timestamp(),
        "entries": {
            "treasury": {"fetched_at": timestamp(), "args": [], "data": snapshot.encode_value(bad_treasury)},
        },
    })
    res_treasury = snapshot.hydrate_snapshot_bytes(raw_bad_treasury, today=TODAY)
    assert res_treasury["hydrated"] == 0
    assert res_treasury["skipped"] == 1
    assert get_treasury_history.peek() is None

    # Empty failure placeholder: get_sector_peers rejects caching/seeding empty DataFrames
    # and snapshot hydration also rejects an empty sector_peers entry.
    cache.clear_all()
    assert get_sector_peers.seed(pd.DataFrame(), fetched_at=timestamp()) is False
    _, summary = snapshot.export_snapshot_bytes(today=TODAY)
    assert "sector_peers" not in summary["exported"]
    assert "sector_peers" in summary["missing"]
    raw_empty_peers = snapshot.dumps_snapshot({
        "schema_version": snapshot.SCHEMA_VERSION,
        "generated_at": timestamp(),
        "entries": {
            "sector_peers": {"fetched_at": timestamp(), "args": [], "data": snapshot.encode_value(pd.DataFrame())},
        },
    })
    res_peers = snapshot.hydrate_snapshot_bytes(raw_empty_peers, today=TODAY)
    assert res_peers["hydrated"] == 0
    assert res_peers["skipped"] == 1
    assert get_sector_peers.peek() is None


def test_universe_hydration_validates_against_bundled_listing_on_cold_boot():
    current_tickers = tuple(get_listed_stocks()["Ticker"])
    reversed_tickers = tuple(reversed(current_tickers))
    payload = {
        "changes": {ticker: {"day": 0.01, "week": 0.02} for ticker in reversed_tickers},
        "fetched_at": "2026-12-07T14:00:00+00:00",
    }
    raw = snapshot.dumps_snapshot({
        "schema_version": snapshot.SCHEMA_VERSION,
        "generated_at": timestamp(),
        "entries": {
            "universe_changes": {
                "fetched_at": timestamp(),
                "args": [list(reversed_tickers)],
                "data": snapshot.encode_value(payload),
            },
        },
    })
    cache.clear_all()  # cold listing cache!
    result = snapshot.hydrate_snapshot_bytes(raw, today=TODAY)
    assert result["hydrated"] == 1
    assert get_universe_changes.peek(current_tickers) is not None
    assert get_universe_changes.peek(reversed_tickers) is None

    # Scalar changes (missing day/week nested record) are rejected
    scalar_raw = snapshot.dumps_snapshot({
        "schema_version": snapshot.SCHEMA_VERSION,
        "generated_at": timestamp(),
        "entries": {
            "universe_changes": {
                "fetched_at": timestamp(),
                "args": [list(current_tickers)],
                "data": snapshot.encode_value({"changes": {ticker: 0.01 for ticker in current_tickers}}),
            },
        },
    })
    cache.clear_all()
    scalar_result = snapshot.hydrate_snapshot_bytes(scalar_raw, today=TODAY)
    assert scalar_result["hydrated"] == 0
    assert scalar_result["skipped"] == 1

    # Changed listing is rejected even when listing cache is cold
    bad_raw = snapshot.dumps_snapshot({
        "schema_version": snapshot.SCHEMA_VERSION,
        "generated_at": timestamp(),
        "entries": {
            "universe_changes": {
                "fetched_at": timestamp(),
                "args": [["FAKE3", "FAKE4"]],
                "data": snapshot.encode_value({"changes": {"FAKE3": 0.01, "FAKE4": -0.02}}),
            },
        },
    })
    cache.clear_all()
    bad_result = snapshot.hydrate_snapshot_bytes(bad_raw, today=TODAY)
    assert bad_result["hydrated"] == 0
    assert bad_result["skipped"] == 1


def test_hydrate_configured_falls_back_to_url_when_local_file_seeds_zero(monkeypatch, tmp_path):
    expired_local = tmp_path / "expired.json.gz"
    expired_raw = snapshot.dumps_snapshot({
        "schema_version": snapshot.SCHEMA_VERSION,
        "generated_at": timestamp() - 400_000,
        "entries": {
            "selic": {"fetched_at": timestamp() - 400_000, "args": [], "data": 0.0005},
        },
    })
    expired_local.write_bytes(expired_raw)

    fresh_raw = snapshot.dumps_snapshot({
        "schema_version": snapshot.SCHEMA_VERSION,
        "generated_at": timestamp(),
        "entries": {
            "selic": {"fetched_at": timestamp(), "args": [], "data": 0.00055},
        },
    })

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read(self, _limit=-1):
            return fresh_raw

    monkeypatch.setenv("B3LAB_SNAPSHOT_PATH", str(expired_local))
    monkeypatch.setenv("B3LAB_SNAPSHOT_URL", "https://example.test/market-cache.json.gz")
    monkeypatch.setattr(snapshot.urllib.request, "urlopen", lambda *_a, **_kw: FakeResponse())

    summary = snapshot.hydrate_configured()
    assert summary["hydrated"] == 1
    assert get_selic_rate.peek()[0] == pytest.approx(0.00055)


def test_save_snapshot_file_skip_empty_preserves_previous_file(tmp_path):
    target = tmp_path / "market-cache.json.gz"
    target.write_bytes(b"previous-good-snapshot")
    cache.clear_all()

    summary = snapshot.save_snapshot_file(target, today=TODAY, skip_empty=True)
    assert summary["exported"] == []
    assert summary["written"] is False
    assert target.read_bytes() == b"previous-good-snapshot"


def test_codec_preserves_datetime_index_freq_and_dst_overlap_instant():
    from zoneinfo import ZoneInfo

    idx = pd.date_range("2026-01-01", periods=5, freq="B", name="dt")
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=idx, name="bench")
    rebuilt = snapshot.decode_value(snapshot.encode_value(series))
    pd.testing.assert_series_equal(rebuilt, series, check_freq=True)

    # Second occurrence (fold=1) of America/New_York fall-back DST overlap: 2026-11-01 01:30 EST (-05:00)
    ny = ZoneInfo("America/New_York")
    dt_fold1 = datetime.datetime(2026, 11, 1, 1, 30, tzinfo=ny, fold=1)
    rebuilt_dt = snapshot.decode_value(snapshot.encode_value(dt_fold1))
    assert rebuilt_dt.timestamp() == dt_fold1.timestamp()
    assert rebuilt_dt.utcoffset() == dt_fold1.utcoffset()

    ts_fold1 = pd.Timestamp(dt_fold1)
    rebuilt_ts = snapshot.decode_value(snapshot.encode_value(ts_fold1))
    assert rebuilt_ts.value == ts_fold1.value
    assert rebuilt_ts.utcoffset() == ts_fold1.utcoffset()

    # Fixed-offset named timezone on pandas.Timestamp round-trips cleanly without UnknownTimeZoneError
    fixed_tz = datetime.timezone(datetime.timedelta(hours=-3), name="BRT")
    ts_fixed = pd.Timestamp(datetime.datetime(2026, 12, 7, 10, 0, tzinfo=fixed_tz))
    rebuilt_fixed = snapshot.decode_value(snapshot.encode_value(ts_fixed))
    assert rebuilt_fixed.value == ts_fixed.value
    assert rebuilt_fixed.utcoffset() == ts_fixed.utcoffset()
