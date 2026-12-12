import datetime

import pytest

from utils import market_data, market_tape

UTC = datetime.timezone.utc
# Wednesday 2026-03-04, 15:00 BRT / 13:00 ET: B3 and the US are both open.
OPEN_NOW = datetime.datetime(2026, 3, 4, 18, 0, tzinfo=UTC)
# Saturday: every exchange behind the items below is closed.
CLOSED_NOW = datetime.datetime(2026, 3, 7, 15, 0, tzinfo=UTC)
# Wednesday 20:30 UTC: B3 closed, NYSE open (15:30 ET).
US_ONLY_NOW = datetime.datetime(2026, 3, 4, 20, 30, tzinfo=UTC)

PRICES = {"PETR4.SA": 40.0, "VALE3.SA": 60.0, "AAPL": 200.0, "^BVSP": 130000.0, "BRL=X": 5.5}
CURRENCIES = {"PETR4.SA": "BRL", "VALE3.SA": "BRL", "AAPL": "USD", "^BVSP": "BRL", "BRL=X": "BRL"}


class FakeSpark:
    """Stands in for Yahoo's spark transport and records every request."""

    def __init__(self, monkeypatch, prices=None, fail=False):
        self.prices = dict(PRICES if prices is None else prices)
        self.fail = fail
        self.malformed = set()
        self.calls = []
        monkeypatch.setattr(market_data, "_spark_batches", self)

    def __call__(self, symbols, label, failed=None):
        self.calls.append(tuple(symbols))
        if self.fail:
            if failed is not None:
                failed.extend(symbols)
            return
        for symbol in symbols:
            if symbol in self.malformed:
                yield symbol, None
                continue
        for symbol in symbols:
            price = self.prices.get(symbol)
            if price is None:
                continue
            yield symbol, {
                "meta": {"symbol": symbol, "regularMarketPrice": price, "currency": CURRENCIES.get(symbol, "USD"),
                         "regularMarketTime": 1772640000, "exchangeTimezoneName": "America/Sao_Paulo",
                         "priceHint": 2},
                "indicators": {"quote": [{"close": [price * 0.98, price * 0.99, price]}]},
            }

    @property
    def requested(self):
        return [symbol for call in self.calls for symbol in call]


@pytest.fixture(autouse=True)
def clean_cache():
    market_tape.reset_cache()
    yield
    market_tape.reset_cache()


def test_default_items_are_todays_twenty_in_order():
    assert market_tape.DEFAULT_ITEMS[:6] == ["ibov", "SMAL11", "XFIX11", "usd", "spx", "brent"]
    assert market_tape.DEFAULT_ITEMS[6:8] == ["PETR4", "VALE3"]
    assert len(market_tape.DEFAULT_ITEMS) == 20
    for item_id in market_tape.DEFAULT_ITEMS:
        assert market_tape.resolve_item(item_id) is not None


def test_ids_normalize_validate_and_reject_duplicates():
    assert market_tape.normalize_items(["usd", "petr4", "AAPL.SA"]) == ["usd", "PETR4", "AAPL"]
    with pytest.raises(ValueError):
        market_tape.normalize_items(["PETR4", "petr4"])
    with pytest.raises(ValueError):
        market_tape.normalize_items(["bad ticker!"])
    with pytest.raises(ValueError):
        market_tape.normalize_items([f"A{n}" for n in range(31)])
    assert market_tape.normalize_items([]) == []


def test_synthetic_fixed_income_is_not_a_yahoo_item():
    with pytest.raises(ValueError):
        market_tape.normalize_items(["TREASURY-5"])


def test_payload_keeps_the_owners_order_and_catalog_units(monkeypatch):
    FakeSpark(monkeypatch)
    payload = market_tape.build_tape(["AAPL", "usd", "PETR4"], now=OPEN_NOW)
    assert [item["key"] for item in payload["items"]] == ["AAPL", "usd", "PETR4"]
    aapl, usd, petr = payload["items"]
    assert (aapl["symbol"], aapl["value"], aapl["currency"]) == ("AAPL", 200.0, "USD")
    assert usd["symbol"] == "BRL=X" and usd["label"] == "Dólar" and usd["digits"] == 3
    assert petr["symbol"] == "PETR4.SA" and petr["change"] == pytest.approx(40 / (40 * 0.99) - 1)
    assert petr["change_unit"] == "fraction" and petr["source"] == "Yahoo Finance"
    assert payload["missing"] == []
    assert payload["stale"] is False


def test_index_items_are_plain_numbers(monkeypatch):
    FakeSpark(monkeypatch)
    ibov = market_tape.build_tape(["ibov"], now=OPEN_NOW)["items"][0]
    assert ibov["unit"] == "number" and ibov["value"] == 130000.0


def test_unavailable_items_stay_in_place_without_a_number(monkeypatch):
    FakeSpark(monkeypatch)
    payload = market_tape.build_tape(["PETR4", "ZZZZ9", "VALE3"], now=OPEN_NOW)
    assert [item["key"] for item in payload["items"]] == ["PETR4", "ZZZZ9", "VALE3"]
    gone = payload["items"][1]
    assert gone["available"] is False and gone["value"] is None and gone["change"] is None
    assert payload["missing"] == ["ZZZZ9"]
    assert payload["updated_at"] is not None


def test_second_call_inside_the_window_makes_no_provider_call(monkeypatch):
    spark = FakeSpark(monkeypatch)
    market_tape.build_tape(["PETR4", "AAPL"], now=OPEN_NOW)
    first = len(spark.calls)
    market_tape.build_tape(["PETR4", "AAPL"], now=OPEN_NOW + datetime.timedelta(seconds=10))
    assert len(spark.calls) == first == 1


def test_owners_with_overlapping_lists_share_one_fetch(monkeypatch):
    spark = FakeSpark(monkeypatch)
    market_tape.build_tape(["PETR4", "VALE3"], now=OPEN_NOW)
    market_tape.build_tape(["VALE3", "AAPL"], now=OPEN_NOW + datetime.timedelta(seconds=2))
    assert spark.requested.count("VALE3.SA") == 1
    assert spark.requested.count("AAPL") == 1


def test_unknown_symbols_are_not_refetched_every_poll(monkeypatch):
    spark = FakeSpark(monkeypatch)
    market_tape.build_tape(["ZZZZ9"], now=OPEN_NOW)
    market_tape.build_tape(["ZZZZ9"], now=OPEN_NOW + datetime.timedelta(seconds=5))
    assert len(spark.calls) == 1


def test_only_the_expired_symbol_is_refetched(monkeypatch):
    spark = FakeSpark(monkeypatch)
    market_tape.build_tape(["PETR4"], now=OPEN_NOW)
    market_tape.build_tape(["VALE3"], now=OPEN_NOW + datetime.timedelta(seconds=15))
    spark.calls.clear()
    spark.prices["PETR4.SA"] = 41.0
    payload = market_tape.build_tape(["PETR4", "VALE3"], now=OPEN_NOW + datetime.timedelta(seconds=25))
    assert spark.requested == ["PETR4.SA"]
    assert payload["items"][0]["value"] == 41.0


def test_provider_failure_serves_last_values_marked_stale(monkeypatch):
    spark = FakeSpark(monkeypatch)
    market_tape.build_tape(["PETR4"], now=OPEN_NOW)
    spark.fail = True
    later = OPEN_NOW + datetime.timedelta(seconds=60)
    payload = market_tape.build_tape(["PETR4", "AAPL"], now=later)
    petr, aapl = payload["items"]
    assert petr["available"] is True and petr["value"] == 40.0
    assert aapl["available"] is False and aapl["value"] is None
    assert payload["stale"] is True
    assert payload["updated_at"].startswith("2026-03-04T18:00")


def test_values_beyond_the_stale_window_are_dropped(monkeypatch):
    spark = FakeSpark(monkeypatch)
    market_tape.build_tape(["PETR4"], now=OPEN_NOW)
    spark.fail = True
    gone = OPEN_NOW + datetime.timedelta(seconds=market_tape.QUOTE_STALE_SECONDS + 60)
    assert market_tape.build_tape(["PETR4"], now=gone)["items"][0]["value"] is None


def test_live_and_refresh_follow_every_market_in_the_strip(monkeypatch):
    FakeSpark(monkeypatch)
    b3_only = market_tape.build_tape(["PETR4", "VALE3"], now=OPEN_NOW)
    assert b3_only["live"] is True and b3_only["refresh_seconds"] == 30
    assert all(item["open"] for item in b3_only["items"])

    market_tape.reset_cache()
    after_b3 = market_tape.build_tape(["PETR4"], now=US_ONLY_NOW)
    assert after_b3["live"] is False and after_b3["refresh_seconds"] == 300
    market_tape.reset_cache()
    with_us = market_tape.build_tape(["PETR4", "AAPL"], now=US_ONLY_NOW)
    assert with_us["live"] is True and with_us["refresh_seconds"] == 30
    assert [item["open"] for item in with_us["items"]] == [False, True]

    market_tape.reset_cache()
    weekend = market_tape.build_tape(["PETR4", "AAPL", "usd"], now=CLOSED_NOW)
    assert weekend["live"] is False and weekend["refresh_seconds"] == 300


def test_empty_strip_is_slow_and_not_live(monkeypatch):
    spark = FakeSpark(monkeypatch)
    payload = market_tape.build_tape([], now=OPEN_NOW)
    assert payload["items"] == [] and payload["live"] is False and payload["refresh_seconds"] == 300
    assert spark.calls == []


def test_catalog_aliases_canonicalize_and_duplicates_by_symbol_are_rejected():
    assert market_tape.normalize_items(["USDBRL=X", "^BVSP", "BTC-USD", "GC=F", "BZ=F"]) == ["usd", "ibov", "btc", "gold", "brent"]
    for pair in (["usd", "USDBRL=X"], ["ibov", "^BVSP"], ["btc", "BTC-USD"], ["brent", "BZ=F"]):
        with pytest.raises(ValueError):
            market_tape.normalize_items(pair)


def test_every_caret_symbol_is_a_plain_number(monkeypatch):
    FakeSpark(monkeypatch, prices={"^RUT": 2000.0, "AAPL": 200.0})
    items = market_tape.build_tape(["^RUT", "AAPL"], now=OPEN_NOW)["items"]
    assert items[0]["unit"] == "number" and items[1]["unit"] == "money"


def test_fetched_at_is_stamped_after_the_provider_returns(monkeypatch):
    spark = FakeSpark(monkeypatch)
    clock = {"now": OPEN_NOW}
    real = spark.__call__

    def slow(symbols, label, failed=None):
        clock["now"] = OPEN_NOW + datetime.timedelta(seconds=3)
        yield from real(symbols, label, failed)

    monkeypatch.setattr(market_data, "_spark_batches", slow)
    monkeypatch.setattr(market_tape, "_now", lambda: clock["now"])
    payload = market_tape.build_tape(["PETR4"])
    assert payload["items"][0]["fetched_at"].startswith("2026-03-04T18:00:03")


def test_cache_is_bounded_and_drops_entries_beyond_the_stale_window(monkeypatch):
    prices = {f"T{n}.SA": 1.0 + n for n in range(10)}
    FakeSpark(monkeypatch, prices=prices)
    monkeypatch.setattr(market_tape, "MAX_CACHED_SYMBOLS", 4)
    market_tape.build_tape([f"T{n}" for n in range(10)][:1], now=OPEN_NOW)
    later = OPEN_NOW + datetime.timedelta(seconds=market_tape.QUOTE_STALE_SECONDS + 60)
    for start in range(0, 10, 2):
        market_tape.build_tape([f"T{n}" for n in range(start, start + 2)], now=later)
    assert market_tape.cache_size() <= 4


def test_config_and_tape_read_the_listed_universe_once_per_request(monkeypatch):
    """A 20-item config cost ~40 listed-stock lookups and made the editor take seconds to open."""
    real = market_tape.get_listed_stocks
    calls = []

    def counted():
        calls.append(1)
        return real()

    monkeypatch.setattr(market_tape, "get_listed_stocks", counted)
    market_tape.config_payload(list(market_tape.DEFAULT_ITEMS))
    assert len(calls) == 1
    calls.clear()
    market_tape.normalize_items(list(market_tape.DEFAULT_ITEMS))
    assert len(calls) == 1


def test_london_pence_become_pounds(monkeypatch):
    FakeSpark(monkeypatch, prices={"VOD.L": 75.0})
    market_tape_currencies = market_tape  # noqa: F841
    CURRENCIES["VOD.L"] = "GBp"
    try:
        item = market_tape.build_tape(["VOD.L"], now=OPEN_NOW)["items"][0]
    finally:
        del CURRENCIES["VOD.L"]
    assert item["currency"] == "GBP" and item["value"] == pytest.approx(0.75)
    assert item["change"] == pytest.approx(75.0 / (75.0 * 0.99) - 1)


def test_unrelated_cache_misses_do_not_wait_for_a_blocked_fetch(monkeypatch):
    import threading

    release, started = threading.Event(), threading.Event()
    inner = FakeSpark(monkeypatch)

    def provider(symbols, label, failed=None):
        if "AAPL" in symbols:
            started.set()
            release.wait(5)
        yield from inner(symbols, label, failed)

    monkeypatch.setattr(market_data, "_spark_batches", provider)
    first = threading.Thread(target=lambda: market_tape.build_tape(["AAPL"], now=OPEN_NOW))
    first.start()
    assert started.wait(5)
    other = {}
    second = threading.Thread(target=lambda: other.update(market_tape.build_tape(["PETR4"], now=OPEN_NOW)))
    second.start()
    second.join(2)
    assert not second.is_alive() and other["items"][0]["value"] == 40.0
    # A third request for the in-flight symbol waits for that fetch instead of duplicating it.
    third_result = {}
    third = threading.Thread(target=lambda: third_result.update(market_tape.build_tape(["AAPL"], now=OPEN_NOW)))
    third.start()
    release.set()
    first.join(5)
    third.join(5)
    assert third_result["items"][0]["value"] == 200.0
    assert sum("AAPL" in call for call in inner.calls) == 1


def test_a_malformed_row_only_loses_its_own_symbol(monkeypatch):
    spark = FakeSpark(monkeypatch, prices={"AAPL": 200.0, "MSFT": 400.0})
    spark.malformed.add("MSFT")
    aapl, msft = market_tape.build_tape(["AAPL", "MSFT"], now=OPEN_NOW)["items"]
    assert aapl["available"] and aapl["value"] == 200.0
    assert msft["available"] is False and msft["value"] is None


def test_a_symbol_yahoo_stops_returning_becomes_unavailable_not_stale(monkeypatch):
    spark = FakeSpark(monkeypatch)
    market_tape.build_tape(["PETR4", "VALE3"], now=OPEN_NOW)
    del spark.prices["VALE3.SA"]
    payload = market_tape.build_tape(["PETR4", "VALE3"], now=OPEN_NOW + datetime.timedelta(seconds=60))
    petr, vale = payload["items"]
    assert petr["available"] and vale["available"] is False and vale["value"] is None
    assert payload["stale"] is False and payload["missing"] == ["VALE3"]


def test_minor_unit_prices_gain_two_digits(monkeypatch):
    FakeSpark(monkeypatch, prices={"VOD.L": 75.23})
    CURRENCIES["VOD.L"] = "GBp"
    try:
        item = market_tape.build_tape(["VOD.L"], now=OPEN_NOW)["items"][0]
    finally:
        del CURRENCIES["VOD.L"]
    assert item["value"] == pytest.approx(0.7523) and item["digits"] == 4
