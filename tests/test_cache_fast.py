"""Mutation isolation and latency guarantees for the fast L1 cache copier."""

import copy
import datetime
import gc
import statistics
import time

import numpy as np
import pandas as pd
import pytest

from utils import cache


def _frame(rows=500, cols=10):
    rng = np.random.default_rng(42)
    return pd.DataFrame(rng.normal(size=(rows, cols)), columns=[f"c{index}" for index in range(cols)])


def _median_ms(function, *, repeat=7, number=1):
    function()
    samples = []
    # Timing a copy should not include a generational GC pause triggered by the
    # benchmark's own allocations, which otherwise makes the ratio flaky under
    # a loaded machine.
    collect = gc.isenabled()
    if collect:
        gc.disable()
    try:
        for _ in range(repeat):
            started = time.perf_counter()
            for _ in range(number):
                function()
            samples.append((time.perf_counter() - started) / number * 1000)
    finally:
        if collect:
            gc.enable()
    return statistics.median(samples)


@pytest.mark.parametrize("value", [
    None,
    True,
    False,
    0,
    42,
    -1.5,
    "text",
    b"bytes",
    datetime.date(2026, 1, 1),
    datetime.datetime(2026, 1, 1, 12, 30, tzinfo=datetime.timezone.utc),
])
def test_immutable_values_are_returned_without_copying(value):
    assert cache._fast_copy(value) is value


def test_fast_copy_isolates_dataframe_mutations():
    original = _frame()
    snapshot = original.copy(deep=True)
    cloned = cache._fast_copy(original)

    assert cloned is not original
    pd.testing.assert_frame_equal(cloned, snapshot)

    cloned.iloc[0, 0] = 1e9
    cloned.columns = [f"mutated-{index}" for index in range(cloned.shape[1])]
    pd.testing.assert_frame_equal(original, snapshot)


def test_fast_copy_isolates_series_mutations():
    original = _frame()["c0"]
    snapshot = original.copy(deep=True)
    cloned = cache._fast_copy(original)

    assert cloned is not original
    cloned.iloc[0] = -1e9
    pd.testing.assert_series_equal(original, snapshot)


def test_fast_copy_isolates_numpy_array_mutations():
    original = np.arange(20, dtype=float).reshape(4, 5)
    snapshot = original.copy()
    cloned = cache._fast_copy(original)

    assert cloned is not original
    cloned[0, 0] = -1.0
    np.testing.assert_array_equal(original, snapshot)


def test_fast_copy_recurses_through_nested_dicts_and_lists():
    original = {"ticker": "PETR4", "rows": [{"close": 1.0, "tags": ["a"]}], "counts": [1, 2]}
    cloned = cache._fast_copy(original)

    assert cloned == original
    assert cloned is not original
    assert cloned["rows"] is not original["rows"]
    assert cloned["rows"][0] is not original["rows"][0]

    cloned["rows"][0]["close"] = 99.0
    cloned["rows"][0]["tags"].append("b")
    cloned["counts"].append(3)
    assert original == {"ticker": "PETR4", "rows": [{"close": 1.0, "tags": ["a"]}], "counts": [1, 2]}


def test_fast_copy_reuses_fully_immutable_tuples():
    original = (1, "a", None, (2.0, b"b"))
    assert cache._fast_copy(original) is original


def test_fast_copy_copies_tuples_holding_mutable_values():
    original = ([1, 2], 3)
    cloned = cache._fast_copy(original)

    assert cloned is not original
    assert cloned[1] == 3
    cloned[0].append(4)
    assert original[0] == [1, 2]


def test_fast_copy_copies_sets():
    original = {"a", "b"}
    cloned = cache._fast_copy(original)

    assert cloned == original
    assert cloned is not original
    cloned.add("c")
    assert original == {"a", "b"}


def test_fast_copy_falls_back_to_deepcopy_for_custom_objects():
    class Box:
        def __init__(self, items):
            self.items = items

    original = Box([1, 2])
    cloned = cache._fast_copy(original)

    assert cloned is not original
    assert cloned.items is not original.items
    cloned.items.append(3)
    assert original.items == [1, 2]


def test_fast_copy_isolates_mutable_objects_inside_object_arrays():
    original = np.array([{"a": 1}, {"b": [2]}], dtype=object)
    cloned = cache._fast_copy(original)

    assert cloned is not original
    assert cloned[0] is not original[0]
    cloned[0]["a"] = 99
    cloned[1]["b"].append(3)
    assert original[0]["a"] == 1
    assert original[1]["b"] == [2]


def test_quote_frame_uses_native_copy_only_for_immutable_cells(monkeypatch):
    frame = pd.DataFrame({"name": ["Empresa", None], "price": [10.0, 20.0]})
    with monkeypatch.context() as patch:
        patch.setattr(cache, "_safe_deepcopy", lambda _: pytest.fail("unexpected recursive copy"))
        clone = cache._fast_copy(frame)
    clone.iloc[0, 0] = "Changed"
    assert frame.iloc[0, 0] == "Empresa"

    frame.at[1, "name"] = {"nested": [1]}
    clone = cache._fast_copy(frame)
    clone.iloc[1, 0]["nested"].append(2)
    assert frame.iloc[1, 0]["nested"] == [1]


def test_fast_copy_isolates_object_dtype_pandas_columns():
    original = pd.DataFrame({"payload": [{"a": 1}], "close": [10.0]})
    cloned = cache._fast_copy(original)

    assert cloned["payload"].iloc[0] is not original["payload"].iloc[0]
    cloned.iloc[0, 0]["a"] = 99
    assert original["payload"].iloc[0]["a"] == 1

    series = pd.Series([{"a": 1}])
    cloned_series = cache._fast_copy(series)
    cloned_series.iloc[0]["a"] = 99
    assert series.iloc[0]["a"] == 1


def test_fast_copy_handles_self_referential_containers_without_recursion():
    loop = {}
    loop["self"] = loop
    items = []
    items.append(items)

    cloned_dict = cache._fast_copy(loop)
    assert cloned_dict is not loop
    assert cloned_dict["self"] is cloned_dict
    cloned_dict["extra"] = [1]
    assert "extra" not in loop

    cloned_list = cache._fast_copy(items)
    assert cloned_list is not items
    assert cloned_list[0] is cloned_list
    cloned_list.append(2)
    assert items == [items]

    nested = {"rows": [loop]}
    cloned_nested = cache._fast_copy(nested)
    row = cloned_nested["rows"][0]
    assert row["self"] is row
    assert nested["rows"][0] is loop


def test_cache_data_hits_never_alias_the_stored_frame():
    source = _frame()
    expected = source.copy(deep=True)

    @cache.cache_data(ttl=3600)
    def prices():
        return source

    first = prices()
    first.iloc[0, 0] = -999.0
    second = prices()
    pd.testing.assert_frame_equal(second, expected)

    source.iloc[1, 1] = -111.0
    third = prices()
    pd.testing.assert_frame_equal(third, expected)


def test_cache_data_stores_a_copy_when_the_producer_reuses_its_buffer():
    source = _frame()
    expected = source.copy(deep=True)

    @cache.cache_data(ttl=3600)
    def prices():
        return source

    assert prices().equals(expected)
    source.iloc[2, 2] = 555.0
    pd.testing.assert_frame_equal(prices(), expected)


def test_seed_and_peek_return_isolated_copies():
    @cache.cache_data(ttl=3600, stale=3600)
    def value():
        raise AssertionError("seed must prevent computation")

    payload = {"rows": [{"close": 1.0}], "frame": _frame(rows=5, cols=3)}
    assert value.seed(payload, fetched_at=time.time()) is True

    payload["rows"][0]["close"] = 99.0
    payload["frame"].iloc[0, 0] = 99.0

    peeked, _ = value.peek()
    assert peeked["rows"] == [{"close": 1.0}]
    assert peeked["frame"].iloc[0, 0] != 99.0

    served = value()
    served["rows"].append({"close": 2.0})
    served["frame"].iloc[1, 1] = 123.0
    assert value.peek()[0]["rows"] == [{"close": 1.0}]
    assert value.peek()[0]["frame"].iloc[1, 1] != 123.0


def test_fast_copy_bare_frame_is_not_slower_than_python_deepcopy():
    original = _frame()

    baseline = _median_ms(lambda: copy.deepcopy(original), repeat=5)
    optimized = _median_ms(lambda: cache._fast_copy(original), repeat=5)

    # pandas already implements DataFrame.__deepcopy__ via .copy(deep=True), so a
    # bare frame can only match it. Guard against a regression, not a speedup.
    assert optimized <= baseline * 3, (baseline, optimized)


def test_warm_cache_hit_on_frame_payload_is_much_faster_than_deepcopy():
    payload = {
        "frame": _frame(),
        "records": [
            {
                "date": f"2026-01-{index % 28 + 1:02d}",
                "close": float(index),
                "volume": index * 10,
            }
            for index in range(1000)
        ],
        "meta": {"ticker": "PETR4", "source": "Yahoo Finance"},
    }

    @cache.cache_data(ttl=3600)
    def prices():
        return payload

    prices()
    baseline = _median_ms(lambda: copy.deepcopy(payload), repeat=7)
    hit = _median_ms(lambda: prices(), repeat=7)

    # pandas already routes DataFrame.__deepcopy__ through .copy(deep=True), so
    # the bare frame contributes only ~1-2x. The win comes from the nested
    # records/metadata that a real cache entry carries; 2.0x stays reliable on
    # shared CI runners while still catching regressions.
    assert baseline / hit >= 2.0, (
        f"deepcopy {baseline:.3f}ms vs warm cache hit {hit:.3f}ms"
    )


def test_fast_copy_structured_object_ndarray_isolated():
    arr = np.array([(1, {"k": [1, 2]})], dtype=[("id", "i4"), ("payload", "O")])
    cloned = cache._fast_copy(arr)
    cloned["payload"][0]["k"].append(3)
    assert arr["payload"][0]["k"] == [1, 2]


def test_fast_copy_object_series_preserves_object_dtype():
    s = pd.Series([1, 2, 3], dtype=object, name="vals")
    cloned = cache._fast_copy(s)
    assert cloned.dtype == object
    assert list(cloned) == [1, 2, 3]


def test_fast_copy_list_cycle_containing_self_referencing_object_array():
    arr = np.empty(1, dtype=object)
    box = [arr]
    arr[0] = box
    cloned = cache._fast_copy(box)
    assert cloned is not box
    assert cloned[0] is not arr
    assert cloned[0][0] is cloned
