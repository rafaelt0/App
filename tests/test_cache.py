import datetime
import threading

import pytest

from backend import warmup
from utils import cache


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(cache.time, "monotonic", lambda: now[0])
    return now


@pytest.fixture
def wall_clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(cache.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(cache.time, "time", lambda: now[0])
    return now


def join_refreshes():
    for thread in threading.enumerate():
        if thread.name.startswith("refresh-"):
            thread.join(5)


def counter(ttl, stale, gate=None):
    calls = []

    @cache.cache_data(ttl=ttl, stale=stale)
    def value():
        calls.append(None)
        if gate is not None:
            gate.wait(5)
        return len(calls)

    return value, calls


def test_fresh_entry_is_reused(clock):
    value, calls = counter(ttl=10, stale=0)
    assert value() == 1
    clock[0] += 9
    assert value() == 1
    assert len(calls) == 1


def test_expired_entry_without_stale_window_blocks_on_recompute(clock):
    value, _ = counter(ttl=10, stale=0)
    value()
    clock[0] += 10
    assert value() == 2


def test_stale_entry_is_served_while_one_background_refresh_runs(clock):
    gate = threading.Event()
    value, calls = counter(ttl=10, stale=100, gate=gate)
    gate.set()
    assert value() == 1
    gate.clear()
    clock[0] += 50
    assert value() == 1, "stale value returned without waiting"
    assert value() == 1
    gate.set()
    join_refreshes()
    assert len(calls) == 2, "concurrent stale reads share one refresh"
    assert value() == 2


def test_entry_past_the_stale_window_is_recomputed_in_line(clock):
    value, _ = counter(ttl=10, stale=100)
    value()
    clock[0] += 110
    assert value() == 2


def test_failed_background_refresh_keeps_the_stale_entry(clock):
    attempts = []

    @cache.cache_data(ttl=10, stale=100)
    def flaky():
        attempts.append(None)
        if len(attempts) > 1:
            raise RuntimeError("provider down")
        return "first"

    assert flaky() == "first"
    clock[0] += 20
    assert flaky() == "first"
    join_refreshes()
    assert flaky() == "first"


def test_clear_discards_a_refresh_that_started_before_it(clock):
    gate = threading.Event()
    value, _ = counter(ttl=10, stale=100, gate=gate)
    gate.set()
    value()
    gate.clear()
    clock[0] += 20
    value()
    value.clear()
    gate.set()
    join_refreshes()
    assert value() == 3


def test_upstream_failure_serves_the_last_entry_inside_the_error_window(clock):
    attempts = []

    @cache.cache_data(ttl=10, stale=5)
    def flaky():
        attempts.append(None)
        if len(attempts) > 1:
            raise RuntimeError("provider down")
        return "first"

    assert flaky() == "first"
    clock[0] += 19  # past ttl + stale (15), inside the default error window (20)
    assert flaky() == "first", "an outage must keep the last known-good value instead of crashing"
    metadata = flaky.freshness()
    assert metadata["stale"] is True
    assert metadata["fetched_at"].endswith("+00:00")
    assert metadata["age_seconds"] == pytest.approx(19)
    assert "provider down" in metadata["error"]


def test_upstream_failure_past_the_error_window_still_propagates(clock):
    attempts = []

    @cache.cache_data(ttl=10, stale=5, error_stale=5)
    def flaky():
        attempts.append(None)
        if len(attempts) > 1:
            raise RuntimeError("provider down")
        return "first"

    assert flaky() == "first"
    clock[0] += 21
    with pytest.raises(RuntimeError, match="provider down"):
        flaky()


def test_failure_without_a_stale_window_never_serves_an_expired_entry(clock):
    attempts = []

    @cache.cache_data(ttl=10, stale=0)
    def flaky():
        attempts.append(None)
        if len(attempts) > 1:
            raise RuntimeError("provider down")
        return "first"

    assert flaky() == "first"
    clock[0] += 11
    with pytest.raises(RuntimeError, match="provider down"):
        flaky()


def test_freshness_reports_the_real_fetch_time_of_a_fresh_entry(clock):
    value, _ = counter(ttl=10, stale=0)
    assert value() == 1

    metadata = value.freshness()
    assert metadata["stale"] is False
    assert metadata["error"] is None
    assert metadata["age_seconds"] == 0
    assert metadata["fetched_at"].endswith("+00:00")

    clock[0] += 4
    assert value.freshness()["age_seconds"] == pytest.approx(4)
    assert value() == 1


def wall_iso(epoch):
    return datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc).isoformat()


def test_seeding_a_fresh_entry_serves_it_without_computing(wall_clock):
    value, calls = counter(ttl=10, stale=100)
    fetched_at = wall_clock[0] - 5
    assert value.seed("snapshot", fetched_at=fetched_at) is True

    assert value() == "snapshot"
    assert calls == []

    metadata = value.freshness()
    assert metadata["stale"] is False
    assert metadata["age_seconds"] == pytest.approx(5)
    assert metadata["fetched_at"] == wall_iso(fetched_at)


def test_seeded_stale_entry_is_served_immediately_and_refreshed_once(wall_clock):
    gate = threading.Event()
    value, calls = counter(ttl=10, stale=0, gate=gate)
    fetched_at = wall_clock[0] - 50
    assert value.seed("snapshot", fetched_at=fetched_at) is True

    assert value() == "snapshot"
    assert value() == "snapshot", "one seeded refresh must be shared by concurrent reads"

    metadata = value.freshness()
    assert metadata["stale"] is True
    assert metadata["age_seconds"] == pytest.approx(50)
    assert metadata["fetched_at"] == wall_iso(fetched_at)

    gate.set()
    join_refreshes()
    assert value() == 1
    assert len(calls) == 1
    assert value.freshness()["stale"] is False


def test_seeding_an_entry_older_than_the_hydration_window_is_rejected(wall_clock):
    value, calls = counter(ttl=10, stale=100)
    assert value.seed("snapshot", fetched_at=wall_clock[0] - 259201) is False
    assert value.peek() is None

    assert value() == 1
    assert len(calls) == 1


@pytest.mark.parametrize("fetched_at", [float("nan"), float("inf"), None, "1000", "not-a-time"])
def test_seeding_rejects_a_non_finite_fetched_at(wall_clock, fetched_at):
    value, calls = counter(ttl=10, stale=0)
    assert value.seed("snapshot", fetched_at=fetched_at) is False
    assert value.peek() is None
    assert calls == []


def test_seeding_respects_cache_if(wall_clock):
    calls = []

    @cache.cache_data(ttl=10, cache_if=lambda candidate: candidate is not None)
    def value():
        calls.append(None)
        return "live"

    assert value.seed(None, fetched_at=wall_clock[0]) is False
    assert value.peek() is None
    assert value() == "live"
    assert len(calls) == 1


def test_seeding_clamps_a_future_fetched_at_to_now(wall_clock):
    value, calls = counter(ttl=10, stale=100)
    assert value.seed("snapshot", fetched_at=wall_clock[0] + 300) is True

    assert value() == "snapshot"
    assert calls == []
    metadata = value.freshness()
    assert metadata["age_seconds"] == 0
    assert metadata["fetched_at"] == wall_iso(wall_clock[0])


def test_peek_returns_a_copy_without_computing_or_refreshing(wall_clock):
    gate = threading.Event()
    gate.set()
    value, calls = counter(ttl=10, stale=0, gate=gate)
    assert value.peek() is None

    payload = {"rows": [1, 2]}
    fetched_at = wall_clock[0] - 50
    assert value.seed(payload, fetched_at=fetched_at) is True

    snapshot, stored_at = value.peek()
    assert snapshot == payload
    assert stored_at == fetched_at
    snapshot["rows"].append(3)
    assert value.peek()[0] == payload

    join_refreshes()
    assert calls == []


def test_seed_and_peek_share_argument_keys(wall_clock):
    calls = []

    @cache.cache_data(ttl=10, stale=0)
    def value(key):
        calls.append(key)
        return f"live-{key}"

    fetched_at = wall_clock[0] - 1
    assert value.seed("seeded-a", fetched_at=fetched_at, args=("a",)) is True
    assert value.seed("seeded-b", fetched_at=fetched_at, kwargs={"key": "b"}) is True

    assert value.peek("a") == ("seeded-a", fetched_at)
    assert value.peek(key="b") == ("seeded-b", fetched_at)
    assert value.peek("c") is None
    assert value("a") == "seeded-a"
    assert value("b") == "seeded-b"
    assert calls == []


def test_seeded_entries_honour_the_lru_bound(wall_clock):
    calls = []

    @cache.cache_data(ttl=10, max_entries=1)
    def value(key):
        calls.append(key)
        return key

    assert value.seed("a", fetched_at=wall_clock[0], args=("a",)) is True
    assert value.seed("b", fetched_at=wall_clock[0], args=("b",)) is True

    assert value.peek("a") is None
    assert value.peek("b") == ("b", wall_clock[0])
    assert calls == []


@pytest.mark.parametrize(("utc", "expected"), [
    ("2026-11-16T13:00:00", True),   # Monday 10:00 in Brasília
    ("2026-11-16T12:30:00", False),  # Monday 09:30, before the opening margin
    ("2026-11-16T21:00:00", True),   # Monday 18:00
    ("2026-11-16T22:00:00", False),  # Monday 19:00
    ("2026-11-14T15:00:00", False),  # Saturday
])
def test_warmup_runs_only_around_the_b3_session(utc, expected):
    now = datetime.datetime.fromisoformat(utc).replace(tzinfo=datetime.timezone.utc)
    assert warmup.in_session(now) is expected


def test_seed_never_overwrites_a_fresher_live_entry(clock, monkeypatch):
    wall = [1_700_000_000.0]
    monkeypatch.setattr(cache.time, "time", lambda: wall[0])
    value, _ = counter(ttl=60, stale=60)

    assert value() == 1
    assert value.seed(999, fetched_at=wall[0] - 120) is False
    assert value() == 1
    assert value.peek() == (1, wall[0])


def test_seeded_entry_expires_strictly_at_max_age_without_error_extension(clock, monkeypatch):
    wall = [1_700_000_000.0]
    monkeypatch.setattr(cache.time, "time", lambda: wall[0])

    @cache.cache_data(ttl=10, stale=600, error_stale=600)
    def flaky():
        raise RuntimeError("provider down")

    assert flaky.seed("from-snapshot", fetched_at=wall[0] - 100, max_age=300) is True
    assert flaky() == "from-snapshot"
    join_refreshes()

    clock[0] += 200  # total age = 300 == max_age (strict cutoff)
    with pytest.raises(RuntimeError, match="provider down"):
        flaky()


def test_live_entry_with_zero_error_window_still_serves_at_exact_ttl_on_provider_error(clock):
    attempts = []

    @cache.cache_data(ttl=10, stale=0, error_stale=0)
    def flaky():
        attempts.append(None)
        if len(attempts) > 1:
            raise RuntimeError("provider down")
        return "live"

    assert flaky() == "live"
    clock[0] += 10  # exact TTL boundary, matching base revision live-entry semantics
    assert flaky() == "live"


def test_refresh_refetches_a_fresh_entry_and_later_reads_see_the_new_value(clock):
    value, calls = counter(ttl=10, stale=100)
    assert value() == 1
    clock[0] += 1
    refreshed, meta = value.call_with_freshness(fetched_after=clock[0])
    assert refreshed == 2 and meta["stale"] is False and meta["error"] is None
    assert value() == 2
    assert len(calls) == 2


def test_failed_refresh_keeps_the_previous_entry_and_flags_it(clock):
    attempts = []

    @cache.cache_data(ttl=10, stale=100)
    def flaky():
        attempts.append(None)
        if len(attempts) > 1:
            raise RuntimeError("provider down")
        return "first"

    assert flaky() == "first"
    clock[0] += 1
    value, meta = flaky.call_with_freshness(fetched_after=clock[0])
    assert value == "first" and meta["stale"] is True and meta["error"]
    assert flaky.freshness()["error"], "later readers see the failed refresh"
    assert flaky() == "first"


def test_failed_refresh_without_a_previous_entry_raises(clock):
    @cache.cache_data(ttl=10, stale=100)
    def offline():
        raise RuntimeError("provider down")

    with pytest.raises(RuntimeError):
        offline.call_with_freshness(fetched_after=clock[0])


def test_refresh_waits_for_an_older_refresh_and_then_fetches_again(clock):
    gate = threading.Event()
    entered = threading.Event()
    calls = []

    @cache.cache_data(ttl=10, stale=100)
    def value():
        calls.append(None)
        if len(calls) == 2:
            entered.set()
            assert gate.wait(5)
        return len(calls)

    value()
    clock[0] += 20
    value()  # starts a background refresh that blocks on the gate
    assert entered.wait(5)
    clock[0] += 1
    cutoff = clock[0]
    result = []
    manual = threading.Thread(target=lambda: result.append(value.call_with_freshness(fetched_after=cutoff)))
    manual.start()
    clock[0] += 1
    gate.set()
    manual.join(5)
    join_refreshes()
    assert result[0][0] == 3, "the manual refresh started after the older one finished"
    assert value() == 3
