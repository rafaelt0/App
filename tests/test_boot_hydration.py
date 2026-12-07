"""Boot hydration: a published snapshot seeds the shared caches before /health turns ok."""

import sys
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import run
from backend import app as api_module, snapshot, state, warmup
from utils import db


SNAPSHOT_URL = "https://github.com/rafaelt0/App/releases/download/cache-snapshot/market-cache.json.gz"


def client_for(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setattr(db, "_DB", str(tmp_path / "sessions.sqlite"))
    monkeypatch.setattr(state, "_states", {})
    return TestClient(api_module.app, raise_server_exceptions=False)


def summary(hydrated=2):
    return {"hydrated": hydrated, "skipped": 0, "keys": ["selic", "treasury"], "error": None}


class Stopping:
    """A stop event that expires after a fixed number of interval waits."""

    def __init__(self, polls):
        self.polls = polls

    def wait(self, timeout):
        self.polls -= 1
        return self.polls < 0


# --- Lifespan --------------------------------------------------------------


def test_boot_hydrates_before_health_and_before_warmup(tmp_path, monkeypatch):
    order = []
    monkeypatch.setenv("B3LAB_WARM_CACHES", "1")
    monkeypatch.setattr(snapshot, "hydrate_configured", lambda: order.append("hydrate") or summary())
    monkeypatch.setattr(warmup, "start", lambda: order.append("warmup") or threading.Event())

    with client_for(tmp_path, monkeypatch) as client:
        assert order == ["hydrate", "warmup"]
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


def test_health_waits_for_a_slow_hydration(tmp_path, monkeypatch):
    started, release, entered = threading.Event(), threading.Event(), threading.Event()
    monkeypatch.setenv("B3LAB_WARM_CACHES", "1")

    def hydrate():
        started.set()
        release.wait(10)
        return summary()

    monkeypatch.setattr(snapshot, "hydrate_configured", hydrate)
    monkeypatch.setattr(warmup, "start", lambda: threading.Event())
    client = client_for(tmp_path, monkeypatch)

    def boot():
        with client:
            entered.set()

    thread = threading.Thread(target=boot, daemon=True)
    thread.start()
    try:
        assert started.wait(10)
        assert not entered.wait(0.25)
    finally:
        release.set()
        thread.join(10)
    assert entered.is_set()


@pytest.mark.parametrize("failure", ["timeout", "error"])
def test_boot_survives_a_broken_snapshot(tmp_path, monkeypatch, failure):
    release = threading.Event()
    warmed = []

    def hydrate():
        if failure == "error":
            raise RuntimeError("snapshot exploded")
        release.wait(5)
        return summary()

    monkeypatch.setenv("B3LAB_WARM_CACHES", "1")
    monkeypatch.setattr(api_module, "snapshot_hydration_timeout", lambda: 0.05)
    monkeypatch.setattr(snapshot, "hydrate_configured", hydrate)
    monkeypatch.setattr(warmup, "start", lambda: warmed.append("warmup") or threading.Event())

    try:
        with client_for(tmp_path, monkeypatch) as client:
            response = client.get("/health")
    finally:
        release.set()

    assert warmed == ["warmup"]
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


def test_boot_does_no_snapshot_work_when_warming_is_disabled(tmp_path, monkeypatch):
    monkeypatch.delenv("B3LAB_WARM_CACHES", raising=False)
    monkeypatch.delenv("B3LAB_SNAPSHOT_URL", raising=False)
    local = tmp_path / "market-cache.json.gz"
    monkeypatch.setenv("B3LAB_SNAPSHOT_PATH", str(local))

    def unexpected(*_args, **_kwargs):
        raise AssertionError("boot must not touch snapshots while warm-up is disabled")

    monkeypatch.setattr(snapshot, "hydrate_configured", unexpected)
    monkeypatch.setattr(warmup, "start", unexpected)

    with client_for(tmp_path, monkeypatch) as client:
        assert client.get("/health").status_code == 200
    assert not local.exists()


# --- Warm-up loop ----------------------------------------------------------


def test_warmup_persists_the_local_snapshot_after_every_pass(monkeypatch, tmp_path):
    destination = tmp_path / ".cache" / "market-cache.json.gz"
    monkeypatch.setenv("B3LAB_SNAPSHOT_PATH", str(destination))
    passes = []
    monkeypatch.setattr(warmup, "warm", lambda: passes.append("warm"))
    saved = []
    monkeypatch.setattr(
        snapshot,
        "save_snapshot_file",
        lambda path, **_kwargs: saved.append(Path(path)) or {"exported": ["selic"], "missing": [], "size_bytes": 128, "written": True},
    )
    monkeypatch.setattr(warmup, "in_session", lambda now: True)

    warmup.run(Stopping(1))

    assert passes == ["warm", "warm"]
    assert saved == [destination, destination]


def test_warmup_skips_persistence_without_a_configured_path(monkeypatch):
    monkeypatch.delenv("B3LAB_SNAPSHOT_PATH", raising=False)
    monkeypatch.setattr(warmup, "warm", lambda: None)

    def unexpected(*_args, **_kwargs):
        raise AssertionError("no snapshot should be written without B3LAB_SNAPSHOT_PATH")

    monkeypatch.setattr(snapshot, "save_snapshot_file", unexpected)

    warmup.run(Stopping(0))


def test_a_disk_error_never_kills_the_warmup_loop(monkeypatch, tmp_path):
    monkeypatch.setenv("B3LAB_SNAPSHOT_PATH", str(tmp_path / "market-cache.json.gz"))
    monkeypatch.setattr(warmup, "warm", lambda: None)

    def broken(_path, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(snapshot, "save_snapshot_file", broken)

    warmup.run(Stopping(1))


# --- Launcher --------------------------------------------------------------


def launch(monkeypatch, tmp_path, *arguments):
    next_cli = tmp_path / "frontend/node_modules/.bin/next"
    next_cli.parent.mkdir(parents=True, exist_ok=True)
    next_cli.touch()
    (tmp_path / "frontend/node_modules/next").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(run, "announce_ready", lambda *_args: None)
    monkeypatch.setattr(run, "shutdown", lambda *_args: None)
    captured = {}

    def supervise(managed, environment, stopping):
        captured.update(environment)

    monkeypatch.setattr(run, "supervise", supervise)
    monkeypatch.setattr(sys, "argv", ["run.py", *arguments])
    assert run.main() == 0
    return captured


def test_launcher_points_at_the_published_snapshot(monkeypatch, tmp_path):
    monkeypatch.delenv("B3LAB_SNAPSHOT_URL", raising=False)
    monkeypatch.delenv("B3LAB_SNAPSHOT_PATH", raising=False)

    environment = launch(monkeypatch, tmp_path)

    assert run.DEFAULT_SNAPSHOT_URL == SNAPSHOT_URL
    assert environment["B3LAB_SNAPSHOT_URL"] == SNAPSHOT_URL
    assert environment["B3LAB_SNAPSHOT_PATH"] == str(tmp_path / ".cache" / "market-cache.json.gz")


def test_launcher_keeps_an_explicit_snapshot_url(monkeypatch, tmp_path):
    monkeypatch.setenv("B3LAB_SNAPSHOT_URL", "")

    environment = launch(monkeypatch, tmp_path)

    assert environment["B3LAB_SNAPSHOT_URL"] == ""


def test_production_uses_the_remote_snapshot_without_a_local_file(monkeypatch, tmp_path):
    monkeypatch.delenv("B3LAB_SNAPSHOT_URL", raising=False)
    monkeypatch.delenv("B3LAB_SNAPSHOT_PATH", raising=False)

    environment = launch(monkeypatch, tmp_path, "--production")

    assert environment["B3LAB_SNAPSHOT_URL"] == SNAPSHOT_URL
    assert "B3LAB_SNAPSHOT_PATH" not in environment


def test_default_hydration_timeout_matches_five_second_budget(monkeypatch):
    monkeypatch.delenv("B3LAB_SNAPSHOT_TIMEOUT", raising=False)
    assert api_module.snapshot_hydration_timeout() == 5.0


def test_timed_out_hydration_worker_never_overwrites_fresher_live_value(monkeypatch, tmp_path):
    import time
    from utils import cache
    from utils.portfolio_data import get_selic_rate

    cache.clear_all()
    monkeypatch.setenv("B3LAB_WARM_CACHES", "1")
    monkeypatch.setenv("B3LAB_SNAPSHOT_TIMEOUT", "0.05")
    monkeypatch.setattr(warmup, "start", lambda: threading.Event())

    gate = threading.Event()
    worker_done = threading.Event()
    stale_time = time.time() - 3600
    raw = snapshot.dumps_snapshot({
        "schema_version": snapshot.SCHEMA_VERSION,
        "generated_at": stale_time,
        "entries": {"selic": {"fetched_at": stale_time, "args": [], "data": 0.0001}},
    })

    def slow_hydrate(*, cancel=None):
        gate.wait(5)
        try:
            return snapshot.hydrate_snapshot_bytes(raw, cancel=cancel)
        finally:
            worker_done.set()

    monkeypatch.setattr(snapshot, "hydrate_configured", slow_hydrate)

    with client_for(tmp_path, monkeypatch) as client:
        assert client.get("/health").status_code == 200
        # Live fetch populates a fresher value after timeout
        assert get_selic_rate.seed(0.00055, fetched_at=time.time()) is True
        gate.set()
        assert worker_done.wait(5)
        assert get_selic_rate.peek()[0] == pytest.approx(0.00055)


def test_timed_out_worker_paused_inside_seed_never_populates_empty_key(monkeypatch, tmp_path):
    import copy
    import time
    from utils import cache
    from utils.portfolio_data import get_selic_rate

    cache.clear_all()
    monkeypatch.setenv("B3LAB_WARM_CACHES", "1")
    monkeypatch.setenv("B3LAB_SNAPSHOT_TIMEOUT", "0.05")
    monkeypatch.setattr(warmup, "start", lambda: threading.Event())

    in_copy = threading.Event()
    release_copy = threading.Event()
    worker_done = threading.Event()
    real_deepcopy = copy.deepcopy

    def slow_deepcopy(value, *args, **kwargs):
        if value == 0.000123:
            in_copy.set()
            release_copy.wait(5)
        return real_deepcopy(value, *args, **kwargs)

    monkeypatch.setattr(cache.copy, "deepcopy", slow_deepcopy)

    raw = snapshot.dumps_snapshot({
        "schema_version": snapshot.SCHEMA_VERSION,
        "generated_at": time.time() - 60,
        "entries": {"selic": {"fetched_at": time.time() - 60, "args": [], "data": 0.000123}},
    })

    def hydrate_with_pause(*, cancel=None):
        try:
            return snapshot.hydrate_snapshot_bytes(raw, cancel=cancel)
        finally:
            worker_done.set()

    monkeypatch.setattr(snapshot, "hydrate_configured", hydrate_with_pause)

    with client_for(tmp_path, monkeypatch) as client:
        assert in_copy.wait(5)
        assert client.get("/health").status_code == 200
        release_copy.set()
        assert worker_done.wait(5)
        assert get_selic_rate.peek() is None


def test_hydration_cancellation_serializes_set_and_commit():
    from utils import cache
    from utils.portfolio_data import get_selic_rate

    cache.clear_all()
    gate = api_module._HydrationCancellation()
    in_action = threading.Event()
    release_action = threading.Event()
    original_commit = gate.commit
    cancel_returned = threading.Event()

    def tracked_commit(action):
        def paused_action():
            in_action.set()
            release_action.wait(5)
            return action()

        # Delegate directly to the real production commit() without touching gate._lock here.
        return original_commit(paused_action)

    gate.commit = tracked_commit

    worker = threading.Thread(
        target=lambda: get_selic_rate.seed(0.00042, fetched_at=1_700_000_000.0, max_age=10**12, cancel=gate),
    )
    worker.start()
    assert in_action.wait(5)

    canceller = threading.Thread(target=lambda: (gate.set(), cancel_returned.set()))
    canceller.start()
    # Production commit() must hold the lock so gate.set() cannot return until paused_action finishes.
    assert not cancel_returned.wait(0.05)
    release_action.set()
    worker.join(5)
    canceller.join(5)
    assert cancel_returned.is_set()
    # Once cancelled, no further seed can commit.
    cache.clear_all()
    assert get_selic_rate.seed(0.00042, fetched_at=1_700_000_000.0, max_age=10**12, cancel=gate) is False
    assert get_selic_rate.peek() is None
