"""SQLite initialization, session write throttling, and session hydration locality."""

import hashlib
import threading
import time

import pytest

from backend import state
from utils import db


@pytest.fixture
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_DB", str(tmp_path / "state.sqlite"))
    monkeypatch.setattr(state, "_states", {})
    monkeypatch.setattr(state, "_creating", {})
    monkeypatch.setattr(state, "_session_schema", {})
    monkeypatch.setattr(state, "_session_cleanup_at", {})
    return state


def _expiry(digest):
    with db._conn() as connection:
        return connection.execute(
            "SELECT expires_at FROM browser_sessions WHERE token_hash = ?", (digest,)
        ).fetchone()[0]


def test_sliding_session_expiry_is_written_at_most_once_an_hour(isolated_state):
    ctx, token = state.resolve_session(None)
    state.release_session(ctx)
    digest = hashlib.sha256(token.encode()).hexdigest()
    created = _expiry(digest)

    again, issued = state.resolve_session(token)
    state.release_session(again)
    assert issued is None
    assert _expiry(digest) == created, "a fresh session must not take a write lock just to slide"

    with db._conn() as connection:
        connection.execute(
            "UPDATE browser_sessions SET expires_at = ? WHERE token_hash = ?",
            (time.time() + state._SESSION_LIFETIME - 5400, digest),
        )
    slid, _ = state.resolve_session(token)
    state.release_session(slid)
    assert _expiry(digest) > time.time() + state._SESSION_LIFETIME - 120


def test_expired_session_cleanup_is_throttled_per_database(isolated_state):
    ctx, _ = state.resolve_session(None)
    state.release_session(ctx)
    digest = "f" * 64
    with db._conn() as connection:
        connection.execute("INSERT INTO browser_sessions VALUES (?, ?, ?)", (digest, "expired", time.time() - 10))

    again, _ = state.resolve_session(None)
    state.release_session(again)
    with db._conn() as connection:
        kept = connection.execute("SELECT 1 FROM browser_sessions WHERE token_hash = ?", (digest,)).fetchone()
    assert kept is not None, "read-only requests must not prune expired rows on every call"

    state._session_cleanup_at.clear()
    later, _ = state.resolve_session(None)
    state.release_session(later)
    with db._conn() as connection:
        assert connection.execute("SELECT 1 FROM browser_sessions WHERE token_hash = ?", (digest,)).fetchone() is None


def test_browser_session_schema_runs_once_per_database_file(isolated_state, monkeypatch):
    calls = []
    original = state._create_session_table
    monkeypatch.setattr(state, "_create_session_table", lambda connection: (calls.append(1), original(connection))[1])

    first, _ = state.resolve_session(None)
    second, _ = state.resolve_session(None)
    state.release_session(first)
    state.release_session(second)
    assert calls == [1]


def test_restored_selection_is_hydrated_outside_the_registry_lock(isolated_state, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def slow_portfolio_get(uid):
        entered.set()
        assert release.wait(5)
        return [], {}

    monkeypatch.setattr(db, "portfolio_get", slow_portfolio_get)
    resolved = {}

    def resolve():
        resolved["ctx"], resolved["token"] = state.resolve_session(None)

    worker = threading.Thread(target=resolve)
    worker.start()
    try:
        assert entered.wait(5)
        acquired = state._states_lock.acquire(blocking=False)
        assert acquired, "database hydration must not hold the session registry lock"
        state._states_lock.release()
    finally:
        release.set()
        worker.join(10)

    assert not worker.is_alive()
    assert resolved["ctx"].uid
    state.release_session(resolved["ctx"])


def test_concurrent_first_requests_hydrate_a_single_state(isolated_state, monkeypatch):
    owner, token = state.resolve_session(None)
    state.release_session(owner)
    state._states.clear()
    calls = []

    def slow_portfolio_get(uid):
        calls.append(uid)
        time.sleep(0.05)
        return [], {}

    monkeypatch.setattr(db, "portfolio_get", slow_portfolio_get)
    barrier = threading.Barrier(2)
    resolved = []

    def resolve():
        barrier.wait()
        ctx, issued = state.resolve_session(token)
        resolved.append((ctx, issued))

    workers = [threading.Thread(target=resolve) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(10)

    assert all(not worker.is_alive() for worker in workers)
    assert len(resolved) == 2 and resolved[0][0] is resolved[1][0]
    assert all(issued is None for _, issued in resolved)
    assert calls == [owner.uid], "concurrent first requests must hydrate the owner only once"
    state.release_session(resolved[0][0])
    state.release_session(resolved[1][0])
