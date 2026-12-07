"""Thread-safe pooled HTTP transport shared by every provider.

Each worker thread owns one :class:`requests.Session`, so concurrent threads
never share a cookie jar or session state, while every session keeps a
keep-alive ``HTTPAdapter`` pool that reuses TCP+TLS connections across calls.

The single test seam is :func:`http_get`: tests monkeypatch
``utils.http_client.http_get`` to keep the network out of the suite.
"""

from __future__ import annotations

import threading
import weakref
from typing import Any, Mapping

import requests
from requests.adapters import HTTPAdapter
from requests.sessions import Session as PooledSession

# One pooled connection per concurrent request, with a generous ceiling for
# bursty warmup/provider fan-out.
POOL_CONNECTIONS = 32
POOL_MAXSIZE = 64
# Failures are surfaced to callers (and their own fallback path); the adapter
# must not transparently replay POST/GET requests behind their back.
MAX_RETRIES = 0
DEFAULT_TIMEOUT = 10
DEFAULT_USER_AGENT = f"B3Lab/1.0 (python-requests {requests.__version__})"
DEFAULT_HEADERS = {
    "User-Agent": DEFAULT_USER_AGENT,
    "Accept-Encoding": "gzip, deflate",
}

# Reentrant: a finalizer for an exited thread can run inside a GC triggered
# while get_session() already holds the lock.
_lock = threading.RLock()
_local = threading.local()
# Only weak references: a worker thread's session is owned by its thread-local
# slot (and the finalizer that closes it when the thread dies), never by this
# registry, so exited threads cannot pin sockets open forever.
_registry: weakref.WeakSet[requests.Session] = weakref.WeakSet()
# Per-session finalizers, keyed by ``id(session)`` so this map never owns a
# session as a key. They are detached by close_sessions() and removed by the
# callback when the owning thread is collected.
_finalizers: dict[int, weakref.finalize] = {}
# Bumped by close_sessions(); thread-local sessions from an older generation are
# rebuilt instead of being handed out after teardown.
_generation = 0


def _close_and_discard(session: requests.Session) -> None:
    """Close a dead worker thread's pooled session and drop it from the registry."""
    try:
        session.close()
    except Exception:  # pragma: no cover - a closing adapter must not raise here
        pass
    try:
        with _lock:
            _registry.discard(session)
            _finalizers.pop(id(session), None)
    except Exception:  # pragma: no cover - interpreter shutdown may clear locks
        pass


def _build_session() -> requests.Session:
    """Create one pooled session with keep-alive, compression, and no retries.

    ``PooledSession`` is bound at import time so Fundamentus' temporary
    ``requests_cache.enabled()`` patch of ``requests.Session`` cannot turn the
    shared transport into a cached session.
    """
    session = PooledSession()
    adapter = HTTPAdapter(
        pool_connections=POOL_CONNECTIONS,
        pool_maxsize=POOL_MAXSIZE,
        max_retries=MAX_RETRIES,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(DEFAULT_HEADERS)
    return session


def get_session() -> requests.Session:
    """Return the current thread's pooled session, creating it on first use."""
    state = getattr(_local, "session_state", None)
    if state is not None and state[0] == _generation:
        return state[1]

    with _lock:
        state = getattr(_local, "session_state", None)
        if state is not None and state[0] == _generation:
            return state[1]

        session = _build_session()
        _local.session_state = (_generation, session)
        _registry.add(session)
        # Tying the finalizer to the thread (rather than storing the session in
        # a strong registry) means a worker that exits closes its socket pool
        # and its session is collected instead of living for the process.
        _finalizers[id(session)] = weakref.finalize(
            threading.current_thread(), _close_and_discard, session
        )
        return session


def close_sessions() -> None:
    """Close every pooled session created by this process.

    Threads keep running: their next :func:`get_session` call builds a fresh
    session from the new generation. Sessions whose owning thread already exited
    were closed by their finalizer and are no longer in the weak registry.
    """
    global _generation
    with _lock:
        _generation += 1
        sessions = list(_registry)
        _registry.clear()
        finalizers = [_finalizers.pop(id(session), None) for session in sessions]
    if getattr(_local, "session_state", None) is not None:
        del _local.session_state
    for finalizer in finalizers:
        if finalizer is not None:
            finalizer.detach()
    for session in sessions:
        session.close()


def http_get(
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float | tuple[float, float] = DEFAULT_TIMEOUT,
    stream: bool = False,
) -> requests.Response:
    """GET ``url`` through the pooled session and raise on non-2xx responses.

    Per-call ``headers`` override the session defaults (for example, a provider
    that needs its own ``User-Agent``).
    """
    merged_headers = dict(DEFAULT_HEADERS)
    if headers:
        merged_headers.update(headers)
    response = get_session().get(
        url,
        params=params,
        headers=merged_headers,
        timeout=timeout,
        stream=stream,
    )
    response.raise_for_status()
    return response
