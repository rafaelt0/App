"""Thread-safe pooled HTTP transport shared by every provider.

Non-streaming GET requests use a process-wide, thread-safe HTTP/2 multiplexed
:class:`httpx.Client` (when ``httpx`` and ``h2`` are installed), allowing
concurrent Yahoo/BCB/provider requests to share a single pre-warmed TLS
connection instead of opening N parallel TCP+TLS handshakes.

Streaming requests and callers that need a :class:`requests.Session` (for
example ``get_session()``) continue to use per-thread pooled
``requests.Session`` instances with keep-alive ``HTTPAdapter`` pools.

The single test seam is :func:`http_get`: tests monkeypatch
``utils.http_client.http_get`` to keep the network out of the suite.
"""

from __future__ import annotations

import logging
import threading
import weakref
from typing import Any, Iterable, Mapping

import requests
from requests.adapters import HTTPAdapter
from requests.sessions import Session as PooledSession

try:
    import h2 as _h2  # noqa: F401
    import httpx as _httpx

    HTTP2_AVAILABLE = True
except ImportError:
    _httpx = None
    HTTP2_AVAILABLE = False

logger = logging.getLogger(__name__)

# One pooled connection per concurrent request, with a generous ceiling for
# bursty warmup/provider fan-out.
POOL_CONNECTIONS = 32
POOL_MAXSIZE = 64
H2_KEEPALIVE_EXPIRY = 60.0
# Failures are surfaced to callers (and their own fallback path); the adapter
# must not transparently replay POST/GET requests behind their back.
MAX_RETRIES = 0
DEFAULT_TIMEOUT = 10
DEFAULT_USER_AGENT = f"B3Lab/1.0 (python-requests {requests.__version__})"
DEFAULT_HEADERS = {
    "User-Agent": DEFAULT_USER_AGENT,
    "Accept-Encoding": "gzip, deflate",
}
YAHOO_PREWARM_URLS = (
    "https://query2.finance.yahoo.com/v1/test/getcrumb",
    "https://query1.finance.yahoo.com/v1/test/getcrumb",
)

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

# Process-wide HTTP/2 multiplexed client (thread-safe via httpcore's pool lock).
_h2_lock = threading.Lock()
_h2_client: Any = None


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


def _build_h2_client():
    """Create the process-wide HTTP/2 multiplexed httpx client."""
    if not HTTP2_AVAILABLE or _httpx is None:
        return None
    limits = _httpx.Limits(
        max_connections=POOL_MAXSIZE,
        max_keepalive_connections=POOL_CONNECTIONS,
        keepalive_expiry=H2_KEEPALIVE_EXPIRY,
    )
    return _httpx.Client(
        http2=True,
        headers=DEFAULT_HEADERS,
        limits=limits,
        follow_redirects=True,
        timeout=DEFAULT_TIMEOUT,
    )


def get_h2_client():
    """Return the shared HTTP/2 multiplexed client, or ``None`` if unavailable."""
    global _h2_client
    client = _h2_client
    if client is not None:
        return client
    if not HTTP2_AVAILABLE:
        return None
    with _h2_lock:
        if _h2_client is None:
            _h2_client = _build_h2_client()
        return _h2_client


def close_h2_client() -> None:
    """Close the shared HTTP/2 client so the next call builds a fresh pool."""
    global _h2_client
    with _h2_lock:
        client = _h2_client
        _h2_client = None
    if client is not None:
        try:
            client.close()
        except Exception:
            pass


def close_sessions() -> None:
    """Close every pooled session and the shared HTTP/2 client.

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
    close_h2_client()


def prewarm_hosts(
    urls: Iterable[str] = YAHOO_PREWARM_URLS,
    *,
    timeout: float = 3.0,
) -> dict[str, bool]:
    """Open keep-alive HTTP/2 TLS connections to upstream hosts at boot.

    Any HTTP status (even 401/404) proves the TCP+TLS+H2 handshake completed
    and the connection is now warm in the shared pool. Network errors are
    swallowed and reported as ``False`` so boot never blocks or fails.
    """
    results: dict[str, bool] = {}
    client = get_h2_client()
    for url in urls:
        ok = False
        try:
            if client is not None:
                client.head(url, timeout=timeout)
                ok = True
            else:
                get_session().head(url, timeout=timeout)
                ok = True
        except Exception as exc:
            logger.debug("Pre-warm for %s skipped: %s", url, exc)
        results[url] = ok
    return results


_DEFAULT_GET_SESSION = get_session


def _httpx_timeout(timeout: float | tuple[float, float]):
    if isinstance(timeout, tuple) and len(timeout) == 2:
        connect, read = timeout
        return _httpx.Timeout(read, connect=connect)
    return timeout


def _merge_headers(
    base: Mapping[str, str],
    overrides: Mapping[str, str] | None,
) -> dict[str, str]:
    merged = dict(base)
    if not overrides:
        return merged
    lower_to_key = {key.lower(): key for key in merged}
    for key, value in overrides.items():
        existing = lower_to_key.get(key.lower())
        if existing is not None and existing != key:
            del merged[existing]
        merged[key] = value
        lower_to_key[key.lower()] = key
    return merged


def http_get(
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float | tuple[float, float] = DEFAULT_TIMEOUT,
    stream: bool = False,
    http2: bool = True,
):
    """GET ``url`` through the pooled transport and raise on non-2xx responses.

    Non-streaming calls use the shared HTTP/2 multiplexed ``httpx.Client`` when
    available (and when ``get_session`` has not been monkeypatched in tests),
    raising ``requests`` exceptions so every caller's error handling stays
    uniform. Streaming calls, HTTP/1.1-only providers and test overrides use the thread-local
    ``requests.Session``.
    """
    merged_headers = _merge_headers(DEFAULT_HEADERS, headers)

    if http2 and not stream and HTTP2_AVAILABLE and get_session is _DEFAULT_GET_SESSION:
        client = get_h2_client()
        if client is not None:
            try:
                response = client.get(
                    url,
                    params=params,
                    headers=merged_headers,
                    timeout=_httpx_timeout(timeout),
                )
                response.raise_for_status()
            except _httpx.HTTPStatusError as exc:
                raise requests.HTTPError(str(exc), response=exc.response) from exc
            except _httpx.TimeoutException as exc:
                raise requests.Timeout(str(exc)) from exc
            except _httpx.ConnectError as exc:
                raise requests.ConnectionError(str(exc)) from exc
            except _httpx.RequestError as exc:
                raise requests.RequestException(str(exc)) from exc
            return response

    response = get_session().get(
        url,
        params=params,
        headers=merged_headers,
        timeout=timeout,
        stream=stream,
    )
    response.raise_for_status()
    return response
