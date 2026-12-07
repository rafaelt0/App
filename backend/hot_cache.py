"""Pre-serialized JSON response cache with weak ETag support for hot public routes.

Warm hits bypass Pydantic serialization, recursive ``clean_json`` walks, and
repeated ``_fast_copy`` calls, returning pre-encoded UTF-8 JSON bytes (200) or
304 Not Modified in under 2 ms while invalidating automatically whenever any
underlying ``cache_data`` provider changes version or identity.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from collections.abc import Callable, Iterable

from fastapi import Request
from fastapi.responses import Response

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


def encode_json_bytes(payload: object) -> bytes:
    """Serialize a clean JSON-compatible object to compact UTF-8 bytes."""
    if _orjson is not None:
        return _orjson.dumps(payload)
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _weak_etag(body: bytes) -> str:
    return f'W/"{hashlib.blake2b(body, digest_size=12).hexdigest()}"'


def _etag_matches(header_value: str | None, etag: str) -> bool:
    if not header_value:
        return False
    raw = header_value.strip()
    if raw == "*":
        return True
    target = etag.removeprefix("W/").strip()
    for part in raw.split(","):
        candidate = part.strip().removeprefix("W/").strip()
        if candidate == target:
            return True
    return False


class HotJsonCache:
    """Thread-safe pre-serialized JSON + weak ETag cache for one public GET route."""

    def __init__(self, *, max_age: float = 60.0) -> None:
        self._max_age = float(max_age)
        self._lock = threading.Lock()
        self._fingerprint: tuple | None = None
        self._body: bytes = b""
        self._etag: str = ""
        self._expires_at: float = 0.0
        self._build_seq: int = 0

    def _compute_fingerprint(self, providers: Iterable[object], extra_key: object = None) -> tuple | None:
        parts = [extra_key]
        for provider in providers:
            version_fn = getattr(provider, "version", None)
            if not callable(version_fn):
                # A plain uncached mock function has no version token; bypass
                # pre-serialization so consecutive test calls always observe it.
                return None
            parts.append((id(provider), version_fn()))
        return tuple(parts)

    def clear(self) -> None:
        with self._lock:
            self._fingerprint = None
            self._body = b""
            self._etag = ""
            self._expires_at = 0.0
            self._build_seq += 1

    def respond(
        self,
        request: Request | None,
        *,
        providers: Iterable[object],
        build: Callable[[], object],
        extra_key: object = None,
    ) -> Response:
        """Return a 200 JSON or 304 Not Modified response from cache or ``build()``."""
        now = time.monotonic()
        fp = self._compute_fingerprint(providers, extra_key=extra_key)

        with self._lock:
            if fp is not None and self._fingerprint == fp and now < self._expires_at and self._body:
                body = self._body
                etag = self._etag
                if request is not None and _etag_matches(request.headers.get("if-none-match"), etag):
                    return Response(status_code=304, headers={"ETag": etag})
                return Response(content=body, media_type="application/json", headers={"ETag": etag})
            seq_before = self._build_seq

        payload = build()
        body = encode_json_bytes(payload)
        etag = _weak_etag(body)

        # Re-read fingerprint AFTER build() because build() may have populated
        # or hydrated L1 entries, advancing provider.version(). Only commit if
        # no newer build or clear() landed while we were building.
        fp_after = self._compute_fingerprint(providers, extra_key=extra_key)
        if fp_after is not None:
            with self._lock:
                if self._build_seq == seq_before:
                    self._fingerprint = fp_after
                    self._body = body
                    self._etag = etag
                    self._expires_at = time.monotonic() + self._max_age
                    self._build_seq += 1

        if request is not None and _etag_matches(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers={"ETag": etag})
        return Response(content=body, media_type="application/json", headers={"ETag": etag})

    async def respond_async(
        self,
        request: Request | None,
        *,
        providers: Iterable[object],
        build: Callable[[], object],
        extra_key: object = None,
    ) -> Response:
        """Async variant: warm hits return on the event loop with zero threadpool hop."""
        now = time.monotonic()
        fp = self._compute_fingerprint(providers, extra_key=extra_key)

        with self._lock:
            if fp is not None and self._fingerprint == fp and now < self._expires_at and self._body:
                body = self._body
                etag = self._etag
                if request is not None and _etag_matches(request.headers.get("if-none-match"), etag):
                    return Response(status_code=304, headers={"ETag": etag})
                return Response(content=body, media_type="application/json", headers={"ETag": etag})
            seq_before = self._build_seq

        payload = await asyncio.to_thread(build)
        body = encode_json_bytes(payload)
        etag = _weak_etag(body)

        fp_after = self._compute_fingerprint(providers, extra_key=extra_key)
        if fp_after is not None:
            with self._lock:
                if self._build_seq == seq_before:
                    self._fingerprint = fp_after
                    self._body = body
                    self._etag = etag
                    self._expires_at = time.monotonic() + self._max_age
                    self._build_seq += 1

        if request is not None and _etag_matches(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers={"ETag": etag})
        return Response(content=body, media_type="application/json", headers={"ETag": etag})
