"""Process-wide pacing for Google News, after cache lookups."""
import email.utils
import threading
import time
import urllib.error

import requests


def retry_after(headers, default):
    """Parse either Retry-After format, converting wall time to a delay once."""
    value = str((headers or {}).get("Retry-After", "")).strip()
    try:
        if value.isascii() and value.isdigit():
            return int(value)
        stamp = email.utils.parsedate_to_datetime(value)
        if stamp.tzinfo is not None:
            return max(0, stamp.timestamp() - time.time())
    except (ValueError, TypeError, OverflowError, OSError):
        pass
    return default


class NewsLimit:
    """Space starts without serializing downloads. Never queue behind a long 429."""

    def __init__(self, interval=0):
        self.interval = interval
        self._lock = threading.Lock()
        self._next = self._blocked_until = 0.0
        self._backoff = 0.0

    def _admit(self):
        queued = time.monotonic()
        while True:
            with self._lock:
                now = time.monotonic()
                start = max(self._next, self._blocked_until)
                if start <= now:
                    # Stagger workers resuming after a throttle, too.
                    recovering = self._backoff and now < self._blocked_until + 5
                    self._next = now + (max(self.interval, 0.1) if recovering else self.interval)
                    return
                if self._blocked_until - queued > 1:
                    raise ConnectionError("Google News HTTP 429 cooldown")
                if start - queued > 8:
                    raise ConnectionError("Google News request queue full")
            time.sleep(start - now)

    def _throttle(self, headers):
        with self._lock:
            now = time.monotonic()
            # Concurrent failures from the same burst count as one event.
            if now >= self._blocked_until:
                self._backoff = (min(8, self._backoff * 2)
                                 if self._backoff and now < self._blocked_until + 30 else 0.5)
            delay = retry_after(headers, default=self._backoff)
            self._blocked_until = max(self._blocked_until, now + delay)

    def limited_since(self, started):
        with self._lock:
            return self._blocked_until > started

    def call(self, fetch, *args, retries=0, **kwargs):
        for attempt in range(retries + 1):
            self._admit()
            try:
                return fetch(*args, **kwargs)
            except (urllib.error.HTTPError, requests.HTTPError) as exc:
                response = exc if isinstance(exc, urllib.error.HTTPError) else exc.response
                throttled = getattr(response, "status_code", None) == 429 or getattr(response, "code", None) == 429
                if throttled:
                    self._throttle(getattr(response, "headers", None))
                    if attempt < retries:
                        continue
                raise


# Article resolution is optional. Its quota must not block headline searches.
# Short 429 cooldowns are retried once by callers; long ones fail fast so they
# can never consume an entire request budget.
google_rss = NewsLimit()
google_articles = NewsLimit()
