import email.utils
import gzip
from types import SimpleNamespace
import urllib.error

import pytest
import requests

from utils import institutional_targets as targets, news, provider_limits as limits


def test_retry_after_handles_delta_date_and_invalid_headers(monkeypatch):
    monkeypatch.setattr(limits.time, "time", lambda: 100)
    for value, expected in [
        ("3", 3), ("0", 0), ("-1", 5), ("oops", 5),
        (email.utils.formatdate(110, usegmt=True), 10),
        (email.utils.formatdate(80, usegmt=True), 0),
    ]:
        assert limits.retry_after({"Retry-After": value}, default=5) == expected


@pytest.mark.parametrize("transport", ["requests", "urllib"])
def test_throttle_blocks_sibling_calls_then_recovers(monkeypatch, transport):
    clock = SimpleNamespace(monotonic=lambda: now, sleep=lambda _: pytest.fail("unexpected wait"))
    monkeypatch.setattr(limits, "time", clock)
    now = 10
    gate = limits.NewsLimit()
    headers = {"Retry-After": "3"}

    def throttled():
        if transport == "requests":
            raise requests.HTTPError(response=SimpleNamespace(status_code=429, headers=headers))
        raise urllib.error.HTTPError("https://news.google.com", 429, "", headers, None)

    with pytest.raises((urllib.error.HTTPError, requests.HTTPError)):
        gate.call(throttled)
    now = 11
    with pytest.raises(ConnectionError, match="429"):
        gate.call(pytest.fail)
    assert limits.NewsLimit().call(lambda: "independent") == "independent"
    now = 13
    assert gate.call(lambda: "recovered") == "recovered"


def test_queued_feed_checks_cooldown_again_before_network(monkeypatch):
    gate = limits.NewsLimit(interval=0.075)
    now = 10
    def sleep(delay):
        nonlocal now
        assert delay == pytest.approx(0.075)
        now += delay
        gate._blocked_until = now + 5

    monkeypatch.setattr(limits, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    gate.call(lambda: None)
    with pytest.raises(ConnectionError, match="429"):
        gate.call(pytest.fail)


def test_compressed_rss_is_bounded(monkeypatch):
    class Response:
        headers = {"Content-Encoding": "gzip"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, size):
            return gzip.compress(body)[:size]

    monkeypatch.setattr(targets, "google_rss", limits.NewsLimit())
    monkeypatch.setattr(targets.urllib.request, "urlopen", lambda *a, **kw: Response())
    body = b"<rss/>"
    assert targets._fetch_google_news_rss("test") == body
    body = b"x" * (2 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="oversized"):
        targets._fetch_google_news_rss("test")


def test_failed_google_link_is_retryable(monkeypatch):
    link = "https://news.google.com/rss/articles/CBMi12345678901234567890"
    calls = []
    def fail(*a, **kw):
        calls.append(1)
        raise TimeoutError

    news.resolve_google_news_url.clear(link, include_l2=True)
    monkeypatch.setattr(news, "_google_news_request", fail)
    assert news.resolve_google_news_url(link) == ""
    assert news.resolve_google_news_url(link) == ""
    assert len(calls) == 2


def test_article_throttle_preserves_headlines_without_caching_partial_evidence(monkeypatch):
    monkeypatch.setattr(targets, "_fetch_google_news_rss_cached", lambda *a: b"<rss/>")
    monkeypatch.setattr(targets, "_parse_rss_institutional_targets", lambda *a, **kw: [{"headline": "XP"}])
    monkeypatch.setenv("B3LAB_TARGET_BODY_FETCH", "1")
    monkeypatch.setattr(targets.google_articles, "limited_since", lambda start: True)
    result = targets._fetch_institutional_targets_cached.__wrapped__("WEGE3")
    assert result == [{"headline": "XP"}]
    assert not targets._cacheable_evidence(result)
    assert not isinstance(result, targets._Uncacheable)


def test_missing_retry_after_staggers_recovery_and_backs_off_by_wave(monkeypatch):
    now = 100
    waits = []

    def sleep(delay):
        nonlocal now
        now += delay
        waits.append(delay)

    monkeypatch.setattr(limits, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    gate = limits.NewsLimit()
    gate._throttle({})
    gate._throttle({})
    gate.call(lambda: None)
    gate.call(lambda: None)
    gate._throttle({})
    gate.call(lambda: None)
    assert waits == pytest.approx([0.5, 0.1, 1])
    gate._throttle({})
    with pytest.raises(ConnectionError, match="429"):
        gate.call(pytest.fail)


def test_call_retries_one_rate_limit_after_short_cooldown(monkeypatch):
    now = 10
    waits = []

    def sleep(delay):
        nonlocal now
        now += delay
        waits.append(delay)

    monkeypatch.setattr(limits, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    gate = limits.NewsLimit()
    calls = []

    def fetch():
        calls.append(1)
        if len(calls) == 1:
            raise requests.HTTPError(response=SimpleNamespace(status_code=429, headers={}))
        return "ok"

    assert gate.call(fetch, retries=1) == "ok"
    assert len(calls) == 2
    assert waits == pytest.approx([0.5])


def test_call_does_not_wait_for_long_retry_after_or_retry_other_errors(monkeypatch):
    now = 10

    def sleep(delay):
        pytest.fail(f"unexpected wait of {delay}")

    monkeypatch.setattr(limits, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    gate = limits.NewsLimit()
    calls = []

    def throttled():
        calls.append(1)
        raise requests.HTTPError(response=SimpleNamespace(status_code=429, headers={"Retry-After": "30"}))

    with pytest.raises(ConnectionError, match="429"):
        gate.call(throttled, retries=1)
    assert len(calls) == 1

    gate = limits.NewsLimit()

    def bad_request():
        calls.append(2)
        raise requests.HTTPError(response=SimpleNamespace(status_code=400, headers={}))

    with pytest.raises(requests.HTTPError):
        gate.call(bad_request, retries=1)
    assert calls.count(2) == 1


def test_rss_fetch_retries_one_429_after_short_cooldown(monkeypatch):
    now = 100
    waits = []

    def sleep(delay):
        nonlocal now
        now += delay
        waits.append(delay)

    monkeypatch.setattr(limits, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    monkeypatch.setattr(targets, "google_rss", limits.NewsLimit())
    calls = []

    class Response:
        headers = {"Content-Encoding": ""}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, size):
            return b"<rss/>"

    def urlopen(request, *, timeout, context):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError(request.full_url, 429, "", {}, None)
        return Response()

    monkeypatch.setattr(targets.urllib.request, "urlopen", urlopen)
    assert targets._fetch_google_news_rss("test") == b"<rss/>"
    assert len(calls) == 2
    assert waits == pytest.approx([0.5])
