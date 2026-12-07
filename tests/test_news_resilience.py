"""Jev bounded concurrency, circuit breaker, cache TTL and RSS failure hygiene."""

import datetime as dt
import json
import threading
import time

import pandas as pd
import pytest
import requests

from backend import news
from backend.state import PortfolioSnapshot, SessionState
from utils import cache as cache_module

REAL_ARTICLE_TEXT_CACHE = news._cached_article_text


def portfolio(tickers):
    weights = {ticker: 1 / len(tickers) for ticker in tickers}
    return PortfolioSnapshot("portfolio-one", 0, tickers, weights, "manual",
                             pd.DataFrame(), pd.DataFrame(), 365, {})


def story(title, url, age_minutes=0):
    published = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=age_minutes)
    return {"title": title, "link": url, "date": published.strftime("%d/%m/%Y %H:%M UTC"),
            "published": published, "provider": "Publisher", "summary": ""}


def jev_response(positive=.6, negative=.1, neutral=.3):
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps({"answers": {"sentiment": {
        "type": "choice",
        "probabilities": {"POSITIVE": positive, "NEGATIVE": negative, "NEUTRAL": neutral},
    }}}).encode()
    return response


@pytest.fixture(autouse=True)
def clean_caches(monkeypatch):
    cached = (news._fetch_brazilian_news, news.get_brazilian_news, news._fetch_international_news,
              news.get_international_news, news._cached_article_text, news._cached_sentiment)
    for function in cached:
        function.clear()
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(news, "_cached_article_text", lambda url: "")
    yield
    for function in cached:
        function.clear()


def feeds_by_ticker(tickers):
    return {ticker: [story(f"{ticker} lucro", f"https://publisher.example/{ticker}")] for ticker in tickers}


def test_uncached_articles_classify_with_four_concurrent_jev_calls(monkeypatch):
    tickers = ["PETR4", "VALE3", "WEGE3", "ITUB4", "BBDC4", "ABEV3", "MGLU3", "RENT3"]
    feeds = feeds_by_ticker(tickers)
    monkeypatch.setenv("TYPESAFE_API_KEY", "server-secret")
    monkeypatch.setattr(news, "get_portfolio_news", lambda ticker: {"ok": True, "items": feeds[ticker]})

    gate = threading.Barrier(4, timeout=15)
    lock = threading.Lock()
    active, peak, calls = [0], [0], []

    def post(url, **kwargs):
        with lock:
            calls.append(url)
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        try:
            gate.wait()
        finally:
            with lock:
                active[0] -= 1
        return jev_response()

    monkeypatch.setattr(news.requests, "post", post)

    data = news.analyze_portfolio(SessionState("owner", selection=tickers), portfolio(tickers))

    assert len(calls) == len(tickers)
    assert peak[0] == 4
    assert all(article["is_jev"] for article in data["articles"])
    assert data["model"]["jev_count"] == len(tickers)


def test_tripped_breaker_stops_new_jev_calls_and_labels_the_lexicon(monkeypatch):
    tickers = ["PETR4", "VALE3", "WEGE3", "ITUB4", "BBDC4", "ABEV3", "MGLU3", "RENT3", "PRIO3", "SUZB3"]
    feeds = feeds_by_ticker(tickers)
    monkeypatch.setenv("TYPESAFE_API_KEY", "server-secret")
    monkeypatch.setattr(news, "get_portfolio_news", lambda ticker: {"ok": True, "items": feeds[ticker]})

    gate = threading.Barrier(4, timeout=15)
    calls, lock = [], threading.Lock()

    def post(url, **kwargs):
        with lock:
            calls.append(url)
        gate.wait()
        raise requests.Timeout("Jev indisponível")

    monkeypatch.setattr(news.requests, "post", post)
    ctx = SessionState("owner", selection=tickers)

    data = news.analyze_portfolio(ctx, portfolio(tickers))

    assert len(calls) == 4  # one bounded wave; the breaker then stops every new model call
    assert ctx.model_retry_at > time.time()
    assert all(article["engine"] == "PLN Léxico (fallback)" for article in data["articles"])
    assert all(article["is_jev"] is False for article in data["articles"])
    assert data["model"]["available"] is False and data["model"]["jev_count"] == 0


def test_extracted_article_text_is_cached_for_six_hours(monkeypatch):
    monkeypatch.setattr(news, "_cached_article_text", REAL_ARTICLE_TEXT_CACHE)
    clock = [1000.0]
    monkeypatch.setattr(cache_module.time, "monotonic", lambda: clock[0])
    extracted = []
    monkeypatch.setattr(news, "extract_article_text", lambda url: extracted.append(url) or "texto do artigo")

    url = "https://publisher.example/materia"
    assert news._cached_article_text(url) == "texto do artigo"
    clock[0] += 3600
    assert news._cached_article_text(url) == "texto do artigo"
    assert extracted == [url]  # still cached one hour later

    clock[0] += 5 * 3600 + 1
    assert news._cached_article_text(url) == "texto do artigo"
    assert extracted == [url, url]  # expires only after six hours


def test_failed_brazilian_rss_response_is_not_cached(monkeypatch):
    attempts = []

    def fetch(ticker):
        attempts.append(ticker)
        if len(attempts) == 1:
            raise OSError("feed indisponível")
        return [{"title": "lucro"}]

    monkeypatch.setattr(news, "_fetch_brazilian_news", fetch)

    assert news.get_brazilian_news("PETR4") == {"ok": False, "items": []}
    assert news.get_brazilian_news("PETR4") == {"ok": True, "items": [{"title": "lucro"}]}
    assert attempts == ["PETR4", "PETR4"]
    # A successful response is still cached for the short window.
    assert news.get_brazilian_news("PETR4") == {"ok": True, "items": [{"title": "lucro"}]}
    assert attempts == ["PETR4", "PETR4"]


def test_failed_international_rss_response_is_not_cached(monkeypatch):
    attempts = []

    def fetch(ticker):
        attempts.append(ticker)
        if len(attempts) == 1:
            raise OSError("feed indisponível")
        return [{"title": "profit"}]

    monkeypatch.setattr(news, "_fetch_international_news", fetch)

    assert news.get_international_news("AAPL")["ok"] is False
    recovered = news.get_international_news("AAPL")
    assert recovered == {"ok": True, "items": [{"title": "profit"}], "locale": "en-US"}
    assert attempts == ["AAPL", "AAPL"]
