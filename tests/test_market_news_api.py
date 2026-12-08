import datetime as dt
import email.utils
import urllib.parse

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import news


@pytest.fixture
def client():
    news._market_headlines.clear()
    app = FastAPI()
    app.include_router(news.router)
    with TestClient(app) as client:
        yield client
    news._market_headlines.clear()


def story(title, hours=0, link=None, provider="Publisher"):
    published = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)
    slug = "-".join(title.casefold().split())
    return {"title": title, "published": published,
            "link": link if link is not None else f"https://publisher.example/{slug}",
            "provider": provider, "summary": ""}


def unavailable(query):
    raise TimeoutError("Source unavailable")


class Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, size):
        assert size == 2 * 1024 * 1024 + 1
        return self.payload


def feed_request(request, timeout):
    """Serve the BR fixture to the pt-BR feed and the global fixture to the en-US feed."""
    assert timeout == 8
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query)
    return Response(feed_request.feeds[query["hl"][0]])


def test_market_headlines_split_brazil_and_global_and_rank_within_window(client, monkeypatch):
    brazil = [story("Bolsa sobe", 0), story("Banco Central decide juros", 1),
              story("Lucro antigo", 49), story("Lucro futuro", -1)]
    global_items = [story("Fed holds rates", 3), story("Wall Street rallies", 2), story("Stale global", 49)]
    monkeypatch.setattr(news, "_fetch_news_query", lambda query: brazil)
    monkeypatch.setattr(news, "_fetch_international_news_query", lambda query: global_items)

    response = client.post("/api/news/market")

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert data["window_hours"] == 48
    assert data["sections"]["brazil"]["ok"] is True
    assert data["sections"]["global"]["ok"] is True
    assert [article["title"] for article in data["sections"]["brazil"]["articles"]] == [
        "Banco Central decide juros", "Bolsa sobe"
    ]
    assert [article["title"] for article in data["sections"]["global"]["articles"]] == [
        "Wall Street rallies", "Fed holds rates"
    ]
    assert [article["scope"] for article in data["sections"]["brazil"]["articles"]] == ["brazil", "brazil"]
    assert [article["scope"] for article in data["sections"]["global"]["articles"]] == ["global", "global"]
    assert [article["title"] for article in data["articles"]] == [
        "Banco Central decide juros", "Bolsa sobe", "Wall Street rallies", "Fed holds rates"
    ]


def test_market_headlines_cap_each_section_at_six_and_combined_at_twelve(client, monkeypatch):
    monkeypatch.setattr(news, "_fetch_news_query", lambda query: [
        story(f"BR {index}", index, f"https://valor.globo.com/{index}") for index in range(9)
    ])
    monkeypatch.setattr(news, "_fetch_international_news_query", lambda query: [
        story(f"GL {index}", index, f"https://www.reuters.com/{index}") for index in range(9)
    ])

    data = client.post("/api/news/market").json()

    assert [article["title"] for article in data["sections"]["brazil"]["articles"]] == [f"BR {index}" for index in range(6)]
    assert [article["title"] for article in data["sections"]["global"]["articles"]] == [f"GL {index}" for index in range(6)]
    assert len(data["articles"]) == 12


@pytest.mark.parametrize("failed_scope", ["brazil", "global"])
def test_market_headlines_partial_failure_keeps_the_healthy_section(client, monkeypatch, failed_scope):
    healthy = lambda query: [story("Manchete saudável", 1)]  # noqa: E731
    if failed_scope == "brazil":
        monkeypatch.setattr(news, "_fetch_news_query", unavailable)
        monkeypatch.setattr(news, "_fetch_international_news_query", healthy)
    else:
        monkeypatch.setattr(news, "_fetch_news_query", healthy)
        monkeypatch.setattr(news, "_fetch_international_news_query", unavailable)

    response = client.post("/api/news/market")

    assert response.status_code == 200
    data = response.json()
    healthy_scope = "global" if failed_scope == "brazil" else "brazil"
    assert data["sections"][failed_scope] == {"ok": False, "articles": []}
    assert data["sections"][healthy_scope]["ok"] is True
    assert [article["title"] for article in data["sections"][healthy_scope]["articles"]] == ["Manchete saudável"]
    assert [article["title"] for article in data["articles"]] == ["Manchete saudável"]


def test_market_headlines_total_failure_returns_503(client, monkeypatch):
    monkeypatch.setattr(news, "_fetch_news_query", unavailable)
    monkeypatch.setattr(news, "_fetch_international_news_query", unavailable)

    response = client.post("/api/news/market")

    assert response.status_code == 503
    assert "indisponíveis" in response.json()["detail"]


def test_market_feeds_parse_deduplicate_and_use_their_own_locale(client, monkeypatch):
    published = email.utils.format_datetime(dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5))
    br_item = (
        f"<item><title>Lucro cresce - Valor Econômico</title>"
        f'<source url="https://valor.globo.com">Valor Econômico</source>'
        f"<link>https://valor.globo.com/story</link><pubDate>{published}</pubDate></item>"
    )
    untrusted = (
        f"<item><title>Boato sem fonte - Blog</title>"
        f'<source url="https://blog.example">Blog</source>'
        f"<link>https://blog.example/story</link><pubDate>{published}</pubDate></item>"
    )
    gl_item = (
        f"<item><title>Fed holds rates - Reuters</title>"
        f'<source url="https://www.reuters.com">Reuters</source>'
        f"<link>https://www.reuters.com/markets/fed</link><pubDate>{published}</pubDate></item>"
    )
    feed_request.feeds = {
        "pt-BR": f"<rss><channel>{br_item}{br_item}{untrusted}</channel></rss>".encode(),
        "en-US": f"<rss><channel>{gl_item}</channel></rss>".encode(),
    }
    requests = []

    def fetch(request, timeout):
        requests.append(request.full_url)
        return feed_request(request, timeout)

    monkeypatch.setattr(news.urllib.request, "urlopen", fetch)

    data = client.post("/api/news/market").json()

    assert [(article["title"], article["provider"]) for article in data["sections"]["brazil"]["articles"]] == [
        ("Lucro cresce", "Valor Econômico")
    ]
    assert [(article["title"], article["provider"]) for article in data["sections"]["global"]["articles"]] == [
        ("Fed holds rates", "Reuters")
    ]
    assert len(requests) == 2
    queries = {
        urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["hl"][0]:
            urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["q"][0]
        for url in requests
    }
    assert "site:valor.globo.com" in queries["pt-BR"] and "when:2d" in queries["pt-BR"]
    assert "site:reuters.com" in queries["en-US"] and "when:2d" in queries["en-US"]


def test_market_feeds_strictly_filter_sources_and_reject_removed_publishers(client, monkeypatch):
    published = email.utils.format_datetime(dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5))

    def item(title, provider, source_url, link):
        return (
            f"<item><title>{title} - {provider}</title>"
            f'<source url="{source_url}">{provider}</source>'
            f"<link>{link}</link><pubDate>{published}</pubDate></item>"
        )

    br_xml = (
        "<rss><channel>"
        + item("Estadão apura", "Estadão", "https://www.estadao.com.br", "https://www.estadao.com.br/economia/1")
        + item("Folha apura", "Folha de S.Paulo", "https://www1.folha.uol.com.br", "https://www1.folha.uol.com.br/mercado/1")
        + item("E-Investidor tenta", "E-Investidor", "https://einvestidor.estadao.com.br", "https://einvestidor.estadao.com.br/mercado/1")
        + item("Valor Investe tenta", "Valor Investe", "https://valorinveste.globo.com", "https://valorinveste.globo.com/mercado/1")
        + item("Money Times tenta", "Money Times", "https://www.moneytimes.com.br", "https://www.moneytimes.com.br/1")
        + "</channel></rss>"
    ).encode()
    gl_xml = (
        "<rss><channel>"
        + item("Reuters reports", "Reuters", "https://www.reuters.com", "https://www.reuters.com/markets/1")
        + item("Bloomberg reports", "Bloomberg", "https://www.bloomberg.com", "https://www.bloomberg.com/markets/1")
        + item("AP tries", "AP News", "https://apnews.com", "https://apnews.com/1")
        + item("BBC tries", "BBC", "https://www.bbc.com", "https://www.bbc.com/1")
        + "</channel></rss>"
    ).encode()
    feed_request.feeds = {"pt-BR": br_xml, "en-US": gl_xml}
    monkeypatch.setattr(news.urllib.request, "urlopen", lambda request, timeout: feed_request(request, timeout))

    data = client.post("/api/news/market").json()

    assert sorted(article["provider"] for article in data["sections"]["brazil"]["articles"]) == [
        "Estadão", "Folha de S.Paulo"
    ]
    assert sorted(article["provider"] for article in data["sections"]["global"]["articles"]) == [
        "Bloomberg", "Reuters"
    ]


def test_market_feed_is_bounded_cached_and_sanitizes_links(client, monkeypatch):
    calls = []

    def fetch_brazil(query):
        calls.append(("brazil", query))
        return [story(f"Lucro BR {index}", index, "javascript:alert(1)") for index in range(20)]

    def fetch_global(query):
        calls.append(("global", query))
        return [story(f"Fed GL {index}", index, "javascript:alert(1)") for index in range(20)]

    monkeypatch.setattr(news, "_fetch_news_query", fetch_brazil)
    monkeypatch.setattr(news, "_fetch_international_news_query", fetch_global)

    first = client.post("/api/news/market").json()
    second = client.post("/api/news/market").json()

    assert first == second
    assert len(calls) == 2
    assert len(first["sections"]["brazil"]["articles"]) == 6
    assert len(first["sections"]["global"]["articles"]) == 6
    assert len(first["articles"]) == 12
    assert first["sections"]["brazil"]["articles"][0]["title"] == "Lucro BR 0"
    assert first["sections"]["global"]["articles"][0]["title"] == "Fed GL 0"
    assert all(article["link"] is None for article in first["articles"])
    assert client.get("/api/news/market").status_code == 405


def test_market_feed_failure_can_retry_and_differs_from_empty(client, monkeypatch):
    monkeypatch.setattr(news, "_fetch_news_query", unavailable)
    monkeypatch.setattr(news, "_fetch_international_news_query", unavailable)
    response = client.post("/api/news/market")
    assert response.status_code == 503

    monkeypatch.setattr(news, "_fetch_news_query", lambda query: [])
    monkeypatch.setattr(news, "_fetch_international_news_query", lambda query: [])
    response = client.post("/api/news/market")

    assert response.status_code == 200
    data = response.json()
    assert data["articles"] == []
    assert data["sections"]["brazil"] == {"ok": True, "articles": []}
    assert data["sections"]["global"] == {"ok": True, "articles": []}
