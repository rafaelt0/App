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


# --- Task 5: Home sections, ranking and backfill -----------------------------


def _duplicate_heavy_feed(prefix, provider):
    """Ten eligible items with four duplicates, so six distinct stories remain."""
    items = []
    for pair in range(4):
        title = f"{prefix} manchete {pair}"
        items.append(story(title, pair * 2, f"https://{provider}/a{pair}", provider=provider))
        items.append(story(title, pair * 2, f"https://{provider}/b{pair}", provider=provider))
    items.extend(
        story(f"{prefix} manchete {index}", index + 4, f"https://{provider}/{index}", provider=provider)
        for index in range(4, 6)
    )
    return items


def test_market_sections_backfill_six_distinct_headlines_after_deduplication(client, monkeypatch):
    monkeypatch.setattr(news, "_fetch_news_query", lambda query: _duplicate_heavy_feed("BR", "valor.globo.com"))
    monkeypatch.setattr(news, "_fetch_international_news_query",
                        lambda query: _duplicate_heavy_feed("GL", "reuters.com"))

    data = client.post("/api/news/market").json()

    for scope, prefix in (("brazil", "BR"), ("global", "GL")):
        titles = [article["title"] for article in data["sections"][scope]["articles"]]
        assert len(titles) == 6
        assert len(set(titles)) == 6
        # The older distinct stories are backfilled instead of being cut before dedup.
        assert {f"{prefix} manchete {index}" for index in range(6)} == set(titles)


def test_market_opaque_google_url_variants_with_equivalent_headlines_collapse(client, monkeypatch):
    brazil = [
        story("Ibovespa fecha em alta", 0, "https://news.google.com/rss/articles/AAA?oc=5",
              provider="Valor Econômico"),
        story("Ibovespa fecha em alta!", 1, "https://news.google.com/rss/articles/BBB?oc=5",
              provider="InfoMoney"),
    ]
    monkeypatch.setattr(news, "_fetch_news_query", lambda query: brazil)
    monkeypatch.setattr(news, "_fetch_international_news_query", lambda query: [story("Wall Street sobe", 0)])

    data = client.post("/api/news/market").json()

    assert [article["title"] for article in data["sections"]["brazil"]["articles"]] == ["Ibovespa fecha em alta"]


def test_market_same_event_words_collapse_within_each_scope(client, monkeypatch):
    brazil = [
        story("Copom mantém Selic em 15%", 0, "https://valor.globo.com/a", provider="Valor Econômico"),
        story("Banco Central mantém taxa Selic em 15%", 1, "https://infomoney.com.br/b",
              provider="InfoMoney"),
    ]
    global_items = [
        story("Fed holds rates at 5.25%", 0, "https://www.reuters.com/a", provider="Reuters"),
        story("Federal Reserve leaves rates unchanged at 5.25%", 1, "https://www.cnbc.com/b",
              provider="CNBC"),
    ]
    monkeypatch.setattr(news, "_fetch_news_query", lambda query: brazil)
    monkeypatch.setattr(news, "_fetch_international_news_query", lambda query: global_items)

    data = client.post("/api/news/market").json()

    assert len(data["sections"]["brazil"]["articles"]) == 1
    assert len(data["sections"]["global"]["articles"]) == 1


def test_market_same_macro_decision_can_appear_once_per_scope(client, monkeypatch):
    brazil = [story("Fed mantém juros em 5,25%", 0, "https://valor.globo.com/a",
                    provider="Valor Econômico")]
    global_items = [story("Fed holds interest rates at 5.25%", 1, "https://www.reuters.com/b",
                          provider="Reuters")]
    monkeypatch.setattr(news, "_fetch_news_query", lambda query: brazil)
    monkeypatch.setattr(news, "_fetch_international_news_query", lambda query: global_items)

    data = client.post("/api/news/market").json()

    assert [article["title"] for article in data["sections"]["brazil"]["articles"]] == [
        "Fed mantém juros em 5,25%"
    ]
    assert [article["title"] for article in data["sections"]["global"]["articles"]] == [
        "Fed holds interest rates at 5.25%"
    ]


def test_out_of_window_richer_copy_cannot_suppress_in_window_copy(client, monkeypatch):
    in_window = story("Copom mantém Selic em 15%", 2, "https://valor.globo.com/a",
                      provider="Valor Econômico")
    old = story("Copom mantém Selic em 15%", 49, "https://valor.globo.com/a",
                provider="Valor Econômico")
    old["summary"] = "Resultado com lucro, dividendo e guidance detalhados."
    monkeypatch.setattr(news, "_fetch_news_query", lambda query: [old, in_window])
    monkeypatch.setattr(news, "_fetch_international_news_query", lambda query: [story("Wall Street sobe", 0)])

    data = client.post("/api/news/market").json()

    brazil = data["sections"]["brazil"]["articles"]
    assert [article["title"] for article in brazil] == ["Copom mantém Selic em 15%"]
    assert brazil[0]["published"] == in_window["published"].isoformat()


def test_market_output_is_order_independent_and_flat_list_joins_both_sections(client, monkeypatch):
    brazil = [
        story("Bolsa sobe", 0, "https://valor.globo.com/a", provider="Valor Econômico"),
        story("Copom mantém Selic em 15%", 1, "https://infomoney.com.br/b", provider="InfoMoney"),
        story("Dólar recua", 2, "https://estadao.com.br/c", provider="Estadão"),
    ]
    global_items = [
        story("Wall Street rallies", 0, "https://www.reuters.com/a", provider="Reuters"),
        story("Fed holds rates at 5.25%", 1, "https://www.cnbc.com/b", provider="CNBC"),
    ]
    monkeypatch.setattr(news, "_fetch_news_query", lambda query: brazil)
    monkeypatch.setattr(news, "_fetch_international_news_query", lambda query: global_items)
    first = client.post("/api/news/market").json()

    news._market_headlines.clear()
    monkeypatch.setattr(news, "_fetch_news_query", lambda query: list(reversed(brazil)))
    monkeypatch.setattr(news, "_fetch_international_news_query", lambda query: list(reversed(global_items)))
    second = client.post("/api/news/market").json()

    assert first["sections"] == second["sections"]
    section_ids = {article["id"] for section in first["sections"].values()
                   for article in section["articles"]}
    assert section_ids
    assert {article["id"] for article in first["articles"]} == section_ids


def test_market_deduplication_makes_two_feed_requests_and_no_per_item_calls(client, monkeypatch):
    calls = []

    def fetch_brazil(query):
        calls.append("brazil")
        return [story("Bolsa sobe", 0, "https://valor.globo.com/a", provider="Valor Econômico")]

    def fetch_global(query):
        calls.append("global")
        return [story("Wall Street rallies", 0, "https://www.reuters.com/a", provider="Reuters")]

    def unexpected(*args, **kwargs):
        raise AssertionError("deduplication must not resolve links, fetch bodies or call the model")

    monkeypatch.setattr(news, "_fetch_news_query", fetch_brazil)
    monkeypatch.setattr(news, "_fetch_international_news_query", fetch_global)
    monkeypatch.setattr(news, "extract_article_text", unexpected)
    monkeypatch.setattr(news, "_cached_article_text", unexpected)
    monkeypatch.setattr(news, "_cached_sentiment", unexpected)

    response = client.post("/api/news/market")

    assert response.status_code == 200
    assert calls == ["brazil", "global"]
