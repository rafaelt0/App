import datetime as dt
import requests

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import news
from backend.state import PortfolioSnapshot, SessionState, replace_selection


@pytest.fixture
def context():
    tickers = ["PETR4", "VALE3", "WEGE3"]
    portfolio = PortfolioSnapshot("portfolio-one", 0, tickers, {"PETR4": .2, "VALE3": .3, "WEGE3": .5},
                                  "manual", pd.DataFrame(), pd.DataFrame(), 365, {})
    return SessionState("owner-one", selection=tickers, portfolio=portfolio)


@pytest.fixture
def client(context):
    app = FastAPI()
    @app.middleware("http")
    async def owner(request, call_next):
        request.state.session = context
        return await call_next(request)
    app.include_router(news.router)
    with TestClient(app) as client:
        yield client


@pytest.fixture(autouse=True)
def isolated_caches(monkeypatch):
    caches = (
        news._fetch_brazilian_news,
        news.get_brazilian_news,
        news._fetch_international_news,
        news.get_international_news,
        news._cached_article_text,
        news._cached_sentiment,
    )
    for cached in caches:
        cached.clear()
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    yield
    for cached in caches:
        cached.clear()


def story(title, url, age=0, summary=""):
    published = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=age)
    return {"title": title, "link": url, "date": published.strftime("%d/%m/%Y %H:%M UTC"),
            "published": published, "provider": "Publisher", "summary": summary}


def test_shared_story_classified_once_and_weighted_per_asset(client, monkeypatch):
    shared = story("lucro recorde", "https://publisher.example/shared?utm_source=one")
    duplicate = {**shared, "link": "HTTPS://PUBLISHER.EXAMPLE/shared#top"}
    negative = story("prejuizo prejuizo", "https://publisher.example/negative", age=1)
    feeds = {"PETR4": [shared, negative], "VALE3": [duplicate], "WEGE3": []}
    monkeypatch.setattr(news, "get_brazilian_news", lambda ticker: {"ok": True, "items": feeds[ticker]})
    extracted = []
    def extract(url):
        extracted.append(url)
        return ""
    monkeypatch.setattr(news, "_cached_article_text", extract)
    response = client.post("/api/news/analyze", json={"revision": 0})
    assert response.status_code == 200
    data = response.json()
    assert len(extracted) == 2  # Shared URL is not extracted independently for each ticker.
    assert data["articles"][0]["tickers"] == ["PETR4", "VALE3"]
    assert data["summary"]["observation_count"] == 3
    assert data["summary"]["counts"] == {"positive": 1, "neutral": 0, "negative": 1}
    # PETR4's mean is zero; VALE3's mean is +1. Story count must not weight PETR4 twice.
    assert data["summary"]["raw_score"] == pytest.approx(.6)
    assert data["summary"]["coverage"] == pytest.approx(.5)
    assert data["summary"]["score100"] == 80
    rows = data["summary"]["tone"]
    assert rows[0]["mean"] == 0
    assert rows[1]["contribution"] == pytest.approx(30)
    assert rows[2]["mean"] is None and rows[2]["contribution"] is None
    assert sum(row["contribution"] or 0 for row in rows) == pytest.approx(30)


def test_feed_failure_empty_and_no_model_work_are_distinct(client, monkeypatch):
    monkeypatch.setattr(news, "get_brazilian_news", lambda ticker: {"ok": ticker != "PETR4", "items": []})
    def forbidden(*args):
        pytest.fail("Empty sample must not initialize model or extract publisher content")
    monkeypatch.setattr(news.requests, "post", forbidden)
    monkeypatch.setattr(news, "_cached_article_text", forbidden)
    data = client.post("/api/news/analyze", json={"revision": 0}).json()
    assert data["summary"]["score100"] is None
    assert data["summary"]["coverage"] == 0
    assert data["summary"]["tone"][0]["state"] == "Feed indisponível"
    assert data["summary"]["tone"][1]["state"] == "Sem notícias nos últimos 7 dias"
    assert data["model"]["engines_used"] == []


def test_news_is_post_only_and_stale_context_never_fetches(client, context, monkeypatch):
    def forbidden(*args):
        pytest.fail("GET or stale/missing portfolio must not run providers")
    monkeypatch.setattr(news, "get_brazilian_news", forbidden)
    assert client.get("/api/news/analyze").status_code == 405
    assert client.get("/api/news/refresh").status_code == 405
    assert client.post("/api/news/analyze", json={"revision": 0, "portfolio_id": "other"}).status_code == 409
    replace_selection(context, ["PETR4"], 0)
    assert client.post("/api/news/analyze", json={"revision": 0}).status_code == 409


def test_selection_change_during_fetch_rejects_publication(client, context, monkeypatch):
    def feed(ticker):
        replace_selection(context, ["PETR4"], context.revision)
        return {"ok": True, "items": []}
    monkeypatch.setattr(news, "get_brazilian_news", feed)
    response = client.post("/api/news/analyze", json={"revision": 0})
    assert response.status_code == 409
    assert "news" not in context.artifacts


def test_cached_rss_rolling_cutoff_and_per_asset_ten_before_shared_merge(context, monkeypatch):
    entries = [story(f"lucro recorde {index}", f"https://publisher.example/{index}", age=index) for index in range(12)]
    entries += [story("prejuizo na operacao", "https://publisher.example/expired", age=169)]
    context.portfolio.tickers = ["PETR4"]
    context.portfolio.weights = {"PETR4": 1}
    monkeypatch.setattr(news, "get_brazilian_news", lambda ticker: {"ok": True, "items": entries})
    monkeypatch.setattr(news, "_cached_article_text", lambda url: "")
    data = news.analyze_portfolio(context, context.portfolio)
    assert {article["link"] for article in data["articles"]} == {f"https://publisher.example/{index}" for index in range(10)}
    assert data["summary"]["counts"] == {"positive": 10, "neutral": 0, "negative": 0}


def test_zero_weight_stories_do_not_fabricate_neutral_portfolio_note(context, monkeypatch):
    context.portfolio.weights = {"PETR4": 0, "VALE3": .5, "WEGE3": .5}
    monkeypatch.setattr(news, "get_brazilian_news", lambda ticker: {"ok": True, "items": [story("lucro", "https://publisher.example/one")] if ticker == "PETR4" else []})
    monkeypatch.setattr(news, "_cached_article_text", lambda url: "")
    data = news.analyze_portfolio(context, context.portfolio)
    assert data["summary"]["counts"]["positive"] == 1
    assert data["summary"]["raw_score"] is None and data["summary"]["score100"] is None
    assert data["articles"][0]["intensity"] == "Evidência limitada"
    assert data["articles"][0]["evidence_count"] == 1
    assert data["articles"][0]["scores"] == []


def jev_response(positive=.399, negative=.2, neutral=.401):
    response = requests.Response()
    response.status_code = 200
    import json
    response._content = json.dumps({"answers": {"sentiment": {
        "type": "choice", "probabilities": {
            "POSITIVE": positive, "NEGATIVE": negative, "NEUTRAL": neutral,
        },
    }}}).encode()
    return response


def test_jev_request_threshold_before_rounding_and_cache(context, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "server-secret")
    calls = []
    def post(url, **kwargs):
        calls.append(kwargs)
        assert url == "https://api.typesafe.ai/v1/systemone"
        assert kwargs["headers"] == {"Authorization": "Bearer server-secret"}
        assert kwargs["json"]["model"] == "jev-latest"
        assert kwargs["json"]["state"] == {"article": "Lucro cresce Resumo"}
        assert kwargs["json"]["questions"]["sentiment"]["type"] == "choice"
        assert kwargs["timeout"] == (5, 20)
        assert kwargs["allow_redirects"] is False
        return jev_response()
    monkeypatch.setattr(news.requests, "post", post)
    result = news.analyze_sentiment("Lucro cresce", "Resumo", context)
    assert result["is_jev"] is True
    assert result["raw_text_length"] == 3
    assert result["score"] == .20
    assert result["sentiment"] == "Neutro"
    assert sum(row["score"] for row in result["scores"]) == pytest.approx(1)
    assert news.analyze_sentiment("Lucro cresce", "Resumo", context) == result
    assert len(calls) == 1


@pytest.mark.parametrize("status", [401, 429, 500, 529, None])
def test_api_failure_backoff_and_recovery(context, monkeypatch, status):
    monkeypatch.setenv("TYPESAFE_API_KEY", "server-secret")
    calls = []
    def post(*args, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            return jev_response(.8, .1, .1)
        if status is None:
            raise requests.Timeout("unavailable")
        response = requests.Response()
        response.status_code = status
        return response
    monkeypatch.setattr(news.requests, "post", post)
    result = news.analyze_sentiment("não lucro. lucro lucro", "", context)
    assert result["is_jev"] is False
    assert result["engine"] == "PLN Léxico (fallback)"
    assert result["pos_terms"] == ["lucro", "lucro"]
    assert len(result["neg_terms"]) == 1
    assert result["score"] == .33
    assert result["evidence_count"] == 3
    assert result["scores"] == []
    assert news.analyze_sentiment("não lucro. lucro lucro", "", context) == result
    assert len(calls) == 1
    context.model_retry_at = 0
    assert news.analyze_sentiment("não lucro. lucro lucro", "", context)["is_jev"] is True
    assert len(calls) == 2


@pytest.mark.parametrize("probabilities", [(.8, .8, .3), (-.1, .5, .6), (float("nan"), .1, .9), (True, 0, 0)])
def test_invalid_jev_probabilities_use_identified_fallback(context, monkeypatch, probabilities):
    monkeypatch.setenv("TYPESAFE_API_KEY", "server-secret")
    monkeypatch.setattr(news.requests, "post", lambda *a, **kw: jev_response(*probabilities))
    result = news.analyze_sentiment("lucro", "", context)
    assert result["engine"] == "PLN Léxico (fallback)"
    assert result["scores"] == []


def test_missing_key_never_calls_api(context, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Missing credentials must not call Jev")
    monkeypatch.setattr(news.requests, "post", forbidden)
    assert news.analyze_sentiment("lucro", "", context)["engine"] == "PLN Léxico (fallback)"


def test_real_feed_wrapper_distinguishes_parse_failure_and_empty(monkeypatch):
    import email.utils
    published = email.utils.format_datetime(dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=10))
    filtered_rss = (
        f"<rss><channel>"
        f'<item><title>Petrobras anuncia dividendos - Valor Econômico</title><link>https://valor.globo.com/1</link>'
        f'<source url="https://valor.globo.com">Valor Econômico</source><pubDate>{published}</pubDate></item>'
        f'<item><title>Futebol feminino: São Paulo é campeão do Paulistão F Petrobras Sub-17 - Valor Econômico</title>'
        f'<link>https://valor.globo.com/2</link><source url="https://valor.globo.com">Valor Econômico</source><pubDate>{published}</pubDate></item>'
        f'<item><title>Petrobras anuncia dividendos - Blog Desconhecido</title><link>https://blog.example/3</link>'
        f'<source url="https://blog.example">Blog Desconhecido</source><pubDate>{published}</pubDate></item>'
        f"</channel></rss>"
    ).encode()
    payloads = [b"<invalid", b"<rss><channel/></rss>", b"x" * (2 * 1024 * 1024 + 1), filtered_rss]
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, size): return payloads.pop(0)[:size]
    def urlopen(request, timeout):
        assert timeout == 8
        return Response()
    monkeypatch.setattr(news.urllib.request, "urlopen", urlopen)
    assert news.get_brazilian_news("PETR4") == {"ok": False, "items": []}
    assert news.get_brazilian_news("VALE3") == {"ok": True, "items": []}
    assert news.get_brazilian_news("WEGE3") == {"ok": False, "items": []}
    news._fetch_brazilian_news.clear()
    news.get_brazilian_news.clear()
    fetched = news.get_brazilian_news("PETR4")
    assert fetched["ok"] is True
    assert [item["title"] for item in fetched["items"]] == ["Petrobras anuncia dividendos"]


def test_rss_vs_extracted_body_provenance_and_importance_remain_independent(context, monkeypatch):
    entry = story("Empresa patrocina esporte", "https://publisher.example/one", summary="Evento de marketing")
    context.portfolio.tickers = ["PETR4"]
    context.portfolio.weights = {"PETR4": 1}
    monkeypatch.setattr(news, "get_brazilian_news", lambda ticker: {"ok": True, "items": [entry]})
    monkeypatch.setattr(news, "_cached_article_text", lambda url: "lucro lucro")
    article = news.analyze_portfolio(context, context.portfolio)["articles"][0]
    assert article["importance_rank"] == 1
    assert article["sentiment"] == "Otimista"
    assert article["summary"] == "Evento de marketing"
    assert article["text_source"] == "Texto do artigo"


def test_refresh_refetches_rss_and_text_and_retries_failed_inference(client, context, monkeypatch):
    context.selection = ["PETR4"]
    context.portfolio.tickers = ["PETR4"]
    context.portfolio.weights = {"PETR4": 1}
    entry = story("Petrobras reporta lucro lucro", "https://valor.globo.com/one")
    news_items = [entry]
    fetched = []
    extracted = []
    # Exercise the real decorated feed caches, with a deterministic external RSS transport.
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, size):
            import email.utils
            published = email.utils.format_datetime(entry["published"])
            xml = "".join(
                f'<item><title>{item["title"]}</title><link>{item["link"]}</link>'
                f'<source url="https://valor.globo.com">Valor Econômico</source>'
                f'<pubDate>{published}</pubDate></item>'
                for item in news_items
            )
            return f"<rss><channel>{xml}</channel></rss>".encode()
    def urlopen(request, timeout):
        fetched.append(request.full_url)
        return Response()
    def extract(url):
        extracted.append(url)
        return ""
    calls = []
    def post(*args, **kwargs):
        calls.append(kwargs["json"]["state"]["article"])
        if len(calls) == 1:
            raise requests.Timeout("transient failure")
        return jev_response(.1, .8, .1)
    monkeypatch.setenv("TYPESAFE_API_KEY", "server-secret")
    monkeypatch.setattr(news.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(news, "extract_article_text", extract)
    monkeypatch.setattr(news.requests, "post", post)
    initial = client.post("/api/news/analyze", json={"revision": 0}).json()
    assert initial["articles"][0]["is_jev"] is False
    news_items.append(story("Petrobras registra prejuizo prejuizo", "https://valor.globo.com/two"))
    context.model_retry_at = 12345
    refreshed = client.post("/api/news/refresh", json={"revision": 0}).json()
    assert len(fetched) == 2
    assert extracted.count("https://valor.globo.com/one") == 2
    assert len(calls) == 3  # Failed judgments are retried after refresh.
    engines = {article["title"]: article["engine"] for article in refreshed["articles"]}
    assert engines == {"Petrobras reporta lucro lucro": "Jev", "Petrobras registra prejuizo prejuizo": "Jev"}
    assert refreshed["summary"]["counts"] == {"positive": 0, "neutral": 0, "negative": 2}
    assert refreshed["model"]["engines_used"] == ["Jev"]
    assert context.model_retry_at == 0


def test_single_term_lexical_items_are_shown_but_excluded_from_the_note(client, monkeypatch):
    feeds = {
        "PETR4": [story("prejuizo", "https://publisher.example/weak")],
        "VALE3": [story("lucro lucro", "https://publisher.example/strong")],
        "WEGE3": [],
    }
    monkeypatch.setattr(news, "get_brazilian_news", lambda ticker: {"ok": True, "items": feeds[ticker]})
    monkeypatch.setattr(news, "_cached_article_text", lambda url: "")
    data = client.post("/api/news/analyze", json={"revision": 0}).json()
    weak = next(article for article in data["articles"] if article["title"] == "prejuizo")
    assert weak["intensity"] == "Evidência limitada"
    assert weak["sentiment"] == "Pessimista"
    summary = data["summary"]
    # The lone weak negative word would have pulled the note to 60 at PETR4's .2 weight.
    assert summary["counts"] == {"positive": 1, "neutral": 0, "negative": 1}
    assert summary["coverage"] == pytest.approx(.3)
    assert summary["raw_score"] == pytest.approx(1)
    assert summary["score100"] == 100
    assert summary["observation_count"] == 2  # Every article-ticker pair is displayed, scored or not.
    assert summary["tone"][0]["state"] == "Evidência limitada"
    assert summary["tone"][0]["contribution"] is None


def test_only_limited_evidence_reports_no_note_instead_of_neutral(client, monkeypatch):
    monkeypatch.setattr(news, "get_brazilian_news",
                        lambda ticker: {"ok": True, "items": [story(f"lucro no setor {ticker}", f"https://publisher.example/{ticker}")]})
    monkeypatch.setattr(news, "_cached_article_text", lambda url: "")
    summary = client.post("/api/news/analyze", json={"revision": 0}).json()["summary"]
    assert summary["score100"] is None
    assert summary["raw_score"] is None
    assert summary["coverage"] == 0
    assert summary["label"] == "Evidência limitada"
    assert summary["counts"]["positive"] == 3


def test_mixed_run_reports_the_jev_and_lexicon_split_per_article(context, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "server-secret")
    context.portfolio.tickers = ["PETR4"]
    context.portfolio.weights = {"PETR4": 1}
    entries = [story("lucro", "https://publisher.example/one"), story("prejuizo", "https://publisher.example/two", age=1)]
    monkeypatch.setattr(news, "get_brazilian_news", lambda ticker: {"ok": True, "items": entries})
    monkeypatch.setattr(news, "_cached_article_text", lambda url: "")
    calls = []
    def post(*args, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise requests.Timeout("unavailable after the first article")
        return jev_response(.8, .1, .1)
    monkeypatch.setattr(news.requests, "post", post)
    model = news.analyze_portfolio(context, context.portfolio)["model"]
    assert model["available"] is True
    assert (model["jev_count"], model["lexicon_count"]) == (1, 1)
    assert model["engines_used"] == ["Jev", "PLN Léxico (fallback)"]


def test_summary_status_keeps_neutral_out_of_the_warning_color(context):
    def summary_for(score):
        article = {"tickers": ["PETR4"], "score": score, "sentiment": "Neutro", "intensity": "Baixo"}
        return news.summarize([article], ["PETR4"], {"PETR4": 1}, {"PETR4": True})
    neutral = summary_for(0)
    assert neutral["score100"] == 50
    assert neutral["status"] == "neutral"
    assert neutral["label"] == "Neutro / equilibrado"
    assert summary_for(.3)["status"] == "positive"
    assert summary_for(-.3)["status"] == "negative"
    assert summary_for(-.3)["label"] == "Pessimista"
    assert summary_for(-.3)["score100"] == 35


def _scoring_article(score, is_jev):
    return {"tickers": ["PETR4"], "score": score,
            "sentiment": "Otimista" if score > 0 else "Pessimista" if score < 0 else "Neutro",
            "intensity": "Alto", "is_jev": is_jev,
            "engine": "Jev" if is_jev else "PLN Léxico (fallback)"}


def _summary(articles):
    return news.summarize(articles, ["PETR4"], {"PETR4": 1}, {"PETR4": True})


def test_summary_small_evidence_caps_strong_label_at_low_confidence():
    strong = _summary([_scoring_article(1.0, True)])
    assert strong["score100"] == 100 and strong["status"] == "positive"
    assert strong["label"] == "Otimista"
    assert strong["confidence"] == "baixa"
    assert "1" in strong["confidence_reason"]
    weak = _summary([_scoring_article(-1.0, True)])
    assert weak["score100"] == 0 and weak["status"] == "negative"
    assert weak["label"] == "Pessimista"
    assert weak["confidence"] == "baixa"


def test_summary_lexicon_majority_caps_strong_label_at_low_confidence():
    result = _summary([_scoring_article(1.0, False) for _ in range(12)])
    assert result["score100"] == 100
    assert result["label"] == "Otimista"
    assert result["confidence"] == "baixa"
    assert "léxico" in result["confidence_reason"]


def test_summary_plentiful_model_evidence_keeps_strong_label_at_high_confidence():
    positive = _summary([_scoring_article(1.0, True) for _ in range(12)])
    assert positive["label"] == "Fortemente otimista"
    assert positive["confidence"] == "alta"
    negative = _summary([_scoring_article(-1.0, True) for _ in range(12)])
    assert negative["label"] == "Fortemente pessimista"
    assert negative["confidence"] == "alta"


def test_summary_shared_article_across_tickers_does_not_inflate_confidence():
    tickers = [f"TICK{i}" for i in range(10)]
    article = _scoring_article(1.0, True)
    article["tickers"] = tickers
    result = news.summarize([article], tickers, {ticker: .1 for ticker in tickers},
                            {ticker: True for ticker in tickers})
    assert result["score100"] == 100
    assert result["confidence"] == "baixa"
    assert "Fortemente" not in result["label"]
    assert result["label"] == "Otimista"
    assert "1" in result["confidence_reason"]


def test_summary_zero_weight_articles_do_not_raise_confidence():
    positive = _scoring_article(1.0, True)
    positive["tickers"] = ["PETR4"]
    unweighted = []
    for _ in range(9):
        item = _scoring_article(-1.0, True)
        item["tickers"] = ["VALE3"]
        unweighted.append(item)
    result = news.summarize([positive, *unweighted], ["PETR4", "VALE3"], {"PETR4": 1.0, "VALE3": 0.0},
                            {"PETR4": True, "VALE3": True})
    assert result["score100"] == 100
    assert result["confidence"] == "baixa"
    assert result["label"] == "Otimista"


def test_summary_unknown_model_marker_does_not_support_high_confidence():
    unknown = _scoring_article(1.0, True)
    del unknown["is_jev"]
    unknown["engine"] = ""
    result = _summary([{**unknown} for _ in range(12)])
    assert result["confidence"] == "baixa"
    assert result["label"] == "Otimista"


def test_summary_moderate_evidence_reports_moderate_confidence():
    result = _summary([_scoring_article(1.0, True) for _ in range(6)])
    assert result["confidence"] == "moderada"
    assert result["confidence_reason"]
    empty = _summary([])
    assert empty["confidence"] == "baixa" and empty["confidence_reason"]


def test_e2e_us_and_br_mixed_portfolio_duplicates_ambiguous_and_sentiment_modes(client, context, monkeypatch):
    import email.utils
    import urllib.parse

    context.selection = ["AAPL", "V", "PETR4"]
    context.portfolio.tickers = ["AAPL", "V", "PETR4"]
    context.portfolio.weights = {"AAPL": 0.4, "V": 0.2, "PETR4": 0.4}

    published_new = email.utils.format_datetime(dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=15))
    published_old = email.utils.format_datetime(dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=45))

    aapl_rss = (
        f"<rss><channel>"
        f'<item><title>Apple reports record quarterly revenue and raises dividend - Reuters</title>'
        f'<link>https://www.reuters.com/technology/apple-earnings?utm_source=google</link>'
        f'<source url="https://www.reuters.com">Reuters</source><pubDate>{published_new}</pubDate></item>'
        # Duplicate URL differing only by case/tracking param must deduplicate.
        f'<item><title>Apple reports record quarterly revenue and raises dividend - Reuters</title>'
        f'<link>HTTPS://WWW.REUTERS.COM/technology/apple-earnings#section</link>'
        f'<source url="https://www.reuters.com">Reuters</source><pubDate>{published_old}</pubDate></item>'
        # Untrusted aggregator must be rejected.
        f'<item><title>Apple stock could triple - Seeking Alpha</title>'
        f'<link>https://seekingalpha.com/article/123</link>'
        f'<source url="https://seekingalpha.com">Seeking Alpha</source><pubDate>{published_new}</pubDate></item>'
        # Irrelevant non-economic story from an allowlisted publisher must be rejected.
        f'<item><title>Best apple pie recipes for autumn baking - BBC</title>'
        f'<link>https://www.bbc.com/food/apple-pie</link>'
        f'<source url="https://www.bbc.com">BBC</source><pubDate>{published_new}</pubDate></item>'
        f"</channel></rss>"
    ).encode()

    visa_rss = (
        f"<rss><channel>"
        f'<item><title>UK regulator to require Mastercard and Visa to provide detailed financial reports - CNBC</title>'
        f'<link>https://www.cnbc.com/visa-regulator-report</link>'
        f'<source url="https://www.cnbc.com">CNBC</source><pubDate>{published_new}</pubDate></item>'
        # Ambiguous immigration visa story must be rejected.
        f'<item><title>China extends visa-free policy to end-2028 - Reuters</title>'
        f'<link>https://www.reuters.com/world/china-visa-free</link>'
        f'<source url="https://www.reuters.com">Reuters</source><pubDate>{published_new}</pubDate></item>'
        f"</channel></rss>"
    ).encode()

    petr_rss = (
        f"<rss><channel>"
        f'<item><title>Petrobras reporta lucro recorde e dividendos - Valor Econômico</title>'
        f'<link>https://valor.globo.com/petrobras-lucro</link>'
        f'<source url="https://valor.globo.com">Valor Econômico</source><pubDate>{published_new}</pubDate></item>'
        # International publisher in BR feed must be rejected (whitelist isolation).
        f'<item><title>Petrobras dividend update - Reuters</title>'
        f'<link>https://www.reuters.com/petrobras-br-leak</link>'
        f'<source url="https://www.reuters.com">Reuters</source><pubDate>{published_new}</pubDate></item>'
        f"</channel></rss>"
    ).encode()

    seen_urls = []

    class Response:
        def __init__(self, payload):
            self.payload = payload
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, size): return self.payload[:size]

    def urlopen(request, timeout):
        assert timeout == 8
        seen_urls.append(request.full_url)
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query)
        q = qs["q"][0]
        if '"AAPL"' in q:
            assert qs["hl"] == ["en-US"] and qs["gl"] == ["US"] and qs["ceid"] == ["US:en"]
            return Response(aapl_rss)
        if '"Visa Inc"' in q:
            assert qs["hl"] == ["en-US"] and qs["gl"] == ["US"] and qs["ceid"] == ["US:en"]
            return Response(visa_rss)
        assert '"PETR4"' in q
        assert qs["hl"] == ["pt-BR"] and qs["gl"] == ["BR"] and qs["ceid"] == ["BR:pt-419"]
        return Response(petr_rss)

    monkeypatch.setattr(news.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(news, "extract_article_text", lambda url: "")

    # 1. Without Jev: English articles stay visible with original attribution and "Evidência limitada"
    #    (no invented sentiment), while BR control PETR4 is scored normally by the PT lexicon.
    fallback = client.post("/api/news/analyze", json={"revision": 0}).json()
    assert len(seen_urls) == 3
    by_ticker = {article["tickers"][0]: article for article in fallback["articles"]}
    assert set(by_ticker) == {"AAPL", "V", "PETR4"}
    assert len(fallback["articles"]) == 3  # Duplicate AAPL URL deduplicated, untrusted & ambiguous dropped.

    assert by_ticker["AAPL"]["provider"] == "Reuters"
    assert by_ticker["AAPL"]["intensity"] == "Evidência limitada"
    assert by_ticker["AAPL"]["evidence_count"] == 0
    assert by_ticker["AAPL"]["score"] == 0.0
    assert by_ticker["AAPL"]["importance_rank"] == 3

    assert by_ticker["V"]["provider"] == "CNBC"
    assert by_ticker["V"]["intensity"] == "Evidência limitada"
    assert by_ticker["V"]["evidence_count"] == 0

    assert by_ticker["PETR4"]["provider"] == "Valor Econômico"
    assert by_ticker["PETR4"]["sentiment"] == "Otimista"

    tone_by_ticker = {row["ticker"]: row for row in fallback["summary"]["tone"]}
    assert tone_by_ticker["AAPL"]["state"] == "Evidência limitada"
    assert tone_by_ticker["AAPL"]["mean"] is None
    assert tone_by_ticker["V"]["state"] == "Evidência limitada"
    assert tone_by_ticker["PETR4"]["state"] == "Com notícias"
    assert fallback["summary"]["coverage"] == pytest.approx(0.4)
    assert fallback["summary"]["score100"] == 100

    # 2. With Jev enabled: English articles are classified with English instructions and contribute to coverage.
    monkeypatch.setenv("TYPESAFE_API_KEY", "server-secret")
    jev_instructions = []

    def fake_jev(url, **kwargs):
        instructions = kwargs["json"]["questions"]["sentiment"]["instructions"]
        article = kwargs["json"]["state"]["article"]
        jev_instructions.append((article, instructions))
        if "Apple" in article:
            return jev_response(0.85, 0.05, 0.10)
        if "Visa" in article:
            return jev_response(0.10, 0.70, 0.20)
        return jev_response(0.80, 0.10, 0.10)

    monkeypatch.setattr(news.requests, "post", fake_jev)
    scored = client.post("/api/news/analyze", json={"revision": 0}).json()
    assert len(jev_instructions) == 3
    for article_text, instruction in jev_instructions:
        if "Petrobras" in article_text:
            assert "Brazilian Portuguese" in instruction
        else:
            assert "English financial" in instruction

    scored_by_ticker = {article["tickers"][0]: article for article in scored["articles"]}
    assert scored_by_ticker["AAPL"]["is_jev"] is True
    assert scored_by_ticker["AAPL"]["sentiment"] == "Otimista"
    assert scored_by_ticker["V"]["is_jev"] is True
    assert scored_by_ticker["V"]["sentiment"] == "Pessimista"
    assert scored_by_ticker["PETR4"]["is_jev"] is True
    assert scored["summary"]["coverage"] == pytest.approx(1.0)
    assert scored["summary"]["score100"] is not None


def test_e2e_unavailable_international_source_partial_failure_and_refresh(client, context, monkeypatch):
    import email.utils
    import urllib.parse

    context.selection = ["AAPL", "PETR4"]
    context.portfolio.tickers = ["AAPL", "PETR4"]
    context.portfolio.weights = {"AAPL": 0.5, "PETR4": 0.5}

    published = email.utils.format_datetime(dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=10))
    petr_rss = (
        f"<rss><channel>"
        f'<item><title>Petrobras reporta lucro e dividendos - Valor Econômico</title>'
        f'<link>https://valor.globo.com/petr-ok</link>'
        f'<source url="https://valor.globo.com">Valor Econômico</source><pubDate>{published}</pubDate></item>'
        f"</channel></rss>"
    ).encode()
    aapl_rss = (
        f"<rss><channel>"
        f'<item><title>Apple earnings beat Wall Street forecast - Financial Times</title>'
        f'<link>https://www.ft.com/content/apple-ok</link>'
        f'<source url="https://www.ft.com">Financial Times</source><pubDate>{published}</pubDate></item>'
        f"</channel></rss>"
    ).encode()

    fail_us = True
    calls = []

    class Response:
        def __init__(self, payload):
            self.payload = payload
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, size): return self.payload[:size]

    def urlopen(request, timeout):
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query)
        q = qs["q"][0]
        calls.append(qs["hl"][0])
        if '"AAPL"' in q:
            if fail_us:
                raise TimeoutError("EN-US feed unavailable")
            return Response(aapl_rss)
        return Response(petr_rss)

    monkeypatch.setattr(news.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(news, "extract_article_text", lambda url: "")

    initial = client.post("/api/news/analyze", json={"revision": 0}).json()
    feeds = {feed["ticker"]: feed for feed in initial["feeds"]}
    assert feeds["AAPL"]["ok"] is False
    assert feeds["AAPL"]["recent_count"] == 0
    assert feeds["PETR4"]["ok"] is True
    assert feeds["PETR4"]["recent_count"] == 1
    tone = {row["ticker"]: row for row in initial["summary"]["tone"]}
    assert tone["AAPL"]["state"] == "Feed indisponível"
    assert tone["AAPL"]["mean"] is None
    assert tone["PETR4"]["state"] == "Com notícias"
    assert initial["summary"]["coverage"] == pytest.approx(0.5)

    # Refresh clears international caches and recovers when the US feed comes back.
    fail_us = False
    refreshed = client.post("/api/news/refresh", json={"revision": 0}).json()
    feeds_after = {feed["ticker"]: feed for feed in refreshed["feeds"]}
    assert feeds_after["AAPL"]["ok"] is True
    assert feeds_after["AAPL"]["recent_count"] == 1
    assert any(article["provider"] == "Financial Times" for article in refreshed["articles"])
    assert calls.count("en-US") == 2
    assert calls.count("pt-BR") == 2


# ---------------------------------------------------------------------------
# Distinct-story sampling at the portfolio endpoint
# ---------------------------------------------------------------------------

def rss_item(title, link, provider, source_url, published, summary=""):
    import email.utils
    import html as html_module
    description = f"<description>{html_module.escape(summary)}</description>" if summary else ""
    return (
        f"<item><title>{html_module.escape(title)}</title><link>{link}</link>"
        f'<source url="{source_url}">{html_module.escape(provider)}</source>'
        f"<pubDate>{email.utils.format_datetime(published)}</pubDate>{description}</item>"
    )


def rss_feed(items):
    return f"<rss><channel>{''.join(items)}</channel></rss>".encode()


class RssResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, size):
        return self.payload[:size]


def feed_router(feeds_by_marker):
    import urllib.parse

    def urlopen(request, timeout):
        assert timeout == 8
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query)["q"][0]
        for marker, payload in feeds_by_marker.items():
            if marker in query:
                return RssResponse(payload)
        raise AssertionError(f"unexpected feed query: {query}")

    return urlopen


def test_portfolio_xml_shared_story_yields_one_representative_and_one_observation_per_ticker(
    client, context, monkeypatch,
):
    now = dt.datetime.now(dt.timezone.utc)
    context.selection = ["PETR3", "PETR4"]
    context.portfolio.tickers = ["PETR3", "PETR4"]
    context.portfolio.weights = {"PETR3": .5, "PETR4": .5}
    feeds = {
        '"PETR3"': rss_feed([rss_item(
            "Petrobras aprova dividendos de R$ 0,50 por ação", "https://valor.globo.com/a",
            "Valor Econômico", "https://valor.globo.com", now - dt.timedelta(minutes=5))]),
        '"PETR4"': rss_feed([rss_item(
            "Conselho da Petrobras aprova dividendo de R$ 0,50 por ação", "https://infomoney.com.br/b",
            "InfoMoney", "https://infomoney.com.br", now - dt.timedelta(minutes=10))]),
    }
    monkeypatch.setattr(news.urllib.request, "urlopen", feed_router(feeds))
    monkeypatch.setattr(news, "extract_article_text", lambda url: "")

    data = client.post("/api/news/analyze", json={"revision": 0}).json()

    assert len(data["articles"]) == 1
    assert data["articles"][0]["tickers"] == ["PETR3", "PETR4"]
    assert data["summary"]["observation_count"] == 2
    feed_rows = {feed["ticker"]: feed for feed in data["feeds"]}
    assert feed_rows["PETR3"]["recent_count"] == 1
    assert feed_rows["PETR4"]["recent_count"] == 1


def test_irrelevant_or_untrusted_duplicate_cannot_displace_an_eligible_copy(client, context, monkeypatch):
    now = dt.datetime.now(dt.timezone.utc)
    context.selection = ["PETR4", "VALE3"]
    context.portfolio.tickers = ["PETR4", "VALE3"]
    context.portfolio.weights = {"PETR4": .5, "VALE3": .5}
    title = "Petrobras aprova dividendos de R$ 0,50 por ação"
    eligible = rss_item(title, "https://valor.globo.com/a", "Valor Econômico",
                        "https://valor.globo.com", now - dt.timedelta(hours=2))
    # Newer, richer copies that would win representation if they were allowed in.
    untrusted = rss_item(title, "https://blog.example/dup", "Blog Desconhecido",
                         "https://blog.example", now, summary="Cobertura completa do evento.")
    irrelevant = rss_item(title, "https://infomoney.com.br/dup", "InfoMoney",
                          "https://infomoney.com.br", now - dt.timedelta(minutes=5),
                          summary="Petrobras paga proventos aos acionistas.")
    # Same article in one feed: the newer, richer copy is irrelevant, while the
    # older copy carries the ticker in its summary. Relevance must see both.
    unclear_title = "Companhia anuncia resultados do trimestre"
    relevant_copy = rss_item(unclear_title, "https://valor.globo.com/vale-resultado",
                             "Valor Econômico", "https://valor.globo.com",
                             now - dt.timedelta(hours=3), summary="VALE3 registra lucro no trimestre.")
    richer_irrelevant_copy = rss_item(unclear_title, "https://valor.globo.com/vale-resultado",
                                      "Valor Econômico", "https://valor.globo.com",
                                      now - dt.timedelta(minutes=10),
                                      summary="Campeonato de futebol feminino movimenta o fim de semana.")
    feeds = {"PETR4": rss_feed([eligible]),
             "VALE3": rss_feed([untrusted, irrelevant, relevant_copy, richer_irrelevant_copy])}
    monkeypatch.setattr(news.urllib.request, "urlopen", feed_router(feeds))
    monkeypatch.setattr(news, "extract_article_text", lambda url: "")

    data = client.post("/api/news/analyze", json={"revision": 0}).json()

    assert len(data["articles"]) == 2
    petr = next(article for article in data["articles"] if article["tickers"] == ["PETR4"])
    assert petr["link"] == "https://valor.globo.com/a"
    assert petr["provider"] == "Valor Econômico"
    feed_rows = {feed["ticker"]: feed for feed in data["feeds"]}
    assert feed_rows["VALE3"]["recent_count"] == 1


def test_mixed_pt_en_case_preserves_attribution_and_english_fallback(client, context, monkeypatch):
    now = dt.datetime.now(dt.timezone.utc)
    context.selection = ["AAPL", "PETR4"]
    context.portfolio.tickers = ["AAPL", "PETR4"]
    context.portfolio.weights = {"AAPL": .5, "PETR4": .5}
    feeds = {
        '"AAPL"': rss_feed([rss_item(
            "Apple reports record quarterly revenue", "https://www.reuters.com/tech/apple",
            "Reuters", "https://www.reuters.com", now - dt.timedelta(minutes=5))]),
        '"PETR4"': rss_feed([rss_item(
            "Petrobras reporta lucro e dividendos", "https://valor.globo.com/petr",
            "Valor Econômico", "https://valor.globo.com", now - dt.timedelta(minutes=10))]),
    }
    monkeypatch.setattr(news.urllib.request, "urlopen", feed_router(feeds))
    monkeypatch.setattr(news, "extract_article_text", lambda url: "")

    fallback = client.post("/api/news/analyze", json={"revision": 0}).json()
    by_ticker = {article["tickers"][0]: article for article in fallback["articles"]}
    assert by_ticker["AAPL"]["provider"] == "Reuters"
    assert by_ticker["AAPL"]["engine"] == "PLN Léxico (fallback)"
    assert by_ticker["AAPL"]["sentiment"] == "Neutro"
    assert by_ticker["AAPL"]["evidence_count"] == 0
    assert by_ticker["PETR4"]["sentiment"] == "Otimista"

    monkeypatch.setenv("TYPESAFE_API_KEY", "server-secret")
    seen = []

    def post(url, **kwargs):
        seen.append((
            kwargs["json"]["state"]["article"],
            kwargs["json"]["questions"]["sentiment"]["instructions"],
        ))
        return jev_response()

    monkeypatch.setattr(news.requests, "post", post)
    client.post("/api/news/analyze", json={"revision": 0})
    apple_instruction = next(instruction for article, instruction in seen if "Apple" in article)
    assert "English financial" in apple_instruction


def test_syndication_does_not_change_counts_means_coverage_or_score(context, monkeypatch):
    context.portfolio.tickers = ["PETR4"]
    context.portfolio.weights = {"PETR4": 1}

    def entry(title, link, provider, hours):
        item = story(title, link, age=hours)
        item["provider"] = provider
        return item

    earnings = "Petrobras registra lucro no 3T25"
    opposing = "Petrobras registra prejuizo no 3T25"
    baseline_items = [
        entry(earnings, "https://valor.globo.com/a", "Valor Econômico", 1),
        entry(opposing, "https://folha.uol.com.br/b", "Folha de S.Paulo", 2),
    ]
    syndicated_items = baseline_items + [
        entry("Petrobras reporta lucro no terceiro trimestre de 2025",
              "https://infomoney.com.br/c", "InfoMoney", 3),
        entry("Petrobras anuncia lucro do 3T25", "https://estadao.com.br/d", "Estadão", 4),
    ]

    def controlled(items, texts, ctx):
        results = []
        for item in items:
            negative = "prejuizo" in item["title"].casefold()
            results.append({
                "sentiment": "Pessimista" if negative else "Otimista",
                "score": -1.0 if negative else 1.0,
                "scores": [], "is_jev": False, "engine": "PLN Léxico (fallback)",
                "pos_terms": [] if negative else ["lucro"],
                "neg_terms": ["prejuizo"] if negative else [],
                "evidence_count": 2, "raw_text_length": 6,
            })
        return results

    runs = []

    def run(items):
        monkeypatch.setattr(news, "get_brazilian_news",
                            lambda ticker: {"ok": True, "items": items})
        extracted = []
        monkeypatch.setattr(news, "_cached_article_text", lambda url: extracted.append(url) or "")
        classified = []

        def classify(rows, texts, ctx):
            classified.append(len(rows))
            return controlled(rows, texts, ctx)

        monkeypatch.setattr(news, "_classify_articles", classify)
        data = news.analyze_portfolio(context, context.portfolio)
        runs.append((data, extracted, classified))
        return data, extracted, classified

    baseline, base_extracted, base_classified = run(baseline_items)
    syndicated, syn_extracted, syn_classified = run(syndicated_items)

    def metrics(data):
        summary = data["summary"]
        return {
            "counts": summary["counts"],
            "direction_totals": {
                key: sum(row[key] for row in summary["distribution"])
                for key in ("positive", "neutral", "negative")
            },
            "per_ticker_means": [row["mean"] for row in summary["tone"]],
            "coverage": summary["coverage"],
            "observation_count": summary["observation_count"],
            "weighted_score": summary["raw_score"],
            "score100": summary["score100"],
        }

    assert metrics(syndicated) == metrics(baseline)
    assert len(baseline["articles"]) == 2
    assert len(syndicated["articles"]) == 2
    assert len(base_extracted) == len(baseline["articles"])
    assert len(syn_extracted) == len(syndicated["articles"])
    assert base_classified == syn_classified == [2]


def test_one_extraction_and_classification_per_selected_story_and_no_extra_fetches(client, context, monkeypatch):
    now = dt.datetime.now(dt.timezone.utc)
    context.selection = ["PETR3", "PETR4", "WEGE3"]
    context.portfolio.tickers = ["PETR3", "PETR4", "WEGE3"]
    context.portfolio.weights = {"PETR3": .3, "PETR4": .4, "WEGE3": .3}
    shared = "Petrobras aprova dividendos de R$ 0,50 por ação"
    feeds = {
        '"PETR3"': rss_feed([
            rss_item(shared, "https://valor.globo.com/a", "Valor Econômico",
                     "https://valor.globo.com", now - dt.timedelta(minutes=5)),
            rss_item(shared, "https://valor.globo.com/a?utm_source=google", "Valor Econômico",
                     "https://valor.globo.com", now - dt.timedelta(minutes=6)),
        ]),
        '"PETR4"': rss_feed([
            rss_item(shared, "https://infomoney.com.br/a", "InfoMoney",
                     "https://infomoney.com.br", now - dt.timedelta(minutes=7)),
            rss_item("Petrobras anuncia dividendos de R$ 0,75 por ação", "https://estadao.com.br/unique",
                     "Estadão", "https://estadao.com.br", now - dt.timedelta(minutes=8)),
        ]),
        '"WEGE3"': rss_feed([]),
    }
    fetched = []
    router = feed_router(feeds)

    def urlopen(request, timeout):
        fetched.append(request.full_url)
        return router(request, timeout)

    monkeypatch.setattr(news.urllib.request, "urlopen", urlopen)
    extracted = []
    monkeypatch.setattr(news, "_cached_article_text", lambda url: extracted.append(url) or "")
    real_classify = news._classify_articles
    classified = []

    def classify(items, texts, ctx):
        classified.append(len(items))
        return real_classify(items, texts, ctx)

    monkeypatch.setattr(news, "_classify_articles", classify)

    data = client.post("/api/news/analyze", json={"revision": 0}).json()

    assert len(fetched) == 3  # one RSS request per ticker, no per-item or resolver calls
    assert len(data["articles"]) == 2
    assert len(extracted) == len(data["articles"])
    assert classified == [len(data["articles"])]
    feed_rows = {feed["ticker"]: feed for feed in data["feeds"]}
    assert feed_rows["PETR3"]["recent_count"] == 1
    assert feed_rows["PETR4"]["recent_count"] == 2
    assert feed_rows["WEGE3"]["recent_count"] == 0


def test_english_event_across_two_outlets_collapses_cleanly(client, context, monkeypatch):
    now = dt.datetime.now(dt.timezone.utc)
    context.selection = ["AAPL"]
    context.portfolio.tickers = ["AAPL"]
    context.portfolio.weights = {"AAPL": 1}
    feeds = {'"AAPL"': rss_feed([
        rss_item("Apple reports Q3 2025 earnings", "https://www.reuters.com/tech/apple",
                 "Reuters", "https://www.reuters.com", now - dt.timedelta(minutes=5)),
        rss_item("Apple posts third quarter 2025 results", "https://www.cnbc.com/tech/apple",
                 "CNBC", "https://www.cnbc.com", now - dt.timedelta(minutes=10)),
    ])}
    monkeypatch.setattr(news.urllib.request, "urlopen", feed_router(feeds))
    monkeypatch.setattr(news, "extract_article_text", lambda url: "")

    data = client.post("/api/news/analyze", json={"revision": 0}).json()

    assert len(data["articles"]) == 1
    assert data["articles"][0]["tickers"] == ["AAPL"]
    assert data["summary"]["observation_count"] == 1
    assert data["feeds"][0]["recent_count"] == 1


def test_news_uses_selection_without_portfolio(client, context, monkeypatch):
    monkeypatch.setattr(news, "get_portfolio_news", lambda ticker: {"ok": True, "items": []})
    replace_selection(context, ["PETR4"], 0)
    for endpoint in ("analyze", "refresh"):
        response = client.post(f"/api/news/{endpoint}", json={"revision": 1, "portfolio_id": None})
        assert response.status_code == 200
        assert response.json()["weights"] == {"PETR4": 1.0}
        assert response.json()["portfolio_id"] is None
        assert context.portfolio is None
    replace_selection(context, [], 1)
    assert client.post("/api/news/analyze", json={"revision": 2}).status_code == 422
