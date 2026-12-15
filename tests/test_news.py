import datetime
import email.utils
import html
import itertools

import pytest

from utils.news import (
    INTERNATIONAL_TRUSTED_NEWS_SOURCES,
    TICKER_TO_COMPANY,
    TRUSTED_NEWS_SOURCES,
    aggregate_ticker_sentiment,
    analise_sentimento_pln,
    build_brazil_market_news_query,
    build_global_market_news_query,
    build_international_news_query,
    build_news_query,
    google_news_article_id,
    has_scoring_evidence,
    html_to_text,
    is_international_news_asset,
    is_relevant_company_news,
    is_trusted_international_news_source,
    is_trusted_news_source,
    merge_shared_articles,
    parse_rss_candidates,
    parse_rss_items,
    rank_news_importance,
    recent_rss_sample,
    resolve_google_news_url,
    rss_snippet,
    sentiment_intensity,
    ticker_tone_rows,
)


def test_news_queries_use_quoted_tickers_and_specific_issuer_names():
    for ticker, company in TICKER_TO_COMPANY.items():
        assert build_news_query(ticker) == f'"{ticker}" OR "{company}"'

    assert build_news_query("VALE3") == '"VALE3" OR "Vale S.A."'
    assert build_news_query("RENT3") == '"RENT3" OR "Localiza Rent a Car"'
    assert build_news_query("UNKNOWN") == '"UNKNOWN"'


def test_news_importance_ranks_material_events_above_promotions_and_complaints():
    assert rank_news_importance("Banco patrocina evento esportivo") == 1
    assert rank_news_importance("Consumidor fala mal do atendimento do banco") == 1
    assert rank_news_importance("Consumidor faz reclamação e crítica ao banco") == 1
    assert rank_news_importance("Companhia reporta lucro e dividendos recordes") == 3
    assert rank_news_importance("Empresa apresenta um novo aplicativo") == 2


def test_rss_filters_recent_parseable_items_deduplicates_and_sorts():
    now = datetime.datetime(2025, 1, 8, 12, tzinfo=datetime.timezone.utc)
    xml = b'''<rss><channel>
      <item><title>Older</title><link>https://x/old</link><pubDate>Tue, 31 Dec 2024 12:00:00 GMT</pubDate></item>
      <item><title>First</title><link>HTTPS://x/a</link><pubDate>Tue, 07 Jan 2025 09:00:00 -0300</pubDate></item>
      <item><title>First duplicate URL</title><link>https://x/a</link><pubDate>Tue, 07 Jan 2025 10:00:00 GMT</pubDate></item>
      <item><title>Second</title><link>https://x/other</link><pubDate>Tue, 07 Jan 2025 11:00:00 GMT</pubDate></item>
      <item><title>Unparseable</title><link>https://x/no-date</link><pubDate>yesterday</pubDate></item>
      <item><title>Newest</title><link>https://x/new</link><pubDate>Wed, 08 Jan 2025 11:00:00 +0000</pubDate></item>
      <item><title>At cutoff</title><link>https://x/cutoff</link><pubDate>Wed, 01 Jan 2025 12:00:00 GMT</pubDate></item>
      <item><title>Fourth</title><link>https://x/fourth</link><pubDate>Wed, 08 Jan 2025 10:00:00 GMT</pubDate></item>
    </channel></rss>'''

    items = parse_rss_items(xml, now=now)

    assert [item["link"] for item in items] == [
        "https://x/new", "https://x/fourth", "HTTPS://x/a", "https://x/other", "https://x/cutoff"
    ]
    assert items[0]["published"].tzinfo is not None


def test_rss_duplicate_url_keeps_newest_item_even_when_older_item_appears_first():
    now = datetime.datetime(2025, 1, 8, 12, tzinfo=datetime.timezone.utc)
    xml = b'''<rss><channel>
      <item><title>Older headline</title><link>https://x/story</link><pubDate>Tue, 07 Jan 2025 09:00:00 GMT</pubDate></item>
      <item><title>Updated headline</title><link>HTTPS://x/story</link><pubDate>Tue, 07 Jan 2025 10:00:00 GMT</pubDate></item>
    </channel></rss>'''

    items = parse_rss_items(xml, now=now)

    assert [item["title"] for item in items] == ["Updated headline"]


def test_rss_equivalent_headlines_collapse_across_query_ids_but_distinct_titles_survive():
    now = datetime.datetime(2025, 1, 8, 12, tzinfo=datetime.timezone.utc)
    xml = b'''<rss><channel>
      <item><title>Same headline</title><link>https://x/story?id=1&amp;utm_source=a</link><pubDate>Wed, 08 Jan 2025 11:00:00 GMT</pubDate></item>
      <item><title>Different headline</title><link>https://x/story?id=2</link><pubDate>Wed, 08 Jan 2025 10:00:00 GMT</pubDate></item>
      <item><title>Same headline</title><link>https://x/story?id=3</link><pubDate>Wed, 08 Jan 2025 09:00:00 GMT</pubDate></item>
      <item><title>same HEADLINE!</title><link>https://x/story?id=4</link><pubDate>Wed, 08 Jan 2025 08:00:00 GMT</pubDate></item>
    </channel></rss>'''

    items = parse_rss_items(xml, now=now)

    assert [item["title"] for item in items] == ["Same headline", "Different headline"]
    # The same-title component keeps its newest member as representative.
    assert items[0]["link"] == "https://x/story?id=1&utm_source=a"


def _rss_xml(entries):
    body = "".join(
        "<item><title>{title}</title><link>{link}</link><pubDate>{date}</pubDate>"
        "<source url=\"{source_url}\">{provider}</source>"
        "<description>{description}</description></item>".format(
            title=html.escape(title), link=html.escape(link), date=date,
            provider=html.escape(provider), source_url=html.escape(source_url),
            description=html.escape(description),
        )
        for title, link, date, provider, source_url, description in entries
    )
    return f"<rss><channel>{body}</channel></rss>".encode()


def test_rss_tracking_variants_and_opaque_google_links_with_equivalent_titles_collapse():
    now = datetime.datetime(2025, 1, 8, 12, tzinfo=datetime.timezone.utc)
    xml = _rss_xml([
        ("Petrobras aprova dividendos - Valor Econômico",
         "https://news.google.com/rss/articles/AAA?oc=5&utm_source=feed",
         "Wed, 08 Jan 2025 11:00:00 GMT", "Valor Econômico", "https://valor.globo.com", ""),
        ("Petrobras aprova dividendos | InfoMoney",
         "https://news.google.com/rss/articles/BBB?oc=5",
         "Wed, 08 Jan 2025 10:00:00 GMT", "InfoMoney", "https://infomoney.com.br", ""),
        ("PETROBRAS APROVA DIVIDENDOS!",
         "https://news.google.com/rss/articles/CCC?oc=5",
         "Wed, 08 Jan 2025 09:00:00 GMT", "Estadão", "https://estadao.com.br", ""),
    ])

    items = parse_rss_items(xml, now=now)

    assert len(items) == 1
    assert items[0]["link"].startswith("https://news.google.com/rss/articles/AAA")


def test_rss_three_row_url_title_bridge_collapses_in_every_permutation():
    now = datetime.datetime(2025, 1, 8, 12, tzinfo=datetime.timezone.utc)
    rows = [
        ("Alpha story", "https://x/a", "Wed, 08 Jan 2025 11:00:00 GMT"),
        ("Beta story", "https://x/a", "Wed, 08 Jan 2025 10:00:00 GMT"),
        ("Beta story", "https://x/b", "Wed, 08 Jan 2025 09:00:00 GMT"),
    ]
    representatives = set()
    for permutation in itertools.permutations(rows):
        entries = [(title, link, date, "", "", "") for title, link, date in permutation]
        items = parse_rss_items(_rss_xml(entries), now=now)
        assert len(items) == 1
        representatives.add((items[0]["title"], items[0]["link"], items[0]["published"]))

    # A/B share a URL, B/C share a title: one component, one deterministic representative.
    assert representatives == {("Alpha story", "https://x/a", datetime.datetime(
        2025, 1, 8, 11, tzinfo=datetime.timezone.utc))}


def test_rss_six_day_gap_still_collapses_exact_reposts():
    now = datetime.datetime(2025, 1, 8, 12, tzinfo=datetime.timezone.utc)
    xml = _rss_xml([
        ("Mesma matéria", "https://x/repost?utm_source=a", "Thu, 02 Jan 2025 12:00:00 GMT", "", "", ""),
        ("Mesma matéria", "https://x/repost", "Wed, 08 Jan 2025 11:00:00 GMT", "", "", ""),
    ])

    items = parse_rss_items(xml, now=now)

    assert len(items) == 1
    assert items[0]["link"] == "https://x/repost"


def test_parse_rss_candidates_keeps_duplicates_for_later_grouping():
    now = datetime.datetime(2025, 1, 8, 12, tzinfo=datetime.timezone.utc)
    xml = _rss_xml([
        ("Story", "https://x/a", "Wed, 08 Jan 2025 11:00:00 GMT", "", "", ""),
        ("Story", "https://x/a", "Wed, 08 Jan 2025 10:00:00 GMT", "", "", ""),
    ])

    assert len(parse_rss_candidates(xml, now=now)) == 2
    assert len(parse_rss_items(xml, now=now)) == 1


def test_shared_article_representative_metadata_and_tickers_are_permutation_invariant():
    rows = [
        {"ticker": "PETR4", "title": "Petrobras lucra", "link": "https://x/s?utm_source=a",
         "published": datetime.datetime(2025, 1, 8, 11, tzinfo=datetime.timezone.utc),
         "summary": "", "provider": "Valor Econômico"},
        {"ticker": "PETR3", "title": "Petrobras lucra!", "link": "https://x/s",
         "published": datetime.datetime(2025, 1, 8, 10, tzinfo=datetime.timezone.utc),
         "summary": "Lede substancial da história", "provider": "InfoMoney"},
        {"ticker": "VALE3", "title": "Vale cai", "link": "https://x/v",
         "published": datetime.datetime(2025, 1, 8, 9, tzinfo=datetime.timezone.utc)},
    ]
    seen = set()
    for permutation in itertools.permutations(rows):
        merged = merge_shared_articles(list(permutation))
        shared = next(item for item in merged if "Petrobras" in item["title"])
        seen.add((shared["link"], shared["title"], shared["provider"], shared["summary"],
                  tuple(shared["tickers"])))

    # The richer RSS lede wins over the newer bare copy, identically in every order.
    assert seen == {("https://x/s", "Petrobras lucra!", "InfoMoney",
                     "Lede substancial da história", ("PETR3", "PETR4"))}


def test_empty_comparison_keys_never_bridge_unrelated_rows():
    rows = [
        {"ticker": "A", "title": "", "link": "https://x/a"},
        {"ticker": "B", "title": "!!! ???", "link": "https://x/b"},
        {"ticker": "C", "title": "Same", "link": "not a url"},
        {"ticker": "D", "title": "Same", "link": ""},
    ]

    merged = merge_shared_articles(rows)

    assert len(merged) == 3
    shared = next(item for item in merged if item["title"] == "Same")
    assert shared["tickers"] == ["C", "D"]


def test_unsafe_links_are_not_identity_keys():
    rows = [
        {"ticker": "A", "title": "Primeira", "link": "javascript:alert(1)"},
        {"ticker": "B", "title": "Segunda", "link": "javascript:alert(1)"},
    ]

    assert len(merge_shared_articles(rows)) == 2


def test_distinct_semantic_query_ids_with_distinct_titles_stay_separate():
    rows = [
        {"ticker": "A", "title": "Petrobras aprova dividendos", "link": "https://x/s?id=1"},
        {"ticker": "B", "title": "Petrobras anuncia recompra", "link": "https://x/s?id=2"},
    ]

    assert len(merge_shared_articles(rows)) == 2


def test_genuine_trailing_dash_clause_is_not_stripped_as_a_publisher():
    rows = [
        {"ticker": "A", "title": "Petrobras anuncia plano - analistas veem risco", "link": "https://x/a"},
        {"ticker": "B", "title": "Petrobras anuncia plano", "link": "https://x/b"},
    ]

    assert len(merge_shared_articles(rows)) == 2


def test_delimited_known_masthead_suffix_is_stripped_for_identity_only():
    rows = [
        {"ticker": "A", "title": "Petrobras anuncia plano - Valor Econômico",
         "link": "https://x/a", "provider": "Valor Econômico"},
        {"ticker": "B", "title": "Petrobras anuncia plano", "link": "https://x/b"},
    ]

    merged = merge_shared_articles(rows)

    assert len(merged) == 1
    assert merged[0]["title"] == "Petrobras anuncia plano - Valor Econômico"


@pytest.mark.parametrize(("left", "right"), [
    ("Lucro cresce 1.5% no trimestre", "Lucro cresce 15% no trimestre"),
    ("Ação recua -2% no dia", "Ação recua +2% no dia"),
    ("Receita de R$ 1,5 bi", "Receita de R$ 15 bi"),
])
def test_financially_meaningful_numeric_differences_remain_distinct(left, right):
    rows = [
        {"ticker": "A", "title": left, "link": "https://x/a"},
        {"ticker": "B", "title": right, "link": "https://x/b"},
    ]

    assert len(merge_shared_articles(rows)) == 2


def test_shared_articles_are_displayed_once_but_count_for_each_asset():
    rows = [
        {"ticker": "AAA", "title": "Company reports gains", "link": "https://news.example/story?utm_source=aaa", "score": 0.8},
        {"ticker": "BBB", "title": "Company reports gains", "link": "HTTPS://NEWS.EXAMPLE/story#top", "score": 0.8},
    ]

    articles = merge_shared_articles(rows)
    per_ticker_items = [
        {"ticker": ticker, "score": article["score"]}
        for article in articles
        for ticker in article["tickers"]
    ]
    score, coverage = aggregate_ticker_sentiment(
        per_ticker_items, {"AAA": 0.25, "BBB": 0.5, "CCC": 0.25}
    )

    assert len(articles) == 1
    assert articles[0]["tickers"] == ["AAA", "BBB"]
    assert abs(score - 0.8) < 1e-9
    assert coverage == 0.75


def test_per_ticker_sample_keeps_newest_ten_after_freshness_and_dedup_before_merge():
    now = datetime.datetime(2025, 1, 8, 12, tzinfo=datetime.timezone.utc)
    def entry(index, published, link=None):
        url = link or f"https://x/story/{index}"
        return (f"<item><title>Story {index}</title><link>{url}</link>"
                f"<pubDate>{email.utils.format_datetime(published, usegmt=True)}</pubDate></item>")

    # A cached feed can still contain an item just beyond the rolling cutoff.
    old = entry("old", now - datetime.timedelta(days=7, minutes=1))
    entries = [entry(i, now - datetime.timedelta(hours=i + 1)) for i in range(12)]
    duplicate = entry("dup", now - datetime.timedelta(hours=13), "https://x/story/0")
    xml_a = f"<rss><channel>{old}{''.join(reversed(entries))}{duplicate}</channel></rss>".encode()
    xml_b = f"<rss><channel>{entries[0]}{''.join(entry(f'b{i}', now - datetime.timedelta(hours=i + 1)) for i in range(10))}</channel></rss>".encode()
    rows = [
        {**item, "ticker": ticker}
        for ticker, xml in (("AAA", xml_a), ("BBB", xml_b))
        for item in recent_rss_sample(parse_rss_items(xml, now - datetime.timedelta(hours=1)), now)
    ]
    assert len(parse_rss_items(xml_a, now - datetime.timedelta(hours=1))) == 13
    assert [item["link"] for item in rows if item["ticker"] == "AAA"] == [
        f"https://x/story/{i}" for i in range(10)
    ]
    assert len([item for item in rows if item["ticker"] == "BBB"]) == 10
    merged = merge_shared_articles(rows)
    assert len(merged) == 19
    assert merged[0]["tickers"] == ["AAA", "BBB"]


def test_petrobras_despenca_headline_is_pessimistic_with_one_negative_term():
    result = analise_sentimento_pln(
        "Petrobras despenca e arrasta Ibovespa (IBOV), enquanto dólar e euro avançam", ""
    )
    assert result["sentiment"] == "Pessimista"
    assert result["score"] == -1.0
    assert result["neg_terms"] == ["despenca"]
    assert result["pos_terms"] == []
    assert result["evidence_count"] == 1


def test_single_term_lexicon_score_is_labeled_low_evidence_not_high_intensity():
    assert sentiment_intensity(1.0, evidence_count=1) == "Evidência limitada"
    assert sentiment_intensity(1.0, evidence_count=2) == "Alto"


def test_lexicon_flips_simple_negation_and_marks_single_term_evidence():
    no_profit = analise_sentimento_pln("Sem lucro no trimestre", "")
    no_loss = analise_sentimento_pln("Não houve prejuízo no trimestre", "")

    assert (no_profit["sentiment"], no_profit["score"], no_profit["evidence_count"]) == (
        "Pessimista", -1.0, 1
    )
    assert (no_loss["sentiment"], no_loss["score"], no_loss["evidence_count"]) == (
        "Otimista", 1.0, 1
    )


def test_negation_does_not_flip_a_second_term_in_the_same_clause():
    result = analise_sentimento_pln("Sem prejuízo e queda", "")

    assert result["pos_terms"] == ["prejuizo"]
    assert result["neg_terms"] == ["queda"]
    assert result["sentiment"] == "Neutro"


def test_portfolio_aggregation_weights_ticker_mean_and_excludes_uncovered_weight():
    items = [
        {"ticker": "AAA", "score": 1.0},
        {"ticker": "AAA", "score": -1.0},
        {"ticker": "BBB", "score": 0.5},
    ]

    score, coverage = aggregate_ticker_sentiment(items, {"AAA": 0.25, "BBB": 0.25, "CCC": 0.5})

    assert score == 0.25
    assert coverage == 0.5


def test_rss_description_is_plain_text_and_utc():
    now = datetime.datetime(2025, 1, 8, 12, tzinfo=datetime.timezone.utc)
    xml = b'''<rss><channel><item><title>News</title><link>https://example.com/a</link>
    <description>&lt;p&gt;Profit &amp;amp; loss&lt;/p&gt;</description>
    <pubDate>Wed, 08 Jan 2025 11:00:00 GMT</pubDate></item></channel></rss>'''
    item = parse_rss_items(xml, now)[0]
    assert item['summary'] == 'Profit & loss'
    assert item['date'].endswith('UTC')


def test_distinct_queries_do_not_merge_but_tracking_does():
    rows = [{'ticker': ticker, 'title': title, 'link': link} for ticker, title, link in [
        ('A', 'Same', 'https://example.com/story?id=1&utm_source=x'),
        ('B', 'Different', 'https://example.com/story?id=2'),
        ('C', 'Same', 'https://example.com/story?utm_medium=rss&id=1'),
    ]]
    merged = merge_shared_articles(rows)
    assert len(merged) == 2
    assert merged[0]['tickers'] == ['A', 'C']


def test_lexicon_sentence_boundary_phrase_repetition_and_word_count():
    result = analise_sentimento_pln('Não. lucro; reduz dívida e reduz dívida', '')
    assert result['pos_terms'] == ['lucro', 'reduz divida', 'reduz divida']
    assert result['raw_text_length'] == 7


def test_article_extraction_rejects_private_and_redirects(monkeypatch):
    import socket
    import pytest
    from utils import news

    monkeypatch.setattr(socket, 'getaddrinfo', lambda *args, **kwargs: [(socket.AF_INET, 0, 0, '', ('127.0.0.1', 80))])
    for url in ('file:///etc/passwd', 'http://user:pass@example.com', 'http://example.com'):
        with pytest.raises(ValueError):
            news.extract_article_text(url)

    monkeypatch.setattr(socket, 'getaddrinfo', lambda host, *args, **kwargs: [(socket.AF_INET, 0, 0, '', ('127.0.0.1' if host == '127.0.0.1' else '8.8.8.8', 80))])
    class Response:
        status = 302
        def getheader(self, name, default=None):
            return 'http://127.0.0.1/private' if name == 'Location' else default
    class Conn:
        sock = type("Sock", (), {"settimeout": lambda self, timeout: None})()
        def close(self): pass
    monkeypatch.setattr(news, '_open_article', lambda *args: (Conn(), Response()))
    with pytest.raises(ValueError):
        news.extract_article_text('http://example.com/story')


def test_article_extraction_html_and_limits(monkeypatch):
    from utils import news
    monkeypatch.setattr(news, '_public_address', lambda url: (type('URL', (), {'scheme': 'https'})(), '8.8.8.8', 443))
    class Conn:
        sock = type("Sock", (), {"settimeout": lambda self, timeout: None})()
        def close(self): pass
    class Response:
        status = 200
        def __init__(self, body, content_type='text/html'):
            self.body, self.content_type = body, content_type
        def getheader(self, name, default=None):
            return self.content_type if name == 'Content-Type' else default
        def read1(self, limit):
            chunk, self.body = self.body[:limit], self.body[limit:]
            return chunk
    paragraph = 'Useful publisher paragraph with sufficient content to analyze. ' * 5
    body = f'<article><nav>junk</nav><p>{paragraph}</p></article>'.encode()
    monkeypatch.setattr(news, '_open_article', lambda *args: (Conn(), Response(body)))
    assert news.extract_article_text('https://example.com') == paragraph.strip()
    monkeypatch.setattr(news, '_open_article', lambda *args: (Conn(), Response(body, 'image/png')))
    assert news.extract_article_text('https://example.com') == ''
    monkeypatch.setattr(news, '_open_article', lambda *args: (Conn(), Response(b'x' * (1024 * 1024 + 1))))
    assert news.extract_article_text('https://example.com') == ''


def test_article_timeout_falls_back_per_item(monkeypatch):
    import socket
    from utils import news
    monkeypatch.setattr(news, '_public_address', lambda url: (None, '8.8.8.8', 443))
    def timed_out(*args):
        raise socket.timeout('blocked')
    monkeypatch.setattr(news, '_open_article', timed_out)
    # The page isolates extraction errors per URL and retains the RSS description.
    try:
        news.extract_article_text('https://example.com')
    except socket.timeout:
        assert analise_sentimento_pln('lucro', 'queda')['evidence_count'] == 2
    else:
        assert False, 'timeout must reach the caller for RSS fallback'


def test_tone_rows_shared_article_coverage_and_raw_weights():
    articles = merge_shared_articles([
        {"ticker": "AAA", "title": "Shared", "link": "https://x/shared?utm_source=a", "score": 1, "sentiment": "Otimista"},
        {"ticker": "BBB", "title": "Shared", "link": "https://x/shared", "score": 1, "sentiment": "Otimista"},
        {"ticker": "AAA", "title": "Exclusive", "link": "https://x/exclusive", "score": -1, "sentiment": "Pessimista"},
    ])
    assert len(articles) == 2
    assert len([a for a in articles if "BBB" in a["tickers"]]) == 1  # ticker filter keeps shared card
    observations = [{"ticker": t, "score": a["score"]} for a in articles for t in a["tickers"]]
    for weights in ({"AAA": .2, "BBB": .3, "CCC": .5}, {"AAA": 2, "BBB": 3, "CCC": 5}):
        rows = ticker_tone_rows(articles, list(weights), weights, {"AAA": True, "BBB": True, "CCC": True})
        score, coverage = aggregate_ticker_sentiment(observations, weights)
        assert (score, coverage, int((score + 1) * 50)) == (.6, .5, 80)
        assert [(r["count"], r["positive"], r["neutral"], r["negative"], r["mean"])
                for r in rows] == [(2, 1, 0, 1, 0), (1, 1, 0, 0, 1), (0, 0, 0, 0, None)]
        assert [r["contribution"] for r in rows] == [0, 30, None]
        assert sum(r["contribution"] for r in rows if r["contribution"] is not None) == 50 * score
        assert [r["covered_share"] for r in rows] == [.4, .6, None]


def test_tone_rows_distinguish_failed_and_empty_feeds_without_neutral_score():
    weights = {"AAA": .4, "BBB": .6}
    for status, expected in [
        ({"AAA": True, "BBB": True}, ["Sem notícias nos últimos 7 dias"] * 2),
        ({"AAA": False, "BBB": False}, ["Feed indisponível"] * 2),
        ({"AAA": False, "BBB": True}, ["Feed indisponível", "Sem notícias nos últimos 7 dias"]),
    ]:
        rows = ticker_tone_rows([], list(weights), weights, status)
        score, coverage = aggregate_ticker_sentiment([], weights)
        assert [r["state"] for r in rows] == expected
        assert all(r["count"] == 0 and r["mean"] is None and r["contribution"] is None for r in rows)
        assert (score, coverage) == (0, 0)
        display = str(int((score + 1) * 50)) if coverage else "—"
        assert display == "—"

    article = [{"tickers": ["BBB"], "score": 1, "sentiment": "Otimista"}]
    rows = ticker_tone_rows(article, list(weights), weights, {"AAA": False, "BBB": True})
    assert rows[0]["state"] == "Feed indisponível"
    assert rows[1]["contribution"] == 50
    assert aggregate_ticker_sentiment([{"ticker": "BBB", "score": 1}], weights) == (1, .6)


@pytest.mark.parametrize(("headline", "sentiment", "score"), [
    ("Lucro da Petrobras cai 30% no trimestre", "Pessimista", -1.0),
    ("Lucro do Itaú fica abaixo do esperado", "Pessimista", -1.0),
    ("Vale corta dividendos", "Pessimista", -1.0),
    ("Banco do Brasil eleva provisões e lucro encolhe", "Pessimista", -1.0),
    ("Dólar em alta pressiona custos da Embraer", "Pessimista", -1.0),
    ("Prejuízo da Azul diminui 80%", "Otimista", 1.0),
    ("Ação da Magalu dispara 15% após balanço", "Otimista", 1.0),
])
def test_lexicon_scores_headline_direction_not_topic_alone(headline, sentiment, score):
    result = analise_sentimento_pln(headline, "")
    assert (result["sentiment"], result["score"]) == (sentiment, score)


@pytest.mark.parametrize(("headline", "sentiment"), [
    ("Lucro acima das estimativas do consenso", "Otimista"),
    ("Lucro abaixo das expectativas", "Pessimista"),
    ("Queda da inadimplência segue no trimestre", "Otimista"),
    ("Alta da inadimplência preocupa", "Pessimista"),
    ("Lucro não cai no trimestre", "Otimista"),
    ("Sem queda do lucro no trimestre", "Otimista"),
    ("Lucro sobe e dívida cai", "Otimista"),
    ("Lucro forte, dividendos recordes", "Otimista"),
    ("Vendas fracas pesam sobre a ação", "Pessimista"),
])
def test_lexicon_pairs_topic_with_direction_and_flips_negated_direction(headline, sentiment):
    assert analise_sentimento_pln(headline, "")["sentiment"] == sentiment


def test_lexicon_ignores_market_moves_without_a_stock_topic():
    result = analise_sentimento_pln("Dólar sobe e bolsa fecha em alta", "")

    assert result["sentiment"] == "Neutro"
    assert result["evidence_count"] == 0
    assert sentiment_intensity(result["score"], result["evidence_count"]) == "Evidência limitada"


def test_lexicon_title_and_summary_never_pair_across_the_boundary():
    result = analise_sentimento_pln("Lucro", "cai")

    assert result["pos_terms"] == ["lucro"]
    assert result["neg_terms"] == ["cai"]
    assert result["sentiment"] == "Neutro"


def test_limited_evidence_items_stay_visible_but_do_not_drive_tone_rows():
    articles = [
        {"tickers": ["AAA"], "score": 1, "sentiment": "Otimista", "intensity": "Evidência limitada"},
        {"tickers": ["BBB"], "score": -1, "sentiment": "Pessimista", "intensity": "Médio"},
    ]
    assert has_scoring_evidence(articles[0]) is False
    assert has_scoring_evidence(articles[1]) is True

    rows = ticker_tone_rows(articles, ["AAA", "BBB"], {"AAA": .5, "BBB": .5}, {"AAA": True, "BBB": True})

    assert rows[0]["state"] == "Evidência limitada"
    assert (rows[0]["count"], rows[0]["positive"], rows[0]["mean"]) == (1, 1, None)
    assert (rows[0]["covered_share"], rows[0]["contribution"]) == (None, None)
    assert rows[1]["covered_share"] == 1
    assert rows[1]["contribution"] == -50


def test_trusted_news_sources_accept_only_validated_financial_publishers():
    for domain, label in TRUSTED_NEWS_SOURCES.items():
        assert is_trusted_news_source(source_url=f"https://{domain}")
        assert is_trusted_news_source(source_url=f"https://www.{domain}")
        assert is_trusted_news_source(provider=label)

    assert not is_trusted_news_source(source_url="https://www.instagram.com", provider="Instagram")
    assert not is_trusted_news_source(source_url="https://futebolpaulista.com.br", provider="Federação Paulista de Futebol")
    assert not is_trusted_news_source(source_url="https://grudiario.com.br", provider="GRU Diário")
    assert not is_trusted_news_source(source_url="https://evil.example", provider="Valor Econômico")

    now = datetime.datetime(2025, 1, 8, 12, tzinfo=datetime.timezone.utc)
    xml = b'''<rss><channel>
      <item>
        <title>Petrobras anuncia plano de investimentos - Valor Econ\xc3\xb4mico</title>
        <link>https://news.google.com/rss/articles/1</link>
        <source url="https://valor.globo.com">Valor Econ\xc3\xb4mico</source>
        <pubDate>Wed, 08 Jan 2025 11:00:00 GMT</pubDate>
      </item>
      <item>
        <title>Paulist\xc3\xa3o Feminino Sub-17 Petrobras - Federa\xc3\xa7\xc3\xa3o Paulista de Futebol</title>
        <link>https://news.google.com/rss/articles/2</link>
        <source url="https://futebolpaulista.com.br">Federa\xc3\xa7\xc3\xa3o Paulista de Futebol</source>
        <pubDate>Wed, 08 Jan 2025 11:30:00 GMT</pubDate>
      </item>
    </channel></rss>'''
    items = parse_rss_items(xml, now=now, trusted_only=True)
    assert [item["provider"] for item in items] == ["Valor Econômico"]


CURATED_BR_SOURCES = {
    "valor.globo.com": "Valor Econômico",
    "braziljournal.com": "Brazil Journal",
    "bloomberglinea.com.br": "Bloomberg Línea",
    "estadao.com.br": "Estadão",
    "folha.uol.com.br": "Folha de S.Paulo",
    "oglobo.globo.com": "O Globo",
    "exame.com": "Exame",
    "neofeed.com.br": "NeoFeed",
    "infomoney.com.br": "InfoMoney",
}

CURATED_GLOBAL_SOURCES = {
    "reuters.com": "Reuters",
    "bloomberg.com": "Bloomberg",
    "ft.com": "Financial Times",
    "wsj.com": "The Wall Street Journal",
    "cnbc.com": "CNBC",
    "marketwatch.com": "MarketWatch",
    "barrons.com": "Barron's",
}

REMOVED_BR_SOURCES = (
    "valorinveste.globo.com",
    "einvestidor.estadao.com.br",
    "moneytimes.com.br",
    "seudinheiro.com",
    "suno.com.br",
    "investidor10.com.br",
    "forbes.com.br",
    "investnews.com.br",
    "economia.uol.com.br",
    "br.investing.com",
    "br.advfn.com",
    "conteudos.xpi.com.br",
    "borainvestir.b3.com.br",
    "investalk.bb.com.br",
    "analisa.genialinvestimentos.com.br",
    "timesbrasil.com.br",
)


def test_curated_brazilian_allowlist_is_exactly_the_nine_approved_mastheads():
    assert TRUSTED_NEWS_SOURCES == CURATED_BR_SOURCES
    for domain, label in CURATED_BR_SOURCES.items():
        assert is_trusted_news_source(source_url=f"https://{domain}") is True
        assert is_trusted_news_source(source_url=f"https://www.{domain}") is True
        assert is_trusted_news_source(link=f"https://noticias.{domain}/materia") is True
        assert is_trusted_news_source(provider=label) is True

    # Legitimate subdomains of an approved masthead stay accepted.
    for url in ("https://www.valor.globo.com/financas", "https://economia.estadao.com.br/noticias",
                "https://www1.folha.uol.com.br/mercado", "https://oglobo.globo.com/economia"):
        assert is_trusted_news_source(source_url=url) is True


def test_curated_brazilian_allowlist_rejects_retail_verticals_removed_outlets_and_spoofing():
    for domain in REMOVED_BR_SOURCES:
        assert is_trusted_news_source(source_url=f"https://{domain}/materia") is False
        assert is_trusted_news_source(link=f"https://www.{domain}/materia") is False

    # E-Investidor is an Estadão vertical: the suffix match must never accept it.
    assert is_trusted_news_source(source_url="https://einvestidor.estadao.com.br/mercado") is False
    assert is_trusted_news_source(source_url="https://news.einvestidor.estadao.com.br/materia") is False
    assert is_trusted_news_source(source_url="https://einvestidor.estadao.com.br", provider="Estadão") is False
    assert is_trusted_news_source(
        source_url="https://estadao.com.br",
        link="https://einvestidor.estadao.com.br/mercado",
    ) is False
    assert is_trusted_news_source(provider="E-Investidor") is False
    assert is_trusted_news_source(provider="Valor Investe") is False
    assert is_trusted_news_source(provider="Money Times") is False

    # Domain spoofing still fails.
    assert is_trusted_news_source(source_url="https://valor.globo.com.evil.example/materia") is False
    assert is_trusted_news_source(source_url="https://evil.example/materia", provider="Valor Econômico") is False


def test_curated_international_allowlist_is_exactly_the_seven_approved_publishers():
    assert INTERNATIONAL_TRUSTED_NEWS_SOURCES == CURATED_GLOBAL_SOURCES
    for domain, label in CURATED_GLOBAL_SOURCES.items():
        assert is_trusted_international_news_source(source_url=f"https://{domain}") is True
        assert is_trusted_international_news_source(source_url=f"https://www.{domain}") is True
        assert is_trusted_international_news_source(provider=label) is True

    for domain in ("apnews.com", "bbc.com", "bbc.co.uk", "finance.yahoo.com", "seekingalpha.com"):
        assert is_trusted_international_news_source(source_url=f"https://{domain}/story") is False
    for provider in ("AP News", "Associated Press", "AP Business", "BBC", "BBC News", "Yahoo Finance", "Seeking Alpha"):
        assert is_trusted_international_news_source(provider=provider) is False


def test_market_news_queries_are_site_scoped_to_curated_domains_within_two_days():
    brazil = build_brazil_market_news_query()
    assert "when:2d" in brazil
    for domain in CURATED_BR_SOURCES:
        assert f"site:{domain}" in brazil
    for domain in REMOVED_BR_SOURCES:
        assert f"site:{domain}" not in brazil

    global_query = build_global_market_news_query()
    assert "when:2d" in global_query
    for domain in CURATED_GLOBAL_SOURCES:
        assert f"site:{domain}" in global_query
    for domain in ("apnews.com", "bbc.com", "bbc.co.uk", "finance.yahoo.com"):
        assert f"site:{domain}" not in global_query


def test_company_relevance_keeps_stock_and_business_news_and_rejects_unrelated_mentions():
    assert is_relevant_company_news("PETR4", "Novo plano da Petrobras ronda os US$ 115 bilhões, com dividendos no radar")
    assert is_relevant_company_news("VALE3", "Vale (VALE3): ações caem 4% com minério na mínima em 16 meses")
    assert is_relevant_company_news("BBAS3", "XP corta preço-alvo das ações do Banco do Brasil (BBAS3)")
    assert is_relevant_company_news("ELET3", "Axia Energia (AXIA3) aprova 15ª emissão de debêntures de até R$ 1,2 bi")
    assert is_relevant_company_news("SBSP3", "Agenda de empresas: Sabesp aprova R$ 2,64 bi em proventos")

    # Rejects sports, cultural sponsorship, generic macro stories, and comparative company-size mentions.
    assert not is_relevant_company_news("PETR4", "Futebol feminino: São Paulo é campeão do Paulistão F Petrobras Sub-17")
    assert not is_relevant_company_news("PETR4", "Dona do Claude estreia na Nasdaq valendo quase 14 Petrobras e 69% do PIB")
    assert not is_relevant_company_news("BBDC4", "IPO da Anthropic captou mais que o valor do Itaú — e quer um Bradesco")
    assert not is_relevant_company_news("BBDC4", "Fórum Longevidade Bradesco: Vida de Edith Piaf inspira reflexões sobre envelhecimento")
    assert not is_relevant_company_news("BBDC4", "Evento da Bradesco Seguros aborda como viver mais e melhor")
    assert not is_relevant_company_news("VALE3", "Vale a pena comprar a queda nas ações de memória? Citi avalia")
    assert not is_relevant_company_news("VALE3", "Dólar supera R$ 5,77 e bate maior valor desde abril de 2025; Ibovespa cai mais de 1,8%")
    assert not is_relevant_company_news("SUZB3", "Suzano Vôlei admite atrasos salariais após protesto do elenco na Superliga")
    assert not is_relevant_company_news("ABEV3", "Cerveja Original vai investir na revitalização de 15 bares em 2027")


def test_html_to_text_and_rss_snippet_strip_google_duplicates_but_keep_ledes():
    assert html_to_text("<p>Profit &amp; loss</p>") == "Profit & loss"
    assert html_to_text("<div>  two   spaces  </div>") == "two spaces"

    google_description = (
        '<a href="https://news.google.com/rss/articles/x">WEG sobe 5% após balanço</a>'
        '&nbsp;&nbsp;<font color="#6f6f6f">InfoMoney</font>'
    )
    assert rss_snippet("WEG sobe 5% após balanço", google_description, "InfoMoney") == ""

    lede = "<p>A XP elevou o preço-alvo da WEG para R$ 60 após o resultado.</p>"
    assert (
        rss_snippet("WEG sobe 5% após balanço", lede, "InfoMoney")
        == "A XP elevou o preço-alvo da WEG para R$ 60 após o resultado."
    )


def test_google_news_article_id_accepts_only_opaque_google_article_links():
    article_id = "CBMiY2h0dHBzOi8vaW5mb21vbmV5LmNvbS5ici9hLzE"
    long_article_id = "CBMi" + ("A" * 716)
    too_long_article_id = "CBMi" + ("A" * 1200)
    assert google_news_article_id(f"https://news.google.com/rss/articles/{article_id}?oc=5") == article_id
    assert google_news_article_id(f"https://news.google.com/articles/{article_id}") == article_id
    assert google_news_article_id(f"https://news.google.com/rss/articles/{long_article_id}?oc=5") == long_article_id
    assert google_news_article_id(f"https://news.google.com/rss/articles/{too_long_article_id}?oc=5") is None
    assert google_news_article_id("https://news.google.com/rss/articles/short") is None
    assert google_news_article_id("https://www.infomoney.com.br/story") is None
    assert google_news_article_id(f"https://evil.example/rss/articles/{article_id}") is None


def test_resolve_google_news_url_uses_triple_nested_batchexecute_envelope(monkeypatch):
    import json
    import urllib.error
    import urllib.parse
    from utils import news

    article_id = "CBMi" + ("X" * 640)
    link = f"https://news.google.com/rss/articles/{article_id}?oc=5"
    page = '<c-wiz><div data-n-a-ts="1796402082" data-n-a-sg="AdwtSYPSMdXaR8TE3c9Z_jL6zBAE"></div></c-wiz>'
    batch = (
        ')]}\'\n\n[["wrb.fr","Fbv4je",'
        '"[\\"garturlres\\",\\"https://www.infomoney.com.br/vale-ubs-bb/\\"]",'
        'null,null,null,"generic"]]'
    )

    def strict_batchexecute(url, *, data=None, headers=None, deadline=None):
        if "batchexecute" not in url:
            return page
        form = urllib.parse.parse_qs(data.decode("utf-8"))
        envelope = json.loads(form["f.req"][0])
        # Google batchexecute requires a 3-level nested array: [[["Fbv4je", payload]]]
        if not (
            isinstance(envelope, list)
            and len(envelope) == 1
            and isinstance(envelope[0], list)
            and len(envelope[0]) == 1
            and isinstance(envelope[0][0], list)
            and len(envelope[0][0]) >= 2
            and envelope[0][0][0] == "Fbv4je"
        ):
            raise urllib.error.HTTPError(url, 400, "Bad Request", {}, None)
        inner = json.loads(envelope[0][0][1])
        assert inner[0] == "garturlreq"
        assert inner[2] == article_id
        assert inner[3] == 1796402082
        assert inner[4] == "AdwtSYPSMdXaR8TE3c9Z_jL6zBAE"
        return batch

    news.resolve_google_news_url.clear()
    monkeypatch.setattr(news, "_google_news_request", strict_batchexecute)
    try:
        assert news.resolve_google_news_url(link) == "https://www.infomoney.com.br/vale-ubs-bb/"
    finally:
        news.resolve_google_news_url.clear()


def test_resolve_google_news_url_two_hop_success_and_fail_closed(monkeypatch):
    from utils import news

    link = (
        "https://news.google.com/rss/articles/"
        "CBMiY2h0dHBzOi8vaW5mb21vbmV5LmNvbS5ici9hLzE?oc=5"
    )
    page = '<c-wiz><div data-n-a-ts="1700000000" data-n-a-sg="abcDEF123"></div></c-wiz>'
    batch = (
        ')]}\'\n\n[["wrb.fr","Fbv4je",'
        '"[\\"garturlres\\",\\"https://www.infomoney.com.br/story\\"]",'
        'null,null,null,"generic"]]'
    )
    calls = []

    def fake_request(url, *, data=None, headers=None, deadline=None):
        calls.append((url, data, headers))
        return batch if "batchexecute" in url else page

    news.resolve_google_news_url.clear()
    monkeypatch.setattr(news, "_google_news_request", fake_request)
    assert news.resolve_google_news_url(link) == "https://www.infomoney.com.br/story"
    assert len(calls) == 2
    assert "f.req=" in calls[1][1].decode()
    assert calls[1][2]["Content-Type"] == "application/x-www-form-urlencoded;charset=utf-8"

    news.resolve_google_news_url.clear()
    monkeypatch.setattr(news, "_google_news_request", lambda *args, **kwargs: "")
    assert news.resolve_google_news_url(link) == ""

    news.resolve_google_news_url.clear()
    monkeypatch.setattr(
        news,
        "_google_news_request",
        lambda *args, **kwargs: batch.replace(
            "https://www.infomoney.com.br/story",
            "https://news.google.com/rss/articles/abcdefghijkl",
        ),
    )
    assert news.resolve_google_news_url(link) == ""

    news.resolve_google_news_url.clear()

    def failing_request(*args, **kwargs):
        raise TimeoutError("blocked")

    monkeypatch.setattr(news, "_google_news_request", failing_request)
    assert news.resolve_google_news_url(link) == ""


def test_article_extraction_supports_deadline_min_chars_and_gzip(monkeypatch):
    import gzip as gzip_module
    from utils import news

    monkeypatch.setattr(
        news, "_public_address", lambda url: (type("URL", (), {"scheme": "https"})(), "8.8.8.8", 443)
    )

    class Conn:
        sock = type("Sock", (), {"settimeout": lambda self, timeout: None})()
        def close(self):
            pass

    paragraph = "Useful publisher paragraph with sufficient content to analyze. " * 5
    body = gzip_module.compress(f"<article><p>{paragraph}</p></article>".encode())

    class Response:
        status = 200
        def __init__(self, payload):
            self.body = payload
        def getheader(self, name, default=None):
            if name == "Content-Type":
                return "text/html"
            if name == "Content-Encoding":
                return "gzip"
            return default
        def read1(self, limit):
            chunk, self.body = self.body[:limit], self.body[limit:]
            return chunk

    monkeypatch.setattr(news, "_open_article", lambda *args: (Conn(), Response(body)))
    assert news.extract_article_text("https://example.com", deadline=3.0, min_chars=10) == paragraph.strip()


def test_resolve_google_news_url_reuses_session_and_bounds_gzip_responses(monkeypatch):
    import gzip as gzip_module
    from utils import news

    link = (
        "https://news.google.com/rss/articles/"
        "CBMiY2h0dHBzOi8vaW5mb21vbmV5LmNvbS5ici9hLzE?oc=5"
    )
    page = b'<div data-n-a-ts="1700000000" data-n-a-sg="abcDEF123"></div>'
    batch = (
        ')]}\'\n\n[["wrb.fr","Fbv4je",'
        '"[\\"garturlres\\",\\"https://www.infomoney.com.br/story\\"]",'
        'null,null,null,"generic"]]'
    ).encode()

    calls = []

    class FakeResponse:
        def __init__(self, payload, encoding=""):
            self.payload = payload
            self.headers = {"Content-Encoding": encoding}
            self.raw = self

        def raise_for_status(self):
            pass

        def read(self, size, decode_content):
            assert size == news._GOOGLE_NEWS_MAX_BYTES + 1
            assert not decode_content
            return self.payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Session:
        def request(self, method, url, **kwargs):
            calls.append(method)
            assert kwargs["stream"]
            return FakeResponse(gzip_module.compress(batch), "gzip") if "batchexecute" in url else FakeResponse(page)

    session = Session()
    news.resolve_google_news_url.clear()
    monkeypatch.setattr(news.http_client, "get_session", lambda: session)
    try:
        assert news.resolve_google_news_url(link) == "https://www.infomoney.com.br/story"
        assert calls == ["GET", "POST"]
    finally:
        news.resolve_google_news_url.clear()


def test_gunzip_bounded_rejects_oversized_and_truncated_streams():
    import gzip as gzip_module
    from utils import news

    bomb = gzip_module.compress(b"A" * (1024 * 64))
    assert news._gunzip_bounded(bomb, 1024) is None

    valid = gzip_module.compress(b"hello world")
    assert news._gunzip_bounded(valid[:-4], 1024) is None
    assert news._gunzip_bounded(valid, 1024) == b"hello world"


def test_resolve_google_news_url_rejects_private_ip_targets(monkeypatch):
    from utils import news

    link = (
        "https://news.google.com/rss/articles/"
        "CBMiY2h0dHBzOi8vaW5mb21vbmV5LmNvbS5ici9hLzE?oc=5"
    )
    page = '<div data-n-a-ts="1700000000" data-n-a-sg="abcDEF123"></div>'
    batch = (
        ')]}\'\n\n[["wrb.fr","Fbv4je",'
        '"[\\"garturlres\\",\\"http://127.0.0.1/admin\\"]",'
        'null,null,null,"generic"]]'
    )
    news.resolve_google_news_url.clear()
    monkeypatch.setattr(
        news,
        "_google_news_request",
        lambda url, **kw: batch if "batchexecute" in url else page,
    )
    try:
        assert news.resolve_google_news_url(link) == ""
    finally:
        news.resolve_google_news_url.clear()


def test_international_news_asset_routing_preserves_br_and_routes_us_global():
    for br_ticker in ("PETR4", "VALE3", "WEGE3", "HGLG11", "BOVA11", "IVVB11", "AAPL34", "TESOURO-IPCA", "CDI", "^BVSP"):
        assert is_international_news_asset(br_ticker) is False
    for intl_ticker in ("AAPL", "MSFT", "NVDA", "V", "O", "BRK-B", "ASML", "TLT", "SPY", "BTC-USD", "SAP.DE"):
        assert is_international_news_asset(intl_ticker) is True


def test_international_news_query_construction_and_ambiguous_ticker_disambiguation():
    aapl_query = build_international_news_query("AAPL")
    assert '"AAPL"' in aapl_query
    assert '"Apple"' in aapl_query
    assert "site:reuters.com" in aapl_query
    assert "when:7d" in aapl_query

    # Short ambiguous tickers omit bare one-letter ticker tokens when issuer name is known.
    visa_query = build_international_news_query("V")
    assert '"Visa Inc"' in visa_query
    assert '"V"' not in visa_query
    assert "site:reuters.com" in visa_query

    realty_query = build_international_news_query("O")
    assert '"Realty Income"' in realty_query
    assert '"O"' not in realty_query

    unknown_query = build_international_news_query("ACME")
    assert unknown_query.startswith('"ACME" (')
    assert "when:7d" in unknown_query


def test_international_trusted_sources_are_isolated_from_br_whitelist():
    for domain, label in INTERNATIONAL_TRUSTED_NEWS_SOURCES.items():
        assert is_trusted_international_news_source(source_url=f"https://{domain}") is True
        assert is_trusted_international_news_source(source_url=f"https://www.{domain}") is True
        assert is_trusted_international_news_source(provider=label) is True
        # Strict isolation: BR whitelist (used by Home headlines and price targets) rejects international domains.
        assert is_trusted_news_source(source_url=f"https://{domain}") is False

    # Rejects lookalikes, spoofed provider names, and aggregators.
    assert is_trusted_international_news_source(source_url="https://reuters.com.evil.example/story") is False
    assert is_trusted_international_news_source(source_url="https://evil.example/story", provider="Reuters") is False
    assert is_trusted_international_news_source(source_url="https://finance.yahoo.com/news/aapl", provider="Yahoo Finance") is False
    assert is_trusted_international_news_source(source_url="https://seekingalpha.com/news/1", provider="Seeking Alpha") is False
    assert is_trusted_international_news_source(source_url="https://valor.globo.com/financas") is False

    now = datetime.datetime(2025, 1, 8, 12, tzinfo=datetime.timezone.utc)
    xml = b'''<rss><channel>
      <item>
        <title>Apple reports record quarterly revenue - Reuters</title>
        <link>https://news.google.com/rss/articles/intl1</link>
        <source url="https://www.reuters.com">Reuters</source>
        <pubDate>Wed, 08 Jan 2025 11:00:00 GMT</pubDate>
      </item>
      <item>
        <title>Apple stock could soar 500% - Seeking Alpha</title>
        <link>https://news.google.com/rss/articles/intl2</link>
        <source url="https://seekingalpha.com">Seeking Alpha</source>
        <pubDate>Wed, 08 Jan 2025 11:30:00 GMT</pubDate>
      </item>
    </channel></rss>'''
    items = parse_rss_items(xml, now=now, trusted_only=True, source_validator=is_trusted_international_news_source)
    assert [(item["title"], item["provider"]) for item in items] == [
        ("Apple reports record quarterly revenue", "Reuters")
    ]


def test_international_company_relevance_filters_english_business_and_ambiguous_names():
    assert is_relevant_company_news("AAPL", "Apple reports record quarterly revenue and raises dividend") is True
    assert is_relevant_company_news("MSFT", "Microsoft Outlook outage could cost nearly $500 million in lost revenue") is True
    assert is_relevant_company_news("V", "UK regulator to require Mastercard and Visa to provide detailed financial reports") is True
    assert is_relevant_company_news("O", "Realty Income Corp. stock outperforms competitors despite losses on the day") is True
    assert is_relevant_company_news("GOOGL", "Alphabet shares surge after cloud earnings beat Wall Street estimates") is True

    # Rejects immigration visa stories, recipes, sports, and quote-directory pages.
    assert is_relevant_company_news("V", "China extends visa-free policy to end-2028") is False
    assert is_relevant_company_news("V", "Australia imposes $1,000 onshore visa fee to curb migration, visa overstays") is False
    assert is_relevant_company_news("V", "EU ministers agree to further tighten visa restrictions for Russians") is False
    assert is_relevant_company_news("AAPL", "Best apple pie recipes for autumn baking") is False
    assert is_relevant_company_news("O", "Realty Income Corporation (0KUE.L) | Stock Price & Latest News") is False
    assert is_relevant_company_news("MSFT", "Premier League highlights and weekend football fixtures") is False


# ---------------------------------------------------------------------------
# Review regressions: compiled matcher, title identity, subject/outlet lookup
# ---------------------------------------------------------------------------


def test_compiled_news_subject_lookup_reuses_compiled_matcher_and_caches(monkeypatch):
    from utils import news, news_events

    sentinel = object()
    calls = []

    def fake_compile(lookup):
        calls.append(lookup)
        return sentinel

    monkeypatch.setattr(news_events, "compile_subject_lookup", fake_compile, raising=False)
    news._compiled_news_subject_lookup.cache_clear()
    try:
        assert news._compiled_news_subject_lookup() is sentinel
        assert calls == [news._news_subject_lookup()]
        # The lru_cache means the matcher is compiled once, not per headline.
        assert news._compiled_news_subject_lookup() is sentinel
        assert len(calls) == 1
    finally:
        news._compiled_news_subject_lookup.cache_clear()


def test_compiled_news_subject_lookup_falls_back_to_raw_lookup(monkeypatch):
    from utils import news, news_events

    monkeypatch.delattr(news_events, "compile_subject_lookup", raising=False)
    news._compiled_news_subject_lookup.cache_clear()
    try:
        assert news._compiled_news_subject_lookup() == news._news_subject_lookup()
    finally:
        news._compiled_news_subject_lookup.cache_clear()


def test_event_evidence_uses_the_compiled_subject_lookup(monkeypatch):
    from utils import news

    seen = []

    def fake_compiled():
        seen.append(True)
        return {}

    monkeypatch.setattr(news, "_compiled_news_subject_lookup", fake_compiled)
    news._cached_event_evidence.cache_clear()
    try:
        news._cached_event_evidence("petrobras registra lucro no 3t25")
        assert seen == [True]
    finally:
        news._cached_event_evidence.cache_clear()


def test_title_key_preserves_unicode_and_dash_minus_signs():
    from utils import news

    ascii_minus = news._article_title_key("Ação recua -0,25% no dia")
    assert news._article_title_key("Ação recua −0,25% no dia") == ascii_minus
    assert news._article_title_key("Ação recua –0,25% no dia") == ascii_minus
    # A negative number never collapses into the unsigned or positive one.
    assert ascii_minus != news._article_title_key("Ação recua 0,25% no dia")
    assert ascii_minus != news._article_title_key("Ação recua +0,25% no dia")


def test_title_key_keeps_currency_symbols_distinct():
    from utils import news

    euro = news._article_title_key("€100 milhões")
    dollar = news._article_title_key("$100 milhões")
    real = news._article_title_key("R$ 100 milhões")

    assert euro != dollar
    assert euro != real
    assert dollar != real
    # Symbols and their ISO codes describe the same currency.
    assert dollar == news._article_title_key("US$ 100 milhões")
    assert dollar == news._article_title_key("USD 100 milhões")
    assert real == news._article_title_key("BRL 100 milhões")
    assert euro == news._article_title_key("EUR 100 milhões")


def test_title_key_strips_known_publisher_after_colon_pipe_and_double_colon():
    from utils import news

    base = news._article_title_key("Petrobras anuncia plano")
    for separator in (" - ", " | ", ": ", " :: "):
        assert news._article_title_key(
            f"Petrobras anuncia plano{separator}Valor Econômico", "Valor Econômico"
        ) == base


def test_news_subject_lookup_gives_each_issuer_alias_one_canonical_owner():
    from utils import news

    lookup = news._news_subject_lookup()
    owners = {}
    for canonical, aliases in lookup.items():
        for alias in aliases:
            owners.setdefault(alias, set()).add(canonical)

    for alias in ("embraer", "eletrobras", "axia", "casas bahia", "gerdau", "motiva", "ccr"):
        assert len(owners[alias]) == 1, (alias, owners[alias])


def test_news_subject_lookup_central_bank_aliases_are_complete_and_disjoint():
    from utils import news

    lookup = news._news_subject_lookup()
    assert {"banco central do brasil", "copom", "bcb", "banco central"} <= set(lookup["bcb"])
    assert {"banco central europeu", "european central bank", "bce", "ecb"} <= set(lookup["ecb"])
    assert "banco central europeu" not in lookup["bcb"]
    assert "banco central do brasil" not in lookup["ecb"]


def test_title_key_preserves_sign_before_currency_and_spaced_minus():
    from utils import news

    assert news._article_title_key("−R$ 100 milhões") != news._article_title_key("R$ 100 milhões")
    assert news._article_title_key("-US$ 50 milhões") != news._article_title_key("US$ 50 milhões")
    assert news._article_title_key("− 0,25%") != news._article_title_key("0,25%")
    assert news._article_title_key("− 0,25%") == news._article_title_key("-0,25%")


def test_google_duplicate_shortcut_preserves_extra_research_text(monkeypatch):
    from utils import news

    title = "XP eleva preço-alvo da WEG"
    description = (
        f'<a href="https://news.google.com/rss/articles/id?oc=5" target="_blank">{title}</a>'
        '&nbsp;&nbsp;<font color="#6f6f6f">InfoMoney</font>'
    )
    lede = "Novo alvo de R$ 60"
    extended = description.replace("</a>", f" - {lede}</a>")
    assert rss_snippet(title, extended, "InfoMoney") == lede
    assert html_to_text("XP &amp; Itaú") == "XP & Itaú"

    with monkeypatch.context() as patch:
        patch.setattr(news, "BeautifulSoup", lambda *args: pytest.fail("unexpected HTML parse"))
        assert rss_snippet(title, description, "InfoMoney") == ""
        assert html_to_text("  XP   eleva ") == "XP eleva"


@pytest.mark.parametrize("encoding", ["utf-8", "iso-8859-1"])
def test_article_paragraphs_preserve_publisher_text_and_skip_boilerplate(encoding):
    from utils.news import _article_paragraphs

    metadata = "" if encoding == "utf-8" else f'<meta charset="{encoding}">'
    unrelated = "Navegação e publicidade que não pertencem ao relatório."
    markup = f"""
        {metadata}<main><p>{unrelated}</p>
        <article>
            <aside><script>ignore</script><p>{unrelated}</p></aside>
            <p>Curto</p>
            <p>Após a revisão, <b>ações da Petrobras</b> têm preço-alvo
            <script>outro valor</script>de R$ 45.</p>
            <footer><p>{unrelated}</p></footer>
        </article></main>"""
    assert _article_paragraphs(markup.encode(encoding)) == (
        "Após a revisão, ações da Petrobras têm preço-alvo de R$ 45."
    )


def test_article_paragraphs_require_editorial_root_and_limit_text():
    from utils.news import _article_paragraphs

    paragraph = b"<p>" + b"x" * 6500 + b"</p>"
    assert _article_paragraphs(paragraph) == ""
    assert _article_paragraphs(b"<main>" + paragraph + b"</main>") == "x" * 6000


@pytest.mark.parametrize("container", [
    '<div id="content">',
    '<div itemprop="articleBody">',
    '<div role="main">',
])
def test_article_paragraphs_support_explicit_editorial_containers(container):
    from utils.news import _article_paragraphs

    paragraph = "Relatório completo com preço-alvo de R$ 48,00 e potencial de alta."
    markup = f"<html><body><header>Fora do escopo</header>{container}<p>{paragraph}</p></div></body></html>"
    assert _article_paragraphs(markup.encode()) == paragraph


def test_article_paragraphs_json_ld_article_body_fallback():
    import json
    from utils.news import _article_paragraphs

    plain = json.dumps({"@type": "NewsArticle", "articleBody": "Texto editorial &amp; completo."})
    graph = json.dumps({
        "@context": "https://schema.org",
        "@graph": [
            {"@type": "Organization", "name": "Casa"},
            {"@type": "NewsArticle", "articleBody": "<p>Preço-alvo &eacute; R$ 48,00\n  &amp; potencial.</p>"},
        ],
    })
    markup = f"""
        <html><body>
            <p>Parágrafo solto que não deve ser extraído.</p>
            <script type="application/ld+json">{plain}</script>
        </body></html>"""
    assert _article_paragraphs(markup.encode()) == "Texto editorial & completo."
    markup = f"""
        <html><body>
            <script type="application/ld+json">{graph}</script>
        </body></html>"""
    assert _article_paragraphs(markup.encode()) == "Preço-alvo é R$ 48,00 & potencial."
    in_list = json.dumps([{"@type": "NewsArticle", "articleBody": "Lista editorial."}])
    assert _article_paragraphs(f'<script type="application/ld+json">{in_list}</script>'.encode()) == "Lista editorial."
    # Empty DOM editorial root falls back to JSON-LD as well.
    fallback = f'<article></article><script type="application/ld+json">{plain}</script>'
    assert _article_paragraphs(fallback.encode()) == "Texto editorial & completo."
    # Unrelated JSON-LD without articleBody never turns bare paragraphs into content.
    unrelated = f'<p>{"x" * 80}</p><script type="application/ld+json">{{"headline":"x"}}</script>'
    assert _article_paragraphs(unrelated.encode()) == ""


def test_article_paragraphs_extract_headings_list_items_and_skip_link_cards():
    from utils.news import _article_paragraphs

    markup = """
        <article>
            <h2>Itaú (ITUB4): ainda há espaço para crescer, mas com menos folga</h2>
            <p>O banco reportou resultado acima do consenso e manteve a recomendação de compra.</p>
            <ul>
                <li>Preço-alvo anterior: R$ 55</li>
                <li>Preço-alvo novo: R$ 51 (potencial de alta de 20% em relação ao último fechamento)</li>
                <li>Curto</li>
                <li><a href="/vale">Vale cai 4% após resultado</a></li>
                <li><a href="/tim">TIM anuncia JCP</a> e revisa guidance para 2027</li>
            </ul>
            <h2><a href="/tim">TIM anuncia JCP de R$ 1 bilhão</a></h2>
        </article>"""
    assert _article_paragraphs(markup.encode()) == (
        "Itaú (ITUB4): ainda há espaço para crescer, mas com menos folga. "
        "O banco reportou resultado acima do consenso e manteve a recomendação de compra. "
        "Preço-alvo anterior: R$ 55. "
        "Preço-alvo novo: R$ 51 (potencial de alta de 20% em relação ao último fechamento). "
        "TIM anuncia JCP e revisa guidance para 2027."
    )


def test_article_paragraphs_keep_short_paragraph_with_financial_signal():
    from utils.news import _article_paragraphs

    markup = """<article>
        <p>Preço-alvo: R$ 48,00</p>
        <p>Curto</p>
        <p>Curto demais</p>
    </article>"""
    assert _article_paragraphs(markup.encode()) == "Preço-alvo: R$ 48,00"


def test_article_connect_timeout_is_clamped_by_remaining_deadline(monkeypatch):
    from utils import news

    monkeypatch.setattr(news, "_public_address", lambda url: (type("URL", (), {"scheme": "https"})(), "8.8.8.8", 443))
    captured = []

    class Response:
        status = 404
        def getheader(self, name, default=None):
            return default

    class Conn:
        def close(self):
            pass

    def opener(*args):
        captured.append(args)
        return Conn(), Response()

    monkeypatch.setattr(news, "_open_article", opener)
    assert news.extract_article_text("https://example.com", deadline=0.5) == ""
    assert len(captured) == 1
    assert 0 < captured[0][3] <= 0.5

    # Expired deadline after DNS resolution must not open a socket.
    captured.clear()
    ticks = iter([10.0, 10.0, 10.6])
    monkeypatch.setattr(news.time, "monotonic", lambda: next(ticks))
    assert news.extract_article_text("https://example.com", deadline=0.5) == ""
    assert captured == []


def test_article_paragraphs_skip_json_ld_when_dom_succeeds_and_unescape_escaped_html(monkeypatch):
    import json
    from utils import news

    called = []
    real_loads = json.loads

    def spy_loads(*args, **kwargs):
        called.append(True)
        return real_loads(*args, **kwargs)

    monkeypatch.setattr(news.json, "loads", spy_loads)
    paragraph = "O Itaú BBA elevou o preço-alvo da Petrobras (PETR4) para R$ 64,00."
    ld = json.dumps({"@type": "NewsArticle", "articleBody": "Corpo alternativo."})
    dom_html = f'<article><p>{paragraph}</p></article><script type="application/ld+json">{ld}</script>'
    assert news._article_paragraphs(dom_html.encode()) == paragraph
    assert called == [], "JSON-LD should not be parsed when DOM extraction already succeeded"

    escaped = json.dumps({
        "@type": "NewsArticle",
        "articleBody": "&lt;p&gt;Preço-alvo de R$ 63,00&lt;/p&gt; &amp; compra.",
    })
    assert news._article_paragraphs(
        f'<script type="application/ld+json">{escaped}</script>'.encode()
    ) == "Preço-alvo de R$ 63,00 & compra."

    # Non-article JSON-LD objects are ignored.
    wrong_type = json.dumps({"@type": "Product", "articleBody": "Ignorar produto."})
    assert news._article_paragraphs(
        f'<script type="application/ld+json">{wrong_type}</script>'.encode()
    ) == ""

    # Word boundary on short <p> prevents "salvo" from bypassing length filter.
    assert news._article_paragraphs(b"<article><p>Foi salvo hoje</p></article>") == ""


def test_news_tls_context_reuses_verified_defaults():
    import ssl
    from utils import news

    context = news._news_tls_context()
    assert context is news._news_tls_context()
    assert context.check_hostname
    assert context.verify_mode == ssl.CERT_REQUIRED


@pytest.mark.parametrize("title", [
    "B3 e WEG", "Ação, Itaú e São Paulo", "ﬁnanceiro – dólar", "İß\u034f",
    "a\u1ab0 東京 שָׁלוֹם", "VALE３ Ｒ＄ ５０",
])
def test_fold_text_preserves_unicode_combining_rules(title):
    import unicodedata
    from utils import news

    folded = unicodedata.normalize("NFKD", title).casefold()
    assert news._fold_text(title) == "".join(c for c in folded if not unicodedata.combining(c))
