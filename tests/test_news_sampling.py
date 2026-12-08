"""Regressions for cycle-event grouping and distinct-story sampling."""

import copy
import datetime
import itertools

import pytest

from utils.news import (
    deduplicate_news_items,
    merge_shared_articles,
    recent_rss_sample,
    sample_portfolio_news,
)

UTC = datetime.timezone.utc
NOW = datetime.datetime(2025, 1, 8, 12, tzinfo=UTC)
HOUR = datetime.timedelta(hours=1)


def row(title, link, published, provider="Valor Econômico", **extra):
    item = {
        "title": title,
        "link": link,
        "published": published,
        "provider": provider,
        "summary": "",
    }
    item.update(extra)
    return item


def at(hours, minutes=0, seconds=0):
    return NOW - datetime.timedelta(hours=hours, minutes=minutes, seconds=seconds)


def snapshot(items):
    return [
        (item["title"], item["link"], tuple(item.get("tickers", ())), item["published"])
        for item in items
    ]


# Same earnings event, two outlets, differing wording.
EARNINGS_A = "Petrobras registra lucro no 3T25"
EARNINGS_B = "Petrobras reporta lucro no terceiro trimestre de 2025"
EARNINGS_C = "Petrobras divulga resultado do 3T25"

DIVIDEND_A = "Petrobras aprova dividendos de R$ 0,50 por ação"
DIVIDEND_B = "Conselho da Petrobras aprova dividendo de R$ 0,50 por ação"
DIVIDEND_PROPOSAL = "Petrobras propõe dividendos de R$ 0,75 por ação"
OUTAGE = "Petrobras registra interrupção em refinaria"

MNA_A = "Petrobras anuncia acordo para adquirir a Vale"
MNA_B = "Petrobras assina acordo de compra da Vale"


# ---------------------------------------------------------------------------
# Cycle window
# ---------------------------------------------------------------------------

def test_same_event_at_thirty_six_hours_inclusive_merges():
    items = [
        row(EARNINGS_A, "https://valor.globo.com/a", at(36), "Valor Econômico"),
        row(EARNINGS_B, "https://infomoney.com.br/b", at(0), "InfoMoney"),
    ]

    assert len(deduplicate_news_items(items)) == 1


def test_thirty_six_hours_plus_one_second_stays_separate():
    items = [
        row(EARNINGS_A, "https://valor.globo.com/a", at(36, seconds=1), "Valor Econômico"),
        row(EARNINGS_B, "https://infomoney.com.br/b", at(0), "InfoMoney"),
    ]

    assert len(deduplicate_news_items(items)) == 2


def test_zero_thirty_sixty_hour_chain_cannot_all_merge():
    items = [
        row(EARNINGS_A, "https://valor.globo.com/a", at(60), "Valor Econômico"),
        row(EARNINGS_B, "https://infomoney.com.br/b", at(30), "InfoMoney"),
        row(EARNINGS_C, "https://estadao.com.br/c", at(0), "Estadão"),
    ]

    groups = deduplicate_news_items(items)

    assert len(groups) == 2
    # The adjacent pair merges; the 60-hour endpoint cannot bridge them.
    assert len({item["link"] for item in groups}) == 2


def test_middle_report_cannot_bridge_incompatible_endpoints():
    # A shares an amount with B, B shares a payout date with C, but A and C share nothing.
    items = [
        row("Petrobras aprova dividendos de R$ 0,50 por ação",
            "https://valor.globo.com/a", at(40), "Valor Econômico"),
        row("Petrobras aprova dividendos de R$ 0,50 por ação com pagamento em 20/04",
            "https://infomoney.com.br/b", at(20), "InfoMoney"),
        row("Petrobras aprova dividendos com pagamento em 20/04",
            "https://estadao.com.br/c", at(0), "Estadão"),
    ]

    groups = deduplicate_news_items(items)

    assert len(groups) == 2


# ---------------------------------------------------------------------------
# Distinct stories
# ---------------------------------------------------------------------------

def test_dividend_and_refinery_outage_on_the_same_day_stay_distinct():
    items = [
        row(DIVIDEND_A, "https://valor.globo.com/a", at(1), "Valor Econômico"),
        row(OUTAGE, "https://infomoney.com.br/b", at(2), "InfoMoney"),
    ]

    assert len(deduplicate_news_items(items)) == 2


def test_multi_day_proposal_and_approval_pair_stays_distinct():
    items = [
        row(DIVIDEND_PROPOSAL, "https://valor.globo.com/a", at(72), "Valor Econômico"),
        row(DIVIDEND_A, "https://infomoney.com.br/b", at(0), "InfoMoney"),
    ]

    assert len(deduplicate_news_items(items)) == 2


def test_same_event_different_wording_merges():
    items = [
        row(DIVIDEND_A, "https://valor.globo.com/a", at(1), "Valor Econômico"),
        row(DIVIDEND_B, "https://infomoney.com.br/b", at(2), "InfoMoney"),
    ]

    assert len(deduplicate_news_items(items)) == 1


def test_same_outlet_does_not_merge_by_event_evidence():
    items = [
        row(DIVIDEND_A, "https://valor.globo.com/a", at(1), "Valor Econômico"),
        row(DIVIDEND_B, "https://valor.globo.com/b", at(2), "Valor Econômico"),
    ]

    assert len(deduplicate_news_items(items)) == 2


# ---------------------------------------------------------------------------
# Determinism and no mutation
# ---------------------------------------------------------------------------

def test_reversing_outlet_ticker_and_candidate_order_is_invariant():
    base_by_ticker = {
        "PETR3": [row(EARNINGS_A, "https://valor.globo.com/a", at(3), "Valor Econômico")],
        "PETR4": [row(EARNINGS_B, "https://infomoney.com.br/b", at(2), "InfoMoney")],
        "VALE3": [
            row(DIVIDEND_A, "https://estadao.com.br/c", at(1), "Estadão"),
            row(OUTAGE, "https://folha.uol.com.br/d", at(4), "Folha de S.Paulo"),
        ],
    }
    results = set()
    count_results = set()
    for ticker_order in itertools.permutations(base_by_ticker):
        for reverse in (False, True):
            items_by_ticker = {
                ticker: list(reversed(base_by_ticker[ticker])) if reverse else list(base_by_ticker[ticker])
                for ticker in ticker_order
            }
            articles, counts = sample_portfolio_news(items_by_ticker, NOW)
            results.add(tuple(snapshot(articles)))
            count_results.add(tuple(sorted(counts.items())))

    assert count_results == {(("PETR3", 1), ("PETR4", 1), ("VALE3", 2))}
    assert len(results) == 1


def test_reusing_cached_input_dicts_is_stable_and_non_mutating():
    items_by_ticker = {
        "PETR3": [row(EARNINGS_A, "https://valor.globo.com/a", at(3), "Valor Econômico")],
        "PETR4": [row(EARNINGS_B, "https://infomoney.com.br/b", at(2), "InfoMoney")],
    }
    original = copy.deepcopy(items_by_ticker)

    first = sample_portfolio_news(items_by_ticker, NOW)
    second = sample_portfolio_news(items_by_ticker, NOW)

    assert first == second
    assert items_by_ticker == original


# ---------------------------------------------------------------------------
# Backfill before the per-ticker cap
# ---------------------------------------------------------------------------

def test_fifteen_candidates_with_five_duplicate_pairs_backfill_to_ten_distinct():
    rows = []
    for index in range(5):
        link = f"https://x/story/{index}"
        title = f"Mercado resume a sessão {index}"
        rows.append(row(title, link, at(index * 2 + 1), "Valor Econômico"))
        rows.append(row(title, link, at(index * 2 + 2), "InfoMoney"))
    for index in range(5, 10):
        rows.append(row(f"Mercado resume a sessão {index}", f"https://x/story/{index}", at(index + 5), "Estadão"))

    articles, counts = sample_portfolio_news({"AAA": rows}, NOW)

    assert counts == {"AAA": 10}
    assert len(articles) == 10
    assert len({(item["title"], item["link"]) for item in articles}) == 10
    # The five older unique rows are backfilled after the duplicates collapse.
    assert {item["title"] for item in articles} >= {
        "Mercado resume a sessão 5", "Mercado resume a sessão 9",
    }


# ---------------------------------------------------------------------------
# Cross-ticker projection
# ---------------------------------------------------------------------------

def test_shared_story_outside_one_tickers_top_ten_only_lists_selecting_ticker():
    shared = row("Petrobras aprova dividendos", "https://x/shared", at(0, minutes=30), "InfoMoney")
    ticker_a = [
        row(f"Outra notícia {index}", f"https://x/a/{index}", at(index + 1), "Valor Econômico")
        for index in range(10)
    ] + [dict(shared, published=at(11), provider="Valor Econômico")]
    ticker_b = [shared, row("Notícia B", "https://x/b/1", at(2), "Estadão")]

    articles, counts = sample_portfolio_news({"AAA": ticker_a, "BBB": ticker_b}, NOW)

    shared_article = next(item for item in articles if item["link"] == "https://x/shared")
    assert shared_article["tickers"] == ["BBB"]
    assert counts["AAA"] == 10 and counts["BBB"] == 2


def test_share_classes_merge_into_one_story_with_both_tickers():
    items_by_ticker = {
        "PETR3": [row(DIVIDEND_A, "https://valor.globo.com/a", at(1), "Valor Econômico")],
        "PETR4": [row(DIVIDEND_B, "https://infomoney.com.br/b", at(2), "InfoMoney")],
    }

    articles, counts = sample_portfolio_news(items_by_ticker, NOW)

    assert len(articles) == 1
    assert articles[0]["tickers"] == ["PETR3", "PETR4"]
    assert counts == {"PETR3": 1, "PETR4": 1}


def test_co_mentioned_issuers_merge_into_one_story():
    items_by_ticker = {
        "PETR4": [row(MNA_A, "https://valor.globo.com/a", at(1), "Valor Econômico")],
        "VALE3": [row(MNA_B, "https://infomoney.com.br/b", at(2), "InfoMoney")],
    }

    articles, counts = sample_portfolio_news(items_by_ticker, NOW)

    assert len(articles) == 1
    assert articles[0]["tickers"] == ["PETR4", "VALE3"]
    assert counts == {"PETR4": 1, "VALE3": 1}


def test_expired_and_future_cached_rows_are_excluded():
    items_by_ticker = {
        "AAA": [
            row("Expirada", "https://x/old", NOW - datetime.timedelta(days=8), "Valor Econômico"),
            row("Futura", "https://x/future", NOW + HOUR, "Valor Econômico"),
            row("Válida", "https://x/now", at(1), "Valor Econômico"),
        ],
        "EMPTY": [],
    }

    articles, counts = sample_portfolio_news(items_by_ticker, NOW)

    assert [item["title"] for item in articles] == ["Válida"]
    assert counts == {"AAA": 1, "EMPTY": 0}


def test_feed_counts_equal_selected_membership_counts_and_cap_at_ten():
    items_by_ticker = {
        "AAA": [row(f"A {index}", f"https://x/a/{index}", at(index + 1), "Valor Econômico") for index in range(12)],
        "BBB": [row(f"B {index}", f"https://x/b/{index}", at(index + 1), "Estadão") for index in range(3)],
        "EMPTY": [],
    }

    articles, counts = sample_portfolio_news(items_by_ticker, NOW)

    assert all(value <= 10 for value in counts.values())
    assert counts == {
        ticker: sum(ticker in item["tickers"] for item in articles)
        for ticker in items_by_ticker
    }
    assert counts == {"AAA": 10, "BBB": 3, "EMPTY": 0}


# ---------------------------------------------------------------------------
# Existing single-feed helpers share the same grouping
# ---------------------------------------------------------------------------

def test_recent_rss_sample_returns_ten_distinct_stories_after_grouping():
    items = [
        row(EARNINGS_A, "https://x/a", at(1), "Valor Econômico"),
        row(EARNINGS_B, "https://x/b", at(2), "InfoMoney"),
    ] + [
        row(f"Mercado resume a sessão {index}", f"https://x/{index}", at(index + 3), "Estadão")
        for index in range(12)
    ]

    sample = recent_rss_sample(items, NOW)

    assert len(sample) == 10
    assert len({item["title"] for item in sample}) == 10


def test_merge_shared_articles_uses_cycle_grouping_and_keeps_ticker_union():
    items = [
        row(DIVIDEND_A, "https://valor.globo.com/a", at(1), "Valor Econômico", ticker="PETR3"),
        row(DIVIDEND_B, "https://infomoney.com.br/b", at(2), "InfoMoney", ticker="PETR4"),
    ]

    merged = merge_shared_articles(items)

    assert len(merged) == 1
    assert merged[0]["tickers"] == ["PETR3", "PETR4"]


def test_merge_shared_articles_still_merges_exact_rows_without_timestamps():
    items = [
        {"ticker": "PETR3", "title": "Petrobras", "link": "https://x/a"},
        {"ticker": "PETR4", "title": "Petrobras", "link": "https://x/a"},
    ]

    merged = merge_shared_articles(items)

    assert len(merged) == 1
    assert merged[0]["tickers"] == ["PETR3", "PETR4"]


# ---------------------------------------------------------------------------
# Review regressions: ambiguous joins, outlet canonicalization, shared sampling
# ---------------------------------------------------------------------------


def test_ambiguous_event_match_stays_separate_when_two_groups_are_compatible():
    # Two approvals disagree on the amount but share the payment date; the third
    # headline cites only that date, so it fits either one. Ambiguity must keep it
    # as its own story instead of attaching it to whichever approval came first.
    items = [
        row("Petrobras aprova dividendos de R$ 0,50 por ação com pagamento em 20/04",
            "https://valor.globo.com/a", at(3), "Valor Econômico"),
        row("Petrobras aprova dividendos de R$ 0,75 por ação com pagamento em 20/04",
            "https://infomoney.com.br/b", at(2), "InfoMoney"),
        row("Petrobras aprova dividendos com pagamento em 20/04",
            "https://estadao.com.br/c", at(1), "Estadão"),
    ]

    assert len(deduplicate_news_items(items)) == 3


@pytest.mark.parametrize("timestamps", [(3, 2, 1), (1, 2, 3), (3, 1, 2), (2, 3, 1)])
def test_ambiguous_event_match_stays_separate_regardless_of_publication_order(timestamps):
    t_a, t_b, t_c = timestamps
    items = [
        row("Petrobras aprova dividendos de R$ 0,50 por ação com pagamento em 20/04",
            "https://valor.globo.com/a", at(t_a), "Valor Econômico"),
        row("Petrobras aprova dividendos de R$ 0,75 por ação com pagamento em 20/04",
            "https://infomoney.com.br/b", at(t_b), "InfoMoney"),
        row("Petrobras aprova dividendos com pagamento em 20/04",
            "https://estadao.com.br/c", at(t_c), "Estadão"),
    ]

    assert len(deduplicate_news_items(items)) == 3


def test_unambiguous_event_match_still_merges():
    items = [
        row("Petrobras aprova dividendos de R$ 0,50 por ação com pagamento em 20/04",
            "https://valor.globo.com/a", at(2), "Valor Econômico"),
        row("Petrobras aprova dividendos com pagamento em 20/04",
            "https://estadao.com.br/c", at(1), "Estadão"),
    ]

    assert len(deduplicate_news_items(items)) == 1


def test_provider_name_and_domain_resolve_to_the_same_outlet():
    items = [
        row(DIVIDEND_A, "https://reuters.com/a", at(1), "Reuters"),
        row(DIVIDEND_B, "https://reuters.com/b", at(2), "reuters.com"),
    ]

    # Same outlet under two spellings: event evidence must not treat them as distinct.
    assert len(deduplicate_news_items(items)) == 2


def test_source_url_domain_matches_provider_outlet():
    items = [
        row(DIVIDEND_A, "https://x/a", at(1), "Reuters"),
        row(DIVIDEND_B, "https://x/b", at(2), "", source_url="https://www.reuters.com"),
    ]

    assert len(deduplicate_news_items(items)) == 2


def test_recent_rss_sample_shares_the_portfolio_sampling_implementation():
    items = [
        row(f"Mercado resume a sessão {index}", f"https://x/{index}", at(index + 1), "Estadão")
        for index in range(12)
    ]
    expected = [
        {key: value for key, value in article.items() if key != "tickers"}
        for article in sample_portfolio_news({"_": items}, NOW).articles
    ]

    assert recent_rss_sample(items, NOW) == expected
