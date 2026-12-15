import datetime as dt
import email.utils
import time

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import home
from backend.state import SessionState
from utils import institutional_targets as it


def test_parse_headline_target_extracts_range_recommendation_and_upside():
    parsed = it.parse_headline_target(
        "XP eleva WEG (WEGE3) para compra e sobe preço-alvo de R$ 53 para R$ 60",
        "WEGE3",
        current_price=50.0,
        stock_currency="BRL",
    )
    assert parsed is not None
    assert parsed["institution"] == "XP Investimentos"
    assert parsed["prior_target"] == pytest.approx(53.0)
    assert parsed["target_price"] == pytest.approx(60.0)
    assert parsed["currency"] == "BRL"
    assert parsed["upside"] == pytest.approx(20.0)
    assert parsed["recommendation"] == "Compra"
    assert parsed["action"] == "Elevou"


def test_parse_headline_target_rejects_delta_as_target_level():
    parsed = it.parse_headline_target(
        "Vale (VALE3): UBS corta preço-alvo em R$ 8 após resultado",
        "VALE3",
        current_price=68.0,
        stock_currency="BRL",
    )
    assert parsed is not None
    assert parsed["institution"] == "UBS"
    assert parsed["target_price"] is None
    assert parsed["upside"] is None
    assert parsed["action"] == "Reduziu"


def test_parse_headline_target_does_not_compute_upside_across_currencies():
    parsed = it.parse_headline_target(
        "BTG Pactual estreia cobertura da Petrobras (PETR3; PETR4) com preço-alvo de US$ 22 para ADRs",
        "PETR4",
        current_price=42.0,
        stock_currency="BRL",
    )
    assert parsed is not None
    assert parsed["institution"] == "BTG Pactual"
    assert parsed["target_price"] == pytest.approx(22.0)
    assert parsed["currency"] == "USD"
    assert parsed["upside"] is None
    assert parsed["action"] == "Iniciou"


def test_parse_headline_target_ignores_ambiguous_multi_stock_price():
    parsed = it.parse_headline_target(
        "BofA corta preço-alvo de Petrobras (PETR4) e Prio (PRIO3) para R$ 50",
        "PETR4",
        current_price=42.0,
        stock_currency="BRL",
    )
    assert parsed is not None
    assert parsed["institution"] == "Bank of America"
    assert parsed["target_price"] is None
    assert parsed["action"] == "Reduziu"


def test_parse_headline_target_uses_provider_for_official_research_portals():
    parsed = it.parse_headline_target(
        "Petrobras (PETR4) 2T26: divulgando novo preço alvo de R$ 55,00 para 2027",
        "PETR4",
        provider="InvesTalk",
        current_price=44.0,
        stock_currency="BRL",
    )
    assert parsed is not None
    assert parsed["institution"] == "BB Investimentos"
    assert parsed["target_price"] == pytest.approx(55.0)
    assert parsed["upside"] == pytest.approx(25.0)


def test_parse_headline_target_rejects_unrelated_ticker():
    assert (
        it.parse_headline_target(
            "XP eleva preço-alvo de WEGE3 para R$ 60",
            "PETR4",
            current_price=42.0,
            stock_currency="BRL",
        )
        is None
    )


def test_parse_yahoo_upgrades_downgrades_normalizes_and_deduplicates():
    now = dt.datetime(2026, 11, 20, 12, 0, tzinfo=dt.timezone.utc)
    frame = pd.DataFrame(
        [
            {
                "Firm": "JP Morgan",
                "ToGrade": "Overweight",
                "FromGrade": "Overweight",
                "Action": "main",
                "priceTargetAction": "Raises",
                "currentPriceTarget": 260.0,
                "priorPriceTarget": 245.0,
            },
            {
                "Firm": "JP Morgan",
                "ToGrade": "Overweight",
                "FromGrade": "Overweight",
                "Action": "main",
                "priceTargetAction": "Lowers",
                "currentPriceTarget": 245.0,
                "priorPriceTarget": 250.0,
            },
            {
                "Firm": "BofA Securities",
                "ToGrade": "Equal-Weight",
                "FromGrade": "Buy",
                "Action": "down",
                "priceTargetAction": "Lowers",
                "currentPriceTarget": 220.0,
                "priorPriceTarget": 250.0,
            },
            {
                "Firm": "Old Bank",
                "ToGrade": "Buy",
                "FromGrade": "Buy",
                "Action": "main",
                "priceTargetAction": "Raises",
                "currentPriceTarget": 300.0,
                "priorPriceTarget": 280.0,
            },
        ],
        index=pd.to_datetime(
            [
                "2026-11-10 14:00:00",
                "2026-08-01 14:00:00",
                "2026-10-15 14:00:00",
                "2024-01-01 14:00:00",
            ]
        ),
    )
    items = it._parse_yahoo_upgrades_downgrades(frame, "AAPL", 200.0, "USD", now=now)
    assert [row["institution"] for row in items] == ["J.P. Morgan", "Bank of America"]
    assert items[0]["target_price"] == pytest.approx(260.0)
    assert items[0]["prior_target"] == pytest.approx(245.0)
    assert items[0]["upside"] == pytest.approx(30.0)
    assert items[0]["recommendation"] == "Compra"
    assert items[0]["action"] == "Elevou"
    assert items[0]["published_at"] == "2026-11-10"
    assert items[1]["recommendation"] == "Neutro"
    assert items[1]["action"] == "Reduziu"


def test_parse_rss_filters_untrusted_sources_and_prefers_numeric_targets():
    now = dt.datetime(2026, 11, 20, 12, 0, tzinfo=dt.timezone.utc)
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>WEGE3: Itau BBA eleva preco-alvo de Weg - Investing.com Brasil - Financas, Cambio e Investimentos</title>
        <link>https://br.investing.com/news/weg-1</link>
        <pubDate>Tue, 10 Nov 2026 10:00:00 GMT</pubDate>
        <source url="https://br.investing.com">Investing.com Brasil - Financas, Cambio e Investimentos</source>
      </item>
      <item>
        <title>WEGE3: Itau BBA sobe preco-alvo de R$ 50 para R$ 62 e mantem compra - InfoMoney</title>
        <link>https://www.infomoney.com.br/weg-2</link>
        <pubDate>Mon, 02 Nov 2026 10:00:00 GMT</pubDate>
        <source url="https://www.infomoney.com.br">InfoMoney</source>
      </item>
      <item>
        <title>WEGE3: BTG Pactual eleva preco-alvo para R$ 64 - Random Untrusted Blog</title>
        <link>https://untrusted-blog.example/weg</link>
        <pubDate>Wed, 11 Nov 2026 10:00:00 GMT</pubDate>
        <source url="https://untrusted-blog.example">Random Untrusted Blog</source>
      </item>
    </channel></rss>"""
    items = it._parse_rss_institutional_targets(xml, "WEGE3", 50.0, "BRL", now=now)
    assert len(items) == 1
    assert items[0]["institution"] == "Itaú BBA"
    assert items[0]["target_price"] == pytest.approx(62.0)
    assert items[0]["prior_target"] == pytest.approx(50.0)
    assert items[0]["upside"] == pytest.approx(24.0)
    assert items[0]["source"] == "InfoMoney"


def test_home_analyze_and_refresh_include_institutional_targets(monkeypatch):
    ctx = SessionState(uid="inst-test", selection=["PETR4"])
    universe = pd.DataFrame({"Ticker": ["PETR4"], "Setor": ["Petróleo, Gás e Biocombustíveis"]})
    raw = pd.DataFrame(
        {
            "Empresa": ["Petrobras"],
            "Setor": ["Petróleo, Gás e Biocombustíveis"],
            "Subsetor": ["Exploração"],
            "Cotacao": ["40,00"],
            "PL": ["500"],
            "PVP": ["120"],
            "EV_EBITDA": ["300"],
            "ROE": ["22,00%"],
            "ROIC": ["15,00%"],
            "Div_Yield": ["12,00%"],
            "Div_Liq_Patrim": ["60"],
            "Liquidez_Corr": ["130"],
            "EV_EBIT": ["400"],
            "Marg_Liquida": ["20,00%"],
            "Marg_EBIT": ["30,00%"],
            "Cres_Rec_5a": ["10,00%"],
        },
        index=["PETR4"],
    )
    monkeypatch.setattr(home, "get_listed_stocks", lambda: universe)
    monkeypatch.setattr(home, "get_fundamentus_data", lambda tickers: raw)
    monkeypatch.setattr(home, "get_sector_peers", lambda: pd.DataFrame())
    monkeypatch.setattr(home, "get_yahoo_quotes", lambda symbols: {})
    monkeypatch.setattr(home, "get_extra_asset_fundamentals", lambda ticker, **kwargs: {"available": False})
    def fake_market(ticker):
        return {
            "company_name": "Petrobras",
            "currency": "BRL",
            "price": 40.0,
            "target_low": 42.0,
            "target_mean": 50.0,
            "target_median": 49.0,
            "target_high": 60.0,
            "analyst_count": 10,
            "recommendation": "buy",
            "recommendation_mean": 1.8,
        }

    fake_market.clear = lambda *a, **kw: None
    monkeypatch.setattr(home, "get_market_target_data", fake_market)
    cleared = []

    def fake_inst(ticker, current_price=None, currency=None, company_name=None, asset_class=None):
        return {
            "ticker": ticker,
            "items": [
                {
                    "ticker": ticker,
                    "institution": "BTG Pactual",
                    "target_price": 52.0,
                    "prior_target": 48.0,
                    "currency": "BRL",
                    "upside": 30.0,
                    "recommendation": "Compra",
                    "action": "Elevou",
                    "published_at": "2026-11-10",
                    "source": "InfoMoney",
                    "source_url": "https://www.infomoney.com.br/petr4",
                    "headline": "BTG eleva preço-alvo de PETR4 para R$ 52",
                }
            ],
            "sources": ["InfoMoney"],
        }

    fake_inst.clear = lambda *a, **kw: cleared.append(True)
    monkeypatch.setattr(home, "get_institutional_targets", fake_inst)

    app = FastAPI()

    @app.middleware("http")
    async def owner(request, call_next):
        request.state.session = ctx
        return await call_next(request)

    app.include_router(home.router)
    client = TestClient(app)

    response = client.post("/api/home/analyze", json={"tickers": ["PETR4"], "revision": 0})
    assert response.status_code == 200
    consensus = response.json()["consensus"]
    assert consensus["has_institutional_targets"] is True
    assert consensus["institutional_sources"] == ["InfoMoney"]
    assert len(consensus["institutions"]) == 1
    assert consensus["institutions"][0]["institution"] == "BTG Pactual"
    assert consensus["institutions"][0]["target_price"] == 52.0

    refresh = client.post("/api/home/consensus/refresh", json={"tickers": ["PETR4"], "revision": 0})
    assert refresh.status_code == 200
    assert cleared == [True]
    assert refresh.json()["institutions"][0]["institution"] == "BTG Pactual"


def test_ticker_regex_accepts_digits_and_thousands_only_numbers():
    assert it._B3_TICKER_RE.findall("B3SA3 XPBR31 B5P211 PETR4") == [
        "B3SA3", "XPBR31", "B5P211", "PETR4"
    ]
    assert it._parse_pt_number("1.920") == pytest.approx(1920.0)
    assert it._parse_pt_number("1.920,50") == pytest.approx(1920.5)
    assert it._parse_pt_number("1,920.50") == pytest.approx(1920.5)


@pytest.mark.parametrize(("body", "target", "prior"), [
    ("A XP elevou o preço-alvo da WEG (WEGE3) de R$ 75 para R$ 90.", 90.0, 75.0),
    ("O BTG Pactual mudou o preço-alvo de WEG para R$ 48 ante R$ 56.", 48.0, 56.0),
    ("O preço-alvo da WEG de R$ 47, ante R$ 51 anteriormente.", 47.0, 51.0),
    ("A XP disse que o alvo cai a R$ 73.", 73.0, None),
    ("Para a XP, o preço-alvo saiu de R$ 26,50 para R$ 16.", 16.0, 26.5),
    ("O preço-alvo da WEG foi fixado em R$ 48.", 48.0, None),
    ("O preço-alvo está estabelecido em R$ 45.", 45.0, None),
    ("O novo preço-alvo é de R$ 60.", 60.0, None),
    ("A XP coloca R$ 15 no preço-alvo da WEG.", 15.0, None),
])
def test_parse_target_text_extracts_body_levels(body, target, prior):
    parsed = it.parse_target_text(
        "XP analisa WEG (WEGE3)", body, "WEGE3", current_price=40.0
    )
    assert parsed is not None
    assert parsed["target_price"] == pytest.approx(target)
    if prior is None:
        assert parsed["prior_target"] is None
    else:
        assert parsed["prior_target"] == pytest.approx(prior)


@pytest.mark.parametrize(("title", "ticker", "body"), [
    ("Vale (VALE3): UBS corta preço-alvo", "VALE3",
     "A UBS cortou o preço-alvo da Vale; foi reduzido em R$ 4."),
    ("UBS corta preço-alvo da Vale (VALE3)", "VALE3",
     "Houve um corte de R$ 8 no preço-alvo da Vale."),
    ("XP analisa WEG (WEGE3)", "WEGE3", "O preço-alvo da WEG subiu em 14%."),
    ("XP analisa WEG (WEGE3)", "WEGE3", "As ações da WEG subiram para R$ 50."),
    ("XP analisa WEG (WEGE3)", "WEGE3",
     "A XP destacou dividendo de R$ 3 e preço-alvo de R$ 50."),
    ("XP analisa WEG (WEGE3)", "WEGE3",
     "A XP projetou JCP de R$ 2 e preço-alvo de R$ 50."),
    ("XP analisa WEG (WEGE3)", "WEGE3",
     "A XP vê receita de R$ 50 bilhões e preço-alvo de R$ 60."),
    ("XP analisa WEG (WEGE3)", "WEGE3",
     "A XP calculou preço-alvo com base no lucro de R$ 50."),
    ("XP analisa WEG (WEGE3)", "WEGE3",
     "O Ibovespa caiu para 1.920 pontos e a XP mantém preço-alvo de R$ 50."),
    ("XP analisa WEG (WEGE3)", "WEGE3",
     "A XP calculou um preço justo de R$ 50 para a WEG."),
    ("XP analisa WEG (WEGE3)", "WEGE3",
     "A XP definiu um preço-teto de R$ 50 para a WEG."),
])
def test_parse_target_text_rejects_false_positive_traps(title, ticker, body):
    parsed = it.parse_target_text(title, body, ticker, current_price=40.0)
    assert (parsed or {}).get("target_price") is None


def test_parse_target_text_scopes_multi_stock_documents_and_carries_topics():
    body = (
        "A XP elevou o preço-alvo da WEG (WEGE3) para R$ 90. "
        "A empresa também foi destaque. "
        "O preço-alvo da Vale (VALE3) foi para R$ 80."
    )
    parsed = it.parse_target_text("XP revisa carteira", body, "WEGE3", current_price=50.0)
    assert parsed["target_price"] == pytest.approx(90.0)
    assert parsed["prior_target"] is None

    carried = (
        "A XP analisou a WEG (WEGE3) e manteve a recomendação de compra. "
        "O preço-alvo do papel é de R$ 95."
    )
    parsed = it.parse_target_text("XP analisa WEG", carried, "WEGE3", current_price=50.0)
    assert parsed["target_price"] == pytest.approx(95.0)

    single_issuer = it.parse_target_text(
        "XP revisa WEG", "O preço-alvo foi elevado para R$ 90.", "WEGE3", current_price=50.0
    )
    assert single_issuer["target_price"] == pytest.approx(90.0)

    other_issuer = it.parse_target_text(
        "XP revisa WEG",
        "A XP elevou o preço-alvo da WEG (WEGE3) e da Vale (VALE3) para R$ 90.",
        "WEGE3",
        current_price=50.0,
    )
    assert (other_issuer or {}).get("target_price") is None


def test_parse_target_text_handles_currencies_and_mixed_ranges():
    adr = it.parse_target_text(
        "BTG inicia Petrobras (PETR4) com preço-alvo de US$ 22",
        "O BTG iniciou cobertura com preço-alvo de US$ 22 para os ADRs.",
        "PETR4",
        current_price=40.0,
    )
    assert adr["target_price"] == pytest.approx(22.0)
    assert adr["currency"] == "USD"
    assert adr["upside"] is None

    mixed = it.parse_target_text(
        "BTG revisa Petrobras (PETR4)",
        "O BTG passou o preço-alvo de R$ 50 para US$ 10.",
        "PETR4",
        current_price=40.0,
    )
    assert (mixed or {}).get("target_price") is None


def test_parse_target_text_merges_headline_body_and_description_precedence():
    conflicting = it.parse_target_text(
        "XP eleva WEG (WEGE3) preço-alvo para R$ 60",
        "No relatório, a XP disse que o preço-alvo é de R$ 75.",
        "WEGE3",
        current_price=50.0,
    )
    assert conflicting["target_price"] == pytest.approx(60.0)
    assert conflicting["prior_target"] is None

    same_level = it.parse_target_text(
        "XP eleva WEG (WEGE3) preço-alvo para R$ 60",
        "No relatório, a XP disse que o preço-alvo subiu de R$ 48 para R$ 60.",
        "WEGE3",
        current_price=50.0,
    )
    assert same_level["target_price"] == pytest.approx(60.0)
    assert same_level["prior_target"] == pytest.approx(48.0)

    body_wins = it.parse_target_text(
        "Cobertura nova da WEG (WEGE3)",
        "O BTG Pactual iniciou cobertura com preço-alvo de R$ 70.",
        "WEGE3",
        description="Analistas veem preço-alvo de R$ 40.",
        current_price=50.0,
    )
    assert body_wins["target_price"] == pytest.approx(70.0)
    assert body_wins["institution"] == "BTG Pactual"

    description_only = it.parse_target_text(
        "XP eleva WEG (WEGE3)",
        "A XP publicou o relatório completo.",
        "WEGE3",
        description="A XP elevou o preço-alvo da WEG para R$ 60.",
        current_price=50.0,
    )
    assert description_only["target_price"] == pytest.approx(60.0)


def test_parse_target_text_requires_renowned_institution_and_ticker_match():
    assert it.parse_target_text(
        "Blog eleva WEG (WEGE3) preço-alvo para R$ 60",
        "O blog disse que o preço-alvo é de R$ 60.",
        "WEGE3",
        current_price=50.0,
    ) is None
    assert it.parse_target_text(
        "XP eleva PETR4 preço-alvo para R$ 60",
        "A XP disse que o preço-alvo é de R$ 60.",
        "VALE3",
        current_price=50.0,
    ) is None


def test_parse_target_text_strips_html_tables_teasers_and_truncated_sentences():
    html = (
        "<table><tr><td>preço-alvo de R$ 10</td></tr></table>"
        "<p>A XP elevou o preço-alvo da WEG (WEGE3) para R$ 90. "
        "Leia também: outra matéria com preço-alvo de R$ 10.</p>"
    )
    parsed = it.parse_target_text("XP analisa WEG", html, "WEGE3", current_price=50.0)
    assert parsed["target_price"] == pytest.approx(90.0)

    truncated = it.parse_target_text(
        "XP analisa WEG",
        "A XP elevou o preço-alvo da WEG (WEGE3) para R$ 90. O analista acrescentou [...]",
        "WEGE3",
        current_price=50.0,
    )
    assert truncated["target_price"] == pytest.approx(90.0)


def test_parse_rss_fetches_bodies_only_when_the_headline_lacks_a_price(monkeypatch):
    now = dt.datetime(2026, 11, 20, 12, 0, tzinfo=dt.timezone.utc)
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>WEGE3: XP eleva preco-alvo - InfoMoney</title>
        <link>https://www.infomoney.com.br/weg-body</link>
        <pubDate>Tue, 10 Nov 2026 10:00:00 GMT</pubDate>
        <source url="https://www.infomoney.com.br">InfoMoney</source>
      </item>
      <item>
        <title>WEGE3: Itau BBA eleva preco-alvo para R$ 62 - InfoMoney</title>
        <link>https://www.infomoney.com.br/weg-headline</link>
        <pubDate>Mon, 02 Nov 2026 10:00:00 GMT</pubDate>
        <source url="https://www.infomoney.com.br">InfoMoney</source>
      </item>
    </channel></rss>"""
    calls = []

    def fake_body(link, deadline=None):
        calls.append(link)
        return "A XP elevou o preço-alvo da WEG (WEGE3) de R$ 50 para R$ 60."

    monkeypatch.setattr(it, "_article_body_cached", fake_body)
    items = it._parse_rss_institutional_targets(
        xml, "WEGE3", 50.0, "BRL", now=now, fetch_bodies=True
    )
    assert calls == ["https://www.infomoney.com.br/weg-body"]
    by_institution = {item["institution"]: item for item in items}
    assert by_institution["XP Investimentos"]["target_price"] == pytest.approx(60.0)
    assert by_institution["XP Investimentos"]["prior_target"] == pytest.approx(50.0)
    assert by_institution["Itaú BBA"]["target_price"] == pytest.approx(62.0)


def test_parse_rss_body_failure_degrades_to_headline_results(monkeypatch):
    now = dt.datetime(2026, 11, 20, 12, 0, tzinfo=dt.timezone.utc)
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>WEGE3: XP eleva preco-alvo - InfoMoney</title>
        <link>https://www.infomoney.com.br/weg-body</link>
        <pubDate>Tue, 10 Nov 2026 10:00:00 GMT</pubDate>
        <source url="https://www.infomoney.com.br">InfoMoney</source>
      </item>
    </channel></rss>"""

    def failing_body(link, deadline=None):
        raise RuntimeError("publisher unavailable")

    monkeypatch.setattr(it, "_article_body_cached", failing_body)
    items = it._parse_rss_institutional_targets(
        xml, "WEGE3", 50.0, "BRL", now=now, fetch_bodies=True
    )
    assert len(items) == 1
    assert items[0]["institution"] == "XP Investimentos"
    assert items[0]["target_price"] is None
    assert items[0]["action"] == "Elevou"


def test_institutional_target_clear_clears_body_and_resolver_caches(monkeypatch):
    calls = []
    monkeypatch.setattr(it._fetch_institutional_targets_cached, "clear", lambda: calls.append("fetch"))
    monkeypatch.setattr(it._article_body_cached, "clear", lambda: calls.append("body"))
    monkeypatch.setattr(it.resolve_google_news_url, "clear", lambda: calls.append("resolve"))
    it.get_institutional_targets.clear()
    assert calls == ["fetch", "body", "resolve"]


def test_empty_explicit_clear_is_a_noop_but_parameterless_clear_still_clears_all(monkeypatch):
    calls = []
    monkeypatch.setattr(it._fetch_institutional_targets_cached, "clear", lambda *a, **k: calls.append("fetch"))
    monkeypatch.setattr(it._article_body_cached, "clear", lambda *a, **k: calls.append("body"))
    monkeypatch.setattr(it.resolve_google_news_url, "clear", lambda *a, **k: calls.append("resolve"))
    monkeypatch.setattr(it._fetch_google_news_rss_cached, "clear", lambda *a, **k: calls.append("rss"))

    it.get_institutional_targets.clear([])
    it.clear_institutional_targets_for_tickers([])
    assert calls == [], "an explicit empty selection must never fall through to a global clear"

    it.get_institutional_targets.clear()
    assert calls == ["fetch", "body", "resolve", "rss"]


def test_article_body_cached_resolves_google_news_and_uses_fetch_budget(monkeypatch):
    link = "https://news.google.com/rss/articles/CBMiY2h0dHBzOi8vaW5mb21vbmV5LmNvbS5ici9hLzE?oc=5"
    captured = []
    monkeypatch.setattr(it, "google_news_article_id", lambda value: "CBMiY2h0dHBzOi8vaW5mb21vbmV5LmNvbS5ici9hLzE")
    monkeypatch.setattr(it, "resolve_google_news_url", lambda value: "https://www.infomoney.com.br/story")

    def fake_extract(url, *, deadline=None, min_chars=None):
        captured.append((url, deadline, min_chars))
        return "corpo do artigo"

    monkeypatch.setattr(it, "extract_article_text", fake_extract)
    it._article_body_cached.clear()
    try:
        assert it._article_body_cached(link) == "corpo do artigo"
    finally:
        it._article_body_cached.clear()
    assert captured == [
        ("https://www.infomoney.com.br/story", it.ARTICLE_FETCH_DEADLINE, it.BODY_MIN_CHARS)
    ]


def test_fetch_institutional_targets_respects_body_fetch_environment(monkeypatch):
    monkeypatch.setenv("B3LAB_TARGET_BODY_FETCH", "0")
    monkeypatch.setattr(it, "_fetch_google_news_rss", lambda query: b"<rss><channel/></rss>")
    captured = {}

    def fake_parse(xml_data, *args, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(it, "_parse_rss_institutional_targets", fake_parse)
    it._fetch_institutional_targets_cached.clear()
    try:
        result = it._fetch_institutional_targets_cached("WEGE3", "BRL", "WEG", "acao_br")
    finally:
        it._fetch_institutional_targets_cached.clear()
    assert result == []
    assert captured["fetch_bodies"] is False


def test_parse_target_text_parses_thousands_separators_in_targets():
    parsed = it.parse_target_text(
        "XP analisa WEG (WEGE3)",
        "A XP fixou o preço-alvo em R$ 1.920.",
        "WEGE3",
        current_price=1000.0,
    )
    assert parsed["target_price"] == pytest.approx(1920.0)
    assert parsed["upside"] == pytest.approx(92.0)


def test_parse_rss_accepts_an_injected_body_fetcher():
    now = dt.datetime(2026, 11, 20, 12, 0, tzinfo=dt.timezone.utc)
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>WEGE3: XP eleva preco-alvo - InfoMoney</title>
        <link>https://www.infomoney.com.br/weg-body</link>
        <pubDate>Tue, 10 Nov 2026 10:00:00 GMT</pubDate>
        <source url="https://www.infomoney.com.br">InfoMoney</source>
      </item>
    </channel></rss>"""
    calls = []

    def fetcher(link):
        calls.append(link)
        return "A XP elevou o preço-alvo da WEG (WEGE3) de R$ 50 para R$ 60."

    items = it._parse_rss_institutional_targets(
        xml, "WEGE3", 50.0, "BRL", now=now, body_fetcher=fetcher
    )
    assert calls == ["https://www.infomoney.com.br/weg-body"]
    assert items[0]["target_price"] == pytest.approx(60.0)


def test_review_regressions_delta_comma_cross_issuer_and_context():
    # Pre-keyword delta followed by real target level must pick 85, not 20.
    parsed = it.parse_target_text(
        "XP revisa WEG (WEGE3)",
        "A XP cortou o preço-alvo da WEG em R$ 20, para R$ 85.",
        "WEGE3",
        current_price=60.0,
    )
    assert parsed["target_price"] == pytest.approx(85.0)

    # Pre-keyword delta without a level must yield None, not 4.
    delta_only = it.parse_target_text(
        "UBS revisa Vale (VALE3)",
        "O UBS reduziu o preço-alvo da Vale em R$ 4.",
        "VALE3",
        current_price=60.0,
    )
    assert delta_only["target_price"] is None

    # Delta noun followed by explicit new target must still extract 85.
    noun_then_level = it.parse_target_text(
        "XP revisa WEG (WEGE3)",
        "Houve um corte de R$ 8 no preço-alvo da WEG, que agora é de R$ 85.",
        "WEGE3",
        current_price=60.0,
    )
    assert noun_then_level["target_price"] == pytest.approx(85.0)

    # Range with comma before "para" must extract new target 16 and prior 26.5.
    comma_range = it.parse_target_text(
        "XP revisa WEG (WEGE3)",
        "Para a XP, o preço-alvo da WEG saiu de R$ 26,50, para R$ 16.",
        "WEGE3",
        current_price=20.0,
    )
    assert comma_range["target_price"] == pytest.approx(16.0)
    assert comma_range["prior_target"] == pytest.approx(26.5)

    # Cross-issuer sentence by company name must pick VALE's 80, not WEG's 90.
    cross = it.parse_target_text(
        "XP atualiza recomendações",
        "A XP fixou o preço-alvo da WEG em R$ 90 e o da Vale em R$ 80.",
        "VALE3",
        current_price=65.0,
    )
    assert cross["target_price"] == pytest.approx(80.0)

    # Legitimate phrasings ("por ação", "após receita recorde", "Ibovespa em queda") must not be dropped.
    for sentence in (
        "A XP elevou o preço-alvo da WEG para R$ 90 por ação.",
        "A XP elevou o preço-alvo da WEG para R$ 90 após receita recorde.",
        "A XP elevou o preço-alvo da WEG para R$ 90, com o Ibovespa em queda.",
        "O preço-alvo da WEG é R$ 90 segundo a XP.",
    ):
        ok = it.parse_target_text("XP analisa WEG (WEGE3)", sentence, "WEGE3", current_price=60.0)
        assert ok["target_price"] == pytest.approx(90.0), sentence

    # Word boundary on "alvo" prevents "salvo em R$ 50" from matching.
    salvo = it.parse_target_text(
        "XP comenta WEG (WEGE3)",
        "O valor foi salvo em R$ 50 na planilha.",
        "WEGE3",
        current_price=50.0,
    )
    assert salvo is None

    # Whole-sentence concept guard rejects "preço-teto, ou preço-alvo".
    concept = it.parse_target_text(
        "XP analisa WEG (WEGE3)",
        "A XP definiu preço-teto, ou preço-alvo, de R$ 50 para a WEG.",
        "WEGE3",
        current_price=50.0,
    )
    assert concept is None

    # Unrelated article with no price-target keyword must not emit a target entry.
    unrelated = it.parse_target_text(
        "XP mantém compra para WEG (WEGE3) após balanço",
        "A XP manteve recomendação de compra após resultado trimestral forte.",
        "WEGE3",
        current_price=50.0,
    )
    assert unrelated is None

    # Five-digit target without thousands separator must not truncate.
    five_digit = it.parse_target_text(
        "XP analisa WEG (WEGE3)",
        "A XP fixou o preço-alvo da WEG em R$ 12000.",
        "WEGE3",
        current_price=10000.0,
    )
    assert five_digit["target_price"] == pytest.approx(12000.0)


def test_rss_body_enrichment_resolves_google_news_batchexecute_end_to_end(monkeypatch):
    import json
    import urllib.error
    import urllib.parse
    from utils import news

    now = dt.datetime(2026, 11, 20, 12, 0, tzinfo=dt.timezone.utc)
    article_id = "CBMi" + ("Z" * 640)
    link = f"https://news.google.com/rss/articles/{article_id}?oc=5"
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>UBS BB passa a tesoura nas ações da Vale (VALE3); veja preço-alvo - InfoMoney</title>
        <link>{link}</link>
        <pubDate>Tue, 10 Nov 2026 10:00:00 GMT</pubDate>
        <source url="https://www.infomoney.com.br">InfoMoney</source>
      </item>
    </channel></rss>""".encode("utf-8")

    page = '<c-wiz><div data-n-a-ts="1796402082" data-n-a-sg="sig123456"></div></c-wiz>'
    batch = (
        ')]}\'\n\n[["wrb.fr","Fbv4je",'
        '"[\\"garturlres\\",\\"https://www.infomoney.com.br/vale-ubs-bb/\\"]",'
        'null,null,null,"generic"]]'
    )

    def strict_batchexecute(url, *, data=None, headers=None, deadline=None):
        if "batchexecute" not in url:
            return page
        envelope = json.loads(urllib.parse.parse_qs(data.decode("utf-8"))["f.req"][0])
        if not (isinstance(envelope, list) and len(envelope) == 1 and isinstance(envelope[0], list) and len(envelope[0]) == 1 and isinstance(envelope[0][0], list)):
            raise urllib.error.HTTPError(url, 400, "Bad Request", {}, None)
        return batch

    monkeypatch.setattr(news, "_google_news_request", strict_batchexecute)
    monkeypatch.setattr(
        it,
        "extract_article_text",
        lambda url, **kw: (
            "O UBS BB reduziu o preço-alvo das ações da Vale (VALE3) de R$ 77 para R$ 73, "
            "mantendo recomendação neutra para o papel."
            if url == "https://www.infomoney.com.br/vale-ubs-bb/"
            else ""
        ),
    )
    it.get_institutional_targets.clear()
    try:
        items = it._parse_rss_institutional_targets(
            xml, "VALE3", 68.0, "BRL", company_name="Vale", now=now, fetch_bodies=True
        )
    finally:
        it.get_institutional_targets.clear()

    assert len(items) == 1
    assert items[0]["institution"] == "UBS BB"
    assert items[0]["target_price"] == pytest.approx(73.0)
    assert items[0]["prior_target"] == pytest.approx(77.0)
    assert items[0]["currency"] == "BRL"
    assert items[0]["recommendation"] == "Neutro"
    assert items[0]["action"] == "Reduziu"
    assert items[0]["source"] == "InfoMoney"


def _rss_item_xml(ticker, link, *, title=None, institution="XP", days_ago=1):
    published = email.utils.format_datetime(
        dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days_ago)
    )
    title = title or f"{ticker}: {institution} eleva preco-alvo - InfoMoney"
    return (
        f'<item><title>{title}</title><link>{link}</link>'
        f"<pubDate>{published}</pubDate>"
        '<source url="https://www.infomoney.com.br">InfoMoney</source></item>'
    )


def _rss_xml(*items):
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0"><channel>' + "".join(items) + "</channel></rss>"
    ).encode("utf-8")


def test_rss_transport_failure_is_not_cached_but_valid_empty_feed_is(monkeypatch):
    query = it._normalize_rss_query(it._rss_query("WEGE3"))
    calls = []

    def failing(normalized):
        calls.append(normalized)
        raise OSError("network down")

    it._fetch_google_news_rss_cached.clear(include_l2=True)
    try:
        monkeypatch.setattr(it, "_fetch_google_news_rss", failing)
        with pytest.raises(OSError):
            it._fetch_google_news_rss_cached(query)
        with pytest.raises(OSError):
            it._fetch_google_news_rss_cached(query)
        assert calls == [query, query]

        empty = b"<rss version='2.0'><channel/></rss>"
        monkeypatch.setattr(it, "_fetch_google_news_rss", lambda value: empty)
        assert it._fetch_google_news_rss_cached(query) == empty
        monkeypatch.setattr(
            it, "_fetch_google_news_rss", lambda value: b"<rss><channel><item/></channel></rss>"
        )
        assert it._fetch_google_news_rss_cached(query) == empty
    finally:
        it._fetch_google_news_rss_cached.clear(include_l2=True)


def test_malformed_rss_error_page_is_not_cached_and_recovery_refetches(monkeypatch):
    query = it._normalize_rss_query(it._rss_query("WEGE3"))
    valid = b"<rss version='2.0'><channel/></rss>"
    payloads = iter([b"<html><body>503 Service Unavailable</body></html>", valid])
    calls = []

    def fake_fetch(normalized):
        calls.append(normalized)
        return next(payloads)

    it._fetch_google_news_rss_cached.clear(include_l2=True)
    try:
        monkeypatch.setattr(it, "_fetch_google_news_rss", fake_fetch)
        with pytest.raises(ValueError):
            it._fetch_google_news_rss_cached(query)
        assert it._fetch_google_news_rss_cached(query) == valid
        assert calls == [query, query], "the HTML error page must not be cached as an empty search"
        assert it._fetch_google_news_rss_cached(query) == valid
        assert calls == [query, query], "the recovered valid feed is cached"
    finally:
        it._fetch_google_news_rss_cached.clear(include_l2=True)


def test_evidence_transport_failure_is_not_cached_but_empty_search_is(monkeypatch):
    it._fetch_institutional_targets_cached.clear(include_l2=True)
    it._fetch_google_news_rss_cached.clear(include_l2=True)
    calls = []

    def failing(query):
        calls.append(query)
        raise OSError("offline")

    monkeypatch.setattr(it, "_fetch_google_news_rss", failing)
    try:
        assert it._fetch_institutional_targets_cached("WEGE3", "BRL", "WEG", "acao_br") == []
        assert it._fetch_institutional_targets_cached("WEGE3", "BRL", "WEG", "acao_br") == []
        assert len(calls) == 2, "a transport failure must not be cached as an empty search"

        monkeypatch.setattr(it, "_fetch_google_news_rss", lambda query: b"<rss><channel/></rss>")
        assert it._fetch_institutional_targets_cached("WEGE3", "BRL", "WEG", "acao_br") == []
        # The successful empty search is cached even when the RSS entry is gone.
        it._fetch_google_news_rss_cached.clear(include_l2=True)

        def must_not_refetch(query):
            raise AssertionError("cached empty search refetched RSS")

        monkeypatch.setattr(it, "_fetch_google_news_rss", must_not_refetch)
        assert it._fetch_institutional_targets_cached("WEGE3", "BRL", "WEG", "acao_br") == []
    finally:
        it._fetch_institutional_targets_cached.clear(include_l2=True)
        it._fetch_google_news_rss_cached.clear(include_l2=True)


def test_get_institutional_targets_preserves_provider_failure_status(monkeypatch):
    it._fetch_institutional_targets_cached.clear(include_l2=True)
    it._fetch_google_news_rss_cached.clear(include_l2=True)
    try:
        monkeypatch.setattr(
            it,
            "_fetch_google_news_rss",
            lambda query: (_ for _ in ()).throw(OSError("offline")),
        )
        failed = it.get_institutional_targets("WEGE3", current_price=50.0, currency="BRL")
        assert failed["failed"] is True
        assert failed["items"] == []
        assert failed["ticker"] == "WEGE3"
        assert "sources" in failed

        monkeypatch.setattr(it, "_fetch_google_news_rss", lambda query: b"<rss><channel/></rss>")
        empty = it.get_institutional_targets("WEGE3", current_price=50.0, currency="BRL")
        assert empty["failed"] is False
        assert empty["items"] == []
    finally:
        it._fetch_institutional_targets_cached.clear(include_l2=True)
        it._fetch_google_news_rss_cached.clear(include_l2=True)


def test_body_fetch_deadline_starts_before_queueing_and_preserves_headline(monkeypatch):
    now = dt.datetime.now(dt.timezone.utc)
    xml = _rss_xml(_rss_item_xml("WEGE3", "https://www.infomoney.com.br/weg"))
    calls = []
    monkeypatch.setattr(it, "BODY_FETCH_BUDGET_SECONDS", 0.0)
    monkeypatch.setattr(it, "_article_body_cached", lambda link, deadline=None: calls.append(link) or "corpo")

    items = it._parse_rss_institutional_targets(
        xml, "WEGE3", 50.0, "BRL", now=now, fetch_bodies=True
    )

    assert calls == []
    assert len(items) == 1
    assert items[0]["institution"] == "XP Investimentos"
    assert items[0]["target_price"] is None
    assert items[0]["action"] == "Elevou"


def test_expired_queued_body_work_skips_semaphore_and_network(monkeypatch):
    class ExplodingSemaphore:
        def __enter__(self):
            raise AssertionError("semaphore acquired after the deadline")

        def __exit__(self, *exc_info):
            return False

    monkeypatch.setattr(it, "_BODY_SEMAPHORE", ExplodingSemaphore())
    entries = [
        {
            "title": "WEGE3: XP eleva preco-alvo",
            "link": "https://www.infomoney.com.br/weg",
            "provider": "InfoMoney",
            "published": dt.datetime.now(dt.timezone.utc),
            "description": "",
            "parsed": {
                "ticker": "WEGE3",
                "institution": "XP Investimentos",
                "target_price": None,
                "action": "Elevou",
            },
        }
    ]

    it._enrich_entries_with_bodies(
        entries, "WEGE3", 50.0, "BRL", "WEG", _deadline=time.monotonic() - 1
    )

    assert entries[0]["parsed"]["action"] == "Elevou"


def test_body_deadline_blocks_publisher_fetch_after_slow_url_resolution(monkeypatch):
    link = "https://news.google.com/rss/articles/CBMiSLOW?oc=5"
    monkeypatch.setattr(it, "google_news_article_id", lambda value: "CBMiSLOW")

    def slow_resolve(value):
        time.sleep(0.05)
        return "https://www.infomoney.com.br/story"

    monkeypatch.setattr(it, "_resolve_google_news_url_cached", slow_resolve)
    monkeypatch.setattr(
        it,
        "_article_text_cached",
        lambda url: (_ for _ in ()).throw(AssertionError("publisher fetched after deadline")),
    )

    assert it._article_body_cached(link, deadline=time.monotonic() + 0.01) == ""


def test_body_fetch_waits_for_the_semaphore_only_until_the_deadline(monkeypatch):
    class BusySemaphore:
        def __init__(self):
            self.timeouts = []

        def acquire(self, timeout=None):
            self.timeouts.append(timeout)
            return False

        def release(self):  # pragma: no cover - never reached
            raise AssertionError("released without acquiring")

    busy = BusySemaphore()
    monkeypatch.setattr(it, "_BODY_SEMAPHORE", busy)
    monkeypatch.setattr(
        it,
        "_article_body_cached",
        lambda link, deadline=None: (_ for _ in ()).throw(AssertionError("network after timeout")),
    )
    entries = [{
        "title": "WEGE3: XP eleva preco-alvo",
        "link": "https://www.infomoney.com.br/weg",
        "provider": "InfoMoney",
        "published": dt.datetime.now(dt.timezone.utc),
        "description": "",
        "parsed": {
            "ticker": "WEGE3",
            "institution": "XP Investimentos",
            "target_price": None,
            "action": "Elevou",
        },
    }]
    deadline = time.monotonic() + 0.5

    it._enrich_entries_with_bodies(entries, "WEGE3", 50.0, "BRL", "WEG", _deadline=deadline)

    assert busy.timeouts, "the body worker must try to acquire the semaphore"
    assert 0 < busy.timeouts[0] <= 0.5, "the wait is bounded by the remaining deadline"


def test_evidence_l2_restart_reapplies_plausibility_and_upside(monkeypatch, tmp_path):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    now = dt.datetime.now(dt.timezone.utc)
    xml = _rss_xml(
        _rss_item_xml(
            "WEGE3",
            "https://www.infomoney.com.br/weg",
            title="WEGE3: XP eleva preco-alvo para R$ 60 - InfoMoney",
        )
    )
    rss_calls = []

    def fake_rss(query):
        rss_calls.append(query)
        return xml

    monkeypatch.setattr(it, "_fetch_google_news_rss", fake_rss)
    it._fetch_institutional_targets_cached.clear(include_l2=True)
    it._fetch_google_news_rss_cached.clear(include_l2=True)
    try:
        first = it.get_institutional_targets("WEGE3", current_price=50.0, currency="BRL")
        assert first["items"][0]["target_price"] == pytest.approx(60.0)
        assert first["items"][0]["upside"] == pytest.approx(20.0)
        assert len(rss_calls) == 1

        # New process: L1 is empty, L2 survives, and the provider is now down.
        it._fetch_institutional_targets_cached.clear()
        monkeypatch.setattr(
            it, "_fetch_google_news_rss", lambda query: (_ for _ in ()).throw(OSError("offline"))
        )

        second = it.get_institutional_targets("WEGE3", current_price=100.0, currency="BRL")
        assert second["items"][0]["target_price"] == pytest.approx(60.0)
        assert second["items"][0]["upside"] == pytest.approx(-40.0)
        assert len(rss_calls) == 1

        third = it.get_institutional_targets("WEGE3", current_price=500.0, currency="BRL")
        assert third["items"][0]["target_price"] is None
        assert third["items"][0]["upside"] is None
        assert third["items"][0]["action"] == "Elevou"
    finally:
        it._fetch_institutional_targets_cached.clear(include_l2=True)
        it._fetch_google_news_rss_cached.clear(include_l2=True)


def test_selective_ticker_refresh_reuses_url_resolutions_and_article_bodies(monkeypatch):
    now = dt.datetime.now(dt.timezone.utc)
    links = {
        "WEGE3": "https://news.google.com/rss/articles/CBMi" + "W" * 20 + "?oc=5",
        "VALE3": "https://news.google.com/rss/articles/CBMi" + "V" * 20 + "?oc=5",
    }
    publishers = {
        "WEGE3": "https://www.infomoney.com.br/weg",
        "VALE3": "https://www.infomoney.com.br/vale",
    }
    by_link = {links[ticker]: publishers[ticker] for ticker in links}
    by_ticker = {publishers[ticker]: ticker for ticker in publishers}
    rss_calls = []
    resolutions = []
    extractions = []

    def fake_rss(query):
        rss_calls.append(query)
        ticker = "WEGE3" if "WEGE3" in query else "VALE3"
        return _rss_xml(_rss_item_xml(ticker, links[ticker]))

    def fake_resolve(link):
        resolutions.append(link)
        return by_link.get(link, "")

    def fake_extract(url, **kwargs):
        extractions.append(url)
        ticker = by_ticker.get(url, "WEGE3")
        issuer = "WEG (WEGE3)" if ticker == "WEGE3" else "Vale (VALE3)"
        return f"A XP elevou o preço-alvo da {issuer} de R$ 50 para R$ 60."

    fake_resolve.clear = lambda *args, **kwargs: None
    fake_extract.clear = lambda *args, **kwargs: None

    it.get_institutional_targets.clear()
    monkeypatch.setattr(it, "_fetch_google_news_rss", fake_rss)
    monkeypatch.setattr(it, "resolve_google_news_url", fake_resolve)
    monkeypatch.setattr(it, "extract_article_text", fake_extract)
    try:
        for ticker in ("WEGE3", "VALE3"):
            it._fetch_institutional_targets_cached(ticker, "BRL", ticker, "acao_br")
        assert len(rss_calls) == 2
        assert len(resolutions) == 2
        assert len(extractions) == 2

        it.get_institutional_targets.clear(["WEGE3"])
        it._fetch_institutional_targets_cached("WEGE3", "BRL", "WEGE3", "acao_br")
        it._fetch_institutional_targets_cached("VALE3", "BRL", "VALE3", "acao_br")

        assert len(rss_calls) == 3, "only the refreshed ticker rediscovers RSS"
        assert len(resolutions) == 2, "URL resolution must be reused"
        assert len(extractions) == 2, "publisher article text must be reused"
    finally:
        it.get_institutional_targets.clear()


def test_trusted_research_sources_include_dedicated_outlets_without_widening_news():
    from utils.news import is_trusted_news_source

    for url, provider in [
        ("https://www.moneytimes.com.br/x", "Money Times"),
        ("https://www.seudinheiro.com/x", "Seu Dinheiro"),
        ("https://valorinveste.globo.com/x", "Valor Investe"),
        ("https://einvestidor.estadao.com.br/x", "E-Investidor"),
        ("https://www.suno.com.br/x", "Suno"),
        ("https://investnews.com.br/x", "InvestNews"),
        ("https://br.investing.com/x", "Investing.com"),
        ("https://conteudos.xpi.com.br/x", "XP Investimentos"),
        ("https://investalk.bb.com.br/x", "InvesTalk"),
        ("https://analisa.genialinvestimentos.com.br/x", "Genial Analisa"),
        ("https://borainvestir.b3.com.br/x", "Bora Investir"),
        ("https://economia.uol.com.br/x", "UOL Economia"),
        ("https://timesbrasil.com.br/x", "Times Brasil"),
    ]:
        assert it._is_trusted_research_source(source_url=url, provider=provider), url
        assert it._is_trusted_research_source(source_url="", provider=provider), provider
    # Headline curation stays narrow: E-Investidor remains excluded from news.
    assert not is_trusted_news_source(source_url="https://einvestidor.estadao.com.br/x", provider="E-Investidor")
    assert not it._is_trusted_research_source(source_url="https://example.com/x", provider="Blog Qualquer")


def test_parser_version_and_body_budget():
    assert it.PARSER_VERSION == 3
    assert it.MAX_BODY_FETCHES_PER_TICKER == 6


def test_body_priority_ranks_open_outlets_above_paywalled_mastheads():
    now = dt.datetime(2026, 11, 20, tzinfo=dt.timezone.utc)
    open_entry = {"title": "EMBR3 preco-alvo", "description": "", "provider": "Money Times",
                  "link": "https://www.moneytimes.com.br/x", "published": now - dt.timedelta(days=5)}
    einvestidor = {"title": "EMBR3 preco-alvo", "description": "", "provider": "E-Investidor",
                   "source_url": "https://einvestidor.estadao.com.br", "link": "https://einvestidor.estadao.com.br/x",
                   "published": now - dt.timedelta(days=5)}
    paywalled = {"title": "EMBR3 preco-alvo", "description": "", "provider": "Valor Econômico",
                 "link": "https://valor.globo.com/x", "published": now}
    assert it._body_priority(open_entry) > it._body_priority(paywalled)
    assert it._body_priority(einvestidor) > it._body_priority(paywalled)


def test_parse_target_text_handles_interpolated_and_horizon_ranges():
    interpolated = it.parse_target_text(
        "XP analisa WEG (WEGE3)",
        "Ao mesmo tempo, cortou o preço-alvo de R$ 89, que valia para o fim de 2026, "
        "para R$ 79, com horizonte no fim de 2027.",
        "WEGE3",
        current_price=60.0,
    )
    assert interpolated["target_price"] == pytest.approx(79.0)
    assert interpolated["prior_target"] == pytest.approx(89.0)

    horizon = it.parse_target_text(
        "Ativa analisa WEG (WEGE3)",
        "A Ativa aumentou o preço-alvo para o fim de 2027 de R$ 49 para R$ 63 por ação.",
        "WEGE3",
        current_price=50.0,
    )
    assert horizon["target_price"] == pytest.approx(63.0)
    assert horizon["prior_target"] == pytest.approx(49.0)


def test_parse_target_text_attaches_prior_only_target_within_two_sentence_scope():
    body = (
        "Itaú (ITUB4): ainda há espaço para crescer, mas com menos folga. "
        "Preço-alvo anterior: R$ 55. "
        "Preço-alvo novo: R$ 51 (potencial de alta de 20% em relação ao último fechamento)."
    )
    parsed = it.parse_target_text(
        "Safra revisa bancos", body, "ITUB4", current_price=42.5
    )
    assert parsed is not None
    assert parsed["institution"] == "Safra"
    assert parsed["target_price"] == pytest.approx(51.0)
    assert parsed["prior_target"] == pytest.approx(55.0)

    prior_only = it.parse_target_text(
        "Safra revisa bancos",
        "Itaú (ITUB4): ainda há espaço. Preço-alvo anterior: R$ 55.",
        "ITUB4",
        current_price=42.5,
    )
    assert (prior_only or {}).get("target_price") is None
    assert (prior_only or {}).get("prior_target") is None


def test_parse_target_text_scopes_bank_bullet_blocks_without_cross_contamination():
    body = (
        "Itaú (ITUB4): ainda há espaço, mas com menos folga. "
        "Preço-alvo anterior: R$ 55. "
        "Preço-alvo novo: R$ 51 (potencial de alta de 20%). "
        "Bradesco (BBDC4): avaliação mais cautelosa. "
        "Preço-alvo anterior: R$ 26. "
        "Preço-alvo novo: R$ 22 (potencial de alta de 10%)."
    )
    itau = it.parse_target_text("Safra revisa bancos", body, "ITUB4", current_price=42.5)
    assert itau["target_price"] == pytest.approx(51.0)
    assert itau["prior_target"] == pytest.approx(55.0)

    bradesco = it.parse_target_text("Safra revisa bancos", body, "BBDC4", current_price=18.0)
    assert bradesco["target_price"] == pytest.approx(22.0)
    assert bradesco["prior_target"] == pytest.approx(26.0)


def test_parse_target_text_accepts_trailing_reference_price_after_target():
    parsed = it.parse_target_text(
        "XP analisa WEG (WEGE3)",
        "O banco manteve recomendação de compra e preço-alvo de R$ 48, "
        "frente ao fechamento de R$ 38,40.",
        "WEGE3",
        current_price=38.4,
    )
    assert parsed is not None
    assert parsed["target_price"] == pytest.approx(48.0)
    assert parsed["upside"] == pytest.approx(25.0)


def _body_entry(title, link, *, provider="InfoMoney", published=None, parsed=None):
    return {
        "title": title,
        "link": link,
        "source_url": "",
        "provider": provider,
        "published": published or dt.datetime.now(dt.timezone.utc),
        "description": "",
        "parsed": parsed,
    }


def test_body_selection_skips_institutions_with_numeric_targets():
    now = dt.datetime.now(dt.timezone.utc)
    entries = [
        _body_entry(
            "WEGE3: Citi eleva preço-alvo para R$ 60",
            "https://www.infomoney.com.br/citi-target",
            published=now,
            parsed={"ticker": "WEGE3", "institution": "Citi", "target_price": 60.0},
        ),
        _body_entry(
            "WEGE3: banco eleva preço-alvo",
            "https://www.infomoney.com.br/citi-parsed",
            published=now - dt.timedelta(hours=1),
            parsed={"ticker": "WEGE3", "institution": "Citi", "target_price": None},
        ),
        _body_entry(
            "WEGE3: Citi eleva preço-alvo",
            "https://www.infomoney.com.br/citi-title",
            published=now - dt.timedelta(hours=2),
        ),
        _body_entry(
            "WEGE3: Bradesco BBI eleva preço-alvo",
            "https://www.infomoney.com.br/bbi-body",
            published=now - dt.timedelta(hours=3),
        ),
    ]
    fetched = []
    it._enrich_entries_with_bodies(
        entries,
        "WEGE3",
        50.0,
        "BRL",
        "WEG",
        body_fetcher=lambda link: fetched.append(link) or "",
    )
    assert fetched == ["https://www.infomoney.com.br/bbi-body"]


def test_body_selection_deduplicates_by_institution():
    now = dt.datetime.now(dt.timezone.utc)
    entries = [
        _body_entry(
            f"WEGE3: Citi eleva preço-alvo ({index})",
            f"https://www.infomoney.com.br/citi-{index}",
            published=now - dt.timedelta(hours=index),
        )
        for index in range(4)
    ] + [
        _body_entry(
            "WEGE3: Bradesco BBI eleva preço-alvo",
            "https://www.infomoney.com.br/bbi",
            published=now - dt.timedelta(hours=5),
        ),
        _body_entry(
            "WEGE3: Itaú BBA eleva preço-alvo",
            "https://www.infomoney.com.br/bba",
            published=now - dt.timedelta(hours=6),
        ),
    ]
    fetched = []
    it._enrich_entries_with_bodies(
        entries,
        "WEGE3",
        50.0,
        "BRL",
        "WEG",
        body_fetcher=lambda link: fetched.append(link) or "",
    )
    assert sorted(fetched) == sorted([
        "https://www.infomoney.com.br/citi-0",
        "https://www.infomoney.com.br/bbi",
        "https://www.infomoney.com.br/bba",
    ])


def test_body_priority_orders_open_paywalled_and_unextractable_hosts():
    now = dt.datetime(2026, 11, 20, tzinfo=dt.timezone.utc)

    def make(provider, link):
        return {
            "title": "WEGE3 preco-alvo",
            "description": "",
            "provider": provider,
            "link": link,
            "source_url": "",
            "published": now,
        }

    einvestidor_path = make(
        "Estadão",
        "https://www.estadao.com.br/einvestidor/2026/11/weg-preco-alvo",
    )
    open_outlet = make("Money Times", "https://www.moneytimes.com.br/weg")
    paywalled = make("Estadão", "https://www.estadao.com.br/economia/weg")
    investing = make(
        "Investing.com Brasil - Financas, Cambio e Investimentos",
        "https://br.investing.com/news/weg",
    )
    investalk = make("InvesTalk", "https://investalk.bb.com.br/weg")
    genial = make("Genial Analisa", "https://analisa.genialinvestimentos.com.br/weg")

    assert not it._is_paywalled_research_entry(einvestidor_path)
    assert not it._is_unextractable_research_entry(open_outlet)
    assert it._is_unextractable_research_entry(investing)
    assert it._is_unextractable_research_entry(investalk)
    assert it._is_unextractable_research_entry(genial)
    assert it._body_priority(einvestidor_path) > it._body_priority(paywalled)
    assert it._body_priority(open_outlet) > it._body_priority(paywalled)
    assert it._body_priority(paywalled) > it._body_priority(investing)
    assert it._body_priority(paywalled) > it._body_priority(investalk)
    assert it._body_priority(paywalled) > it._body_priority(genial)


def test_body_selection_fetches_upside_headlines_without_target_keyword():
    now = dt.datetime.now(dt.timezone.utc)
    entries = [
        _body_entry(
            "Weg (WEGE3): Safra aponta empresa como favorita e vê potencial",
            "https://www.moneytimes.com.br/weg-safra",
            provider="Money Times",
            published=now,
        )
    ]
    fetched = []

    def body_fetcher(link):
        fetched.append(link)
        return "O Safra elevou o preço-alvo da WEG (WEGE3) para R$ 90."

    it._enrich_entries_with_bodies(
        entries, "WEGE3", 50.0, "BRL", "WEG", body_fetcher=body_fetcher
    )
    assert fetched == ["https://www.moneytimes.com.br/weg-safra"]
    assert entries[0]["parsed"] is not None
    assert entries[0]["parsed"]["target_price"] == pytest.approx(90.0)


def test_review_regressions_p1_market_price_same_sentence_prior_and_cross_issuer():
    # P1 must not confuse a market/trading price in the gap with a new target.
    traded = it.parse_target_text(
        "XP analisa WEG (WEGE3)",
        "O preço-alvo de R$ 50, com a ação negociada a R$ 38, segue atraente.",
        "WEGE3",
        current_price=38.0,
    )
    assert traded is not None
    assert traded["target_price"] == pytest.approx(50.0)
    assert traded["prior_target"] is None

    falling = it.parse_target_text(
        "XP analisa WEG (WEGE3)",
        "O preço-alvo de R$ 50 foi mantido, com o papel caindo a R$ 38.",
        "WEGE3",
        current_price=38.0,
    )
    assert (falling or {}).get("target_price") != pytest.approx(38.0)

    # Same-sentence prior + new target must extract both levels.
    same_p1 = it.parse_target_text(
        "XP analisa WEG (WEGE3)",
        "O preço-alvo anterior de R$ 55 foi elevado para R$ 63.",
        "WEGE3",
        current_price=50.0,
    )
    assert same_p1 is not None
    assert same_p1["target_price"] == pytest.approx(63.0)
    assert same_p1["prior_target"] == pytest.approx(55.0)

    same_new = it.parse_target_text(
        "XP analisa WEG (WEGE3)",
        "Preço-alvo anterior era R$ 55 e o novo é R$ 63.",
        "WEGE3",
        current_price=50.0,
    )
    assert same_new is not None
    assert same_new["target_price"] == pytest.approx(63.0)
    assert same_new["prior_target"] == pytest.approx(55.0)

    # Prior-only phrasings ("antigo preço-alvo", "anteriormente era de") must never emit target_price.
    for body in (
        "O antigo preço-alvo de R$ 55 foi revisado.",
        "O preço-alvo anteriormente era de R$ 55 e foi mantido.",
    ):
        prior_only = it.parse_target_text("XP analisa WEG (WEGE3)", body, "WEGE3", current_price=50.0)
        assert (prior_only or {}).get("target_price") is None, body

    # Cross-issuer named in the attribution span must not steal another stock's target.
    cross_named = it.parse_target_text(
        "XP analisa WEG (WEGE3)",
        "O preço-alvo da Vale de R$ 80, frente ao preço atual de R$ 50, foi mantido.",
        "WEGE3",
        current_price=50.0,
    )
    assert (cross_named or {}).get("target_price") is None

    # Stale prior must not leak across unrelated intervening sentences.
    stale_prior = it.parse_target_text(
        "XP analisa WEG (WEGE3)",
        "Preço-alvo anterior: R$ 55. A empresa divulgou resultado operacional sólido no trimestre. O preço-alvo é de R$ 63.",
        "WEGE3",
        current_price=50.0,
    )
    assert stale_prior is not None
    assert stale_prior["target_price"] == pytest.approx(63.0)
    assert stale_prior["prior_target"] is None


def test_unextractable_keyword_headline_ranks_below_open_upside_headline():
    now = dt.datetime(2026, 11, 20, tzinfo=dt.timezone.utc)
    open_upside = {
        "title": "Weg (WEGE3): Safra vê potencial de valorização",
        "description": "",
        "provider": "Money Times",
        "link": "https://www.moneytimes.com.br/weg-safra",
        "source_url": "https://www.moneytimes.com.br",
        "published": now - dt.timedelta(days=2),
    }
    blocked_keyword = {
        "title": "WEGE3: Itaú BBA eleva preço-alvo",
        "description": "",
        "provider": "Investing.com Brasil - Financas, Cambio e Investimentos",
        "link": "https://br.investing.com/news/weg",
        "source_url": "https://br.investing.com",
        "published": now,
    }
    assert it._body_priority(open_upside) > it._body_priority(blocked_keyword)


def test_article_text_cache_ignores_private_deadline_in_cache_key(monkeypatch):
    it._article_text_cached.clear(include_l2=True)
    calls = []
    monkeypatch.setattr(
        it,
        "extract_article_text",
        lambda url, *, deadline=None, min_chars=None: calls.append(deadline) or "corpo válido do artigo",
    )
    try:
        assert it._article_text_cached("https://example.com/key-test", _deadline=1.5) == "corpo válido do artigo"
        assert it._article_text_cached("https://example.com/key-test", _deadline=2.5) == "corpo válido do artigo"
        assert it._article_text_cached("https://example.com/key-test") == "corpo válido do artigo"
        assert calls == [1.5]
        # Non-positive deadline skips fetch immediately.
        assert it._article_text_cached("https://example.com/expired", _deadline=0.0) == ""
        assert len(calls) == 1
    finally:
        it._article_text_cached.clear(include_l2=True)


def test_rss_query_includes_unambiguous_company_alias_and_clear_evicts_same_key(monkeypatch):
    assert '"Embraer"' in it._rss_query("EMBR3")
    assert '"Ambev"' in it._rss_query("ABEV3")
    assert '"Eletrobras"' in it._rss_query("ELET3")
    assert '"Embraer"' in it._rss_query("EMBR3", "Embraer")
    # Ticker-only fallback stays for tickers without a clean alias.
    assert it._rss_query("WEGE3") == 'WEGE3 "preço-alvo" when:180d'

    cleared = []
    monkeypatch.setattr(it, "_call_clear", lambda fn, *args, include_l2=True: cleared.append((fn, args)))
    it.clear_institutional_targets_for_tickers(["EMBR3"])
    rss_keys = [args[0] for fn, args in cleared if fn is it._fetch_google_news_rss_cached]
    assert it._normalize_rss_query(it._rss_query("EMBR3")) in rss_keys

    cleared.clear()
    it._clear_institutional_target_caches("ABEV3")
    rss_keys = [args[0] for fn, args in cleared if fn is it._fetch_google_news_rss_cached]
    assert it._normalize_rss_query(it._rss_query("ABEV3")) in rss_keys


def test_article_text_cache_stores_only_valid_extraction(monkeypatch):
    it._article_text_cached.clear(include_l2=True)
    calls = []
    monkeypatch.setattr(
        it, "extract_article_text", lambda url, **kwargs: calls.append(url) or ""
    )
    try:
        assert it._article_text_cached("https://example.com/empty") == ""
        assert it._article_text_cached("https://example.com/empty") == ""
        assert calls == ["https://example.com/empty", "https://example.com/empty"]

        monkeypatch.setattr(
            it, "extract_article_text", lambda url, **kwargs: calls.append(url) or "texto válido"
        )
        assert it._article_text_cached("https://example.com/valid") == "texto válido"
        assert it._article_text_cached("https://example.com/valid") == "texto válido"
        assert calls.count("https://example.com/valid") == 1
    finally:
        it._article_text_cached.clear(include_l2=True)


def test_teaser_offsets_preserve_original_unicode_and_skip_unused_mapping(monkeypatch):
    text = "Ação da ﬁrma sobe após revisão."
    assert it._normalize_body_text(text + " Leia também: outras ações") == text
    monkeypatch.setattr(it, "_fold_with_map", lambda value: pytest.fail("unneeded offset map"))
    assert it._normalize_body_text(text) == text


def test_research_trust_reuse_keeps_publisher_and_direct_links_distinct():
    google = "https://news.google.com/rss/articles/"
    trusted = _rss_item_xml("PETR4", google + "one")
    unknown = _rss_item_xml("PETR4", google + "two", institution="BTG").replace(
        "www.infomoney.com.br", "example.org"
    )
    direct = unknown.replace(google + "two", "https://www.infomoney.com.br/report")
    rows = it._parse_rss_institutional_targets(
        _rss_xml(trusted, unknown), "PETR4", None, "BRL"
    )
    assert [row["institution"] for row in rows] == ["XP Investimentos"]
    rows = it._parse_rss_institutional_targets(
        _rss_xml(unknown, direct), "PETR4", None, "BRL"
    )
    assert [row["institution"] for row in rows] == ["BTG Pactual"]


def test_named_target_beats_carried_and_single_issuer_candidates():
    body = (
        "O preço-alvo é de R$ 50. A WEG (WEGE3) divulgou resultados. "
        "O preço-alvo é de R$ 55. O preço-alvo da WEG é de R$ 60. "
        "O preço-alvo da WEG é de R$ 65."
    )
    result = it.parse_target_text("XP revisa WEG", body, "WEGE3")
    assert result["target_price"] == 60


def test_ready_body_is_parsed_while_another_publisher_is_pending(monkeypatch):
    import threading

    parsed = threading.Event()
    entries = [
        dict(title=title, description="", provider="InfoMoney",
             link=f"https://www.infomoney.com.br/{name}", published=dt.datetime.now(dt.timezone.utc))
        for name, title in (
            ("fast", "XP eleva preço-alvo de WEGE3"),
            ("slow", "Bradesco BBI eleva preço-alvo de WEGE3"),
        )
    ]

    def fetch(link):
        if link.endswith("slow"):
            return "second" if parsed.wait(timeout=2) else ""
        return "first"

    def parse(title, body, *args, **kwargs):
        parsed.set()
        return {"body": body}

    monkeypatch.setattr(it, "parse_target_text", parse)
    it._enrich_entries_with_bodies(entries, "WEGE3", 50, "BRL", "WEG", body_fetcher=fetch)
    assert [row["parsed"]["body"] for row in entries] == ["first", "second"]
