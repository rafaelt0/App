import datetime as dt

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
