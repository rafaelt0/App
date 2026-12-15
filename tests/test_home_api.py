import io
import threading
import time
import types

import pandas as pd
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from backend import home
from backend.state import SessionState, replace_selection
from utils import market_data


@pytest.fixture
def home_api(monkeypatch):
    ctx = SessionState(uid="home-test", selection=["AAA3", "BBB4"])
    universe = pd.DataFrame({"Ticker": ["AAA3", "BBB4", "CCC3", "DDD3"], "Setor": ["Banco"] * 4})
    monkeypatch.setattr(home, "get_listed_stocks", lambda: universe)
    monkeypatch.setattr(home, "get_yahoo_quotes", lambda symbols: {})
    monkeypatch.setattr(home, "get_extra_asset_fundamentals", lambda ticker, **kwargs: {"available": False})
    monkeypatch.setattr(
        home, "get_us_sector_peers",
        lambda: (pd.DataFrame(), pd.DataFrame(columns=["Ticker", "Setor"]), "Yahoo Finance · Ações EUA"),
    )
    monkeypatch.setattr(
        home, "get_fii_sector_peers",
        lambda: (pd.DataFrame(), pd.DataFrame(columns=["Ticker", "Setor"]), "Fundamentus · FIIs"),
    )
    monkeypatch.setattr(
        home, "get_reit_sector_peers",
        lambda: (pd.DataFrame(), pd.DataFrame(columns=["Ticker", "Setor"]), "Yahoo Finance · REITs EUA"),
    )
    app = FastAPI()

    @app.middleware("http")
    async def owner(request, call_next):
        request.state.session = ctx
        return await call_next(request)

    app.include_router(home.router)
    app.include_router(home.catalog_router)
    return TestClient(app), ctx, universe


def detail_frame():
    return pd.DataFrame({"Empresa": ["A antiga", "A atual"], "Setor": ["Banco"] * 2,
                         "Subsetor": ["Crédito"] * 2, "Cotacao": ["10,00", "20,00"],
                         "PL": ["900", "1250"], "PVP": ["100", "150"], "EV_EBITDA": ["0", "0"],
                         "ROE": ["5,00%", "15,00%"], "ROIC": ["12,00%", "12,00%"],
                         "Div_Yield": ["4,00%", "4,01%"], "Div_Liq_Patrim": ["150", "287"],
                         "Liquidez_Corr": ["150", "100"], "EV_EBIT": ["1200", "2000"],
                         "Marg_Liquida": ["0,0%", "0,0%"]}, index=["AAA3.SA", "AAA3"])


def test_partial_analysis_preserves_order_nulls_raw_export_and_corrected_units(home_api, monkeypatch):
    client, _, _ = home_api
    cleared = []
    monkeypatch.setattr(home, "get_fundamentus_data", lambda tickers: detail_frame())
    monkeypatch.setattr(home, "get_sector_peers", lambda: pd.DataFrame())
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: {"_error": "offline"})
    monkeypatch.setattr(home, "clear_fundamentus_cache", lambda: cleared.append(True))
    response = client.post("/api/home/analyze", json={"tickers": ["AAA3", "BBB4"], "revision": 0})
    assert response.status_code == 200
    result = response.json()
    first, missing = result["companies"]
    assert result["missing_tickers"] == ["BBB4"]
    # A partial B3 detail response must keep the successful sibling entries.
    assert cleared == []
    assert first["identity"]["company"] == "A atual"
    assert first["market"]["price"] == 20
    assert first["indicators"]["pl"] == 12.5
    assert first["indicators"]["roe"] == 15
    assert first["indicators"]["net_margin"] is None  # Fundamentus 0,0% placeholder for banks
    assert missing["indicators"]["pl"] is None
    assert missing["health"]["metrics"] == []
    assert [(m["label"], m["value"]) for m in first["health"]["metrics"]] == [
        ("Dív. Líquida/PL", 2.87), ("Liquidez Corrente", 1.0), ("EV / EBIT", 20.0)]
    assert [m["status"] for m in first["health"]["metrics"]] == ["warning", "warning", "warning"]
    missing_metrics = [m for group in missing["metric_groups"].values() for m in group]
    assert all(m["value"] is None and m["status"] == "neutral" and m["classification"] is None for m in missing_metrics)
    raw = client.get(f"/api/home/{result['id']}/fundamentals.csv")
    assert raw.content.startswith(b"\xef\xbb\xbf")
    csv = pd.read_csv(io.BytesIO(raw.content), index_col=0)
    assert csv["PL"].tolist() == [900, 1250]
    assert csv["ROE"].tolist() == ["5,00%", "15,00%"]
    assert "fundamentus_AAA3+BBB4_" in raw.headers["content-disposition"]


def test_missing_indicator_stays_null_without_classification():
    for key in ("roic", "dy", "roe", "pl", "ev_ebitda"):
        metric = home.indicator_metric(key, "X", "percent", "", None, "Intermediários Financeiros")
        assert metric["value"] is None and metric["status"] == "neutral" and metric["classification"] is None
    roic = home.indicator_metric("roic", "ROIC", "percent", "", 0, "Intermediários Financeiros")
    assert roic["value"] == 0 and roic["classification"] == "Fraco" and roic["status"] == "negative"


def test_only_missing_roe_is_not_classified_as_weak_while_other_fields_stay_present():
    raw = pd.DataFrame({"Empresa": ["A"], "Setor": ["Banco"], "Subsetor": ["Crédito"], "Cotacao": ["10,00"],
                        "PL": ["1000"], "ROE": [None], "ROIC": ["12,00%"], "Div_Yield": [None],
                        "Marg_Liquida": ["10,00%"], "Marg_EBIT": ["12,00%"], "Cres_Rec_5a": [None]}, index=["AAA3"])
    universe = pd.DataFrame({"Ticker": ["AAA3"], "Setor": ["Banco"]})
    result = home.build_analysis(raw, pd.DataFrame(), ["AAA3"], universe)
    metrics = {metric["label"]: metric for group in result["companies"][0]["metric_groups"].values() for metric in group}
    assert metrics["P/L"]["value"] == 10
    for label in ("ROE", "Dividend Yield", "Crescimento Receita (5 anos)"):
        assert metrics[label]["value"] is None and metrics[label]["classification"] is None and metrics[label]["status"] == "neutral"
    assert result["companies"][0]["indicator_available"]["roe"] is False
    assert "Dívida Líquida/PL acima de 3×" in result["health_summary"]


def test_negative_profit_multiples_are_kept_but_not_classified_as_cheap():
    pl = home.indicator_metric("pl", "P/L", "multiple", "", -4.72, "Serviços")
    assert pl["value"] == -4.72 and pl["status"] == "neutral"
    assert pl["classification"] == "Prejuízo — múltiplo não interpretável"
    ev = home.indicator_metric("ev_ebitda", "EV/EBITDA", "multiple", "", -0.5, "Serviços")
    assert ev["value"] == -0.5 and ev["status"] == "neutral"
    assert ev["classification"] == "EBITDA negativo — múltiplo não interpretável"
    assert home.indicator_metric("pl", "P/L", "multiple", "", 8, "Serviços")["classification"] is None


def test_negative_equity_marks_pvp_and_roe_as_not_interpretable():
    for key, value in (("pvp", -0.4), ("roe", 69.0)):
        metric = home.indicator_metric(key, key.upper(), "percent", "", value, "Telecomunicações", negative_equity=True)
        assert metric["value"] == value and metric["status"] == "neutral"
        assert metric["classification"] == "Patrimônio líquido negativo — indicador não interpretável"
    assert home.indicator_metric("roe", "ROE", "percent", "", 69.0, "")["classification"] == "Forte"


def test_financial_intermediaries_get_bank_ev_ebitda_explanation():
    bank = home.indicator_metric("ev_ebitda", "EV/EBITDA", "multiple", "", .009, "Intermediários Financeiros")
    assert bank["value"] is None and bank["classification"] == "P/L · P/VP"
    tech = home.indicator_metric("ev_ebitda", "EV/EBITDA", "multiple", "", .009, "Programas e Serviços")
    assert tech["classification"] == "EV/Sales"


def test_net_debt_and_liquidity_use_fundamentus_keys_scaled_from_hundredths():
    net_cash = home.health(pd.Series({"Div_Liq_Patrim": "-020", "Liquidez_Corr": "250"}))
    assert net_cash["metrics"][0] == {"label": "Dív. Líquida/PL", "value": pytest.approx(-0.2), "unit": "multiple", "status": "positive"}
    assert net_cash["metrics"][1]["value"] == pytest.approx(2.5)
    assert net_cash["diagnostics"][0]["status"] == "positive" and "caixa líquido" in net_cash["diagnostics"][0]["text"]
    stale_keys = home.health(pd.Series({"Dív.Brut/Patrim.": "300", "Liq. Corr.": "100"}))
    assert stale_keys["metrics"] == []


def test_single_metric_exact_classification_and_health_boundaries():
    assert home.indicator_metric("roe", "ROE", "percent", "", 15, "")["classification"] == "Moderado"
    assert home.indicator_metric("roe", "ROE", "percent", "", 15.01, "")["status"] == "positive"
    assert home.indicator_metric("roic", "ROIC", "percent", "", 5, "")["classification"] == "Moderado"
    dy = home.indicator_metric("dy", "DY", "percent", "", 4.01, "")
    assert dy["classification"] == "Moderado" and dy["status"] == "positive"
    ev = home.indicator_metric("ev_ebitda", "EV/EBITDA", "ratio", "", .009, "Banco")
    assert ev["value"] is None and ev["classification"] == "P/L · P/VP"
    result = home.health(pd.Series({"Div_Liq_Patrim": "310", "Liquidez_Corr": "100", "EV/EBIT": "2000"}))
    assert [metric["status"] for metric in result["metrics"]] == ["negative", "warning", "warning"]
    assert len(result["diagnostics"]) == 2
    healthy = home.health(pd.Series({"Div_Liq_Patrim": "150", "Liquidez_Corr": "150", "EV_EBIT": "1200"}))
    assert [metric["status"] for metric in healthy["metrics"]] == ["positive"] * 3
    negative_ebit = home.health(pd.Series({"EV_EBIT": "-300"}))
    assert negative_ebit["metrics"][0]["status"] == "neutral" and "não interpretável" in negative_ebit["metrics"][0]["help"]


def test_export_fields_cover_every_displayed_market_health_and_currency_column():
    assert {"Data_ult_cot", "Vol_med_2m", "Valor_de_mercado", "Div_Liq_Patrim", "Liquidez_Corr",
            "EV_EBIT", "Moeda", "Classe", "Fonte"} <= set(home.EXPORT_FIELDS)


def test_export_keeps_market_health_currency_source_and_treasury_values(home_api, monkeypatch):
    client, _, _ = home_api
    frame = detail_frame().copy()
    frame["Data_ult_cot"] = ["2026-11-20", "2026-11-21"]
    frame["Vol_med_2m"] = [1_500_000, 2_500_000]
    frame["Valor_de_mercado"] = [1_000_000_000, 2_000_000_000]
    frame["Classe"] = ["acao_br", "acao_br"]
    frame["Moeda"] = ["BRL", "BRL"]
    frame["Fonte"] = ["Fundamentus", "Fundamentus"]
    frame["Tesouro"] = [None, {"buy_price": 780.0, "sell_price": 775.0, "buy_rate": 13.2, "sell_rate": 13.4,
                               "rate_unit": "% a.a.", "maturity": "2031-01-01", "quote_date": "2026-11-21",
                               "source": "Tesouro Transparente · Taxa e PU Compra/Venda Manhã"}]
    monkeypatch.setattr(home, "get_fundamentus_data", lambda tickers: frame)
    monkeypatch.setattr(home, "get_sector_peers", lambda: pd.DataFrame())
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: {"_error": "offline"})
    monkeypatch.setattr(home, "clear_fundamentus_cache", lambda: 0)

    result = client.post("/api/home/analyze", json={"tickers": ["AAA3", "BBB4"], "revision": 0}).json()
    exported = pd.read_csv(io.BytesIO(client.get(f"/api/home/{result['id']}/fundamentals.csv").content), index_col=0)

    assert {"Data_ult_cot", "Vol_med_2m", "Valor_de_mercado", "Div_Liq_Patrim", "Liquidez_Corr",
            "EV_EBIT", "Moeda", "Classe", "Fonte"} <= set(exported.columns)
    assert exported["Data_ult_cot"].tolist() == ["2026-11-20", "2026-11-21"]
    assert exported["Vol_med_2m"].tolist() == [1_500_000, 2_500_000]
    assert exported["Moeda"].tolist() == ["BRL", "BRL"]
    assert exported["Fonte"].tolist() == ["Fundamentus", "Fundamentus"]
    assert exported["EV_EBIT"].tolist() == [1200, 2000]
    assert exported["Tesouro_Taxa_Compra"].notna().sum() == 1
    assert exported["Tesouro_PU_Venda"].dropna().tolist() == [775.0]
    assert exported["Tesouro_Vencimento"].dropna().tolist() == ["2031-01-01"]
    assert exported["Tesouro_Fonte"].dropna().tolist() == ["Tesouro Transparente · Taxa e PU Compra/Venda Manhã"]


@pytest.mark.parametrize("subsector", ["Bancos", "Máquinas"])
def test_early_b3_ranking_respects_detail_subsector(subsector):
    universe = pd.DataFrame({"Ticker": ["AAA3", "BBB3", "CCC3"], "Setor": ["Serviços"] * 3})
    peers = pd.DataFrame({"PL": [1, 2, 3], "EV_EBITDA": [4, 5, 6]}, index=universe.Ticker)
    raw = pd.DataFrame({"Subsetor": [subsector]}, index=["AAA3"])
    early = home.compute_sector_ranking(peers, "AAA3", "Serviços", universe)
    expected = home.build_analysis(raw, peers, ["AAA3"], universe)
    actual = home.build_analysis(raw, peers, ["AAA3"], universe, b3_rankings={"AAA3": early})
    assert actual == expected
    labels = {d["label"] for d in actual["companies"][0]["synthesis"]["details"]}
    assert ("EV/EBITDA" in labels) == (subsector == "Máquinas")


def test_sector_percentiles_ties_and_minimum_observations():
    universe = pd.DataFrame({"Ticker": ["AAA3", "BBB3", "CCC3", "DDD3"], "Setor": ["Máquinas"] * 4})
    peers = pd.DataFrame({"PL": [1, 2, 3, 4], "ROE": [.4, .3, .2, .1], "Div_Yield": [.1, .1, .05, .02]}, index=universe.Ticker)
    result = home.build_analysis(pd.DataFrame({"Setor": ["Outro setor da fonte"]}, index=["AAA3"]), peers, ["AAA3"], universe)["companies"][0]["synthesis"]
    assert result["sector"] == "Máquinas"
    # AAA3 is best on P/L and ROE (2 core pillars); DY is informational for equities and ties BBB3: (2 + 0.5) / 3.
    assert result["favorable_categories"] == 2
    assert result["categorias_validas"] == 2
    assert result["categorias"]["Valuation"]["percentil"] == 100
    assert result["informational"]["Dividendos"]["percentil"] == 83.3
    yield_detail = next(detail for detail in result["details"] if detail["category"] == "Dividendos")
    assert yield_detail["value"] == 10 and yield_detail["observations"] == 4
    assert yield_detail["informational"] is True
    insufficient = home.build_analysis(pd.DataFrame({"Setor": ["Máquinas"]}, index=["AAA3"]), peers.iloc[:2], ["AAA3"], universe)["companies"][0]["synthesis"]
    assert insufficient["categorias_validas"] == 0 and insufficient["details"] == []


def test_build_analysis_abstains_from_all_market_fallback_for_missing_sector_peers():
    universe = pd.DataFrame(
        {
            "Ticker": ["SOLO3", "SIDA3", "SIDB3", "SIDC3", "BNCA3", "BNCB3", "BNCC3", "BNCD3"],
            "Setor": ["Nicho", "Siderurgia", "Siderurgia", "Siderurgia", "Bancos", "Bancos", "Bancos", "Bancos"],
        }
    )
    peers = pd.DataFrame(
        {
            "PL": [5.0, 6.0, 0.0, None, 15.0, 20.0, 25.0, 30.0],
            "ROE": [0.30, 0.24, 0.16, 0.08, 0.50, 0.60, 0.70, 0.80],
            "Cres_Rec_5a": [0.20, 0.15, 0.10, 0.05, 0.25, 0.30, 0.35, 0.40],
            "Div_Yield": [0.09, 0.08, 0.04, 0.02, 0.20, 0.25, 0.30, 0.35],
        },
        index=universe["Ticker"],
    )
    raw = pd.DataFrame({"Setor": ["Nicho", "Siderurgia"]}, index=["SOLO3", "SIDA3"])

    companies = {
        company["ticker"]: company["synthesis"]
        for company in home.build_analysis(raw, peers, ["SOLO3", "SIDA3"], universe)["companies"]
    }

    solo = companies["SOLO3"]
    assert solo["veredicto"] == "DADOS INSUFICIENTES"
    assert solo["categorias"] == {}
    assert solo["details"] == []
    assert solo["favorable_categories"] == 0

    sida = companies["SIDA3"]
    assert set(sida["categorias"]) == {"Rentabilidade", "Crescimento"}
    assert "Dividendos" in sida["informational"]
    assert [detail["label"] for detail in sida["details"]] == ["ROE (%)", "Cresc. Receita (%)", "Div. Yield (%)"]
    assert all(detail["observations"] == 3 for detail in sida["details"])
    assert sida["favorable_categories"] == 2
    assert sida["veredicto"] == "ATRATIVO"


def test_build_analysis_exposes_unrounded_percentiles_and_peer_counts_at_boundaries():
    # 30 wins out of 43 peers => 69.767...% (displays 69.8, Neutro)
    # 142 wins out of 203 peers => 69.9507...% (rounds to 70.0, still strictly < 70 => Neutro)
    from itertools import product

    letters = [a + b for a, b in product("ABCDEFGHIJKLMNOPQRSTUVWXYZ", repeat=2)]
    tickers = [f"{prefix}Q3" for prefix in letters[:204]]
    universe = pd.DataFrame({"Ticker": tickers, "Setor": ["Indústria"] * len(tickers)})
    pl = [10.0] + [11.0] * 142 + [9.0] * 61
    pvp = [10.0] + [11.0] * 30 + [9.0] * 13 + [None] * 160
    roe = [0.20] + [0.10] * 142 + [0.30] * 61
    peers = pd.DataFrame({"PL": pl, "PVP": pvp, "ROE": roe}, index=tickers)
    raw = pd.DataFrame({"Setor": ["Indústria"]}, index=[tickers[0]])

    synthesis = home.build_analysis(raw, peers, [tickers[0]], universe)["companies"][0]["synthesis"]

    valuation = synthesis["categorias"]["Valuation"]
    expected_pl = 142 / 203 * 100
    expected_pvp = 30 / 43 * 100
    expected_val_median = (expected_pl + expected_pvp) / 2
    assert valuation["veredicto"] == "Neutro"
    assert valuation["percentil"] == round(expected_val_median, 1)
    assert valuation["percentil_exato"] == pytest.approx(expected_val_median)

    rent = synthesis["categorias"]["Rentabilidade"]
    assert rent["veredicto"] == "Neutro"
    assert rent["percentil"] == 70.0
    assert rent["percentil_exato"] == pytest.approx(expected_pl)
    assert rent["percentil_exato"] < 70

    by_label = {detail["label"]: detail for detail in synthesis["details"]}
    assert by_label["P/L"]["peers"] == 203
    assert by_label["P/L"]["observations"] == 204
    assert by_label["P/L"]["percentile"] == 70.0
    assert by_label["P/L"]["percentile_raw"] == pytest.approx(expected_pl)
    assert by_label["P/L"]["verdict"] == "Neutro"

    assert by_label["P/VP"]["peers"] == 43
    assert by_label["P/VP"]["observations"] == 44
    assert by_label["P/VP"]["percentile"] == 69.8
    assert by_label["P/VP"]["percentile_raw"] == pytest.approx(expected_pvp)
    assert by_label["P/VP"]["verdict"] == "Neutro"


def test_comparison_availability_preserves_near_zero_boundary_and_missing_values():
    tickers = ["AAA3", "BBB4", "CCC3"]
    raw = pd.DataFrame({
        "Empresa": ["A", "B", "C"], "Setor": ["Banco"] * 3,
        "EV_EBITDA": [.99, 1.0, None],
    }, index=tickers)
    universe = pd.DataFrame({"Ticker": tickers, "Setor": ["Banco"] * 3})
    companies = home.build_analysis(raw, pd.DataFrame(), tickers, universe)["companies"]
    assert companies[0]["indicators"]["ev_ebitda"] == pytest.approx(.0099, abs=1e-12)
    assert companies[1]["indicators"]["ev_ebitda"] == pytest.approx(.01, abs=1e-12)
    assert companies[2]["indicators"]["ev_ebitda"] is None
    assert [company["indicator_available"]["ev_ebitda"] for company in companies] == [False, True, False]


def test_consensus_fallback_currency_invalid_numbers_and_failure(monkeypatch):
    sources = {"AAA3": {"price": -1, "regular_price": 10, "target_low": 0, "target_mean": 8,
                        "target_high": float("inf"), "analyst_count": 3.9, "currency": "usd", "recommendation_mean": 2.5},
               "BBB4": {"_error": "offline"}}
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: sources[ticker])
    result = home.consensus(["AAA3", "BBB4"])
    row = result["rows"][0]
    assert row["currency"] == "USD" and row["price"] == 10
    assert row["upside"] == pytest.approx(-20)
    assert row["target_low"] is None and row["target_high"] is None
    assert row["analyst_count"] == 3 and row["recommendation"] == "Compra"
    assert result["failed_tickers"] == ["BBB4"] and result["has_targets"]
    assert result["rows"][1]["price"] is None


def test_us_consensus_falls_back_to_nasdaq_when_yahoo_has_no_targets(monkeypatch):
    nasdaq = {"company_name": "Palantir Technologies Inc.", "currency": "USD", "price": 180.0, "regular_price": None,
              "target_low": 80.0, "target_mean": 225.0, "target_median": None, "target_high": 274.0,
              "analyst_count": 27, "recommendation": "buy", "recommendation_mean": None, "source": "Nasdaq"}
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: {"_error": "Too Many Requests"})
    monkeypatch.setattr(home, "get_nasdaq_target_data", lambda ticker: nasdaq if ticker == "PLTR" else {})

    result = home.consensus(["PLTR"])

    row = result["rows"][0]
    assert result["failed_tickers"] == [] and result["has_targets"]
    assert row["target_mean"] == 225.0 and row["analyst_count"] == 27 and row["recommendation"] == "Compra"
    assert row["upside"] == pytest.approx(25.0)
    assert row["source"] == "Nasdaq" and result["source"] == "Nasdaq"

    # A Nasdaq-backed core skips Yahoo, and Nasdaq still answers.
    skipped = home.consensus(["PLTR"], skip_yahoo={"PLTR"}, markets={"PLTR": {"price": 1.0}})
    assert skipped["failed_tickers"] == [] and skipped["rows"][0]["target_mean"] == 225.0


def test_yahoo_targets_are_never_replaced_by_nasdaq(monkeypatch):
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: {"price": 100.0, "target_mean": 120.0, "currency": "USD"})
    called = []
    monkeypatch.setattr(home, "get_nasdaq_target_data", lambda ticker: called.append(ticker) or {"target_mean": 1.0})

    result = home.consensus(["PLTR"])

    assert called == []
    assert result["rows"][0]["target_mean"] == 120.0 and result["rows"][0]["source"] == "Yahoo Finance"


def test_explicit_gate_revision_and_owner_bound_artifact(home_api, monkeypatch):
    client, ctx, _ = home_api
    assert client.post("/api/home/consensus/refresh", json={"tickers": ctx.selection, "revision": 0}).status_code == 409
    assert client.post("/api/home/analyze", json={"tickers": ["AAA3"], "revision": 0}).status_code == 409
    monkeypatch.setattr(home, "get_fundamentus_data", lambda tickers: detail_frame())
    monkeypatch.setattr(home, "get_sector_peers", lambda: pd.DataFrame())
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: {})
    monkeypatch.setattr(home, "clear_fundamentus_cache", lambda: 0)
    result = client.post("/api/home/analyze", json={"tickers": ctx.selection, "revision": 0}).json()
    replace_selection(ctx, ["AAA3"], 0)
    assert client.get(f"/api/home/{result['id']}/fundamentals.csv").status_code == 404
    assert client.post("/api/home/analyze", json={"tickers": ["AAA3"], "revision": 0}).status_code == 409


def test_selection_changed_during_fetch_cannot_publish(home_api, monkeypatch):
    client, ctx, _ = home_api

    def changed(tickers):
        replace_selection(ctx, ["AAA3"], 0)
        return detail_frame()

    monkeypatch.setattr(home, "get_fundamentus_data", changed)
    monkeypatch.setattr(home, "get_sector_peers", lambda: pd.DataFrame())
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: {})
    monkeypatch.setattr(home, "clear_fundamentus_cache", lambda: 0)
    response = client.post("/api/home/analyze", json={"tickers": ["AAA3", "BBB4"], "revision": 0})
    assert response.status_code == 409 and "home" not in ctx.artifacts


def test_analysis_io_failure_does_not_wipe_process_shared_caches(home_api, monkeypatch):
    from utils import cache
    client, ctx, _ = home_api
    cleared = []
    monkeypatch.setattr(cache, "clear_all", lambda: cleared.append(True))

    def failed(tickers):
        raise OSError("fixture IO failure")

    monkeypatch.setattr(home, "get_fundamentus_data", failed)
    monkeypatch.setattr(home, "get_sector_peers", lambda: pd.DataFrame())
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: {})
    response = client.post("/api/home/analyze", json={"tickers": ctx.selection, "revision": 0})
    assert response.status_code == 503
    assert "cache" not in response.json()["detail"].lower()
    assert cleared == []
    assert "home" not in ctx.artifacts


def test_sector_peers_load_concurrently_with_fundamentus_detail(home_api, monkeypatch):
    import threading

    client, ctx, _ = home_api
    barrier = threading.Barrier(2, timeout=15)

    def detail(tickers):
        barrier.wait()
        return detail_frame()

    def peers():
        barrier.wait()
        return pd.DataFrame()

    monkeypatch.setattr(home, "get_fundamentus_data", detail)
    monkeypatch.setattr(home, "get_sector_peers", peers)
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: {})
    monkeypatch.setattr(home, "clear_fundamentus_cache", lambda: 0)

    response = client.post("/api/home/analyze", json={"tickers": ctx.selection, "revision": 0})

    assert response.status_code == 200, response.text
    assert response.json()["companies"][0]["ticker"] == "AAA3"


def test_consensus_runs_concurrently_with_missing_history_fetch(home_api, monkeypatch):
    import threading

    client, ctx, _ = home_api
    barrier = threading.Barrier(2, timeout=15)
    arrived, guard = set(), threading.Lock()

    def arrive(tag):
        with guard:
            first = tag not in arrived
            arrived.add(tag)
        if first:
            barrier.wait()

    def history(ticker, symbol=None):
        arrive("history")
        return {"ticker": ticker, "available": True, "source": "Yahoo Finance"}

    def market(ticker):
        arrive("market")
        return {"price": 10, "target_mean": 12}

    monkeypatch.setattr(home, "get_fundamentus_data", lambda tickers: detail_frame())
    monkeypatch.setattr(home, "get_sector_peers", lambda: pd.DataFrame())
    monkeypatch.setattr(home, "get_equity_history", history)
    monkeypatch.setattr(home, "get_market_target_data", market)
    monkeypatch.setattr(home, "clear_fundamentus_cache", lambda: 0)

    response = client.post("/api/home/analyze", json={"tickers": ctx.selection, "revision": 0})

    assert response.status_code == 200, response.text
    result = response.json()
    assert all(company["history"] for company in result["companies"])
    assert result["consensus"]["rows"][0]["upside"] == pytest.approx(20)
    assert arrived == {"history", "market"}


def test_consensus_fetches_market_and_institutional_targets_in_parallel(monkeypatch):
    import threading

    barrier = threading.Barrier(2, timeout=15)
    arrived, guard = set(), threading.Lock()

    def arrive(tag):
        with guard:
            first = tag not in arrived
            arrived.add(tag)
        if first:
            barrier.wait()

    def market(ticker):
        arrive(f"market-{ticker}")
        return {"price": 10, "target_mean": 12}

    def institutional(ticker, current_price=None, currency=None, company_name=None, asset_class=None):
        arrive(f"inst-{ticker}")
        return {"items": [], "sources": []}

    monkeypatch.setattr(home, "get_market_target_data", market)
    monkeypatch.setattr(home, "get_institutional_targets", institutional)

    result = home.consensus(["AAA3", "BBB4"])

    assert [row["ticker"] for row in result["rows"]] == ["AAA3", "BBB4"]
    assert arrived == {"market-AAA3", "market-BBB4", "inst-AAA3", "inst-BBB4"}



def _consensus_mocks(monkeypatch, institutional_by_ticker, markets=None):
    markets = markets or {}
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: markets.get(ticker, {"price": 10.0, "target_mean": 12.0, "currency": "BRL"}))
    monkeypatch.setattr(home, "get_institutional_targets", lambda ticker, **kw: institutional_by_ticker.get(ticker, {"items": [], "sources": [], "failed": False}))


def test_consensus_propagates_institutional_failure_for_br_and_us(monkeypatch):
    _consensus_mocks(monkeypatch, {
        "PETR4": {"items": [], "sources": [], "failed": True},
        "AAPL": {"items": [], "sources": [], "failed": True},
    })
    result = home.consensus(["PETR4", "AAPL"])
    assert result["institutional_failed_tickers"] == ["PETR4", "AAPL"]
    assert result["failed_tickers"] == []
    assert result["has_targets"] is True  # market targets unaffected
    assert home.empty_consensus()["institutional_failed_tickers"] == []


def test_consensus_mixed_br_us_institutional_targets(monkeypatch):
    _consensus_mocks(monkeypatch, {
        "PETR4": {"items": [{"ticker": "PETR4", "institution": "XP", "target_price": 50.0, "currency": "BRL", "source": "Money Times"}], "sources": ["Money Times"], "failed": False},
        "AAPL": {"items": [{"ticker": "AAPL", "institution": "JPMorgan", "target_price": 300.0, "currency": "USD", "source": "Yahoo Finance"}], "sources": ["Yahoo Finance"], "failed": False},
    }, markets={"AAPL": {"price": 200.0, "target_mean": 250.0, "currency": "USD"}})
    result = home.consensus(["PETR4", "AAPL"])
    assert result["institutional_failed_tickers"] == []
    by_ticker = {i["ticker"]: i for i in result["institutions"]}
    assert by_ticker["PETR4"]["currency"] == "BRL" and by_ticker["PETR4"]["upside"] == pytest.approx(400.0)
    assert by_ticker["AAPL"]["currency"] == "USD" and by_ticker["AAPL"]["upside"] == pytest.approx(50.0)


def test_consensus_excludes_usd_target_from_brl_range_and_names_potential_bases(monkeypatch):
    _consensus_mocks(monkeypatch, {
        "PETR4": {"items": [
            {"ticker": "PETR4", "institution": "XP Investimentos", "target_price": 44.0, "currency": "BRL", "source": "Money Times"},
            {"ticker": "PETR4", "institution": "Safra", "target_price": 52.0, "currency": "BRL", "source": "Money Times"},
            {"ticker": "PETR4", "institution": "BTG Pactual", "target_price": 22.0, "currency": "USD", "source": "Yahoo Finance"},
        ], "sources": ["Money Times", "Yahoo Finance"], "failed": False},
    }, markets={"PETR4": {"price": 39.79, "target_low": 44.0, "target_mean": 48.0,
                          "target_median": 48.0, "target_high": 52.0, "currency": "BRL"}})
    result = home.consensus(["PETR4"])

    # The BRL consensus list/range contains only the BRL targets: 22 (US$) is out.
    brl_targets = sorted(item["target_price"] for item in result["institutions"])
    assert brl_targets == [44.0, 52.0]
    assert all(item["excluded_from_consensus"] is False for item in result["institutions"])

    excluded = result["excluded_institutions"]
    assert len(excluded) == 1
    assert excluded[0]["institution"] == "BTG Pactual"
    assert excluded[0]["currency"] == "USD" and excluded[0]["target_price"] == 22.0
    assert excluded[0]["excluded_from_consensus"] is True
    assert excluded[0]["upside"] is None

    # Each BRL upside names the Yahoo quote it was measured against.
    xp = result["institutions"][0]
    assert xp["potential_base_price"] == 39.79 and xp["potential_base_source"] == "Yahoo Finance"
    assert xp["potential_base_currency"] == "BRL"
    assert xp["upside"] == pytest.approx((44.0 / 39.79 - 1) * 100)

    row = result["rows"][0]
    assert row["price"] == 39.79 and row["price_source"] == "Yahoo Finance"
    assert row["potential_base_price"] == 39.79 and row["potential_base_source"] == "Yahoo Finance"
    assert row["potential_base_currency"] == "BRL"
    assert row["upside"] == pytest.approx((48.0 / 39.79 - 1) * 100)


def test_institutional_upside_falls_back_to_reference_quote_and_names_it(monkeypatch):
    _consensus_mocks(monkeypatch, {
        "PETR4": {"items": [
            {"ticker": "PETR4", "institution": "Genial Investimentos", "target_price": 50.0, "currency": "BRL", "source": "Money Times"},
        ], "sources": ["Money Times"], "failed": False},
    }, markets={"PETR4": {"target_mean": 50.0, "currency": "BRL"}})
    result = home.consensus(
        ["PETR4"],
        reference_prices={"PETR4": 41.42},
        reference_sources={"PETR4": "Fundamentus"},
    )

    item = result["institutions"][0]
    assert item["potential_base_price"] == 41.42
    assert item["potential_base_source"] == "Fundamentus"
    assert item["potential_base_currency"] == "BRL"
    assert item["upside"] == pytest.approx((50.0 / 41.42 - 1) * 100)
    assert result["excluded_institutions"] == []


def test_nasdaq_fallback_keeps_yahoo_quote_as_potential_base(monkeypatch):
    # Yahoo supplies the quote (US$ 175) but no targets; Nasdaq supplies the
    # targets and its own quote (US$ 180). The calculation keeps US$ 175 and
    # must attribute the potential base to Yahoo, not to Nasdaq.
    _consensus_mocks(monkeypatch, {
        "PLTR": {"items": [
            {"ticker": "PLTR", "institution": "JPMorgan", "target_price": 210.0, "currency": "USD", "source": "Yahoo Finance"},
        ], "sources": ["Yahoo Finance"], "failed": False},
    }, markets={"PLTR": {"price": 175.0, "currency": "USD"}})
    monkeypatch.setattr(home, "get_nasdaq_target_data", lambda ticker: {
        "company_name": "Palantir Technologies Inc.", "currency": "USD", "price": 180.0, "regular_price": None,
        "target_low": 80.0, "target_mean": 210.0, "target_median": None, "target_high": 274.0,
        "analyst_count": 27, "recommendation": "buy", "recommendation_mean": None, "source": "Nasdaq"})

    result = home.consensus(["PLTR"])

    row = result["rows"][0]
    assert row["price"] == 175.0 and row["target_mean"] == 210.0
    assert row["source"] == "Nasdaq"  # targets source
    assert row["price_source"] == "Yahoo Finance"  # quote source, tracked separately
    assert row["potential_base_price"] == 175.0 and row["potential_base_source"] == "Yahoo Finance"
    assert row["upside"] == pytest.approx(20.0)

    item = result["institutions"][0]
    assert item["potential_base_price"] == 175.0 and item["potential_base_source"] == "Yahoo Finance"
    assert item["potential_base_currency"] == "USD"
    assert item["upside"] == pytest.approx(20.0)
    assert result["excluded_institutions"] == []


def test_nasdaq_fallback_names_nasdaq_when_its_price_outranks_yahoo_regular_price(monkeypatch):
    # Yahoo sends only regular_price; Nasdaq fills the higher-precedence `price`,
    # so the base is Nasdaq's 180 and must be labelled Nasdaq.
    _consensus_mocks(monkeypatch, {
        "PLTR": {"items": [
            {"ticker": "PLTR", "institution": "JPMorgan", "target_price": 210.0, "currency": "USD", "source": "Yahoo Finance"},
        ], "sources": ["Yahoo Finance"], "failed": False},
    }, markets={"PLTR": {"regular_price": 175.0, "currency": "USD"}})
    monkeypatch.setattr(home, "get_nasdaq_target_data", lambda ticker: {
        "company_name": "Palantir Technologies Inc.", "currency": "USD", "price": 180.0, "regular_price": None,
        "target_low": 80.0, "target_mean": 210.0, "target_median": None, "target_high": 274.0,
        "analyst_count": 27, "recommendation": "buy", "recommendation_mean": None, "source": "Nasdaq"})

    row = home.consensus(["PLTR"])["rows"][0]

    assert row["potential_base_price"] == 180.0
    assert row["price_source"] == "Nasdaq" and row["potential_base_source"] == "Nasdaq"


def test_consensus_currency_aliases_match_quote_currency(monkeypatch):
    _consensus_mocks(monkeypatch, {
        "PETR4": {"items": [
            {"ticker": "PETR4", "institution": "XP Investimentos", "target_price": 44.0, "currency": "R$", "source": "Money Times"},
            {"ticker": "PETR4", "institution": "BTG Pactual", "target_price": 22.0, "currency": "USD", "source": "Yahoo Finance"},
        ], "sources": ["Money Times", "Yahoo Finance"], "failed": False},
        "AAPL": {"items": [
            {"ticker": "AAPL", "institution": "JPMorgan", "target_price": 300.0, "currency": "US$", "source": "Yahoo Finance"},
        ], "sources": ["Yahoo Finance"], "failed": False},
    }, markets={"PETR4": {"price": 39.79, "target_mean": 48.0, "currency": " R$ "},
                "AAPL": {"price": 200.0, "target_mean": 250.0, "currency": "USD"}})
    result = home.consensus(["PETR4", "AAPL"])

    by_ticker = {}
    for item in result["institutions"]:
        by_ticker.setdefault(item["ticker"], []).append(item)
    # "R$" is BRL: kept in the consensus, normalized to the ISO code.
    assert [item["currency"] for item in by_ticker["PETR4"]] == ["BRL"]
    assert by_ticker["PETR4"][0]["upside"] == pytest.approx((44.0 / 39.79 - 1) * 100)
    # "US$" is USD: kept on a USD quote.
    assert [item["currency"] for item in by_ticker["AAPL"]] == ["USD"]
    assert by_ticker["AAPL"][0]["upside"] == pytest.approx(50.0)
    # A USD target on a BRL quote stays out of the consensus.
    assert [(item["ticker"], item["institution"], item["currency"]) for item in result["excluded_institutions"]] == [("PETR4", "BTG Pactual", "USD")]
    assert result["excluded_institutions"][0]["upside"] is None
    rows = {row["ticker"]: row for row in result["rows"]}
    assert rows["PETR4"]["currency"] == "BRL" and rows["PETR4"]["potential_base_currency"] == "BRL"


def test_build_analysis_exposes_price_provenance_without_changing_price():
    raw = pd.DataFrame({
        "Empresa": ["Petrobras"], "Setor": ["Óleo e gás"], "Cotacao": [39.79],
        "Fonte": ["Fundamentus"], "Data_ult_cot": ["2026-12-10"],
    }, index=["PETR4"])
    universe = pd.DataFrame({"Ticker": ["PETR4"], "Setor": ["Óleo e gás"]})
    company = home.build_analysis(raw, pd.DataFrame(), ["PETR4"], universe)["companies"][0]
    assert company["market"]["price"] == pytest.approx(39.79)
    assert company["market"]["price_source"] == "Fundamentus"
    assert company["market"]["price_as_of"] == "2026-12-10"
    assert company["market"]["last_quote_date"] == "2026-12-10"


def test_consensus_excludes_non_eligible_asset_classes(monkeypatch):
    classes = {"PETR4": "acao_br", "BOVA11": "etf", "HGLG11": "fii", "CDI": "titulo"}
    assert home.consensus_eligible(list(classes), classes) == ["PETR4"]
    inst_calls = []
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: {"price": 10.0})
    monkeypatch.setattr(home, "get_institutional_targets", lambda ticker, **kw: inst_calls.append(ticker) or {"items": [], "sources": [], "failed": False})
    result = home.consensus(list(classes), asset_classes=classes)
    assert [row["ticker"] for row in result["rows"]] == ["PETR4"]
    assert inst_calls == ["PETR4"]


def test_consensus_refresh_only_evicts_analyzed_selection(home_api, monkeypatch):
    client, ctx, _ = home_api

    class Source:
        def __init__(self):
            self.values = {"AAA3": {"price": 10, "target_mean": 12}, "BBB4": {}, "UNSELECTED": {"price": 1, "target_mean": 9}}
            self.evicted = []

        def __call__(self, ticker):
            return self.values[ticker]

        def clear(self, ticker, include_l2=False):
            self.evicted.append((ticker, include_l2))
            if include_l2 and ticker == "AAA3":
                self.values[ticker] = {"price": 10, "target_mean": 8}

    source = Source()
    monkeypatch.setattr(home, "get_market_target_data", source)
    monkeypatch.setattr(home, "get_fundamentus_data", lambda tickers: detail_frame())
    monkeypatch.setattr(home, "get_sector_peers", lambda: pd.DataFrame())
    monkeypatch.setattr(home, "clear_fundamentus_cache", lambda: 0)
    initial = client.post("/api/home/analyze", json={"tickers": ctx.selection, "revision": 0}).json()
    assert initial["consensus"]["rows"][0]["upside"] == pytest.approx(20)
    refreshed = client.post("/api/home/consensus/refresh", json={"tickers": ctx.selection, "revision": 0}).json()
    assert refreshed["rows"][0]["upside"] == pytest.approx(-20)
    assert source.evicted == [("AAA3", True), ("BBB4", True)]
    assert source.values["UNSELECTED"]["target_mean"] == 9


def test_empty_detail_source_reports_failure_not_zero_cards(home_api, monkeypatch):
    client, ctx, _ = home_api
    monkeypatch.setattr(home, "get_fundamentus_data", lambda tickers: pd.DataFrame())
    monkeypatch.setattr(home, "get_sector_peers", lambda: pd.DataFrame())
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: {})
    response = client.post("/api/home/analyze", json={"tickers": ctx.selection, "revision": 0})
    assert response.status_code == 503 and "não retornou dados" in response.json()["detail"]
    assert "home" not in ctx.artifacts


def test_b3_detail_falls_back_to_yahoo_with_source_and_units(home_api, monkeypatch):
    client, ctx, _ = home_api
    monkeypatch.setattr(home, "get_fundamentus_data", lambda tickers: detail_frame())
    monkeypatch.setattr(home, "get_sector_peers", pd.DataFrame)
    monkeypatch.setattr(home, "clear_fundamentus_cache", lambda: 0)
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: {})
    monkeypatch.setattr(home, "get_extra_asset_fundamentals", lambda ticker, **kwargs: {
        "available": True, "asset_class": "acao_br", "source": "Yahoo Finance", "currency": "BRL",
        "price": 42, "indicators": {"pl": 12.4, "roe": 8.5},
    })

    response = client.post("/api/home/analyze", json={"tickers": ctx.selection, "revision": 0})

    assert response.status_code == 200
    result = response.json()
    primary, fallback = result["companies"]
    assert primary["source"] == "Fundamentus"
    assert fallback["source"] == "Yahoo Finance"
    assert fallback["market"]["price"] == 42
    assert fallback["indicators"]["pl"] == 12.4 and fallback["indicators"]["roe"] == 8.5
    assert result["missing_tickers"] == []
    exported = client.get(f"/api/home/{result['id']}/fundamentals.csv")
    assert "Yahoo Finance" in exported.text


def test_universe_liquidity_maps_brazilian_values_and_nulls_missing_tickers(home_api, monkeypatch):
    client, _, _ = home_api
    frame = pd.DataFrame({"Liq.2meses": ["1.234.567,89", "", "0,00"]}, index=["AAA3", "BBB4", "DDD3"])
    frame.attrs["fetched_at"] = "2026-10-12T12:00:00+00:00"
    monkeypatch.setattr(market_data, "get_full_market_data", lambda: frame)
    response = client.get("/api/universe/liquidity")
    assert response.status_code == 200
    assert response.json() == {"source": "Fundamentus · liquidez média diária em 2 meses (R$)", "fetched_at": "2026-10-12T12:00:00+00:00",
                               "liquidity": {"AAA3": 1234567.89, "BBB4": None, "CCC3": None, "DDD3": 0.0}}


def test_universe_liquidity_fetch_failure_is_503_not_empty_success(home_api, monkeypatch):
    client, _, _ = home_api

    def unavailable():
        raise RuntimeError("fonte indisponível")

    monkeypatch.setattr(market_data, "get_full_market_data", unavailable)
    response = client.get("/api/universe/liquidity")
    assert response.status_code == 503
    assert response.json()["detail"] == "Não foi possível carregar a liquidez da Fundamentus: fonte indisponível"


def adjusted_closes():
    sessions = pd.to_datetime([f"2026-11-0{day}" for day in range(1, 8)])
    nan = float("nan")
    return pd.DataFrame({"AAA3.SA": [100, 101, 102, 103, 104, 110, 99],
                         "BBB4.SA": [10, 10, 10, 10, 10, nan, 10],
                         "CCC3.SA": [5, 5, 5, 5, 5, 5, nan]}, index=sessions)


def test_universe_changes_use_the_latest_common_sessions_and_never_span_a_gap():
    result = market_data.universe_changes(adjusted_closes(), ["AAA3", "BBB4", "CCC3", "DDD3"])
    assert result["session"] == "2026-11-07"
    assert result["changes"]["AAA3"] == {"day": pytest.approx(99 / 110 - 1), "week": pytest.approx(99 / 101 - 1)}
    # BBB4 missed the previous session, CCC3 the latest one, DDD3 is absent from the download.
    assert result["changes"]["BBB4"] == {"day": None, "week": pytest.approx(0.0)}
    assert result["changes"]["CCC3"] == {"day": None, "week": None}
    assert result["changes"]["DDD3"] == {"day": None, "week": None}


def test_universe_changes_ignore_a_partial_row_that_is_not_a_session():
    # Yahoo can return a Saturday row quoted for a single symbol; it must not become the latest session.
    adjusted = pd.concat([adjusted_closes().iloc[:-1],
                          pd.DataFrame({"AAA3.SA": [98.0]}, index=pd.to_datetime(["2026-11-07"]))])
    result = market_data.universe_changes(adjusted, ["AAA3", "BBB4", "CCC3"])
    assert result["session"] == "2026-11-06"
    assert result["changes"]["AAA3"]["day"] == pytest.approx(110 / 104 - 1)
    assert result["changes"]["CCC3"] == {"day": pytest.approx(0.0), "week": pytest.approx(0.0)}


def test_universe_changes_fail_when_most_symbols_came_back_empty():
    # A rate-limited download keeps the failed symbols as all-NaN columns instead of raising.
    nan = float("nan")
    adjusted = adjusted_closes().assign(**{"BBB4.SA": nan, "CCC3.SA": nan})
    with pytest.raises(ValueError, match="poucas ações"):
        market_data.universe_changes(adjusted, ["AAA3", "BBB4", "CCC3", "DDD3"])


def test_universe_changes_route_reports_fractions_and_fails_with_503(home_api, monkeypatch):
    client, _, _ = home_api
    seen = []

    def fetch(tickers):
        seen.append(tickers)
        return {**market_data.universe_changes(adjusted_closes(), tickers), "fetched_at": "2026-11-07T18:00:00+00:00"}

    monkeypatch.setattr(home, "get_universe_changes", fetch)
    body = client.get("/api/universe/changes").json()
    assert seen == [("AAA3", "BBB4", "CCC3", "DDD3")]
    assert body["unit"] == "fraction" and body["session"] == "2026-11-07" and body["changes"]["DDD3"] == {"day": None, "week": None}

    def unavailable(tickers):
        raise ValueError("Yahoo Finance não retornou cotações.")

    monkeypatch.setattr(home, "get_universe_changes", unavailable)
    response = client.get("/api/universe/changes")
    assert response.status_code == 503 and "Yahoo Finance não retornou cotações" in response.json()["detail"]


def _class_payload(asset_class="fii"):
    return {"asset_class": asset_class, "session": "2026-11-06", "fetched_at": "2026-11-07T18:00:00+00:00",
            "changes": {"FIIA11": {"day": 0.01, "week": 0.02}, "FIIB11": {"day": None, "week": None}},
            "liquidity": {"FIIA11": 5000.0, "FIIB11": None},
            "currency": {"FIIA11": "BRL", "FIIB11": "BRL"}, "excluded_synthetic": 0}


def test_universe_changes_route_serves_a_class_and_rejects_unknown_classes(home_api, monkeypatch):
    client, _, _ = home_api
    seen = []

    def fetch(asset_class):
        seen.append(asset_class)
        return _class_payload(asset_class)

    monkeypatch.setattr(home, "get_class_changes", fetch)
    body = client.get("/api/universe/changes", params={"asset_class": "fii"}).json()
    assert seen == ["fii"]
    assert body["unit"] == "fraction" and body["asset_class"] == "fii" and body["liquidity"]["FIIA11"] == 5000.0
    assert body["changes"]["FIIB11"] == {"day": None, "week": None}
    assert client.get("/api/universe/changes", params={"asset_class": "bogus"}).status_code == 422

    def unavailable(asset_class):
        raise ValueError("Yahoo Finance não retornou cotações.")

    monkeypatch.setattr(home, "get_class_changes", unavailable)
    response = client.get("/api/universe/changes", params={"asset_class": "etf"})
    assert response.status_code == 503 and "Yahoo Finance" in response.json()["detail"]


def test_universe_changes_default_and_acao_br_keep_the_b3_payload(home_api, monkeypatch):
    client, _, _ = home_api
    home._UNIVERSE_CHANGES_HOT_CACHE.clear()
    monkeypatch.setattr(home, "get_universe_changes", lambda tickers: {
        **market_data.universe_changes(adjusted_closes(), tickers), "fetched_at": "x"})
    monkeypatch.setattr(home, "get_class_changes", lambda c: pytest.fail("B3 must not use the class path"))
    default = client.get("/api/universe/changes").json()
    explicit = client.get("/api/universe/changes", params={"asset_class": "acao_br"}).json()
    assert default == explicit and "liquidity" not in default and default["unit"] == "fraction"


def test_class_suggestions_rank_by_traded_value_and_cap_autopick_at_eight(home_api, monkeypatch):
    client, _, _ = home_api
    entries = {f"F{n:02d}": {"ticker": f"F{n:02d}", "asset_class": "fii", "sector": "Papel", "yahoo_symbol": f"F{n:02d}.SA"}
               for n in range(10)}
    entries["FX"] = {"ticker": "FX", "asset_class": "fii", "sector": "Tijolo", "yahoo_symbol": "FX.SA"}
    entries["SYN"] = {"ticker": "SYN", "asset_class": "fii", "sector": "Papel", "yahoo_symbol": None}
    monkeypatch.setattr(home, "EXTRA_ASSETS_BY_TICKER", entries)
    liquidity = {f"F{n:02d}": float(n) for n in range(9)}
    liquidity["F09"] = None
    monkeypatch.setattr(home, "get_class_changes", lambda c: {"liquidity": liquidity})
    body = client.post("/api/universe/suggestions", json={"sectors": ["Papel"], "asset_class": "fii"}).json()
    assert body["tickers"] == [f"F{n:02d}" for n in range(8, -1, -1)] + ["F09"]
    assert body["autopick"] == [f"F{n:02d}" for n in range(8, 0, -1)] and len(body["autopick"]) == 8
    assert body["count"] == 10 and "Yahoo" in body["source"]
    assert client.post("/api/universe/suggestions", json={"asset_class": "bogus"}).status_code == 422

    def unavailable(asset_class):
        raise ValueError("falhou")

    monkeypatch.setattr(home, "get_class_changes", unavailable)
    assert client.post("/api/universe/suggestions", json={"asset_class": "fii"}).status_code == 503


# --- Progressive Home analysis (mode="core" + /enrich) ----------------------


def progressive_providers(monkeypatch, *, markets=None, histories=None):
    """Deterministic providers shared by the progressive-flow tests."""
    monkeypatch.setattr(home, "get_fundamentus_data", lambda tickers: detail_frame())
    monkeypatch.setattr(home, "get_sector_peers", lambda: pd.DataFrame())
    monkeypatch.setattr(home, "get_market_target_data",
                        markets or (lambda ticker: {"price": 10, "target_mean": 12}))
    monkeypatch.setattr(home, "get_equity_history",
                        histories or (lambda ticker, symbol=None: {
                            "ticker": ticker, "available": True, "source": "Yahoo Finance"}))


def _wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_core_returns_pending_enrichment_with_working_stable_csv(home_api, monkeypatch):
    client, ctx, _ = home_api
    progressive_providers(monkeypatch)

    core = client.post("/api/home/analyze",
                       json={"tickers": ctx.selection, "revision": 0, "mode": "core"}).json()

    assert core["revision"] == 0
    assert core["enrichment"] == {"state": "pending", "history_tickers": ["AAA3", "BBB4"],
                                  "consensus_tickers": ["AAA3", "BBB4"]}
    assert core["consensus"] == home.empty_consensus()
    assert all(company["history"] is None for company in core["companies"])
    assert client.get("/api/home/current").json()["id"] == core["id"]

    before = client.get(f"/api/home/{core['id']}/fundamentals.csv").content
    assert before.startswith(b"\xef\xbb\xbf")

    enriched = client.post(f"/api/home/{core['id']}/enrich", json={"revision": 0}).json()

    assert enriched["id"] == core["id"]
    assert enriched["enrichment"]["state"] == "complete"
    assert all(company["history"]["available"] for company in enriched["companies"])
    after = client.get(f"/api/home/{core['id']}/fundamentals.csv").content
    assert after == before


def test_core_then_enrich_matches_full_mode(home_api, monkeypatch):
    client, ctx, _ = home_api
    progressive_providers(monkeypatch)

    core = client.post("/api/home/analyze",
                       json={"tickers": ctx.selection, "revision": 0, "mode": "core"}).json()
    enriched = client.post(f"/api/home/{core['id']}/enrich", json={"revision": 0}).json()
    full = client.post("/api/home/analyze",
                       json={"tickers": ctx.selection, "revision": 0, "mode": "full"}).json()

    for key in ("companies", "consensus", "enrichment", "missing_tickers",
                "comparison_indicators", "sources", "health_summary"):
        assert enriched[key] == full[key], key


def test_concurrent_enrich_coalesces_and_completed_retry_returns_saved(home_api, monkeypatch):
    client, ctx, _ = home_api
    started, release = threading.Event(), threading.Event()
    calls = []

    def history(ticker, symbol=None):
        calls.append(ticker)
        started.set()
        assert release.wait(10)
        return {"ticker": ticker, "available": True, "source": "Yahoo Finance"}

    progressive_providers(monkeypatch, histories=history)
    core = client.post("/api/home/analyze",
                       json={"tickers": ctx.selection, "revision": 0, "mode": "core"}).json()

    responses = []

    def run_enrich():
        responses.append(client.post(f"/api/home/{core['id']}/enrich", json={"revision": 0}))

    leader = threading.Thread(target=run_enrich)
    leader.start()
    assert started.wait(10)
    waiter = threading.Thread(target=run_enrich)
    waiter.start()
    assert _wait_until(lambda: (lambda run: bool(run and run.get("waiters")))(ctx.enrichment_runs.get(core["id"])))
    release.set()
    leader.join(15)
    waiter.join(15)

    assert [response.status_code for response in responses] == [200, 200]
    assert sorted(calls) == ["AAA3", "BBB4"], "one upstream execution per ticker"

    retry = client.post(f"/api/home/{core['id']}/enrich", json={"revision": 0})
    assert retry.status_code == 200
    assert sorted(calls) == ["AAA3", "BBB4"]


def test_same_revision_reanalysis_blocks_superseded_enrichment(home_api, monkeypatch):
    client, ctx, _ = home_api
    started, release = threading.Event(), threading.Event()

    def history(ticker, symbol=None):
        started.set()
        assert release.wait(10)
        return {"ticker": ticker, "available": True}

    progressive_providers(monkeypatch, histories=history)
    first = client.post("/api/home/analyze",
                        json={"tickers": ctx.selection, "revision": 0, "mode": "core"}).json()
    response = {}
    thread = threading.Thread(
        target=lambda: response.update(
            result=client.post(f"/api/home/{first['id']}/enrich", json={"revision": 0})
        )
    )
    thread.start()
    assert started.wait(10)

    second = client.post("/api/home/analyze",
                         json={"tickers": ctx.selection, "revision": 0, "mode": "core"}).json()
    release.set()
    thread.join(15)

    assert response["result"].status_code == 409
    assert client.get("/api/home/current").json()["id"] == second["id"]


def test_enrich_validates_owner_mode_and_selection(home_api, monkeypatch):
    import types

    client, ctx, _ = home_api
    progressive_providers(monkeypatch)
    core = client.post("/api/home/analyze",
                       json={"tickers": ctx.selection, "revision": 0, "mode": "core"}).json()

    invalid = client.post("/api/home/analyze",
                          json={"tickers": ctx.selection, "revision": 0, "mode": "partial"})
    assert invalid.status_code == 422

    other_owner = SessionState(uid="other-owner")
    request = types.SimpleNamespace(state=types.SimpleNamespace(session=other_owner))
    with pytest.raises(HTTPException) as error:
        home.enrich_home(core["id"], home.EnrichRequest(revision=0), request)
    assert error.value.status_code == 404

    replace_selection(ctx, ["AAA3"], 0)
    changed = client.post(f"/api/home/{core['id']}/enrich", json={"revision": 0})
    assert changed.status_code == 409


def test_explicit_consensus_refresh_wins_over_late_enrichment(home_api, monkeypatch):
    client, ctx, _ = home_api
    started, release = threading.Event(), threading.Event()

    def history(ticker, symbol=None):
        started.set()
        assert release.wait(10)
        return {"ticker": ticker, "available": True}

    class Source:
        def __init__(self):
            self.value = 12
            self.calls = []

        def __call__(self, ticker):
            self.calls.append(ticker)
            return {"price": 10, "target_mean": self.value}

        def clear(self, ticker, include_l2=False):
            self.value = 8

    source = Source()
    progressive_providers(monkeypatch, markets=source, histories=history)
    core = client.post("/api/home/analyze",
                       json={"tickers": ctx.selection, "revision": 0, "mode": "core"}).json()
    response = {}
    thread = threading.Thread(
        target=lambda: response.update(
            result=client.post(f"/api/home/{core['id']}/enrich", json={"revision": 0})
        )
    )
    thread.start()
    assert started.wait(10)
    # The in-flight enrichment has already assembled its (older) consensus.
    assert _wait_until(lambda: len(source.calls) >= 2)

    refreshed = client.post("/api/home/consensus/refresh",
                            json={"tickers": ctx.selection, "revision": 0})
    assert refreshed.status_code == 200
    assert refreshed.json()["rows"][0]["target_mean"] == 8

    release.set()
    thread.join(15)
    enriched = response["result"].json()

    assert enriched["enrichment"]["state"] == "complete"
    assert enriched["consensus"]["rows"][0]["target_mean"] == 8, "explicit refresh must win"
    assert all(company["history"] for company in enriched["companies"]), "history still publishes"


def test_core_completes_immediately_for_inapplicable_selection(home_api, monkeypatch):
    client, ctx, _ = home_api
    ctx.selection = ["TESOURO-SELIC"]
    monkeypatch.setattr(home, "get_extra_asset_fundamentals", lambda ticker, **kwargs: {
        "available": True, "asset_class": "titulo", "company": ticker, "sector": "Tesouro Direto",
        "currency": "BRL", "price": 100.0, "source": "Tesouro Transparente",
    })

    result = client.post("/api/home/analyze",
                         json={"tickers": ["TESOURO-SELIC"], "revision": 0, "mode": "core"}).json()

    assert result["enrichment"] == {"state": "complete", "history_tickers": [], "consensus_tickers": []}
    assert result["consensus"] == home.empty_consensus()


def test_freshness_reports_stale_underlying_sources(home_api, monkeypatch):
    client, ctx, _ = home_api

    class StalePeers:
        def __call__(self):
            return pd.DataFrame()

        def freshness(self):
            return {"fetched_at": "2026-01-01T00:00:00+00:00", "age_seconds": 99999,
                    "stale": True, "error": None}

    class FreshDetail:
        def __call__(self, ticker):
            return pd.DataFrame()

        def freshness(self, ticker):
            return {"fetched_at": "2026-01-02T00:00:00+00:00", "age_seconds": 5,
                    "stale": False, "error": None}

    monkeypatch.setattr(home, "get_sector_peers", StalePeers())
    monkeypatch.setattr(home, "get_fundamentus_detail", FreshDetail())
    monkeypatch.setattr(home, "get_fundamentus_data", lambda tickers: detail_frame())
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: {})

    result = client.post("/api/home/analyze",
                         json={"tickers": ctx.selection, "revision": 0, "mode": "core"}).json()

    assert result["freshness"]["stale"] is True
    assert result["freshness"]["fetched_at"] == "2026-01-01T00:00:00+00:00"
    assert result["freshness"]["sources"]["sector_peers"]["stale"] is True
    assert result["freshness"]["sources"]["fundamentus_detail:AAA3"]["stale"] is False
    assert result["freshness"]["peers"] == {"stale": True, "fetched_at": "2026-01-01T00:00:00+00:00"}
    assert result["freshness"]["fundamentals"] == {"stale": False, "fetched_at": None}
    assert result["freshness"]["history"] == {"stale": False, "fetched_at": None}
    assert result["freshness"]["consensus"] == {"stale": False, "fetched_at": None}


def test_freshness_stale_aggregate_ignores_fresh_source_timestamps(home_api, monkeypatch):
    client, ctx, _ = home_api

    class StalePeers:
        def __call__(self):
            return pd.DataFrame()

        def freshness(self):
            return {"fetched_at": "2026-02-01T00:00:00+00:00", "stale": True}

    class FreshDetail:
        def __call__(self, ticker):
            return pd.DataFrame()

        def freshness(self, ticker):
            return {"fetched_at": "2025-01-01T00:00:00+00:00", "stale": False}

    monkeypatch.setattr(home, "get_sector_peers", StalePeers())
    monkeypatch.setattr(home, "get_fundamentus_detail", FreshDetail())
    monkeypatch.setattr(home, "get_fundamentus_data", lambda tickers: detail_frame())
    monkeypatch.setattr(home, "get_market_target_data", lambda ticker: {})

    result = client.post("/api/home/analyze",
                         json={"tickers": ctx.selection, "revision": 0, "mode": "core"}).json()

    # The fresh detail is older than the stale peers, but only stale data ages the aggregate.
    assert result["freshness"]["fetched_at"] == "2026-02-01T00:00:00+00:00"
    assert result["freshness"]["peers"] == {"stale": True, "fetched_at": "2026-02-01T00:00:00+00:00"}
    assert result["freshness"]["fundamentals"] == {"stale": False, "fetched_at": None}


def test_enrichment_freshness_populates_history_and_consensus_sections(home_api, monkeypatch):
    client, ctx, _ = home_api

    class StaleHistory:
        def __call__(self, ticker, symbol=None):
            return {"ticker": ticker, "available": True, "source": "Yahoo Finance"}

        def freshness(self, *args):
            return {"fetched_at": "2026-01-05T00:00:00+00:00", "stale": True}

    class FreshMarkets:
        def __call__(self, ticker):
            return {"price": 10, "target_mean": 12}

        def freshness(self, ticker):
            return {"fetched_at": "2024-01-01T00:00:00+00:00", "stale": False}

    class FreshInfo:
        def __call__(self, symbol):
            return {}

        def freshness(self, symbol):
            return {"fetched_at": "2024-01-02T00:00:00+00:00", "stale": False}

    progressive_providers(monkeypatch, markets=FreshMarkets(), histories=StaleHistory())
    monkeypatch.setattr(home, "get_yahoo_info", FreshInfo())
    core = client.post("/api/home/analyze",
                       json={"tickers": ctx.selection, "revision": 0, "mode": "core"}).json()

    enriched = client.post(f"/api/home/{core['id']}/enrich", json={"revision": 0}).json()

    assert enriched["freshness"]["history"] == {"stale": True, "fetched_at": "2026-01-05T00:00:00+00:00"}
    assert enriched["freshness"]["consensus"] == {"stale": False, "fetched_at": None}
    assert enriched["freshness"]["fetched_at"] == "2026-01-05T00:00:00+00:00"


def test_consensus_refresh_clears_yahoo_targets_including_l2(monkeypatch):
    class MarketSource:
        def __init__(self):
            self.persisted = True
            self.clears = []

        def __call__(self, ticker):
            return {"price": 10, "target_mean": 1 if self.persisted else 2}

        def clear(self, ticker, include_l2=False):
            self.clears.append((ticker, include_l2))
            if include_l2:
                self.persisted = False

    class InfoSource:
        def __init__(self):
            self.persisted = True
            self.clears = []

        def __call__(self, symbol):
            return {"target_mean": 1 if self.persisted else 2}

        def clear(self, symbol, include_l2=False):
            self.clears.append((symbol, include_l2))
            if include_l2:
                self.persisted = False

    institutional_clears = []

    def institutional(ticker, **kwargs):
        return {"items": [], "sources": []}

    institutional.clear = lambda tickers: institutional_clears.append(list(tickers))
    market, info = MarketSource(), InfoSource()
    monkeypatch.setattr(home, "get_market_target_data", market)
    monkeypatch.setattr(home, "get_yahoo_info", info)
    monkeypatch.setattr(home, "get_institutional_targets", institutional)

    result = home.consensus(["AAA3"], refresh=True)

    assert result["rows"][0]["target_mean"] == 2, "refresh must drop persisted L2 targets"
    assert market.clears == [("AAA3", True)]
    assert info.clears == [("AAA3", True)]
    assert institutional_clears == [["AAA3"]]

    home.consensus(["TESOURO-SELIC"], refresh=True)

    assert market.clears == [("AAA3", True)]
    assert info.clears == [("AAA3", True)]
    assert institutional_clears == [["AAA3"]], "nothing eligible, nothing to invalidate"


def test_consensus_starts_institutional_lookup_before_all_markets_finish(monkeypatch):
    institutional_started = threading.Event()

    def market(ticker):
        if ticker == "AAA3":
            assert institutional_started.wait(10), "institutions must start while its market is pending"
            return {"price": 10, "target_mean": 12}
        return {"price": 20, "target_mean": 24}

    def institutional(ticker, **kwargs):
        if ticker == "AAA3":
            institutional_started.set()
        return {"items": [], "sources": []}

    monkeypatch.setattr(home, "get_market_target_data", market)
    monkeypatch.setattr(home, "get_institutional_targets", institutional)

    result = home.consensus(["AAA3", "BBB4"])

    assert [row["ticker"] for row in result["rows"]] == ["AAA3", "BBB4"]


def test_delayed_older_consensus_refresh_cannot_overwrite_newer(home_api, monkeypatch):
    client, ctx, _ = home_api
    progressive_providers(monkeypatch)
    core = client.post("/api/home/analyze",
                       json={"tickers": ctx.selection, "revision": 0, "mode": "core"}).json()
    assert core["enrichment"]["state"] == "pending"

    started, release = threading.Event(), threading.Event()
    counter, guard = 0, threading.Lock()

    def market(ticker):
        nonlocal counter
        with guard:
            position = counter
            counter += 1
        if position == 0:
            started.set()
            assert release.wait(10)
            return {"price": 10, "target_mean": 111}
        return {"price": 10, "target_mean": 222}

    monkeypatch.setattr(home, "get_market_target_data", market)
    request = types.SimpleNamespace(state=types.SimpleNamespace(session=ctx))
    responses = []

    def refresh():
        try:
            responses.append(("ok", home.refresh_consensus(
                home.HomeRequest(tickers=ctx.selection, revision=0), request)))
        except HTTPException as exc:
            responses.append(("error", exc.status_code))

    older = threading.Thread(target=refresh)
    older.start()
    assert started.wait(10)
    newer = threading.Thread(target=refresh)
    newer.start()
    newer.join(15)
    release.set()
    older.join(15)

    assert not older.is_alive() and not newer.is_alive()
    assert ("error", 409) in responses
    assert ctx.artifacts["home"]["result"]["consensus"]["rows"][0]["target_mean"] == 222


def test_full_and_progressive_modes_match_for_mixed_b3_and_nasdaq(home_api, monkeypatch):
    client, ctx, _ = home_api
    ctx.selection = ["AAA3", "AAPL"]

    def extra(ticker, **kwargs):
        return {"available": True, "asset_class": "acao_us", "source": "Nasdaq",
                "company": "Apple Inc.", "sector": "Tecnologia (EUA)", "currency": "USD",
                "price": 200.0, "indicators": {"pl": 30.0, "dy": 0.5}}

    monkeypatch.setattr(home, "get_extra_asset_fundamentals", extra)
    monkeypatch.setattr(home, "get_fundamentus_data", lambda tickers: detail_frame())
    monkeypatch.setattr(home, "get_sector_peers", lambda: pd.DataFrame())
    monkeypatch.setattr(home, "get_equity_history",
                        lambda ticker, symbol=None: {"ticker": ticker, "available": True, "source": "Yahoo Finance"})

    def market(ticker):
        return {"price": 10 if ticker == "AAA3" else 200,
                "target_mean": 12 if ticker == "AAA3" else 240,
                "currency": "BRL" if ticker == "AAA3" else "USD"}

    monkeypatch.setattr(home, "get_market_target_data", market)

    core = client.post("/api/home/analyze",
                       json={"tickers": ctx.selection, "revision": 0, "mode": "core"}).json()
    enriched = client.post(f"/api/home/{core['id']}/enrich", json={"revision": 0}).json()
    full = client.post("/api/home/analyze",
                       json={"tickers": ctx.selection, "revision": 0, "mode": "full"}).json()

    for key in ("companies", "consensus", "enrichment", "missing_tickers",
                "comparison_indicators", "sources", "health_summary"):
        assert enriched[key] == full[key], key


def test_mixed_non_b3_csv_preserves_selection_order(home_api, monkeypatch):
    client, ctx, _ = home_api
    ctx.selection = ["^BVSP", "AAPL"]
    monkeypatch.setattr(home, "get_yahoo_quotes",
                        lambda symbols: {"^BVSP": {"price": 1000.0, "currency": "BRL"}})
    monkeypatch.setattr(home, "get_yahoo_info", lambda symbol: {})

    def extra(ticker, **kwargs):
        return {"available": True, "asset_class": "acao_us", "source": "Nasdaq",
                "company": "Apple Inc.", "sector": "Tecnologia (EUA)", "currency": "USD",
                "price": 200.0, "indicators": {"pl": 30.0}}

    monkeypatch.setattr(home, "get_extra_asset_fundamentals", extra)

    result = client.post("/api/home/analyze",
                         json={"tickers": ctx.selection, "revision": 0, "mode": "core"}).json()
    exported = pd.read_csv(
        io.BytesIO(client.get(f"/api/home/{result['id']}/fundamentals.csv").content), index_col=0)

    assert list(exported.index) == ["^BVSP", "AAPL"]


@pytest.mark.parametrize("revision", [False, "0", 0.0])
def test_enrich_rejects_non_integer_revision(home_api, revision):
    client, _, _ = home_api

    response = client.post("/api/home/anything/enrich", json={"revision": revision})

    assert response.status_code == 422


@pytest.mark.parametrize("revision", [False, "0", 0.0])
def test_analyze_rejects_non_integer_revision(home_api, revision):
    client, _, _ = home_api

    response = client.post("/api/home/analyze", json={"tickers": ["AAA3"], "revision": revision})

    assert response.status_code == 422


def test_home_enrich_takes_an_analysis_capacity_slot():
    from backend import app as api_module

    assert api_module.analysis_capacity_path("/api/home/abc123/enrich")
    assert api_module.analysis_capacity_path("/api/home/analyze")
    assert not api_module.analysis_capacity_path("/api/home/abc123/fundamentals.csv")


def test_mixed_multi_asset_synthesis_via_api(home_api, monkeypatch):
    client, ctx, _ = home_api
    ctx.selection = ["AAA3", "NVDA", "HGLG11", "O", "BOVA11"]

    b3_universe = pd.DataFrame({
        "Ticker": ["AAA3", "BBB4", "CCC3", "DDD3", "EEE3", "FFF3"],
        "Setor": ["Indústria"] * 6,
    })
    monkeypatch.setattr(home, "get_listed_stocks", lambda: b3_universe)

    b3_detail = pd.DataFrame({
        "Empresa": ["Indústria A"], "Setor": ["Indústria"], "Subsetor": ["Máquinas"],
        "Cotacao": ["20,00"], "PL": ["1000"], "PVP": ["150"], "ROE": ["25,00%"],
        "Div_Yield": ["5,00%"], "Cres_Rec_5a": ["15,00%"],
        "Div_Liq_Patrim": ["50"], "Liquidez_Corr": ["250"],
    }, index=["AAA3"])
    monkeypatch.setattr(home, "get_fundamentus_data", lambda tickers: b3_detail)

    b3_peers = pd.DataFrame({
        "PL": [10.0, 12.0, 15.0, 18.0, 20.0, 22.0],
        "ROE": [0.25, 0.20, 0.18, 0.15, 0.12, 0.10],
        "Cres_Rec_5a": [0.15, 0.12, 0.10, 0.08, 0.06, 0.04],
        "Div_Liq_Patrim": [0.5, 0.8, 1.0, 1.2, 1.5, 2.0],
        "Div_Yield": [0.05, 0.04, 0.03, 0.02, 0.01, 0.06],
    }, index=b3_universe["Ticker"])
    monkeypatch.setattr(home, "get_sector_peers", lambda: b3_peers)

    us_peers = pd.DataFrame({
        "PL": [20.0, 25.0, 30.0, 35.0, 40.0, 45.0],
        "ROE": [0.45, 0.35, 0.30, 0.25, 0.20, 0.15],
        "Cres_Rec_5a": [0.50, 0.20, 0.15, 0.12, 0.08, 0.05],
        "Div_Liq_Patrim": [-0.1, 0.2, 0.5, 0.8, 1.0, 1.2],
        "Div_Yield": [0.0, 0.01, 0.02, 0.025, 0.03, 0.04],
    }, index=["NVDA", "MSFT", "AAPL", "GOOGL", "META", "AVGO"])
    us_univ = pd.DataFrame({"Ticker": list(us_peers.index), "Setor": ["Tecnologia"] * len(us_peers)})
    monkeypatch.setattr(home, "get_us_sector_peers", lambda: (us_peers, us_univ, "Yahoo Finance · Ações EUA"))

    fii_peers = pd.DataFrame({
        "PVP": [0.85, 0.92, 0.98, 1.02, 1.08, 1.15],
        "Div_Yield": [0.11, 0.10, 0.095, 0.09, 0.085, 0.08],
        "Vacancia": [0.02, 0.04, 0.06, 0.08, 0.10, 0.12],
    }, index=["HGLG11", "BTLG11", "XPLG11", "BRCO11", "LVBI11", "VILG11"])
    fii_univ = pd.DataFrame({"Ticker": list(fii_peers.index), "Setor": ["Logística"] * len(fii_peers)})
    monkeypatch.setattr(home, "get_fii_sector_peers", lambda: (fii_peers, fii_univ, "Fundamentus · FIIs"))

    reit_peers = pd.DataFrame({
        "PVP": [1.10, 1.30, 1.50, 1.70, 1.90, 2.10],
        "Div_Yield": [0.06, 0.05, 0.045, 0.04, 0.035, 0.03],
    }, index=["O", "NNN", "ADC", "WPC", "EPRT", "SRC"])
    reit_univ = pd.DataFrame({"Ticker": list(reit_peers.index), "Setor": ["Varejo"] * len(reit_peers)})
    monkeypatch.setattr(home, "get_reit_sector_peers", lambda: (reit_peers, reit_univ, "Yahoo Finance · REITs EUA"))

    extra_map = {
        "NVDA": {
            "available": True, "asset_class": "acao_us", "source": "Yahoo Finance",
            "company": "NVIDIA", "sector": "Tecnologia (EUA)", "currency": "USD",
            "price": 120.0, "indicators": {"pl": 20.0, "roe": 45.0, "dy": 0.0, "growth": 50.0},
            "health": {"debt_equity": -0.1, "current_ratio": 3.0},
        },
        "HGLG11": {
            "available": True, "asset_class": "fii", "source": "Fundamentus · FIIs",
            "company": "CSHG Logística", "sector": "Logística", "currency": "BRL",
            "price": 160.0, "indicators": {"pvp": 0.85, "dy": 11.0},
        },
        "O": {
            "available": True, "asset_class": "reit", "source": "Yahoo Finance",
            "company": "Realty Income", "sector": "REIT · Varejo", "currency": "USD",
            "price": 55.0, "indicators": {"pvp": 1.10, "dy": 6.0},
        },
        "BOVA11": {
            "available": True, "asset_class": "etf", "source": "Yahoo Finance",
            "company": "iShares Ibovespa", "sector": "ETF Brasil", "currency": "BRL",
            "price": 125.0, "indicators": {"dy": 0.0},
        },
    }
    monkeypatch.setattr(home, "get_extra_asset_fundamentals", lambda ticker, **kwargs: extra_map[ticker])

    response = client.post("/api/home/analyze", json={"tickers": ctx.selection, "revision": 0, "mode": "core"})
    assert response.status_code == 200, response.text
    by_ticker = {c["ticker"]: c["synthesis"] for c in response.json()["companies"]}

    assert by_ticker["AAA3"]["eligible"] is True
    assert by_ticker["AAA3"]["source"] == "Fundamentus"
    assert by_ticker["AAA3"]["categorias_validas"] == 4
    assert by_ticker["AAA3"]["favorable_categories"] == 4
    assert "Dividendos" in by_ticker["AAA3"]["informational"]

    # US growth stock with 0% DY: Dividendos is informational only and never penalizes core count.
    nvda = by_ticker["NVDA"]
    assert nvda["eligible"] is True
    assert nvda["asset_class"] == "acao_us"
    assert nvda["source"] == "Yahoo Finance · Ações EUA"
    assert nvda["categorias_validas"] == 4
    assert nvda["favorable_categories"] == 4
    assert "Dividendos" not in nvda["categorias"]
    assert nvda["informational"]["Dividendos"]["veredicto"] == "Desfavorável"
    assert nvda["low_confidence"] is False

    # FII uses real-estate core pillars (Valuation, Rendimentos, Qualidade).
    fii = by_ticker["HGLG11"]
    assert fii["eligible"] is True
    assert fii["source"] == "Fundamentus · FIIs"
    assert set(fii["categorias"]) == {"Valuation", "Rendimentos", "Qualidade"}
    assert fii["favorable_categories"] == 3
    assert fii["informational"] == {}

    # REIT uses real-estate core pillars (Valuation, Rendimentos).
    reit = by_ticker["O"]
    assert reit["eligible"] is True
    assert reit["source"] == "Yahoo Finance · REITs EUA"
    assert set(reit["categorias"]) == {"Valuation", "Rendimentos"}
    assert reit["favorable_categories"] == 2

    # ETF is not eligible for sector synthesis.
    etf = by_ticker["BOVA11"]
    assert etf["eligible"] is False
    assert etf["categorias"] == {}
    assert etf["veredicto"] == "DADOS INSUFICIENTES"


def test_dynamic_us_stock_injected_into_live_us_peers(home_api, monkeypatch):
    client, ctx, _ = home_api
    ctx.selection = ["PLTR"]

    us_peers = pd.DataFrame({
        "PL": [25.0, 30.0, 35.0, 40.0, 45.0],
        "PSR": [6.0, 8.0, 10.0, 12.0, 14.0],
        "ROE": [0.10, 0.15, 0.20, 0.25, 0.30],
        "Cres_Rec_5a": [0.05, 0.08, 0.12, 0.15, 0.18],
        "Div_Liq_Patrim": [0.2, 0.4, 0.6, 0.8, 1.0],
        "Div_Yield": [0.01, 0.015, 0.02, 0.025, 0.03],
    }, index=["MSFT", "AAPL", "ORCL", "CRM", "ADBE"])
    us_univ = pd.DataFrame({"Ticker": list(us_peers.index), "Setor": ["Tecnologia (EUA)"] * len(us_peers)})
    monkeypatch.setattr(home, "get_us_sector_peers", lambda: (us_peers, us_univ, "Yahoo Finance · Ações EUA"))

    monkeypatch.setattr(
        home, "get_extra_asset_fundamentals",
        lambda ticker, **kwargs: {
            "available": True, "asset_class": "acao_us", "source": "Yahoo Finance",
            "company": "Palantir Technologies", "sector": "Technology", "currency": "USD",
            "price": 60.0,
            "indicators": {"pl": 20.0, "psr": 5.0, "roe": 35.0, "growth": 30.0, "dy": 0.0},
            "health": {"debt_equity": -0.3, "current_ratio": 4.0},
        },
    )

    response = client.post("/api/home/analyze", json={"tickers": ["PLTR"], "revision": 0, "mode": "core"})
    assert response.status_code == 200, response.text
    synth = response.json()["companies"][0]["synthesis"]
    assert synth["eligible"] is True
    assert synth["sector"] == "Tecnologia (EUA)"
    assert synth["categorias_validas"] == 4
    assert synth["favorable_categories"] == 4
    assert synth["veredicto"] == "ATRATIVO"
    assert "Dividendos" in synth["informational"]
    labels = {d["label"] for d in synth["details"]}
    assert {"P/L", "PSR", "ROE (%)", "Cresc. Receita (%)", "Dív. Líq./PL", "Div. Yield (%)"} <= labels


def test_loss_making_valuation_cap_low_confidence_and_alerts():
    universe = pd.DataFrame({"Ticker": ["LOSS3", "VARA3", "VARB3", "VARC3"], "Setor": ["Varejo"] * 4})
    peers = pd.DataFrame({
        "PL": [-10.0, 12.0, 15.0, 18.0],
        "PVP": [0.5, 2.0, 2.5, 3.0],
        "ROE": [0.30, 0.20, 0.15, 0.10],
        "Div_Yield": [0.0, 0.03, 0.04, 0.05],
    }, index=universe["Ticker"])
    raw = pd.DataFrame({"Setor": ["Varejo"]}, index=["LOSS3"])

    synth = home.build_analysis(raw, peers, ["LOSS3"], universe)["companies"][0]["synthesis"]
    val = synth["categorias"]["Valuation"]
    assert val["veredicto"] == "Neutro"
    assert val["capped"] is True
    assert "Prejuízo" in (val["cap_reason"] or "")
    assert val["low_confidence"] is True
    assert synth["low_confidence"] is True
    alert_codes = {a["code"] for a in synth["alerts"]}
    assert "negative_earnings" in alert_codes
    assert "low_confidence" in alert_codes
    assert all(d["low_confidence"] is True for d in synth["details"])


def test_peer_source_failure_degrades_gracefully(home_api, monkeypatch):
    client, ctx, _ = home_api
    ctx.selection = ["AAPL"]

    def broken_us_peers():
        raise RuntimeError("Yahoo offline")

    monkeypatch.setattr(home, "get_us_sector_peers", broken_us_peers)
    monkeypatch.setattr(
        home, "get_extra_asset_fundamentals",
        lambda ticker, **kwargs: {
            "available": True, "asset_class": "acao_us", "source": "Nasdaq",
            "company": "Apple Inc.", "sector": "Tecnologia (EUA)", "currency": "USD",
            "price": 200.0, "indicators": {"pl": 30.0, "dy": 0.5},
        },
    )

    response = client.post("/api/home/analyze", json={"tickers": ["AAPL"], "revision": 0, "mode": "core"})
    assert response.status_code == 200, response.text
    synth = response.json()["companies"][0]["synthesis"]
    assert synth["eligible"] is True
    assert synth["veredicto"] == "DADOS INSUFICIENTES"
    assert synth["categorias"] == {}
    assert synth["details"] == []
