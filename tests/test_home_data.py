import threading
import time
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from utils import home_data
from utils.charts import CHART_ACCENT, CHART_DANGER, CHART_MUTED, CHART_POSITIVE
from utils.home_data import build_analyst_synthesis, compute_sector_ranking


def _b3_data():
    return pd.DataFrame(
        {
            "Ticker": ["AAA1", "BBB1", "CCC1", "DDD1", "ZZZ1"],
            "Setor": ["Bancos", "Bancos", "Bancos", "Bancos", "Varejo"],
        }
    )


def _sector_peers(valuation_values, profitability_values, yield_values):
    return pd.DataFrame(
        {
            "PL": valuation_values,
            "PVP": valuation_values,
            "EV_EBITDA": valuation_values,
            "EV_EBIT": valuation_values,
            "PSR": valuation_values,
            "ROE": profitability_values,
            "ROIC": profitability_values,
            "Marg_EBIT": profitability_values,
            "Marg_Liquida": profitability_values,
            "Div_Yield": yield_values,
        },
        index=["AAA1", "BBB1", "CCC1", "DDD1"],
    )


def test_compute_sector_ranking_favoravel_for_cheap_low_multiple():
    # AAA1 has the lowest P/L (lower is better) among its sector peers.
    peers_raw = pd.DataFrame(
        {"PL": ["5", "10", "15", "20"]}, index=["AAA1", "BBB1", "CCC1", "DDD1"]
    )
    rank = compute_sector_ranking(peers_raw, "AAA1", "Bancos", _b3_data())
    row = rank[rank["Múltiplo"] == "P/L"].iloc[0]
    # AAA1 beats all three peers (10, 15, 20), so it is the best in sector.
    assert row["Percentil"] == 100.0
    assert row["Veredicto"] == "Favorável"
    assert row["Peers (n)"] == 4


def test_compute_sector_ranking_desfavoravel_for_expensive_low_multiple():
    peers_raw = pd.DataFrame(
        {"PL": ["5", "10", "15", "20"]}, index=["AAA1", "BBB1", "CCC1", "DDD1"]
    )
    rank = compute_sector_ranking(peers_raw, "DDD1", "Bancos", _b3_data())
    row = rank[rank["Múltiplo"] == "P/L"].iloc[0]
    assert row["Percentil"] == 0.0
    assert row["Veredicto"] == "Desfavorável"


def test_compute_sector_ranking_higher_better_metric_inverts_direction():
    # ROE: higher is better, so the highest ROE gets the best percentile.
    peers_raw = pd.DataFrame(
        {"ROE": ["5", "10", "15", "20"]}, index=["AAA1", "BBB1", "CCC1", "DDD1"]
    )
    rank = compute_sector_ranking(peers_raw, "DDD1", "Bancos", _b3_data())
    row = rank[rank["Múltiplo"] == "ROE (%)"].iloc[0]
    assert row["Percentil"] == 100.0
    assert row["Veredicto"] == "Favorável"


def test_compute_sector_ranking_restricts_to_same_sector():
    peers_raw = pd.DataFrame(
        {"PL": ["5", "100", "15", "20"]},
        index=["AAA1", "ZZZ1", "CCC1", "DDD1"],  # ZZZ1 is a Varejo outlier
    )
    rank = compute_sector_ranking(peers_raw, "AAA1", "Bancos", _b3_data())
    row = rank[rank["Múltiplo"] == "P/L"].iloc[0]
    # Only the 3 Bancos peers (AAA1, CCC1, DDD1) should count — ZZZ1 excluded.
    assert row["Peers (n)"] == 3


def test_compute_sector_ranking_treats_zero_as_not_applicable():
    peers_raw = pd.DataFrame(
        {"PL": ["0", "10", "15", "20"]}, index=["AAA1", "BBB1", "CCC1", "DDD1"]
    )
    rank = compute_sector_ranking(peers_raw, "BBB1", "Bancos", _b3_data())
    row = rank[rank["Múltiplo"] == "P/L"].iloc[0]
    # AAA1's zero P/L is dropped, leaving 3 peers (BBB1, CCC1, DDD1).
    assert row["Peers (n)"] == 3


def test_compute_sector_ranking_ticker_not_in_peers_returns_empty():
    peers_raw = pd.DataFrame({"PL": ["5", "10"]}, index=["BBB1", "CCC1"])
    rank = compute_sector_ranking(peers_raw, "AAA1", "Bancos", _b3_data())
    assert rank.empty


def test_build_analyst_synthesis_marks_favorable_core_categories_attractive():
    peers_raw = _sector_peers(
        [1, 2, 3, 4],
        [0.4, 0.3, 0.2, 0.1],
        [0.06, 0.05, 0.04, 0.03],
    )

    synthesis = build_analyst_synthesis(peers_raw, "AAA1", "Bancos", _b3_data())

    assert synthesis["veredicto"] == "ATRATIVO"
    assert synthesis["cor_veredicto"] == CHART_POSITIVE
    # Dividendos is informational for equities; Bancos has Valuation & Rentabilidade as core pillars.
    assert synthesis["categorias_validas"] == 2
    assert set(synthesis["categorias"]) == {"Valuation", "Rentabilidade"}
    assert "Dividendos" in synthesis["informational"]
    assert all(
        category["veredicto"] == "Favorável"
        for category in synthesis["categorias"].values()
    )
    pl_signal = next(
        signal
        for signal in synthesis["pontos_positivos"]
        if signal[0].startswith("P/L ")
    )
    assert pl_signal[0] == "P/L 1 · P100.0 · n=4"
    assert "percentil 100.0" in pl_signal[1]
    roe_signal = next(
        signal
        for signal in synthesis["pontos_positivos"]
        if signal[0].startswith("ROE ")
    )
    assert roe_signal[0] == "ROE 40% · P100.0 · n=4"
    assert "valor 40%" in roe_signal[1]


def test_build_analyst_synthesis_marks_unfavorable_core_categories_weak():
    peers_raw = _sector_peers(
        [4, 3, 2, 1],
        [0.1, 0.2, 0.3, 0.4],
        [0.01, 0.02, 0.03, 0.04],
    )

    synthesis = build_analyst_synthesis(peers_raw, "AAA1", "Bancos", _b3_data())

    assert synthesis["veredicto"] == "FRACO"
    assert synthesis["cor_veredicto"] == CHART_DANGER
    assert synthesis["categorias_validas"] == 2
    assert all(
        category["veredicto"] == "Desfavorável"
        for category in synthesis["categorias"].values()
    )


def test_build_analyst_synthesis_returns_insufficient_without_peers():
    synthesis = build_analyst_synthesis(
        pd.DataFrame(),
        "AAA1",
        "Bancos",
        _b3_data(),
    )

    assert synthesis["veredicto"] == "DADOS INSUFICIENTES"
    assert synthesis["cor_veredicto"] == CHART_MUTED
    assert synthesis["indicadores_validos"] == 0
    assert synthesis["categorias_validas"] == 0


def test_build_analyst_synthesis_requires_two_available_categories():
    peers_raw = pd.DataFrame(
        {
            "PL": [1, 2, 3, 4],
            "PVP": [1, 2, 3, 4],
            "EV_EBITDA": [1, 2, 3, 4],
            "EV_EBIT": [1, 2, 3, 4],
            "PSR": [1, 2, 3, 4],
        },
        index=["AAA1", "BBB1", "CCC1", "DDD1"],
    )
    industrial_b3 = pd.DataFrame(
        {"Ticker": ["AAA1", "BBB1", "CCC1", "DDD1"], "Setor": ["Indústria"] * 4}
    )

    synthesis = build_analyst_synthesis(peers_raw, "AAA1", "Indústria", industrial_b3)

    assert synthesis["veredicto"] == "DADOS INSUFICIENTES"
    assert synthesis["indicadores_validos"] == 5
    assert synthesis["categorias_validas"] == 1
    assert synthesis["categorias"]["Valuation"]["veredicto"] == "Favorável"


def test_build_analyst_synthesis_excludes_indicators_with_fewer_than_three_peers():
    peers_raw = pd.DataFrame(
        {
            "PL": [1, 2, None, None],
            "PVP": [1, 2, 3, None],
            "ROE": [0.1, 0.2, 0.3, 0.4],
            "Div_Yield": [0.01, 0.02, 0.03, 0.04],
        },
        index=["AAA1", "BBB1", "CCC1", "DDD1"],
    )

    synthesis = build_analyst_synthesis(peers_raw, "AAA1", "Bancos", _b3_data())

    # 1 favorable core category (Valuation) + 1 unfavorable (Rentabilidade) -> NEUTRO.
    # Dividendos is informational and does not tip the overall verdict.
    assert synthesis["veredicto"] == "NEUTRO"
    assert synthesis["indicadores_validos"] == 2
    assert synthesis["categorias_validas"] == 2
    assert synthesis["categorias"]["Valuation"] == {
        "percentil": 100.0,
        "veredicto": "Favorável",
        "indicadores_validos": 1,
        "min_peers": 2,
        "low_confidence": True,
        "capped": False,
        "cap_reason": None,
    }
    assert not any(
        label.startswith("P/L ")
        for group in (
            synthesis["pontos_positivos"],
            synthesis["pontos_negativos"],
            synthesis["alertas"],
        )
        for label, _ in group
    )
    assert any(
        label == "P/VP 1 · P100.0 · n=3"
        for label, _ in synthesis["pontos_positivos"]
    )


def test_build_analyst_synthesis_weights_categories_equally():
    peers_raw = _sector_peers(
        [1, 2, 3, 4],
        [0.1, 0.2, 0.3, 0.4],
        [0.02, 0.01, 0.015, 0.03],
    )
    industrial_b3 = pd.DataFrame(
        {"Ticker": ["AAA1", "BBB1", "CCC1", "DDD1"], "Setor": ["Indústria"] * 4}
    )

    synthesis = build_analyst_synthesis(peers_raw, "AAA1", "Indústria", industrial_b3)

    assert synthesis["categorias"] == {
        "Valuation": {
            "percentil": 100.0,
            "veredicto": "Favorável",
            "indicadores_validos": 5,
            "min_peers": 3,
            "low_confidence": True,
            "capped": False,
            "cap_reason": None,
        },
        "Rentabilidade": {
            "percentil": 0.0,
            "veredicto": "Desfavorável",
            "indicadores_validos": 4,
            "min_peers": 3,
            "low_confidence": True,
            "capped": False,
            "cap_reason": None,
        },
    }
    assert synthesis["informational"] == {
        "Dividendos": {
            # DY 2% beats 1% and 1.5% and loses to 3%: (2 + 0) / 3.
            "percentil": 66.7,
            "veredicto": "Neutro",
            "indicadores_validos": 1,
            "min_peers": 3,
            "low_confidence": True,
            "capped": False,
            "cap_reason": None,
        },
    }
    assert synthesis["veredicto"] == "NEUTRO"


STANDARD_DETAIL_HTML = """
<html><body>
<table>
<tr><td>?Papel</td><td>WEGE3</td><td>?Cotação</td><td>87,36</td></tr>
<tr><td>?Tipo</td><td>ON NM</td><td>?Data últ cot</td><td>23/12/2020</td></tr>
<tr><td>?Empresa</td><td>WEG ON NM</td><td>?Min 52 sem</td><td>32,82</td></tr>
<tr><td>?Setor</td><td>Máquinas</td><td>?Max 52 sem</td><td>87,80</td></tr>
<tr><td>?Subsetor</td><td>Motores</td><td>?Vol $ méd (2m)</td><td>2.438.780.000</td></tr>
</table>
<table>
<tr><td>?Valor de mercado</td><td>461.652.000.000</td><td>?Últ balanço processado</td><td>30/09/2020</td></tr>
<tr><td>?Valor da firma</td><td>496.745.000.000</td><td>?Nro. Ações</td><td>5.284.470.000</td></tr>
</table>
<table>
<tr><td>Oscilações</td><td>Oscilações</td><td>Indicadores fundamentalistas</td><td>Indicadores fundamentalistas</td><td>Indicadores fundamentalistas</td><td>Indicadores fundamentalistas</td></tr>
<tr><td>Dia</td><td>0,48%</td><td>?P/L</td><td>29,82</td><td>?LPA</td><td>2,93</td></tr>
<tr><td>Mês</td><td>12,00%</td><td>?P/VP</td><td>2,37</td><td>?VPA</td><td>36,83</td></tr>
<tr><td>30 dias</td><td>22,54%</td><td>?P/EBIT</td><td>5,98</td><td>?Marg. Bruta</td><td>46,7%</td></tr>
<tr><td>12 meses</td><td>70,03%</td><td>?PSR</td><td>2,71</td><td>?Marg. EBIT</td><td>45,3%</td></tr>
<tr><td>2020</td><td>70,30%</td><td>?P/Ativos</td><td>1,02</td><td>?Marg. Líquida</td><td>7,3%</td></tr>
<tr><td>2019</td><td>6,85%</td><td>?Div. Yield</td><td>4,4%</td><td>?ROE</td><td>8,0%</td></tr>
<tr><td>2018</td><td>31,11%</td><td>?EV / EBITDA</td><td>5,30</td><td>?Liquidez Corr</td><td>1,64</td></tr>
<tr><td>2017</td><td>62,56%</td><td>?Cres. Rec (5a)</td><td>17,0%</td><td>?Giro Ativos</td><td>0,38</td></tr>
</table>
<table>
<tr><td>Dados Balanço Patrimonial</td><td>Dados Balanço Patrimonial</td><td>Dados Balanço Patrimonial</td><td>Dados Balanço Patrimonial</td></tr>
<tr><td>?Ativo</td><td>451.140.000.000</td><td>?Dív. Bruta</td><td>84.982.400.000</td></tr>
<tr><td>?Disponibilidades</td><td>49.889.400.000</td><td>?Dív. Líquida</td><td>35.093.000.000</td></tr>
<tr><td>?Ativo Circulante</td><td>98.957.100.000</td><td>?Patrim. Líq</td><td>194.640.000.000</td></tr>
</table>
<table>
<tr><td>Dados demonstrativos de resultados</td><td>Dados demonstrativos de resultados</td><td>Dados demonstrativos de resultados</td><td>Dados demonstrativos de resultados</td></tr>
<tr><td>Últimos 12 meses</td><td>Últimos 12 meses</td><td>Últimos 3 meses</td><td>Últimos 3 meses</td></tr>
<tr><td>?Receita Líquida</td><td>170.609.000.000</td><td>?Receita Líquida</td><td>57.905.700.000</td></tr>
<tr><td>?EBIT</td><td>77.219.600.000</td><td>?EBIT</td><td>31.328.800.000</td></tr>
<tr><td>?Lucro Líquido</td><td>15.480.900.000</td><td>?Lucro Líquido</td><td>15.615.100.000</td></tr>
</table>
</body></html>
"""

BANK_DETAIL_HTML = """
<html><body>
<table>
<tr><td>?Papel</td><td>ITUB4</td><td>?Cotação</td><td>24,50</td></tr>
<tr><td>?Tipo</td><td>PN N1</td><td>?Data últ cot</td><td>31/12/2021</td></tr>
<tr><td>?Empresa</td><td>ITAU UNIBANCO PN N1</td><td>?Min 52 sem</td><td>18,20</td></tr>
<tr><td>?Setor</td><td>Bancos</td><td>?Max 52 sem</td><td>26,10</td></tr>
<tr><td>?Subsetor</td><td>Bancos</td><td>?Vol $ méd (2m)</td><td>1.234.567.000</td></tr>
</table>
<table>
<tr><td>?Valor de mercado</td><td>240.000.000.000</td><td>?Últ balanço processado</td><td>30/09/2021</td></tr>
<tr><td>?Valor da firma</td><td>250.000.000.000</td><td>?Nro. Ações</td><td>9.800.000.000</td></tr>
</table>
<table>
<tr><td>Oscilações</td><td>Oscilações</td><td>Indicadores fundamentalistas</td><td>Indicadores fundamentalistas</td><td>Indicadores fundamentalistas</td><td>Indicadores fundamentalistas</td></tr>
<tr><td>Dia</td><td>0,00%</td><td>?P/L</td><td>8,50</td><td>?LPA</td><td>2,88</td></tr>
<tr><td>Mês</td><td>-1,20%</td><td>?P/VP</td><td>1,20</td><td>?VPA</td><td>20,41</td></tr>
<tr><td>30 dias</td><td>2,00%</td><td>?P/EBIT</td><td>4,10</td><td>?Marg. Bruta</td><td>0,0%</td></tr>
<tr><td>12 meses</td><td>10,00%</td><td>?PSR</td><td>1,50</td><td>?Marg. EBIT</td><td>0,0%</td></tr>
<tr><td>2021</td><td>5,00%</td><td>?P/Ativos</td><td>0,15</td><td>?Marg. Líquida</td><td>0,0%</td></tr>
<tr><td>2020</td><td>-8,00%</td><td>?Div. Yield</td><td>0,0%</td><td>?ROE</td><td>15,0%</td></tr>
<tr><td>2019</td><td>12,00%</td><td>?EV / EBITDA</td><td>-</td><td>?Liquidez Corr</td><td>-</td></tr>
<tr><td>2018</td><td>3,00%</td><td>?Cres. Rec (5a)</td><td>-</td><td>?Giro Ativos</td><td>-</td></tr>
</table>
<table>
<tr><td>Dados Balanço Patrimonial</td><td>Dados Balanço Patrimonial</td><td>Dados Balanço Patrimonial</td><td>Dados Balanço Patrimonial</td></tr>
<tr><td>?Ativo</td><td>2.000.000.000.000</td><td>?Dív. Bruta</td><td></td></tr>
<tr><td>?Disponibilidades</td><td>100.000.000.000</td><td>?Dív. Líquida</td><td>-</td></tr>
<tr><td>?Ativo Circulante</td><td>900.000.000.000</td><td>?Patrim. Líq</td><td>150.000.000.000</td></tr>
</table>
<table>
<tr><td>Dados demonstrativos de resultados</td><td>Dados demonstrativos de resultados</td><td>Dados demonstrativos de resultados</td><td>Dados demonstrativos de resultados</td></tr>
<tr><td>Últimos 12 meses</td><td>Últimos 12 meses</td><td>Últimos 3 meses</td><td>Últimos 3 meses</td></tr>
<tr><td>?Receita Líquida</td><td>200.000.000.000</td><td>?Receita Líquida</td><td>55.000.000.000</td></tr>
<tr><td>?EBIT</td><td>-</td><td>?EBIT</td><td>10.000.000.000</td></tr>
<tr><td>?Lucro Líquido</td><td>30.000.000.000</td><td>?Lucro Líquido</td><td>8.000.000.000</td></tr>
</table>
</body></html>
"""

MALFORMED_DETAIL_HTML = """
<html><body>
<table><tr><td>?Papel</td><td>WEGE3</td></tr></table>
<table><tr><td>?Valor de mercado</td><td>1</td></tr></table>
</body></html>
"""


def _detail_html(ticker):
    return STANDARD_DETAIL_HTML.replace("WEGE3", ticker)


def _pinned_detail(monkeypatch, html, ticker):
    """Run the pinned fundamentus==0.2.0 parser over the fixture without network."""
    import contextlib

    import fundamentus.detalhes as detalhes

    monkeypatch.setattr(detalhes.requests_cache, "enabled", lambda: contextlib.nullcontext())
    monkeypatch.setattr(
        detalhes.requests,
        "get",
        lambda url, **kwargs: SimpleNamespace(text=html, from_cache=True),
    )
    return detalhes.get_detalhes_papel(ticker)


def _clear_detail_caches():
    home_data.get_fundamentus_detail.clear(include_l2=True)


@pytest.mark.parametrize(
    ("html", "ticker"),
    [(STANDARD_DETAIL_HTML, "WEGE3"), (BANK_DETAIL_HTML, "ITUB4")],
)
def test_detail_parser_matches_pinned_fundamentus_0_2_0(monkeypatch, html, ticker):
    expected = _pinned_detail(monkeypatch, html, ticker)

    parsed = home_data._parse_detail_html(html, ticker)

    pd.testing.assert_frame_equal(parsed, expected)


def test_detail_parser_public_pandas_fallback(monkeypatch):
    expected = _pinned_detail(monkeypatch, BANK_DETAIL_HTML, "ITUB4")
    monkeypatch.setattr(pd, "__version__", "future")
    pd.testing.assert_frame_equal(home_data._parse_detail_html(BANK_DETAIL_HTML, "ITUB4"), expected)


def test_detail_parser_rejects_truncated_income_statement():
    prefix, _ = STANDARD_DETAIL_HTML.rsplit("<table>", 1)
    truncated = prefix + "<table><tr><td>DRE</td><td>1</td><td>2</td><td>3</td></tr></table></body></html>"
    assert home_data._parse_detail_html(truncated, "WEGE3") is None


def test_detail_parser_rejects_malformed_html(monkeypatch):
    assert _pinned_detail(monkeypatch, MALFORMED_DETAIL_HTML, "WEGE3") is None
    assert home_data._parse_detail_html(MALFORMED_DETAIL_HTML, "WEGE3") is None


def test_detail_fetch_uses_pooled_transport_with_timeout_and_no_request_lock(monkeypatch):
    _clear_detail_caches()
    observed = {}

    def fake_get(url, **kwargs):
        observed.update(url=url, **kwargs)
        return SimpleNamespace(text=_detail_html("TIME3"))

    monkeypatch.setattr(home_data.http_client, "http_get", fake_get)

    frame = home_data.get_fundamentus_detail("TIME3")

    assert not frame.empty
    assert observed == {
        "url": home_data.FUNDAMENTUS_DETAIL_URL,
        "params": {"papel": "TIME3"},
        "headers": home_data.FUNDAMENTUS_DETAIL_HEADERS,
        "http2": False,
        "timeout": 20,
    }
    assert home_data.FUNDAMENTUS_TIMEOUT_SECONDS == 20
    assert not hasattr(home_data, "FUNDAMENTUS_REQUEST_LOCK")
    _clear_detail_caches()


def test_detail_fetches_are_capped_at_four_process_wide(monkeypatch):
    _clear_detail_caches()
    lock = threading.Lock()
    release = threading.Event()
    four_running = threading.Event()
    state = {"in_flight": 0, "peak": 0}

    def fake_get(url, **kwargs):
        ticker = kwargs["params"]["papel"]
        with lock:
            state["in_flight"] += 1
            state["peak"] = max(state["peak"], state["in_flight"])
            if state["in_flight"] == 4:
                four_running.set()
        assert release.wait(10)
        with lock:
            state["in_flight"] -= 1
        return SimpleNamespace(text=_detail_html(ticker))

    monkeypatch.setattr(home_data.http_client, "http_get", fake_get)
    selections = [
        ("AAAA3", "BBBB3", "CCCC3", "DDDD3"),
        ("EEEE3", "FFFF3", "GGGG3", "HHHH3"),
    ]
    workers = [
        threading.Thread(target=home_data.get_fundamentus_data, args=(selection,))
        for selection in selections
    ]
    for worker in workers:
        worker.start()
    try:
        assert four_running.wait(10), "four detail GETs should run concurrently"
        assert state["peak"] == 4
    finally:
        release.set()
        for worker in workers:
            worker.join(10)
    assert state["peak"] == 4, "a fifth detail GET must wait for a semaphore slot"
    assert not any(worker.is_alive() for worker in workers)
    _clear_detail_caches()


def test_detail_fetch_retries_a_failed_ticker_once(monkeypatch):
    _clear_detail_caches()
    attempts = []

    def flaky_get(url, **kwargs):
        ticker = kwargs["params"]["papel"]
        attempts.append(ticker)
        if attempts.count(ticker) == 1:
            raise requests.ConnectionError("temporary")
        return SimpleNamespace(text=_detail_html(ticker))

    monkeypatch.setattr(home_data.http_client, "http_get", flaky_get)

    frame = home_data.get_fundamentus_detail("RETRY3")

    assert attempts == ["RETRY3", "RETRY3"]
    assert not frame.empty
    _clear_detail_caches()


def test_detail_fetch_does_not_retry_a_permanent_http_error(monkeypatch):
    _clear_detail_caches()
    attempts = []

    def not_found(url, **kwargs):
        attempts.append(kwargs["params"]["papel"])
        raise requests.HTTPError("404", response=SimpleNamespace(status_code=404))

    monkeypatch.setattr(home_data.http_client, "http_get", not_found)

    assert home_data.get_fundamentus_detail("MISS3").empty
    assert attempts == ["MISS3"]
    _clear_detail_caches()


def test_detail_fetch_honors_429_retry_after(monkeypatch):
    _clear_detail_caches()
    attempts = []
    sleeps = []

    def rate_limited(url, **kwargs):
        ticker = kwargs["params"]["papel"]
        attempts.append(ticker)
        if len(attempts) == 1:
            raise requests.HTTPError(
                "429",
                response=SimpleNamespace(status_code=429, headers={"Retry-After": "1"}),
            )
        return SimpleNamespace(text=_detail_html(ticker))

    monkeypatch.setattr(home_data.http_client, "http_get", rate_limited)
    monkeypatch.setattr(home_data.time, "sleep", lambda seconds: sleeps.append(seconds))

    frame = home_data.get_fundamentus_detail("RATE3")

    assert attempts == ["RATE3", "RATE3"]
    assert sleeps == [1], "a short Retry-After is slept once before the single retry"
    assert not frame.empty
    _clear_detail_caches()


def test_detail_fetch_retries_missing_retry_after_once(monkeypatch):
    _clear_detail_caches()
    attempts = []
    sleeps = []

    def rate_limited(url, **kwargs):
        ticker = kwargs["params"]["papel"]
        attempts.append(ticker)
        if len(attempts) == 1:
            raise requests.HTTPError(
                "429",
                response=SimpleNamespace(status_code=429, headers={}),
            )
        return SimpleNamespace(text=_detail_html(ticker))

    monkeypatch.setattr(home_data.http_client, "http_get", rate_limited)
    monkeypatch.setattr(home_data.time, "sleep", lambda seconds: sleeps.append(seconds))

    frame = home_data.get_fundamentus_detail("RATE3")

    assert attempts == ["RATE3", "RATE3"]
    assert sleeps == [1], "missing Retry-After waits one second before retrying once"
    assert not frame.empty
    _clear_detail_caches()


def test_detail_fetch_skips_retry_when_retry_after_exceeds_cap(monkeypatch):
    _clear_detail_caches()
    attempts = []
    sleeps = []

    def rate_limited(url, **kwargs):
        attempts.append(kwargs["params"]["papel"])
        raise requests.HTTPError(
            "429",
            response=SimpleNamespace(status_code=429, headers={"Retry-After": "30"}),
        )

    monkeypatch.setattr(home_data.http_client, "http_get", rate_limited)
    monkeypatch.setattr(home_data.time, "sleep", lambda seconds: sleeps.append(seconds))

    assert home_data.get_fundamentus_detail("RATE3").empty
    assert attempts == ["RATE3"], "a long Retry-After must not be retried immediately"
    assert sleeps == []
    _clear_detail_caches()


def test_concurrent_callers_for_one_ticker_share_a_single_fetch(monkeypatch):
    _clear_detail_caches()
    calls = []
    entered = threading.Event()
    release = threading.Event()

    def blocking_get(url, **kwargs):
        calls.append(kwargs["params"]["papel"])
        entered.set()
        assert release.wait(10)
        return SimpleNamespace(text=_detail_html("SINGLE3"))

    monkeypatch.setattr(home_data.http_client, "http_get", blocking_get)
    results = []
    workers = [
        threading.Thread(target=lambda: results.append(home_data.get_fundamentus_detail("SINGLE3")))
        for _ in range(2)
    ]
    workers[0].start()
    assert entered.wait(10)
    workers[1].start()
    release.set()
    for worker in workers:
        worker.join(10)

    assert calls == ["SINGLE3"]
    assert len(results) == 2 and all(not frame.empty for frame in results)
    _clear_detail_caches()


def test_detail_fetch_failure_is_isolated_and_not_cached(monkeypatch):
    _clear_detail_caches()
    attempts = []

    def failing_get(url, **kwargs):
        attempts.append(kwargs["params"]["papel"])
        raise requests.Timeout("fundamentus não respondeu")

    monkeypatch.setattr(home_data.http_client, "http_get", failing_get)

    assert home_data.get_fundamentus_detail("FAIL3").empty
    assert attempts == ["FAIL3", "FAIL3"], "one retry, then give up"
    assert home_data.get_fundamentus_detail.peek("FAIL3") is None
    _clear_detail_caches()


def test_overlapping_selection_fetches_only_the_uncached_ticker(monkeypatch):
    _clear_detail_caches()
    calls = []

    def fake_get(url, **kwargs):
        ticker = kwargs["params"]["papel"]
        calls.append(ticker)
        return SimpleNamespace(text=_detail_html(ticker))

    monkeypatch.setattr(home_data.http_client, "http_get", fake_get)
    first = ["AAAA3", "BBBB3", "CCCC3", "DDDD3", "EEEE3", "FFFF3", "GGGG3", "HHHH3"]
    home_data.get_fundamentus_data(first)
    calls.clear()

    second = first[:7] + ["IIII3"]
    result = home_data.get_fundamentus_data(second)

    assert calls == ["IIII3"]
    assert list(result.index) == second, "requested order is preserved"
    _clear_detail_caches()


def test_detail_cache_key_is_canonical_uppercase(monkeypatch):
    _clear_detail_caches()
    calls = []

    def fake_get(url, **kwargs):
        ticker = kwargs["params"]["papel"]
        calls.append(ticker)
        return SimpleNamespace(text=_detail_html(ticker))

    monkeypatch.setattr(home_data.http_client, "http_get", fake_get)

    home_data.get_fundamentus_data(["wege3"])
    home_data.get_fundamentus_data(["WEGE3"])
    home_data.get_fundamentus_data(["wege3.sa"])

    assert calls == ["WEGE3"]
    _clear_detail_caches()


def test_warm_fundamentus_detail_skips_fresh_and_fetches_stale_without_swr(monkeypatch):
    _clear_detail_caches()
    calls = []

    def fake_get(url, **kwargs):
        ticker = kwargs["params"]["papel"]
        calls.append(ticker)
        return SimpleNamespace(text=_detail_html(ticker))

    monkeypatch.setattr(home_data.http_client, "http_get", fake_get)

    assert home_data.warm_fundamentus_detail("wege3.sa") is True
    assert calls == ["WEGE3"], "warmup must canonicalize before fetching"
    assert home_data.warm_fundamentus_detail("WEGE3") is False
    assert calls == ["WEGE3"], "a fresh entry must not be fetched again"

    # Simulate an entry that is still serveable but past its TTL.
    home_data.get_fundamentus_detail.clear()
    home_data.get_fundamentus_detail.seed(
        pd.DataFrame({"old": [1]}, index=["WEGE3"]),
        fetched_at=time.time() - home_data.FUNDAMENTUS_DETAIL_TTL - 10,
        args=("WEGE3",),
    )
    started, release = threading.Event(), threading.Event()

    def blocking_get(url, **kwargs):
        calls.append(kwargs["params"]["papel"])
        started.set()
        assert release.wait(10)
        return SimpleNamespace(text=_detail_html(kwargs["params"]["papel"]))

    monkeypatch.setattr(home_data.http_client, "http_get", blocking_get)
    outcome = {}
    worker = threading.Thread(
        target=lambda: outcome.setdefault("warmed", home_data.warm_fundamentus_detail("WEGE3"))
    )
    worker.start()
    assert started.wait(10)
    assert worker.is_alive(), "warmup must fetch synchronously instead of returning stale via SWR"
    release.set()
    worker.join(10)

    assert outcome["warmed"] is True
    warmed_frame, fetched_at = home_data.get_fundamentus_detail.peek("WEGE3")
    assert "old" not in warmed_frame.columns
    assert time.time() - fetched_at < home_data.FUNDAMENTUS_DETAIL_TTL
    _clear_detail_caches()


def test_batch_fetch_stops_writing_selection_keyed_fund_entries(monkeypatch):
    _clear_detail_caches()
    writes = []
    monkeypatch.setattr(home_data._db, "cache_set", lambda key, value: writes.append(key))
    monkeypatch.setattr(
        home_data.http_client,
        "http_get",
        lambda url, **kwargs: SimpleNamespace(text=_detail_html(kwargs["params"]["papel"])),
    )

    home_data.get_fundamentus_data(["AAAA3", "BBBB3"])

    assert writes == []
    _clear_detail_caches()


def test_duplicate_tickers_are_fetched_once_and_concatenated_in_order(monkeypatch):
    _clear_detail_caches()
    calls = []

    def fake_get(url, **kwargs):
        ticker = kwargs["params"]["papel"]
        calls.append(ticker)
        return SimpleNamespace(text=_detail_html(ticker))

    monkeypatch.setattr(home_data.http_client, "http_get", fake_get)

    result = home_data.get_fundamentus_data(["BBB3", "AAAA3", "BBB3"])

    assert calls == ["BBB3", "AAAA3"]
    assert list(result.index) == ["BBB3", "AAAA3", "BBB3"]
    _clear_detail_caches()


def test_partial_failure_preserves_successful_sibling_entries(monkeypatch):
    _clear_detail_caches()
    served = {"AAAA3": True, "BBB3": False, "CCC3": True}
    calls = []

    def fake_get(url, **kwargs):
        ticker = kwargs["params"]["papel"]
        calls.append(ticker)
        if not served[ticker]:
            raise requests.ConnectionError("boom")
        return SimpleNamespace(text=_detail_html(ticker))

    monkeypatch.setattr(home_data.http_client, "http_get", fake_get)

    result = home_data.get_fundamentus_data(["AAAA3", "BBB3", "CCC3"])

    assert list(result.index) == ["AAAA3", "CCC3"]
    assert calls.count("BBB3") == 2
    served["BBB3"] = True
    calls.clear()
    # Repeating the same selection must revalidate only the failed ticker: the
    # selection-level batch itself is never cached.
    retried = home_data.get_fundamentus_data(["AAAA3", "BBB3", "CCC3"])
    assert calls == ["BBB3"], "successful siblings must stay cached after a partial failure"
    assert list(retried.index) == ["AAAA3", "BBB3", "CCC3"]
    _clear_detail_caches()


def test_detail_cache_hydrates_from_l2_after_l1_clear(monkeypatch, tmp_path):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    _clear_detail_caches()
    calls = []

    def fake_get(url, **kwargs):
        ticker = kwargs["params"]["papel"]
        calls.append(ticker)
        return SimpleNamespace(text=_detail_html(ticker))

    monkeypatch.setattr(home_data.http_client, "http_get", fake_get)
    first = home_data.get_fundamentus_detail("L2DET3")
    fetched_at = home_data.get_fundamentus_detail.freshness("L2DET3")["fetched_at"]
    home_data.get_fundamentus_detail.clear()  # L1 only: a new process' empty memory

    second = home_data.get_fundamentus_detail("L2DET3")

    assert calls == ["L2DET3"], "L2 must answer without an upstream call"
    pd.testing.assert_frame_equal(first, second)
    assert home_data.get_fundamentus_detail.freshness("L2DET3")["fetched_at"] == fetched_at
    _clear_detail_caches()


def test_clear_fundamentus_cache_clears_detail_and_legacy_fund_keys(monkeypatch):
    prefixes = []
    monkeypatch.setattr(home_data._db, "cache_clear_prefix", lambda prefix: prefixes.append(prefix) or 3)
    home_data.get_fundamentus_detail.seed(
        pd.DataFrame({"Papel": ["WEGE3"]}, index=["WEGE3"]),
        fetched_at=time.time(),
        args=("WEGE3",),
    )

    removed = home_data.clear_fundamentus_cache()

    assert removed == 3
    assert prefixes == ["fund_"]
    assert home_data.get_fundamentus_detail.peek("WEGE3") is None


def test_in_flight_detail_fetch_cannot_repopulate_cache_after_clear(monkeypatch, tmp_path):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    _clear_detail_caches()
    monkeypatch.setattr(home_data._db, "cache_clear_prefix", lambda prefix: 0)
    started, release = threading.Event(), threading.Event()
    calls = []

    def blocking_get(url, **kwargs):
        ticker = kwargs["params"]["papel"]
        calls.append(ticker)
        started.set()
        assert release.wait(10)
        return SimpleNamespace(text=_detail_html(ticker))

    monkeypatch.setattr(home_data.http_client, "http_get", blocking_get)
    outcome = {}
    worker = threading.Thread(
        target=lambda: outcome.setdefault("frame", home_data.get_fundamentus_detail("EPOCH3"))
    )
    worker.start()
    assert started.wait(10)

    home_data.clear_fundamentus_cache()
    release.set()
    worker.join(10)

    assert outcome["frame"].empty
    assert home_data.get_fundamentus_detail.peek("EPOCH3") is None

    # L2 must be empty too: with L1 cleared and a failing provider, no stale
    # pre-invalidation frame may be hydrated from disk.
    home_data.get_fundamentus_detail.clear()

    def failing_get(url, **kwargs):
        calls.append(kwargs["params"]["papel"])
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(home_data.http_client, "http_get", failing_get)
    assert home_data.get_fundamentus_detail("EPOCH3").empty
    assert calls.count("EPOCH3") == 3  # the discarded fetch plus one retried pair
    _clear_detail_caches()


def test_sector_peers_empty_frame_is_not_cached(monkeypatch):
    home_data.get_sector_peers.clear(include_l2=True)
    calls = []

    def empty_market():
        calls.append(None)
        return pd.DataFrame()

    monkeypatch.setattr(home_data, "get_full_market_data", empty_market)

    first = home_data.get_sector_peers()
    assert home_data.get_sector_peers.peek() is None, "an empty peer frame is a failure, not a cached snapshot"
    second = home_data.get_sector_peers()

    assert first.empty and second.empty
    assert len(calls) >= 2
    assert home_data.get_sector_peers.peek() is None
    home_data.get_sector_peers.clear(include_l2=True)
