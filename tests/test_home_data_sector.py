"""Regression tests for sector-relative ranking: midrank percentiles, zero yield,
negative equity, share-class deduplication and trimmed sector means."""

from itertools import product

import pandas as pd
import pytest

from utils import home_data
from utils.home_data import build_analyst_synthesis, compute_sector_ranking


def _b3(rows):
    return pd.DataFrame(rows, columns=["Ticker", "Setor"])


def _bancos(*tickers):
    return _b3([(ticker, "Bancos") for ticker in tickers])


def _row(ranking, name):
    return ranking[ranking["Múltiplo"] == name].iloc[0]


def _names(ranking):
    return set() if ranking.empty else set(ranking["Múltiplo"])


def _distinct_tickers(count):
    """Tickers whose roots (letters before the class digit) are all distinct."""
    letters = [a + b for a, b in product("ABCDEFGHIJKLMNOPQRSTUVWXYZ", repeat=2)]
    return [f"{prefix}Q3" for prefix in letters[:count]]


# 1. Percentile ceiling: the ticker is excluded from its own denominator and
#    the best peer-relative value reaches 100.


def test_best_in_sector_reaches_100_with_minimum_observations():
    peers_raw = pd.DataFrame({"PL": ["5", "10", "20"]}, index=["AAA1", "BBB1", "CCC1"])

    ranking = compute_sector_ranking(peers_raw, "AAA1", "Bancos", _bancos("AAA1", "BBB1", "CCC1"))

    row = _row(ranking, "P/L")
    assert row["Peers (n)"] == 3
    assert row["Percentil"] == 100.0
    assert row["Veredicto"] == "Favorável"


def test_ties_count_as_half_against_peers_only():
    # Ticker 10 vs peers 10 (tie) and 20 (beaten): (1 + 0.5 * 1) / 2 peers.
    peers_raw = pd.DataFrame({"PL": ["10", "10", "20"]}, index=["AAA1", "BBB1", "CCC1"])

    ranking = compute_sector_ranking(peers_raw, "AAA1", "Bancos", _bancos("AAA1", "BBB1", "CCC1"))

    row = _row(ranking, "P/L")
    assert row["Peers (n)"] == 3
    assert row["Percentil"] == 75.0


def test_higher_is_better_best_in_sector_reaches_100_in_synthesis():
    peers_raw = pd.DataFrame(
        {"PL": ["5", "10", "20"], "ROE": ["30", "10", "5"], "Div_Yield": ["9", "3", "1"]},
        index=["AAA1", "BBB1", "CCC1"],
    )

    synthesis = build_analyst_synthesis(peers_raw, "AAA1", "Bancos", _bancos("AAA1", "BBB1", "CCC1"))

    assert synthesis["categorias"]["Valuation"]["percentil"] == 100.0
    assert synthesis["categorias"]["Rentabilidade"]["percentil"] == 100.0
    assert synthesis["categorias"]["Valuation"]["veredicto"] == "Favorável"
    assert synthesis["indicadores_validos"] == 3


# 2. Dividend yield of zero is a real observation; other multiples keep 0 -> NA.


def test_zero_dividend_yield_stays_in_distribution():
    peers_raw = pd.DataFrame(
        {"Div_Yield": ["5", "0", "2", "3"]}, index=["AAA1", "BBB1", "CCC1", "DDD1"]
    )

    ranking = compute_sector_ranking(
        peers_raw, "AAA1", "Bancos", _bancos("AAA1", "BBB1", "CCC1", "DDD1")
    )

    row = _row(ranking, "Div. Yield (%)")
    # The non-payer BBB1 is a peer: 3 of 3 peers are beaten by the 5% yield.
    assert row["Peers (n)"] == 4
    assert row["Percentil"] == 100.0


def test_zero_dividend_yield_ticker_is_ranked_not_dropped():
    peers_raw = pd.DataFrame(
        {"Div_Yield": ["5,00%", "0,00%", "2,00%", "3,00%"]},
        index=["AAA1", "BBB1", "CCC1", "DDD1"],
    )

    ranking = compute_sector_ranking(
        peers_raw, "BBB1", "Bancos", _bancos("AAA1", "BBB1", "CCC1", "DDD1")
    )

    row = _row(ranking, "Div. Yield (%)")
    assert row["Valor"] == 0.0
    assert row["Peers (n)"] == 4
    assert row["Percentil"] == 0.0


def test_zero_still_means_not_applicable_for_other_multiples():
    peers_raw = pd.DataFrame(
        {"PL": ["0", "10", "15", "20"], "Div_Yield": ["0", "1", "2", "3"]},
        index=["AAA1", "BBB1", "CCC1", "DDD1"],
    )

    ranking = compute_sector_ranking(
        peers_raw, "BBB1", "Bancos", _bancos("AAA1", "BBB1", "CCC1", "DDD1")
    )

    assert _row(ranking, "P/L")["Peers (n)"] == 3
    assert _row(ranking, "Div. Yield (%)")["Peers (n)"] == 4


# 3. Negative equity: P/VP and ROE are not meaningful for the ticker or peers.


def _telecom():
    return _b3(
        [
            ("OIBR3", "Telecom"),
            ("TELB4", "Telecom"),
            ("VIVT3", "Telecom"),
            ("TIMS3", "Telecom"),
            ("BRIT3", "Telecom"),
        ]
    )


TELECOM_TICKERS = ["OIBR3", "TELB4", "VIVT3", "TIMS3", "BRIT3"]


def test_negative_equity_ticker_has_no_roe_or_pvp():
    peers_raw = pd.DataFrame(
        {
            "ROE": ["69", "20", "15", "40", "5"],
            "PVP": ["-1,5", "1,2", "2", "-0,5", "1"],
            "Patrim_Liq": ["-52700000000", "5000", "9000", "-100", "3000"],
        },
        index=TELECOM_TICKERS,
    )

    ranking = compute_sector_ranking(peers_raw, "OIBR3", "Telecom", _telecom())

    assert "ROE (%)" not in _names(ranking)
    assert "P/VP" not in _names(ranking)


def test_negative_equity_peers_are_excluded_from_roe_and_pvp_distributions():
    peers_raw = pd.DataFrame(
        {
            "ROE": ["69", "20", "15", "40", "5"],
            "PVP": ["-1,5", "1,2", "2", "-0,5", "1"],
            "Patrim_Liq": ["-52700000000", "5000", "9000", "-100", "3000"],
        },
        index=TELECOM_TICKERS,
    )

    ranking = compute_sector_ranking(peers_raw, "TELB4", "Telecom", _telecom())

    # OIBR3 (ROE 69) and TIMS3 (ROE 40) have negative equity and drop out.
    # Only VIVT3 (15) and BRIT3 (5) remain; TELB4's 20 beats both.
    roe = _row(ranking, "ROE (%)")
    assert roe["Peers (n)"] == 3
    assert roe["Percentil"] == 100.0

    pvp = _row(ranking, "P/VP")
    # Peers with positive equity: VIVT3 (2.0, beaten by 1.2) and BRIT3 (1.0).
    assert pvp["Peers (n)"] == 3
    assert pvp["Percentil"] == 50.0


def test_negative_patrimonio_liquido_nulls_roe_even_without_pvp():
    peers_raw = pd.DataFrame(
        {"ROE": ["69", "15"], "PVP": [None, "2"], "Patrim_Liq": ["-100", "9000"]},
        index=["OIBR3", "VIVT3"],
    )
    b3 = _b3([("OIBR3", "Telecom"), ("VIVT3", "Telecom")])

    ranking = compute_sector_ranking(peers_raw, "OIBR3", "Telecom", b3)

    # OIBR3's only usable value was ROE, which is now null, so no row is left.
    assert ranking.empty


# 4. Share classes count once per issuer: the most liquid class represents it,
#    and the ticker's own issuer is not a peer.


def test_share_classes_collapse_to_most_liquid_representative():
    peers_raw = pd.DataFrame(
        {
            "PL": ["10", "1", "4", "6", "20"],
            "Liq_2meses": ["1000", "9000", "100", "500", "300"],
        },
        index=["AAA1", "AAA4", "BBB3", "BBB4", "CCC1"],
    )

    ranking = compute_sector_ranking(
        peers_raw, "AAA1", "Bancos", _bancos("AAA1", "AAA4", "BBB3", "BBB4", "CCC1")
    )

    row = _row(ranking, "P/L")
    # AAA4 is the ticker's own issuer and BBB3 loses to BBB4 on liquidity.
    # Observations: AAA1 (ticker), BBB4 (6), CCC1 (20).
    assert row["Peers (n)"] == 3
    assert row["Percentil"] == 50.0
    assert row["Mediana Setor"] == 10.0
    assert row["Média Setor"] == 12.0


def test_share_class_without_liquidity_column_keeps_first_listed_class():
    peers_raw = pd.DataFrame(
        {"PL": ["10", "4", "6", "20"]}, index=["AAA1", "BBB3", "BBB4", "CCC1"]
    )

    ranking = compute_sector_ranking(
        peers_raw, "AAA1", "Bancos", _bancos("AAA1", "BBB3", "BBB4", "CCC1")
    )

    row = _row(ranking, "P/L")
    assert row["Peers (n)"] == 3
    assert row["Média Setor"] == 11.33  # mean of 10, 4 (BBB3), 20


def test_ticker_own_issuer_is_not_a_peer_even_when_more_liquid():
    peers_raw = pd.DataFrame(
        {"PL": ["10", "1", "30"], "Liq_2meses": ["100", "9000", "100"]},
        index=["AAA3", "AAA4", "CCC1"],
    )

    ranking = compute_sector_ranking(peers_raw, "AAA3", "Bancos", _bancos("AAA3", "AAA4", "CCC1"))

    row = _row(ranking, "P/L")
    # Only CCC1 is a peer. AAA4 (P/L 1) would have made the ticker look expensive.
    assert row["Peers (n)"] == 2
    assert row["Percentil"] == 100.0


def test_get_sector_peers_carries_liquidity_and_equity_columns(monkeypatch):
    raw = pd.DataFrame(
        {
            "P/L": ["10"],
            "Liq.2meses": ["1.000.000"],
            "Patrim. Líq": ["-5.000"],
        },
        index=["AAA3"],
    )
    monkeypatch.setattr(home_data, "get_full_market_data", lambda: raw)

    # Bypass the process cache to exercise the renaming directly.
    peers = home_data.get_sector_peers.__wrapped__()

    assert {"PL", "Liq_2meses", "Patrim_Liq"}.issubset(peers.columns)
    assert peers.loc["AAA3", "Liq_2meses"] == "1.000.000"


# 5. Trimmed sector mean: outliers do not dominate, output names are unchanged.


def test_sector_mean_is_trimmed_and_median_unchanged():
    tickers = _distinct_tickers(12)
    ticker, peers = tickers[0], tickers[1:]
    # Ticker 5 among 12 observations; outliers -100 and 1000 are trimmed (10% each side).
    values = [-100, 1, 2, 2, 3, 4, 7, 8, 9, 1000, 6]
    peers_raw = pd.DataFrame(
        {"Marg_EBIT": [str(v) for v in [5] + values]},
        index=[ticker] + peers,
    )
    b3 = _bancos(*([ticker] + peers))

    ranking = compute_sector_ranking(peers_raw, ticker, "Bancos", b3)

    row = _row(ranking, "Margem EBIT (%)")
    assert row["Peers (n)"] == 12
    # Sorted observations: -100 1 2 2 3 4 5 6 7 8 9 1000; trimmed 10 middle values.
    assert row["Média Setor"] == 4.7
    assert row["Mediana Setor"] == 4.5
    assert list(ranking.columns) == [
        "Categoria",
        "Múltiplo",
        "Valor",
        "Mediana Setor",
        "Média Setor",
        "Peers (n)",
        "Percentil",
        "Veredicto",
    ]


def test_small_sector_mean_is_not_trimmed():
    peers_raw = pd.DataFrame({"Marg_EBIT": ["1", "2", "3", "100"]}, index=["AAA1", "BBB1", "CCC1", "DDD1"])

    ranking = compute_sector_ranking(
        peers_raw, "AAA1", "Bancos", _bancos("AAA1", "BBB1", "CCC1", "DDD1")
    )

    # With fewer than 10 observations trim_mean removes nothing: (1 + 2 + 3 + 100) / 4.
    assert _row(ranking, "Margem EBIT (%)")["Média Setor"] == 26.5


@pytest.mark.parametrize("ticker", ["TAEE11", "TAEE3", "TAEE4"])
def test_issuer_key_groups_share_classes_by_root(ticker):
    assert home_data._issuer_of(ticker) == "TAEE"


# 6. Sector abstention: zero comparable sector issuers never falls back to all-market.


def _mixed_sector_universe():
    return _b3(
        [
            ("SOLO3", "Nicho"),
            ("SOLO4", "Nicho"),
            ("SIDA3", "Siderurgia"),
            ("SIDB3", "Siderurgia"),
            ("SIDC3", "Siderurgia"),
            ("BNCA3", "Bancos"),
            ("BNCB3", "Bancos"),
            ("BNCC3", "Bancos"),
            ("BNCD3", "Bancos"),
        ]
    )


def test_sole_sector_issuer_abstains_instead_of_falling_back_to_other_sectors():
    b3 = _mixed_sector_universe()
    peers_raw = pd.DataFrame(
        {
            "PL": ["5", "4", "8", "10", "12", "15", "20", "25", "30"],
            "ROE": ["30", "31", "15", "12", "10", "8", "6", "5", "4"],
            "Div_Yield": ["9", "9", "5", "4", "3", "2", "1", "1", "0"],
            "Liq_2meses": ["1000", "9000", "500", "500", "500", "5000", "5000", "5000", "5000"],
        },
        index=b3["Ticker"],
    )

    ranking = compute_sector_ranking(peers_raw, "SOLO3", "Nicho", b3)
    synthesis = build_analyst_synthesis(peers_raw, "SOLO3", "Nicho", b3, ranking=ranking)

    assert ranking.empty
    assert synthesis["veredicto"] == "DADOS INSUFICIENTES"
    assert synthesis["indicadores_validos"] == 0
    assert synthesis["categorias_validas"] == 0
    assert synthesis["categorias"] == {}
    assert synthesis["pontos_positivos"] == []
    assert synthesis["pontos_negativos"] == []
    assert synthesis["alertas"] == []


def test_mixed_sector_abstains_per_indicator_without_peers_while_preserving_genuine_sector_peers():
    b3 = _mixed_sector_universe()
    # Siderurgia has 3 distinct issuers (SIDA3, SIDB3, SIDC3):
    # - PL: SIDB3 is 0 (N/A) and SIDC3 is missing, leaving 0 comparable sector peers
    #   even though Bancos has 4 valid PL issuers.
    # - ROE & Div_Yield: SIDB3 and SIDC3 are valid peers, meeting the 3-observation minimum.
    peers_raw = pd.DataFrame(
        {
            "PL": ["5", "4", "6", "0", None, "15", "20", "25", "30"],
            "ROE": ["30", "31", "24", "16", "8", "50", "60", "70", "80"],
            "Div_Yield": ["9", "9", "8", "4", "2", "20", "25", "30", "35"],
        },
        index=b3["Ticker"],
    )

    ranking = compute_sector_ranking(peers_raw, "SIDA3", "Siderurgia", b3)
    synthesis = build_analyst_synthesis(peers_raw, "SIDA3", "Siderurgia", b3, ranking=ranking)

    assert _names(ranking) == {"ROE (%)", "Div. Yield (%)"}
    roe = _row(ranking, "ROE (%)")
    dy = _row(ranking, "Div. Yield (%)")
    assert roe["Peers (n)"] == 3
    assert roe["Percentil"] == 100.0
    assert roe["Mediana Setor"] == 16.0
    assert dy["Peers (n)"] == 3
    assert dy["Percentil"] == 100.0
    assert dy["Mediana Setor"] == 4.0

    assert set(synthesis["categorias"]) == {"Rentabilidade", "Yield"}
    assert "Valuation" not in synthesis["categorias"]
    assert synthesis["indicadores_validos"] == 2
    assert synthesis["categorias_validas"] == 2
    assert synthesis["veredicto"] == "ATRATIVO"


def test_same_sector_control_preserves_three_observation_ranking_in_mixed_market():
    b3 = _mixed_sector_universe()
    # Control: SIDB3 and SIDC3 also report PL, so Siderurgia has 2 genuine peer issuers (n=3)
    # on all three multiples; Bancos outliers must not affect Siderurgia stats.
    peers_raw = pd.DataFrame(
        {
            "PL": ["5", "4", "6", "10", "14", "100", "120", "140", "160"],
            "ROE": ["30", "31", "24", "16", "8", "50", "60", "70", "80"],
            "Div_Yield": ["9", "9", "8", "4", "2", "20", "25", "30", "35"],
        },
        index=b3["Ticker"],
    )

    ranking = compute_sector_ranking(peers_raw, "SIDA3", "Siderurgia", b3)
    synthesis = build_analyst_synthesis(peers_raw, "SIDA3", "Siderurgia", b3, ranking=ranking)

    assert _names(ranking) == {"P/L", "ROE (%)", "Div. Yield (%)"}
    pl = _row(ranking, "P/L")
    assert pl["Peers (n)"] == 3
    assert pl["Percentil"] == 100.0
    assert pl["Mediana Setor"] == 10.0
    assert pl["Média Setor"] == 10.0
    assert set(synthesis["categorias"]) == {"Valuation", "Rentabilidade", "Yield"}
    assert synthesis["indicadores_validos"] == 3
    assert synthesis["categorias_validas"] == 3
    assert synthesis["veredicto"] == "ATRATIVO"


# 7. Peer integrity: distinct tickers with identical metrics, same-sector
#    representative selection, deterministic tie-breaking, and unrounded bands.


def test_get_sector_peers_preserves_distinct_tickers_with_identical_metrics_and_dedupes_index(monkeypatch):
    raw = pd.DataFrame(
        {
            "P/L": ["10", "11", "11", "12", "99"],
            "ROE": ["20%", "10%", "10%", "9%", "50%"],
            "Liq.2meses": ["1000", "500", "500", "300", "900"],
        },
        index=["AAAA3", "BBBB3", "CCCC3", "DDDD3", "BBBB3"],
    )
    monkeypatch.setattr(home_data, "get_full_market_data", lambda: raw)

    peers = home_data.get_sector_peers.__wrapped__()

    assert peers.index.tolist() == ["AAAA3", "BBBB3", "CCCC3", "DDDD3"]
    assert peers.loc["BBBB3", "PL"] == "11"
    assert peers.loc["CCCC3", "PL"] == "11"


def test_representative_share_class_selected_after_limiting_to_same_sector():
    b3 = _b3(
        [
            ("AAAA3", "S"),
            ("BBBB3", "S"),
            ("BBBB4", "X"),
            ("CCCC3", "S"),
            ("DDDD3", "S"),
        ]
    )
    peers_raw = pd.DataFrame(
        {
            "PL": ["10", "9", "12", "11", "12"],
            "Liq_2meses": ["20", "5", "100", "9", "9"],
        },
        index=b3["Ticker"],
    )

    with_off_sector = compute_sector_ranking(peers_raw, "AAAA3", "S", b3)
    without_off_sector = compute_sector_ranking(
        peers_raw.drop(index=["BBBB4"]),
        "AAAA3",
        "S",
        b3[b3["Ticker"] != "BBBB4"],
    )

    row = _row(with_off_sector, "P/L")
    control = _row(without_off_sector, "P/L")
    assert row["Peers (n)"] == 4
    assert row["Percentil"] == 66.7
    assert row["Veredicto"] == "Neutro"
    assert row["Mediana Setor"] == control["Mediana Setor"]
    assert row["Média Setor"] == control["Média Setor"]


@pytest.mark.parametrize("liquidity_values", [["20", "5", "5", "9", "9"], [None, None, None, None, None]])
def test_equal_or_missing_liquidity_uses_deterministic_ticker_order(liquidity_values):
    b3_a = _b3([("AAAA3", "S"), ("BBBB3", "S"), ("BBBB4", "S"), ("CCCC3", "S"), ("DDDD3", "S")])
    peers_a = pd.DataFrame(
        {"PL": ["10", "9", "11", "12", "13"], "Liq_2meses": liquidity_values},
        index=b3_a["Ticker"],
    )
    b3_b = _b3([("AAAA3", "S"), ("BBBB4", "S"), ("BBBB3", "S"), ("CCCC3", "S"), ("DDDD3", "S")])
    peers_b = pd.DataFrame(
        {"PL": ["10", "11", "9", "12", "13"], "Liq_2meses": liquidity_values},
        index=b3_b["Ticker"],
    )

    ranking_a = compute_sector_ranking(peers_a, "AAAA3", "S", b3_a)
    ranking_b = compute_sector_ranking(peers_b, "AAAA3", "S", b3_b)

    row_a = _row(ranking_a, "P/L")
    row_b = _row(ranking_b, "P/L")
    # BBBB3 < BBBB4 lexicographically, so BBBB3 (PL=9) is chosen in both input orders.
    assert row_a["Peers (n)"] == 4
    assert row_a["Percentil"] == 66.7
    assert row_b["Peers (n)"] == row_a["Peers (n)"]
    assert row_b["Percentil"] == row_a["Percentil"]
    assert row_b["Mediana Setor"] == row_a["Mediana Setor"]
    assert row_b["Média Setor"] == row_a["Média Setor"]


def test_usable_liquidity_beats_missing_or_negative_liquidity():
    b3 = _b3([("AAAA3", "S"), ("BBBB3", "S"), ("BBBB4", "S"), ("CCCC3", "S")])
    peers_raw = pd.DataFrame(
        {"PL": ["10", "20", "5", "15"], "Liq_2meses": ["100", "-50", "0", "100"]},
        index=b3["Ticker"],
    )

    ranking = compute_sector_ranking(peers_raw, "AAAA3", "S", b3)
    row = _row(ranking, "P/L")
    # BBBB4 (liquidity 0, usable) beats BBBB3 (negative liquidity, unusable).
    # Observations: AAAA3 (10), BBBB4 (5), CCCC3 (15) -> 1 of 2 peers beaten.
    assert row["Peers (n)"] == 3
    assert row["Percentil"] == 50.0


def test_unrounded_classification_at_70_and_40_boundaries():
    # 142 wins out of 203 peers => 69.9507389...% (< 70, rounds to 70.0 at 1 decimal).
    tickers_70 = _distinct_tickers(204)
    peers_70 = pd.DataFrame(
        {"PL": [10.0] + [11.0] * 142 + [9.0] * 61},
        index=tickers_70,
    )
    b3_70 = _bancos(*tickers_70)
    ranking_70 = compute_sector_ranking(peers_70, tickers_70[0], "Bancos", b3_70)
    synthesis_70 = build_analyst_synthesis(peers_70, tickers_70[0], "Bancos", b3_70, ranking=ranking_70)

    row_70 = _row(ranking_70, "P/L")
    assert row_70["Percentil"] == 70.0
    assert row_70["Veredicto"] == "Neutro"
    assert synthesis_70["categorias"]["Valuation"]["veredicto"] == "Neutro"
    assert synthesis_70["pontos_positivos"] == []
    assert len(synthesis_70["alertas"]) == 1

    # 81 wins + 1 tie out of 204 peers => 81.5 / 204 * 100 = 39.95098...% (< 40, rounds to 40.0).
    tickers_40 = _distinct_tickers(205)
    peers_40 = pd.DataFrame(
        {"PL": [10.0] + [11.0] * 81 + [10.0] + [9.0] * 122},
        index=tickers_40,
    )
    b3_40 = _bancos(*tickers_40)
    ranking_40 = compute_sector_ranking(peers_40, tickers_40[0], "Bancos", b3_40)
    synthesis_40 = build_analyst_synthesis(peers_40, tickers_40[0], "Bancos", b3_40, ranking=ranking_40)

    row_40 = _row(ranking_40, "P/L")
    assert row_40["Percentil"] == 40.0
    assert row_40["Veredicto"] == "Desfavorável"
    assert synthesis_40["categorias"]["Valuation"]["veredicto"] == "Desfavorável"
    assert synthesis_40["alertas"] == []
    assert len(synthesis_40["pontos_negativos"]) == 1
