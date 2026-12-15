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
    assert synthesis["informational"]["Dividendos"]["percentil"] == 100.0
    assert synthesis["indicadores_validos"] == 2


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
    b3 = _b3([(t, "Indústria") for t in [ticker] + peers])

    ranking = compute_sector_ranking(peers_raw, ticker, "Indústria", b3)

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
        "Extremo",
    ]


def test_small_sector_mean_is_not_trimmed():
    peers_raw = pd.DataFrame({"Marg_EBIT": ["1", "2", "3", "100"]}, index=["AAA1", "BBB1", "CCC1", "DDD1"])
    b3 = _b3([(t, "Indústria") for t in ("AAA1", "BBB1", "CCC1", "DDD1")])

    ranking = compute_sector_ranking(peers_raw, "AAA1", "Indústria", b3)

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
    # - ROE & Cres_Rec_5a: SIDB3 and SIDC3 are valid peers, meeting the 3-observation minimum.
    # - Div_Yield: informational only.
    peers_raw = pd.DataFrame(
        {
            "PL": ["5", "4", "6", "0", None, "15", "20", "25", "30"],
            "ROE": ["0,30", "0,31", "0,24", "0,16", "0,08", "0,50", "0,60", "0,70", "0,80"],
            "Cres_Rec_5a": ["0,20", "0,20", "0,18", "0,10", "0,04", "0,30", "0,35", "0,40", "0,45"],
            "Div_Yield": ["0,09", "0,09", "0,08", "0,04", "0,02", "0,20", "0,25", "0,30", "0,35"],
        },
        index=b3["Ticker"],
    )

    ranking = compute_sector_ranking(peers_raw, "SIDA3", "Siderurgia", b3)
    synthesis = build_analyst_synthesis(peers_raw, "SIDA3", "Siderurgia", b3, ranking=ranking)

    assert _names(ranking) == {"ROE (%)", "Cresc. Receita (%)", "Div. Yield (%)"}
    roe = _row(ranking, "ROE (%)")
    dy = _row(ranking, "Div. Yield (%)")
    assert roe["Peers (n)"] == 3
    assert roe["Percentil"] == 100.0
    assert roe["Mediana Setor"] == 0.16
    assert dy["Peers (n)"] == 3
    assert dy["Percentil"] == 100.0
    assert dy["Mediana Setor"] == 0.04

    assert set(synthesis["categorias"]) == {"Rentabilidade", "Crescimento"}
    assert set(synthesis["informational"]) == {"Dividendos"}
    assert "Valuation" not in synthesis["categorias"]
    assert synthesis["indicadores_validos"] == 2
    assert synthesis["categorias_validas"] == 2
    assert synthesis["veredicto"] == "ATRATIVO"


def test_same_sector_control_preserves_three_observation_ranking_in_mixed_market():
    b3 = _mixed_sector_universe()
    # Control: SIDB3 and SIDC3 also report PL, so Siderurgia has 2 genuine peer issuers (n=3)
    # on all multiples; Bancos outliers must not affect Siderurgia stats.
    peers_raw = pd.DataFrame(
        {
            "PL": ["5", "4", "6", "10", "14", "100", "120", "140", "160"],
            "ROE": ["0,30", "0,31", "0,24", "0,16", "0,08", "0,50", "0,60", "0,70", "0,80"],
            "Div_Yield": ["0,09", "0,09", "0,08", "0,04", "0,02", "0,20", "0,25", "0,30", "0,35"],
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
    assert set(synthesis["categorias"]) == {"Valuation", "Rentabilidade"}
    assert set(synthesis["informational"]) == {"Dividendos"}
    assert synthesis["indicadores_validos"] == 2
    assert synthesis["categorias_validas"] == 2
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


def test_shared_liquidity_order_selects_a_reporting_class_per_multiple():
    peers = pd.DataFrame({
        "PL": [10, 20, 30],
        "PVP": [None, 2, 3],
        home_data.LIQUIDITY_COL: [500, 100, 50],
    }, index=["ABCD3", "ABCD4", "WXYZ3"])
    original = peers.copy(deep=True)
    context = home_data.sector_context(peers, _bancos(*peers.index))
    assert context.sector_one_class("PL", "Bancos")[1].tolist() == ["ABCD3", "WXYZ3"]
    assert context.sector_one_class("PVP", "Bancos")[1].tolist() == ["ABCD4", "WXYZ3"]
    pd.testing.assert_frame_equal(peers, original)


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


# 8. Phase 1: 4 core pillars + informational Dividendos, financial exclusions,
#    net cash, extreme >= 500x, loss-making cap, alerts, confidence, cross-market dedup, FII/REIT.


def test_four_core_pillars_and_informational_dividendos_do_not_penalize_growth_stock():
    tickers = ["NVDA", "AMD", "AVGO", "INTC", "QCOM", "TXN"]
    universe = _b3([(t, "Tecnologia (EUA)") for t in tickers])
    peers_raw = pd.DataFrame(
        {
            "PL": [20.0, 25.0, 30.0, 35.0, 40.0, 45.0],
            "PVP": [4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
            "ROE": [0.45, 0.30, 0.25, 0.20, 0.15, 0.10],
            "Cres_Rec_5a": [0.40, 0.20, 0.15, 0.10, 0.05, -0.02],
            "Div_Liq_Patrim": [-0.30, 0.0, 0.40, 0.80, 1.20, 1.80],
            "Liq_Corr": [3.5, 2.5, 2.0, 1.5, 1.2, 0.9],
            # NVDA pays 0% DY while peers pay 1%-5%
            "Div_Yield": [0.0, 0.01, 0.02, 0.03, 0.04, 0.05],
        },
        index=tickers,
    )

    synthesis = build_analyst_synthesis(
        peers_raw, "NVDA", "Tecnologia (EUA)", universe, asset_class="acao_us", source="Yahoo Finance · Ações EUA"
    )

    assert set(synthesis["categorias"]) == {"Valuation", "Rentabilidade", "Crescimento", "Saúde Financeira"}
    assert synthesis["categorias_validas"] == 4
    assert synthesis["favorable_categories"] == 4
    assert synthesis["veredicto"] == "ATRATIVO"
    assert synthesis["low_confidence"] is False  # 5 other issuers -> high confidence
    assert synthesis["informational"]["Dividendos"]["percentil"] == 0.0
    assert synthesis["informational"]["Dividendos"]["veredicto"] == "Desfavorável"
    assert synthesis["pontos_negativos"] == []
    assert synthesis["fonte"] == "Yahoo Finance · Ações EUA"


def test_net_cash_and_zero_debt_are_ranked_favorably_in_saude_financeira():
    tickers = ["AAA3", "BBB3", "CCC3", "DDD3"]
    universe = _b3([(t, "Indústria") for t in tickers])
    peers_raw = pd.DataFrame(
        {"Div_Liq_Patrim": [-0.40, 0.0, 0.50, 1.50]},
        index=tickers,
    )

    rank_net_cash = compute_sector_ranking(peers_raw, "AAA3", "Indústria", universe)
    rank_zero_debt = compute_sector_ranking(peers_raw, "BBB3", "Indústria", universe)

    row_nc = _row(rank_net_cash, "Dív. Líq./PL")
    assert row_nc["Valor"] == -0.4
    assert row_nc["Peers (n)"] == 4
    assert row_nc["Percentil"] == 100.0
    assert row_nc["Veredicto"] == "Favorável"

    row_zd = _row(rank_zero_debt, "Dív. Líq./PL")
    assert row_zd["Valor"] == 0.0
    assert row_zd["Peers (n)"] == 4
    assert row_zd["Percentil"] == 66.7


@pytest.mark.parametrize("sector", ["Bancos", "Financeiro (EUA)", "Seguradoras", "Holdings"])
def test_financial_sector_excludes_industrial_multiples(sector):
    tickers = ["AAA3", "BBB3", "CCC3", "DDD3"]
    universe = _b3([(t, sector) for t in tickers])
    peers_raw = pd.DataFrame(
        {
            "PL": [8, 10, 12, 14],
            "PVP": [1.0, 1.5, 2.0, 2.5],
            "EV_EBITDA": [5, 6, 7, 8],
            "EV_EBIT": [6, 7, 8, 9],
            "PSR": [1.0, 2.0, 3.0, 4.0],
            "ROE": [0.22, 0.18, 0.14, 0.10],
            "ROIC": [0.15, 0.12, 0.10, 0.08],
            "Marg_EBIT": [0.30, 0.25, 0.20, 0.15],
            "Marg_Liquida": [0.25, 0.20, 0.15, 0.10],
            "Div_Liq_Patrim": [0.5, 1.0, 1.5, 2.0],
            "Liq_Corr": [1.5, 1.2, 1.0, 0.8],
            "Div_Yield": [0.06, 0.05, 0.04, 0.03],
        },
        index=tickers,
    )

    ranking = compute_sector_ranking(peers_raw, "AAA3", sector, universe)
    assert _names(ranking) == {"P/L", "P/VP", "ROE (%)", "Marg. Líq. (%)", "Div. Yield (%)"}


def test_extreme_multiple_ge_500_is_penalized_at_zero_without_skewing_peer_stats():
    tickers = ["AAA3", "BBB3", "CCC3", "DDD3"]
    universe = _b3([(t, "Indústria") for t in tickers])
    peers_raw = pd.DataFrame(
        {
            "PL": [650.0, 10.0, 12.0, 14.0],
            "ROE": [0.25, 0.20, 0.15, 0.10],
        },
        index=tickers,
    )

    ranking = compute_sector_ranking(peers_raw, "AAA3", "Indústria", universe)
    pl_row = _row(ranking, "P/L")
    assert pl_row["Valor"] == 650.0
    assert pl_row["Percentil"] == 0.0
    assert pl_row["Veredicto"] == "Desfavorável"
    assert bool(pl_row["Extremo"]) is True
    assert pl_row["Peers (n)"] == 4
    # Peer median and mean are computed on [10, 12, 14] only — unskewed by 650!
    assert pl_row["Mediana Setor"] == 12.0
    assert pl_row["Média Setor"] == 12.0

    synthesis = build_analyst_synthesis(peers_raw, "AAA3", "Indústria", universe, ranking=ranking)
    assert any(a["code"] == "extreme_multiple" for a in synthesis["alertas_estruturados"])


@pytest.mark.parametrize(
    ("neg_col", "expected_code"),
    [
        ("PL", "negative_earnings"),
        ("EV_EBITDA", "negative_ebitda"),
        ("EV_EBIT", "negative_ebit"),
    ],
)
def test_loss_making_valuation_caps_favorable_at_neutro_and_emits_alert(neg_col, expected_code):
    tickers = ["AAA3", "BBB3", "CCC3", "DDD3"]
    universe = _b3([(t, "Indústria") for t in tickers])
    peers_raw = pd.DataFrame(
        {
            "PL": [10.0, 12.0, 15.0, 20.0],
            "PVP": [0.5, 1.5, 2.0, 3.0],  # AAA3 looks super cheap on P/VP (P100)
            "EV_EBITDA": [6.0, 8.0, 10.0, 12.0],
            "EV_EBIT": [7.0, 9.0, 11.0, 13.0],
            "ROE": [0.25, 0.20, 0.15, 0.10],
        },
        index=tickers,
    )
    peers_raw.loc["AAA3", neg_col] = -8.5

    synthesis = build_analyst_synthesis(peers_raw, "AAA3", "Indústria", universe)

    val_cat = synthesis["categorias"]["Valuation"]
    assert val_cat["veredicto"] == "Neutro"
    assert val_cat["capped"] is True
    assert val_cat["cap_reason"] is not None
    assert any(a["code"] == expected_code for a in synthesis["alertas_estruturados"])


def test_loss_making_valuation_keeps_desfavoravel_when_below_40():
    tickers = ["AAA3", "BBB3", "CCC3", "DDD3"]
    universe = _b3([(t, "Indústria") for t in tickers])
    peers_raw = pd.DataFrame(
        {
            "PL": [-5.0, 10.0, 12.0, 15.0],
            "PVP": [5.0, 1.0, 1.5, 2.0],  # AAA3 is expensive on P/VP (P0)
            "ROE": [0.05, 0.10, 0.15, 0.20],
        },
        index=tickers,
    )

    synthesis = build_analyst_synthesis(peers_raw, "AAA3", "Indústria", universe)
    assert synthesis["categorias"]["Valuation"]["veredicto"] == "Desfavorável"
    assert synthesis["categorias"]["Valuation"]["capped"] is False


def test_negative_equity_dividend_trap_and_low_confidence_alerts():
    # 3 other issuers (n=4 -> low_confidence=True)
    tickers = ["AAA3", "BBB3", "CCC3", "DDD3"]
    universe = _b3([(t, "Indústria") for t in tickers])
    peers_raw = pd.DataFrame(
        {
            "PL": [8.0, 10.0, 12.0, 14.0],
            "PVP": [-1.2, 1.5, 2.0, 2.5],
            "Patrim_Liq": [-500.0, 1000.0, 2000.0, 3000.0],
            "ROE": [0.50, 0.20, 0.15, 0.10],
            "Marg_Liquida": [0.20, 0.15, 0.10, 0.05],
            "Div_Yield": [0.25, 0.05, 0.04, 0.03],  # 25% > 20% equity threshold
        },
        index=tickers,
    )

    synthesis = build_analyst_synthesis(peers_raw, "AAA3", "Indústria", universe)
    codes = {a["code"] for a in synthesis["alertas_estruturados"]}
    assert {"negative_equity", "dividend_trap", "low_confidence"}.issubset(codes)
    assert synthesis["low_confidence"] is True
    assert synthesis["categorias"]["Valuation"]["min_peers"] == 3
    assert synthesis["categorias"]["Valuation"]["low_confidence"] is True


def test_cross_market_issuer_deduplication():
    assert home_data._issuer_of("GOOGL", "acao_us") == "GOOG"
    assert home_data._issuer_of("GOOG", "acao_us") == "GOOG"
    assert home_data._issuer_of("BRK-A", "acao_us") == "BRK"
    assert home_data._issuer_of("BRK-B", "acao_us") == "BRK"
    assert home_data._issuer_of("FOXA", "acao_us") == "FOX"
    assert home_data._issuer_of("NWSA", "acao_us") == "NWS"
    assert home_data._issuer_of("BF-A", "acao_us") == "BF"
    assert home_data._issuer_of("AAPL", "acao_us") == "AAPL"
    assert home_data._issuer_of("AMZN", "acao_us") == "AMZN"
    assert home_data._issuer_of("HGLG11", "fii") == "HGLG11"

    # GOOGL must not compete with GOOG in US Communication Services
    tickers = ["GOOGL", "GOOG", "META", "NFLX", "DIS"]
    universe = _b3([(t, "Comunicação (EUA)") for t in tickers])
    peers_raw = pd.DataFrame(
        {
            "PL": [20.0, 20.5, 25.0, 35.0, 30.0],
            "Liq_2meses": [90_000_000, 85_000_000, 80_000_000, 75_000_000, 70_000_000],
        },
        index=tickers,
    )
    ranking = compute_sector_ranking(peers_raw, "GOOGL", "Comunicação (EUA)", universe, asset_class="acao_us")
    pl_row = _row(ranking, "P/L")
    # 3 other issuers (META, NFLX, DIS) + GOOGL = 4 observations (GOOG excluded)
    assert pl_row["Peers (n)"] == 4
    assert pl_row["Percentil"] == 100.0


def test_fii_and_reit_synthesis_uses_real_estate_pillars():
    fii_tickers = ["HGLG11", "BTLG11", "XPLG11", "BRCO11", "VILG11", "LVBI11"]
    fii_universe = _b3([(t, "Logística") for t in fii_tickers])
    fii_peers = pd.DataFrame(
        {
            "PVP": [0.85, 0.95, 1.00, 1.05, 1.10, 1.15],
            "Div_Yield": [0.11, 0.10, 0.095, 0.09, 0.085, 0.08],
            "Vacancia": [0.0, 0.03, 0.05, 0.08, 0.10, 0.12],
        },
        index=fii_tickers,
    )

    fii_syn = build_analyst_synthesis(
        fii_peers, "HGLG11", "Logística", fii_universe, asset_class="fii", source="Fundamentus · FIIs"
    )
    assert set(fii_syn["categorias"]) == {"Valuation", "Rendimentos", "Qualidade"}
    assert fii_syn["informational"] == {}
    assert fii_syn["categorias_validas"] == 3
    assert fii_syn["veredicto"] == "ATRATIVO"
    assert fii_syn["low_confidence"] is False

    reit_tickers = ["O", "ADC", "NNN", "KIM"]
    reit_universe = _b3([(t, "REIT · Varejo") for t in reit_tickers])
    reit_peers = pd.DataFrame(
        {
            "PVP": [1.20, 1.50, 1.80, 2.00],
            "Div_Yield": [0.06, 0.05, 0.045, 0.04],
        },
        index=reit_tickers,
    )
    reit_syn = build_analyst_synthesis(
        reit_peers, "O", "REIT · Varejo", reit_universe, asset_class="reit", source="Yahoo Finance · REITs EUA"
    )
    assert set(reit_syn["categorias"]) == {"Valuation", "Rendimentos"}
    assert reit_syn["informational"] == {}
    assert reit_syn["veredicto"] == "ATRATIVO"
    assert reit_syn["low_confidence"] is True


def test_get_sector_peers_prefers_net_debt_over_gross_debt(monkeypatch):
    raw_both = pd.DataFrame(
        {
            "P/L": ["10"],
            "Cresc. Rec.5a": ["15,0%"],
            "Dív.Líq/ Patrim.": ["-0,20"],
            "Dív.Brut/ Patrim.": ["0,80"],
            "Liq. Corr.": ["2,10"],
        },
        index=["WEGE3"],
    )
    monkeypatch.setattr(home_data, "get_full_market_data", lambda: raw_both)
    peers = home_data.get_sector_peers.__wrapped__()
    assert peers.loc["WEGE3", "Div_Liq_Patrim"] == "-0,20"
    assert peers.loc["WEGE3", "Cres_Rec_5a"] == "15,0%"
    assert peers.loc["WEGE3", "Liq_Corr"] == "2,10"

    raw_gross_only = raw_both.drop(columns=["Dív.Líq/ Patrim."])
    monkeypatch.setattr(home_data, "get_full_market_data", lambda: raw_gross_only)
    peers_gross = home_data.get_sector_peers.__wrapped__()
    assert peers_gross.loc["WEGE3", "Div_Liq_Patrim"] == "0,80"


# 9. Phase 2: Sector normalization, Yahoo/FII/REIT live peer adapters & dynamic ticker injection.


def test_normalize_us_and_reit_sectors():
    from utils.assets import normalize_reit_sector, normalize_us_sector

    assert normalize_us_sector("Technology") == "Tecnologia (EUA)"
    assert normalize_us_sector("Tecnologia e Cibersegurança (EUA)") == "Tecnologia (EUA)"
    assert normalize_us_sector("Financial Services") == "Financeiro (EUA)"
    assert normalize_us_sector("Financeiro e Bancos (EUA)") == "Financeiro (EUA)"
    assert normalize_us_sector("Healthcare") == "Saúde (EUA)"
    assert normalize_us_sector("Consumer Cyclical") == "Consumo Cíclico (EUA)"
    assert normalize_us_sector("Consumer Defensive") == "Consumo Básico (EUA)"
    assert normalize_us_sector("Communication Services") == "Comunicação (EUA)"
    assert normalize_us_sector("Industrials") == "Indústria (EUA)"
    assert normalize_us_sector("Energy") == "Energia (EUA)"
    assert normalize_us_sector("Utilities") == "Utilidade Pública (EUA)"
    assert normalize_us_sector("Basic Materials") == "Materiais Básicos (EUA)"
    assert normalize_us_sector("Real Estate") == "Imobiliário (EUA)"
    assert normalize_us_sector("") == ""

    assert normalize_reit_sector("REIT · Varejo e Renda Mensal") == "REIT · Varejo"
    assert normalize_reit_sector("REIT · Logística e Galpões") == "REIT · Logística e Industrial"
    assert normalize_reit_sector("REIT · Residencial (Multifamily)") == "REIT · Residencial"
    assert normalize_reit_sector("REIT · Data Centers e Cloud") == "REIT · Data Centers e Torres"
    assert normalize_reit_sector("REIT · Saúde e Hospitais") == "REIT · Saúde"
    assert normalize_reit_sector("REIT · Self-Storage") == "REIT · Self-Storage"
    assert normalize_reit_sector("REIT · Lajes Corporativas") == "REIT · Escritórios e Comercial"
    assert normalize_reit_sector("REIT · Hipotecas e Recebíveis (mREIT)") == "REIT · Hipotecas (mREIT)"
    assert normalize_reit_sector("Real Estate", "REIT - Retail") == "REIT · Varejo"
    assert normalize_reit_sector("REIT · Florestal e Madeira") == "REIT · Outros"


def test_yahoo_equity_screener_row_extracts_extended_fundamentals_and_respects_financial_exclusions():
    from utils.assets import yahoo_equity_screener_row

    tech_meta = {"asset_class": "acao_us", "sector": "Tecnologia (EUA)", "currency": "USD"}
    tech_info = {
        "regularMarketPrice": 200.0,
        "marketCap": 3_000_000_000_000.0,
        "trailingPE": 30.0,
        "priceToBook": 10.0,
        "priceToSalesTrailing12Months": 7.5,
        "enterpriseValue": 3_050_000_000_000.0,
        "totalRevenue": 400_000_000_000.0,
        "operatingMargins": 0.30,
        "profitMargins": 0.25,
        "returnOnEquity": 0.35,
        "revenueGrowth": 0.14,
        "totalDebt": 100_000_000_000.0,
        "totalCash": 150_000_000_000.0,
        "currentRatio": 1.8,
        "sector": "Technology",
        "industry": "Consumer Electronics",
    }
    row = yahoo_equity_screener_row("AAPL", tech_meta, tech_info)
    assert row is not None
    assert row["psr"] == pytest.approx(7.5)
    assert row["evebit"] == pytest.approx(3_050 / 120)
    assert row["c5y"] == pytest.approx(0.14)
    # Net cash: (100B - 150B) / 300B = -1/6
    assert row["divbpatr"] == pytest.approx(-50.0 / 300.0)
    assert row["liqc"] == pytest.approx(1.8)
    assert row["patrliq"] == pytest.approx(300_000_000_000.0)
    assert row["sector_gics"] == "Tecnologia (EUA)"

    bank_meta = {"asset_class": "acao_us", "sector": "Financeiro e Bancos (EUA)", "currency": "USD"}
    bank_info = {
        "regularMarketPrice": 220.0,
        "marketCap": 600_000_000_000.0,
        "trailingPE": 12.0,
        "priceToBook": 2.0,
        "priceToSalesTrailing12Months": 4.0,
        "totalDebt": 900_000_000_000.0,
        "totalCash": 500_000_000_000.0,
        "currentRatio": 1.1,
        "sector": "Financial Services",
        "industry": "Banks - Diversified",
    }
    bank_row = yahoo_equity_screener_row("JPM", bank_meta, bank_info)
    assert bank_row is not None
    assert bank_row["psr"] is None
    assert bank_row["evebit"] is None
    assert bank_row["divbpatr"] is None
    assert bank_row["liqc"] is None
    assert bank_row["sector_gics"] == "Financeiro (EUA)"


def test_live_peer_adapters_and_dynamic_ticker_injection(monkeypatch):
    us_frame = pd.DataFrame(
        {
            "pl": [20.0, 25.0, 30.0],
            "pvp": [5.0, 6.0, 7.0],
            "roe": [0.35, 0.25, 0.15],
            "c5y": [0.20, 0.12, 0.05],
            "divbpatr": [-0.1, 0.2, 0.5],
            "liqc": [2.2, 1.6, 1.1],
            "dy": [0.0, 0.01, 0.02],
            "liq2m": [90e6, 80e6, 70e6],
            "sector_gics": ["Tecnologia (EUA)"] * 3,
            "setor": ["Tecnologia (EUA)"] * 3,
        },
        index=["AAPL", "MSFT", "ORCL"],
    )
    us_frame.attrs["source"] = "Yahoo Finance · Ações EUA"
    monkeypatch.setattr(home_data, "get_us_market_data", lambda: us_frame)
    us_peers, us_univ, us_src = home_data.get_us_sector_peers()
    assert us_src == "Yahoo Finance · Ações EUA"
    assert {"PL", "PVP", "ROE", "Cres_Rec_5a", "Div_Liq_Patrim", "Liq_Corr", "Div_Yield"}.issubset(us_peers.columns)
    assert set(us_univ["Ticker"]) == {"AAPL", "MSFT", "ORCL"}

    # Dynamically inject an out-of-catalog ticker without mutating cached frames
    inj_peers, inj_univ = home_data.inject_ticker_row(
        us_peers,
        us_univ,
        "DDOG",
        "Tecnologia (EUA)",
        {"PL": 18.0, "ROE": 0.40, "Cres_Rec_5a": 0.30, "Div_Yield": 0.0},
    )
    assert "DDOG" not in us_peers.index
    assert "DDOG" in inj_peers.index
    assert "DDOG" in set(inj_univ["Ticker"])
    syn = build_analyst_synthesis(inj_peers, "DDOG", "Tecnologia (EUA)", inj_univ, asset_class="acao_us", source=us_src)
    assert syn["veredicto"] == "ATRATIVO"

    fii_frame = pd.DataFrame(
        {
            "setor": ["Logística", "Logística", "Logística"],
            "pvp": [0.90, 1.00, 1.10],
            "dy": [10.0, 9.0, 8.0],  # percentage points in get_fii_market_data
            "vacancia": [2.0, 5.0, 8.0],
            "liq2m": [10e6, 8e6, 6e6],
        },
        index=["HGLG11", "BTLG11", "XPLG11"],
    )
    monkeypatch.setattr(home_data, "get_fii_market_data", lambda: fii_frame)
    fii_peers, fii_univ, fii_src = home_data.get_fii_sector_peers()
    assert fii_src == "Fundamentus · FIIs"
    assert fii_peers.loc["HGLG11", "Div_Yield"] == pytest.approx(0.10)
    assert fii_peers.loc["HGLG11", "Vacancia"] == pytest.approx(0.02)
    assert set(fii_univ["Setor"]) == {"Logística"}

    reit_frame = pd.DataFrame(
        {
            "pvp": [1.2, 1.5, 1.8],
            "dy": [0.055, 0.045, 0.035],
            "liq2m": [60e6, 50e6, 40e6],
            "sector_gics": ["REIT · Varejo"] * 3,
            "setor": ["REIT · Varejo e Renda Mensal"] * 3,
        },
        index=["O", "ADC", "NNN"],
    )
    monkeypatch.setattr(home_data, "get_reit_market_data", lambda: reit_frame)
    reit_peers, reit_univ, reit_src = home_data.get_reit_sector_peers()
    assert reit_src == "Yahoo Finance · REITs EUA"
    assert {"PVP", "Div_Yield"}.issubset(reit_peers.columns)
    assert set(reit_univ["Setor"]) == {"REIT · Varejo"}


def test_fii_market_data_captures_optional_vacancia_and_extra_fundamentals_keeps_us_growth_psr(monkeypatch):
    from types import SimpleNamespace
    from utils import assets, market_data

    html = """
    <html><body><table id="tabelaResultado">
    <thead><tr><th>Papel</th><th>Segmento</th><th>Cotação</th><th>P/VP</th><th>Dividend Yield</th><th>Liquidez</th><th>Vacância Média</th></tr></thead>
    <tbody><tr><td>HGLG11</td><td>Logística</td><td>155,00</td><td>1,02</td><td>8,50%</td><td>10.000.000</td><td>3,20%</td></tr></tbody>
    </table></body></html>
    """
    market_data.get_fii_market_data.clear(include_l2=True)
    monkeypatch.setattr(
        market_data,
        "_fetch_public_market_data",
        lambda url, **kw: SimpleNamespace(content=html.encode("iso-8859-1")),
    )
    fii = market_data.get_fii_market_data()
    assert fii.loc["HGLG11", "vacancia"] == pytest.approx(3.2)
    market_data.get_fii_market_data.clear(include_l2=True)

    monkeypatch.setattr(
        assets,
        "get_yahoo_info",
        lambda symbol: {
            "quoteType": "EQUITY",
            "currency": "USD",
            "regularMarketPrice": 200.0,
            "trailingPE": 25.0,
            "priceToSalesTrailing12Months": 6.4,
            "revenueGrowth": 0.18,
            "sector": "Technology",
        },
    )
    detail = assets.get_extra_asset_fundamentals("AAPL", include_history=False)
    assert detail["indicators"]["growth"] == pytest.approx(18.0)
    assert detail["indicators"]["psr"] == pytest.approx(6.4)


def test_normalize_us_and_reit_sectors_avoid_substring_misclassification():
    from utils.assets import normalize_reit_sector, normalize_us_sector

    # "ia" must only match standalone token, never inside energia/industria/materiais/financial.
    assert normalize_us_sector("Tecnologia e IA (EUA)") == "Tecnologia (EUA)"
    assert normalize_us_sector("Petróleo e Energia (EUA)") == "Energia (EUA)"
    assert normalize_us_sector("Energia Elétrica e Renováveis (EUA)") == "Utilidade Pública (EUA)"
    assert normalize_us_sector("Automóveis e Energia (EUA)") == "Consumo Cíclico (EUA)"
    assert normalize_us_sector("Indústria e Aeroespacial (EUA)") == "Indústria (EUA)"
    assert normalize_us_sector("Materiais e Química (EUA)") == "Materiais Básicos (EUA)"
    assert normalize_us_sector("Financial") == "Financeiro (EUA)"
    assert normalize_us_sector("Industrial") == "Indústria (EUA)"

    # "hospital" must not match "hospitalidade".
    assert normalize_reit_sector("REIT · Entretenimento e Hospitalidade") == "REIT · Escritórios e Comercial"
    assert normalize_reit_sector("REIT · Saúde e Hospitais") == "REIT · Saúde"


def test_percentage_fraction_precision_preserved_in_ranking():
    peers_raw = pd.DataFrame(
        {"Div_Yield": [0.003033, 0.00512, 0.00845, 0.0123]},
        index=["AAPL", "MSFT", "AVGO", "TXN"],
    )
    univ = pd.DataFrame({"Ticker": ["AAPL", "MSFT", "AVGO", "TXN"], "Setor": ["Tecnologia (EUA)"] * 4})
    ranking = compute_sector_ranking(peers_raw, "AAPL", "Tecnologia (EUA)", univ, asset_class="acao_us")
    row = _row(ranking, "Div. Yield (%)")
    assert row["Valor"] == pytest.approx(0.0030)
    assert round(row["Valor"] * 100, 2) == pytest.approx(0.30)


def test_paper_fiis_and_all_zero_vacancy_skip_qualidade_and_reit_etfs_excluded(monkeypatch):
    fii_frame = pd.DataFrame(
        {
            "setor": ["Títulos e Val. Mob."] * 3,
            "pvp": [0.95, 1.00, 1.05],
            "dy": [11.5, 10.8, 10.2],
            "vacancia": [0.0, 0.0, 0.0],
            "liq2m": [10e6, 8e6, 6e6],
        },
        index=["MXRF11", "KNCR11", "CPTS11"],
    )
    monkeypatch.setattr(home_data, "get_fii_market_data", lambda: fii_frame)
    fii_peers, fii_univ, _ = home_data.get_fii_sector_peers()
    syn = build_analyst_synthesis(fii_peers, "MXRF11", "Títulos e Val. Mob.", fii_univ, asset_class="fii")
    assert "Qualidade" not in syn["categorias"]
    assert set(syn["categorias"].keys()) == {"Valuation", "Rendimentos"}

    reit_frame = pd.DataFrame(
        {
            "pvp": [1.2, 1.5, 1.8, 2.6],
            "dy": [0.055, 0.045, 0.035, 0.033],
            "liq2m": [60e6, 50e6, 40e6, 50e6],
            "sector_gics": ["REIT · Varejo", "REIT · Varejo", "REIT · Varejo", "REIT · Outros"],
            "setor": ["REIT · Varejo", "REIT · Varejo", "REIT · Varejo", "REIT · ETF Setorial Imobiliário S&P 500"],
        },
        index=["O", "ADC", "NNN", "XLRE"],
    )
    monkeypatch.setattr(home_data, "get_reit_market_data", lambda: reit_frame)
    reit_peers, reit_univ, _ = home_data.get_reit_sector_peers()
    assert "XLRE" not in reit_peers.index
    assert "XLRE" not in set(reit_univ["Ticker"])
