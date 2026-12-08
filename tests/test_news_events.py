"""Table-driven regressions for bilingual news event evidence."""

import time

import pytest

from utils.news_events import (
    FAMILY_DIVIDEND,
    FAMILY_EARNINGS,
    FAMILY_M_AND_A,
    FAMILY_POLICY,
    EventEvidence,
    SubjectMatcher,
    are_events_compatible,
    compile_subject_lookup,
    extract_event_evidence,
)


SUBJECTS = {
    "petrobras": ("Petrobras", "Petróleo Brasileiro", "PETR3", "PETR4"),
    "vale": ("Vale", "Vale S.A.", "VALE3"),
    "suzano": ("Suzano", "SUZB3"),
    "fed": ("Fed", "Federal Reserve", "FOMC"),
    "copom": ("Copom", "Banco Central", "BCB", "Banco Central do Brasil"),
    "ecb": ("ECB", "BCE", "Banco Central Europeu"),
}


def evidence(title):
    return extract_event_evidence(title, SUBJECTS)


def compatible_pair(first, second):
    left, right = evidence(first), evidence(second)
    assert left is not None, f"no evidence for {first!r}"
    assert right is not None, f"no evidence for {second!r}"
    assert are_events_compatible(left, right), (first, left, second, right)
    return left, right


def incompatible_pair(first, second):
    left, right = evidence(first), evidence(second)
    assert left is not None, f"no evidence for {first!r}"
    assert right is not None, f"no evidence for {second!r}"
    assert not are_events_compatible(left, right), (first, left, second, right)


EARNINGS_POSITIVE = [
    (
        "Petrobras registra lucro de R$ 32 bilhões no 3T25",
        "Petrobras reporta lucro no terceiro trimestre de 2025",
    ),
    (
        "Petrobras lucra no 3T25",
        "Petrobras posts Q3 2025 earnings",
    ),
    (
        "Petrobras divulga resultado do 2T25",
        "Petrobras reports Q2 2025 results",
    ),
    (
        "Petrobras registra prejuízo no 4º trimestre de 2024",
        "Petrobras reports a loss in Q4 2024",
    ),
]


DIVIDEND_POSITIVE = [
    (
        "Petrobras aprova dividendos de R$ 0,50 por ação",
        "Conselho da Petrobras aprova dividendo de R$ 0,50 por ação",
    ),
    (
        "Petrobras declara dividendos de R$ 0,50 por ação",
        "Petrobras approves a dividend of R$ 0,50 per share",
    ),
    (
        "Petrobras propõe dividendos de R$ 0,75 por ação",
        "Petrobras proposes a dividend of R$ 0,75 per share",
    ),
    (
        "Petrobras paga dividendos de R$ 0,50 por ação em 20/04",
        "Petrobras pagou dividendo de R$ 0,50 por ação em 20 de abril",
    ),
]


M_AND_A_POSITIVE = [
    (
        "Petrobras anuncia acordo para adquirir a Vale",
        "Petrobras assina acordo de compra da Vale",
    ),
    (
        "Petrobras adquire a Vale",
        "Vale é adquirida pela Petrobras",
    ),
    (
        "Vale e Suzano anunciam fusão",
        "Suzano e Vale anunciam fusão",
    ),
]


POLICY_POSITIVE = [
    (
        "Fed mantém juros em 5,25%",
        "Federal Reserve leaves interest rates unchanged at 5.25%",
    ),
    (
        "Fed decide manter taxa de juros em 5,25%",
        "FOMC keeps rates unchanged at 5.25%",
    ),
    (
        "Copom corta Selic em 0,25 p.p.",
        "Copom reduz a Selic em 25 bps",
    ),
    (
        "Copom mantém a Selic em 15%",
        "Banco Central mantém taxa Selic em 15,00%",
    ),
    (
        "Banco Central keeps Selic rate unchanged at 15%",
        "Copom mantém a taxa Selic em 15 por cento",
    ),
]


@pytest.mark.parametrize(("first", "second"), EARNINGS_POSITIVE)
def test_earnings_paraphrases_are_compatible(first, second):
    left, right = compatible_pair(first, second)
    assert left.family == right.family == FAMILY_EARNINGS


@pytest.mark.parametrize(("first", "second"), DIVIDEND_POSITIVE)
def test_dividend_paraphrases_are_compatible(first, second):
    left, right = compatible_pair(first, second)
    assert left.family == right.family == FAMILY_DIVIDEND


@pytest.mark.parametrize(("first", "second"), M_AND_A_POSITIVE)
def test_acquisition_paraphrases_are_compatible(first, second):
    left, right = compatible_pair(first, second)
    assert left.family == right.family == FAMILY_M_AND_A


@pytest.mark.parametrize(("first", "second"), POLICY_POSITIVE)
def test_policy_paraphrases_are_compatible(first, second):
    left, right = compatible_pair(first, second)
    assert left.family == right.family == FAMILY_POLICY


EARNINGS_NEGATIVE = [
    (
        "Petrobras reporta lucro no 3T25",
        "Petrobras reporta lucro no 4T25",
    ),
    (
        "Petrobras registra prejuízo no 3T25",
        "Petrobras registra lucro no 3T25",
    ),
]


DIVIDEND_NEGATIVE = [
    (
        "Petrobras propõe dividendos de R$ 0,50 por ação",
        "Petrobras aprova dividendos de R$ 0,50 por ação",
    ),
    (
        "Petrobras aprova dividendos de R$ 0,50 por ação",
        "Petrobras aprova dividendos de R$ 0,60 por ação",
    ),
    (
        "Petrobras aprova R$ 1 bilhão em dividendos",
        "Petrobras aprova R$ 2 bilhões em dividendos",
    ),
    (
        "Petrobras terá data ex-dividendo em 10/03",
        "Petrobras terá data ex-dividendo em 11/03",
    ),
]


M_AND_A_NEGATIVE = [
    (
        "Petrobras adquire a Vale",
        "Petrobras adquire a Suzano",
    ),
    (
        "Petrobras adquire a Vale",
        "Suzano adquire a Vale",
    ),
    (
        "Petrobras faz oferta pela Vale",
        "Petrobras conclui aquisição da Vale",
    ),
]


POLICY_NEGATIVE = [
    (
        "Fed corta juros em 25 bps",
        "Fed mantém juros em 5,25%",
    ),
    (
        "Fed mantém juros em 5,25%",
        "Fed mantém juros em 5,50%",
    ),
    (
        "Fed corta juros em 25 bps",
        "Fed corta juros em 50 bps",
    ),
    (
        "Fed mantém juros em 5,25%",
        "Copom mantém Selic em 15%",
    ),
]


@pytest.mark.parametrize(("first", "second"), EARNINGS_NEGATIVE)
def test_earnings_close_negatives_are_incompatible(first, second):
    incompatible_pair(first, second)


@pytest.mark.parametrize(("first", "second"), DIVIDEND_NEGATIVE)
def test_dividend_close_negatives_are_incompatible(first, second):
    incompatible_pair(first, second)


@pytest.mark.parametrize(("first", "second"), M_AND_A_NEGATIVE)
def test_acquisition_close_negatives_are_incompatible(first, second):
    incompatible_pair(first, second)


@pytest.mark.parametrize(("first", "second"), POLICY_NEGATIVE)
def test_policy_close_negatives_are_incompatible(first, second):
    incompatible_pair(first, second)


NOT_EVIDENCE = [
    "Analistas preveem lucro da Petrobras no 3T25",
    "Petrobras: o que esperar do resultado do 3T25",
    "Petrobras revisa projeção de lucro para 2025",
    "Mercado espera que Fed mantenha juros em 5,25%",
    "Ata do Copom mostra preocupação com inflação",
    "Ibovespa fecha em alta de 1% com expectativa sobre juros",
    "Wall Street fecha em alta após balanço da Petrobras",
    "Petrobras reporta lucro no 3T25, mas registra interrupção em refinaria",
    "Petrobras aprova dividendos e reporta lucro no 3T25",
    "Petrobras sobe após anunciar resultado do 3T25",
]


@pytest.mark.parametrize("title", NOT_EVIDENCE)
def test_non_events_are_rejected(title):
    assert evidence(title) is None


def test_forecast_is_not_compatible_with_actual_release():
    forecast = evidence("Analistas preveem lucro da Petrobras no 3T25")
    actual = evidence("Petrobras reporta lucro no 3T25")
    assert forecast is None
    assert actual is not None
    assert not are_events_compatible(forecast, actual)


def test_evidence_is_hashable_and_exposes_facts():
    item = evidence("Copom corta Selic em 0,25 p.p.")
    assert isinstance(item, EventEvidence)
    assert hash(item) == hash(evidence("Copom reduz a Selic em 25 bps"))
    assert item.fact("size_bps") == "25"
    assert item.subjects == frozenset({"bcb"})
    assert item.instrument == "selic"
    assert item.direction == "cut"


def test_bare_headline_is_folded_internally():
    first = extract_event_evidence("PETROBRAS REGISTRA LUCRO NO 3T25", SUBJECTS)
    second = extract_event_evidence("petrobras registra lucro no 3t25", SUBJECTS)
    assert first is not None and second is not None
    assert first == second


# ---------------------------------------------------------------------------
# Compiled subject lookup (one longest-first alternation)
# ---------------------------------------------------------------------------


def test_compiled_subject_matcher_consumes_longest_alias():
    matcher = compile_subject_lookup(SUBJECTS)
    assert isinstance(matcher, SubjectMatcher)
    found = matcher.find("banco central europeu eleva juros")
    # "banco central europeu" is consumed whole, so "banco central" never matches.
    assert set(found) == {"ecb"}
    assert found["ecb"] == 0


def test_extract_accepts_compiled_matcher_and_iterable_pairs():
    matcher = compile_subject_lookup(SUBJECTS)
    title = "Petrobras registra lucro no 3T25"
    assert extract_event_evidence(title, matcher) == evidence(title)
    assert extract_event_evidence(
        "Copom corta Selic em 0,25 p.p.", tuple(SUBJECTS.items())
    ) is not None


def test_compiled_subject_lookup_is_fast_for_100_headlines():
    matcher = compile_subject_lookup(SUBJECTS)
    headlines = [
        (
            f"Petrobras registra lucro de R$ {index + 1} bilhões no "
            f"{index % 4 + 1}T2{index % 10}"
        )
        for index in range(100)
    ]
    started = time.perf_counter()
    for title in headlines:
        extract_event_evidence(title, matcher)
    elapsed = time.perf_counter() - started
    assert elapsed < 0.5, elapsed


# ---------------------------------------------------------------------------
# Signed and currency-typed numeric facts
# ---------------------------------------------------------------------------


def test_unicode_minus_is_normalized_and_preserved():
    negative = evidence("Copom reduz a Selic em \u22120,25 p.p.")
    positive = evidence("Copom reduz a Selic em 0,25 p.p.")
    assert negative is not None and positive is not None
    assert negative.fact("size_bps") == "-25"
    assert positive.fact("size_bps") == "25"
    assert not are_events_compatible(negative, positive)


def test_dividend_currency_is_part_of_amount_fact():
    euro = evidence("Petrobras aprova €100 milhões em dividendos")
    dollar = evidence("Petrobras aprova $100 milhões em dividendos")
    assert euro is not None and dollar is not None
    assert euro.fact("amount_total") == "EUR:100000000"
    assert dollar.fact("amount_total") == "USD:100000000"
    assert not are_events_compatible(euro, dollar)


def test_dividend_amount_sign_is_preserved():
    negative = evidence("Petrobras aprova dividendos de \u2212R$ 0,50 por ação")
    positive = evidence("Petrobras aprova dividendos de R$ 0,50 por ação")
    assert negative is not None and positive is not None
    assert negative.fact("amount_per_share") == "BRL:-0.5"
    assert positive.fact("amount_per_share") == "BRL:0.5"
    assert not are_events_compatible(negative, positive)


# ---------------------------------------------------------------------------
# Conflicting figures and insufficient policy evidence
# ---------------------------------------------------------------------------


def test_earnings_conflicting_amounts_are_incompatible():
    incompatible_pair(
        "Petrobras registra lucro de R$ 5 bilhões no 3T25",
        "Petrobras registra lucro de R$ 8 bilhões no 3T25",
    )


def test_earnings_conflicting_percentage_change_is_incompatible():
    incompatible_pair(
        "Petrobras registra lucro 20% maior no 3T25",
        "Petrobras registra lucro 30% maior no 3T25",
    )


def test_earnings_missing_amount_can_still_match():
    compatible_pair(
        "Petrobras registra lucro de R$ 5 bilhões no 3T25",
        "Petrobras registra lucro no 3T25",
    )


def test_policy_rate_and_move_size_do_not_merge():
    incompatible_pair(
        "Fed corta juros em 25 bps",
        "Fed corta juros para 2%",
    )


# ---------------------------------------------------------------------------
# Stage detection: speculation, denials and multi-event incidents
# ---------------------------------------------------------------------------

SPECULATIVE = [
    "Petrobras pode comprar a Vale",
    "Petrobras estuda comprar a Vale",
    "Petrobras avalia aquisição da Vale",
    "Petrobras negocia compra da Vale",
    "Petrobras may buy Vale",
    "Board weighs Vale bid",
]


@pytest.mark.parametrize("title", SPECULATIVE)
def test_speculation_is_not_a_confirmed_event(title):
    assert evidence(title) is None


DENIALS = [
    "Petrobras não aprova dividendos",
    "Petrobras rejeita compra da Vale",
    "Petrobras nega venda da refinaria",
    "Petrobras cancela aquisição da Vale",
    "Petrobras veta dividendos",
    "Petrobras rejects Vale bid",
    "Petrobras denies dividend approval",
    "Petrobras calls off Vale deal",
]


@pytest.mark.parametrize("title", DENIALS)
def test_denials_are_not_affirmative_events(title):
    assert evidence(title) is None


MULTI_EVENT_INCIDENTS = [
    "Petrobras aprova dividendos após paralisação em refinaria",
    "Petrobras adquire a Vale após vazamento em duto",
    "Copom corta Selic em 25 bps em meio a greve",
    "Petrobras registra lucro no 3T25 após acidente em plataforma",
]


@pytest.mark.parametrize("title", MULTI_EVENT_INCIDENTS)
def test_operational_incidents_do_not_merge_across_families(title):
    assert evidence(title) is None


def test_singular_bp_is_recognized_and_conflicts_with_different_size():
    cut_25_bp = evidence("Fed cuts rates by 25 bp to 2%")
    cut_50_bp = evidence("Fed cuts rates by 50 bp to 2%")
    cut_25_bps = evidence("Fed lowers interest rates by 25 bps")
    cut_25_bp_only = evidence("Fed trims interest rates by 25 bp")

    assert cut_25_bp is not None and cut_50_bp is not None
    assert not are_events_compatible(cut_25_bp, cut_50_bp)
    assert cut_25_bps is not None and cut_25_bp_only is not None
    assert are_events_compatible(cut_25_bps, cut_25_bp_only)


def test_abbreviated_scale_bi_matches_bilhoes_and_differs_from_per_share():
    div_bi = evidence("Petrobras aprova dividendos de R$ 5 bi")
    div_per_share = evidence("Petrobras aprova dividendos de R$ 5 por ação")
    earn_bi = evidence("Petrobras registra lucro de R$ 5 bi no 3T25")
    earn_bilhoes = evidence("Petrobras reporta lucro de R$ 5 bilhões no 3T25")

    assert div_bi is not None and div_per_share is not None
    assert not are_events_compatible(div_bi, div_per_share)
    assert earn_bi is not None and earn_bilhoes is not None
    assert are_events_compatible(earn_bi, earn_bilhoes)
