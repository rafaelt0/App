"""Institutional price targets from Yahoo Finance and trusted financial reports.

Sources:
- Yahoo Finance ``upgrades_downgrades`` for US/global equities and REITs.
- Public Google News RSS filtered to trusted Brazilian financial outlets and
  renowned banks/research houses for B3 equities where Yahoo does not publish
  per-firm target history.

Target levels are extracted from the headline, the RSS description, and (within
a bounded, cached fetch budget) the publisher article body.

Never fabricates target prices: if an institution's report does not state an
explicit target level in the headline, description, or article body,
``target_price`` stays ``None``.
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import email.utils
import html
import logging
import math
import os
import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
import pandas as pd

from utils.assets import asset_metadata, is_synthetic_fixed_income, provider_symbol
from utils.cache import cache_data
from utils.provider_limits import google_articles, google_rss
from utils.market_data import compute_target_upside
from utils.news import (
    TICKER_TO_COMPANY,
    TRUSTED_NEWS_SOURCES,
    _ISSUER_ALIASES,
    _TRUSTED_PROVIDER_NAMES,
    _fold_text,
    _news_tls_context,
    _gunzip_bounded,
    extract_article_text,
    google_news_article_id,
    is_trusted_news_source,
    resolve_google_news_url,
    rss_snippet,
)

logger = logging.getLogger(__name__)

MAX_AGE_DAYS = 365
RSS_MAX_AGE_DAYS = 180
PARSER_VERSION = 3
MAX_ITEMS_PER_TICKER = 12
MAX_BODY_FETCHES_PER_TICKER = 6
BODY_FETCH_BUDGET_SECONDS = 5.0
ARTICLE_FETCH_DEADLINE = 3.0
BODY_MIN_CHARS = 80
_BODY_FETCH_WORKERS = 4
_BODY_SEMAPHORE = threading.BoundedSemaphore(4)
_BODY_FETCH_ENV = "B3LAB_TARGET_BODY_FETCH"
_RSS_TIMEOUT_SECONDS = 8
_RSS_USER_AGENT = "Mozilla/5.0 (compatible; B3Lab/1.0)"

# Additional official institutional portals that publish their own equity research notes.
_INSTITUTION_PORTALS = {
    "safra.com.br": "Safra",
    "btgpactual.com": "BTG Pactual",
    "content.btgpactual.com": "BTG Pactual",
    "xpi.com.br": "XP Investimentos",
    "itau.com.br": "Itaú BBA",
    "bradescobbi.com.br": "Bradesco BBI",
    "agorainvestimentos.com.br": "Ágora Investimentos",
}

# Dedicated institutional-research allowlist, kept separate from the narrowed
# headline allowlist in utils/news.py: Brazilian research outlets that routinely
# republish per-firm price targets are trusted here for research reports only.
_TRUSTED_RESEARCH_SOURCES = {
    **TRUSTED_NEWS_SOURCES,
    "moneytimes.com.br": "Money Times",
    "seudinheiro.com": "Seu Dinheiro",
    "valorinveste.globo.com": "Valor Investe",
    "einvestidor.estadao.com.br": "E-Investidor",
    "suno.com.br": "Suno",
    "investnews.com.br": "InvestNews",
    "br.investing.com": "Investing.com",
    "conteudos.xpi.com.br": "XP Investimentos",
    "investalk.bb.com.br": "InvesTalk",
    "analisa.genialinvestimentos.com.br": "Genial Analisa",
    "borainvestir.b3.com.br": "Bora Investir",
    "economia.uol.com.br": "UOL Economia",
    "timesbrasil.com.br": "Times Brasil",
    **_INSTITUTION_PORTALS,
}

_TRUSTED_RESEARCH_PROVIDER_NAMES = {
    **{_fold_text(name): name for name in _TRUSTED_RESEARCH_SOURCES.values()},
    **_TRUSTED_PROVIDER_NAMES,
    "money times": "Money Times",
    "seu dinheiro": "Seu Dinheiro",
    "valor investe": "Valor Investe",
    "e-investidor": "E-Investidor",
    "e investidor": "E-Investidor",
    "suno": "Suno",
    "suno research": "Suno",
    "investnews": "InvestNews",
    "investing.com": "Investing.com",
    "investing.com brasil": "Investing.com",
    "investing": "Investing.com",
    "investalk": "InvesTalk",
    "genial analisa": "Genial Analisa",
    "bora investir": "Bora Investir",
    "uol economia": "UOL Economia",
    "economia uol": "UOL Economia",
    "times brasil": "Times Brasil",
    "xp conteudos": "XP Investimentos",
}

# Paywalled mastheads whose article bodies often cannot be extracted; open
# research outlets are fetched first so they do not starve the body budget.
_PAYWALLED_RESEARCH_DOMAINS = frozenset({
    "valor.globo.com",
    "estadao.com.br",
    "folha.uol.com.br",
    "oglobo.globo.com",
    "braziljournal.com",
    "bloomberglinea.com.br",
})
_PAYWALLED_RESEARCH_PROVIDERS = frozenset(
    _fold_text(name) for name in (
        "Valor Econômico", "Estadão", "Folha de S.Paulo", "O Globo",
        "Brazil Journal", "Bloomberg Línea", "Bloomberg Linea",
    )
)

# Trusted research hosts whose automated HTML fetches currently return 403 or
# time out. They stay in _TRUSTED_RESEARCH_SOURCES so their headlines remain
# usable, but they rank last for the bounded body-fetch budget.
_UNEXTRACTABLE_RESEARCH_DOMAINS = frozenset({
    "br.investing.com",
    "investalk.bb.com.br",
    "analisa.genialinvestimentos.com.br",
})
_UNEXTRACTABLE_RESEARCH_PROVIDERS = frozenset(
    _fold_text(name) for name in (
        "investing.com",
        "investing.com brasil",
        "investing.com brasil - financas, cambio e investimentos",
        "investalk",
        "genial analisa",
    )
)

# Ordered longest/most-specific first so "UBS BB" matches before "UBS" and "Itaú BBA" before "Itaú".
RENOWNED_INSTITUTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("UBS BB", (r"\bubs\s*[-/]?\s*bb\b",)),
    ("BTG Pactual", (r"\bbtg\s+pactual\b", r"\bbtg\b")),
    ("XP Investimentos", (r"\bxp\s+investimentos\b", r"\bxp\s+research\b", r"\bxpi\b", r"\bxp\b")),
    ("Itaú BBA", (r"\bitau\s+bba\b",)),
    ("Bradesco BBI", (r"\bbradesco\s+bbi\b", r"\bbbi\b")),
    ("BB Investimentos", (r"\bbb\s+investimentos\b", r"\bbb\s*[-/]?\s*bi\b", r"\binvestalk\b")),
    ("Genial Investimentos", (r"\bgenial\s+investimentos\b", r"\bgenial\s+analisa\b", r"\bgenial\b")),
    ("Ágora Investimentos", (r"\bagora\s+investimentos\b", r"\bagora\b")),
    ("Inter Research", (r"\binter\s+research\b",)),
    ("Guide Investimentos", (r"\bguide\s+investimentos\b",)),
    ("Ativa Investimentos", (r"\bativa\s+investimentos\b", r"\bativa\s+research\b", r"\bativa\b")),
    ("Terra Investimentos", (r"\bterra\s+investimentos\b",)),
    ("Suno Research", (r"\bsuno\s+research\b",)),
    ("Empiricus", (r"\bempiricus\b",)),
    ("Safra", (r"\bbanco\s+safra\b", r"\bsafra\s+corretora\b", r"\bsafra\b")),
    ("Santander", (r"\bsantander\b",)),
    ("J.P. Morgan", (r"\bj\.?\s*p\.?\s*morgan\b", r"\bjpmorgan\b")),
    ("Goldman Sachs", (r"\bgoldman\s+sachs\b", r"\bgoldman\b")),
    ("Morgan Stanley", (r"\bmorgan\s+stanley\b",)),
    ("Bank of America", (r"\bbank\s+of\s+america\b", r"\bbofa\s+securities\b", r"\bbofa\b")),
    ("Citi", (r"\bcitigroup\b", r"\bcitibank\b", r"\bciti\b")),
    ("UBS", (r"\bubs\b",)),
    ("HSBC", (r"\bhsbc\b",)),
    ("Jefferies", (r"\bjefferies\b",)),
    ("Barclays", (r"\bbarclays\b",)),
    ("Bernstein", (r"\bbernstein\b",)),
    ("Deutsche Bank", (r"\bdeutsche\s+bank\b",)),
    ("Wells Fargo", (r"\bwells\s+fargo\b",)),
    ("RBC Capital", (r"\brbc\s+capital\b", r"\brbc\b")),
    ("Scotiabank", (r"\bscotiabank\b", r"\bscotia\b")),
    ("Evercore ISI", (r"\bevercore\s+isi\b", r"\bevercore\b")),
    ("TD Cowen", (r"\btd\s+cowen\b", r"\bcowen\b")),
    ("Piper Sandler", (r"\bpiper\s+sandler\b",)),
    ("Raymond James", (r"\braymond\s+james\b",)),
    ("Wedbush", (r"\bwedbush\b",)),
    ("Stifel", (r"\bstifel\b",)),
    ("Oppenheimer", (r"\boppenheimer\b",)),
    ("Wolfe Research", (r"\bwolfe\s+research\b",)),
    ("BMO Capital", (r"\bbmo\s+capital\b", r"\bbmo\b")),
    ("Mizuho", (r"\bmizuho\b",)),
    ("Macquarie", (r"\bmacquarie\b",)),
    ("BNP Paribas", (r"\bbnp\s+paribas\b",)),
)

_INSTITUTION_PATTERNS: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = tuple(
    (name, tuple(re.compile(pattern) for pattern in patterns))
    for name, patterns in RENOWNED_INSTITUTIONS
)

# Reject headlines with no institution in one scan. For matches, retain the
# ordered alias rules below (a more specific alias can occur later in the text).
_ANY_INSTITUTION = re.compile("|".join(
    pattern for _, patterns in RENOWNED_INSTITUTIONS for pattern in patterns
))

_PROVIDER_INSTITUTION = {
    "investalk": "BB Investimentos",
    "genial analisa": "Genial Investimentos",
    "xp investimentos": "XP Investimentos",
    "safra": "Safra",
}

_GRADE_MAP = {
    "strongbuy": "Compra forte",
    "buy": "Compra",
    "outperform": "Compra",
    "overweight": "Compra",
    "marketoutperform": "Compra",
    "sectoroutperform": "Compra",
    "accumulate": "Compra",
    "add": "Compra",
    "positive": "Compra",
    "hold": "Neutro",
    "neutral": "Neutro",
    "equalweight": "Neutro",
    "marketperform": "Neutro",
    "sectorperform": "Neutro",
    "sectorweight": "Neutro",
    "peerperform": "Neutro",
    "inline": "Neutro",
    "perform": "Neutro",
    "underperform": "Venda",
    "underweight": "Venda",
    "sell": "Venda",
    "reduce": "Venda",
    "negative": "Venda",
    "strongsell": "Venda forte",
}

_YAHOO_ACTION_MAP = {
    "raises": "Elevou",
    "up": "Elevou",
    "lowers": "Reduziu",
    "down": "Reduziu",
    "maintains": "Manteve",
    "reiterates": "Manteve",
    "main": "Manteve",
    "reit": "Manteve",
    "announces": "Iniciou",
    "init": "Iniciou",
    "initiates": "Iniciou",
}

_NUM = r"(\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?|\d+(?:[.,]\d{1,2})?)"
_CURR = r"(r\$|us\$|\$)"
_TARGET_KW = r"\b(?:preco[\s-]*alvos?|alvos?)\b"

# "de R$ 53 para R$ 60" / "passa de R$ 53 para R$ 60" (require currency on both sides so "de R$ 55 para 2027" is not misread as a range)
_RANGE_RE = re.compile(
    rf"(?:{_TARGET_KW})[^.;]*?\bde\s+{_CURR}\s*{_NUM}\s*,?\s+(?:para|a)\s+{_CURR}\s*{_NUM}",
    re.IGNORECASE,
)
# "corta/reduz/eleva/sobe/aumenta preço-alvo em R$ 8" -> delta, NOT a target level!
# A bounded gap keeps "corta preço-alvo da PETR4 em R$ 8" a revision amount too.
_DELTA_RE = re.compile(
    rf"\b(?:corta|cortou|reduz|reduziu|eleva|elevou|sobe|subiu|aumenta|aumentou|baixa|baixou)"
    rf"\s+(?:o\s+|os\s+)?(?:{_TARGET_KW})[^.;!?]{{0,60}}?\bem\s+{_CURR}\s*{_NUM}",
    re.IGNORECASE,
)
# "preço-alvo para R$ 65" / "preço-alvo de R$ 55,00" / "preço-alvo em R$ 48" / "preço-alvo: R$ 42"
_SINGLE_RE = re.compile(
    rf"(?:{_TARGET_KW})[^.;]{{0,32}}?(?:\b(?:para|de|em|a)\b|[:])\s*{_CURR}\s*{_NUM}",
    re.IGNORECASE,
)
_B3_TICKER_RE = re.compile(r"\b[A-Z][A-Z0-9]{3}(?:3|4|5|6|11|31)\b")

# --- Article-body extraction -------------------------------------------------

_BODY_CUR = r"(?P<cur{side}>r\$|us\$|\$)"
_BODY_NUM_TEXT = r"\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?|\d+(?:[.,]\d{1,2})?"
_BODY_NUM = r"(?P<num{side}>" + _BODY_NUM_TEXT + r")"
_KW_BODY = r"\b(?:pre[cç][a-z]{0,2}[\s-]*alvos?|alvos?)\b"
_BODY_STOP = r"[^.;!?]{0,90}?"
_BODY_VERBS = r"(?:cai|caiu|sobe|subiu|recua|recuou|avanca|avancou|vai|foi|fica|passa|passou|saiu)"
_CUR1, _CUR2 = _BODY_CUR.format(side="1"), _BODY_CUR.format(side="2")
_NUM1, _NUM2 = _BODY_NUM.replace("{side}", "1"), _BODY_NUM.replace("{side}", "2")

# (template, kind) pairs, tried in order: ranges first, then a delta verb, then a single level.
_BODY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(template, re.IGNORECASE), kind)
    for template, kind in (
        # "para R$ 48 ante R$ 56" / "de R$ 47, ante R$ 51 anteriormente" / "para R$ 48 (antes R$ 56)"
        (rf"{_KW_BODY}{_BODY_STOP}\b(?:para|a|de|em)\s+{_CUR1}\s*{_NUM1}\s*,?\s*(?:\(\s*)?"
         rf"(?:ante|antes|contra|vs\.?|frente\s+a)\s+(?:os?\s+)?{_CUR2}\s*{_NUM2}", "P2"),
        # "de R$ 75 para R$ 90" / "saiu de R$ 26,50, para R$ 16"
        # / "de R$ 89, que valia para o fim de 2026, para R$ 79"
        (rf"{_KW_BODY}{_BODY_STOP}\bde\s+{_CUR1}\s*{_NUM1}"
         rf"[^.;!?$]{{0,55}}?\s+(?:para|a)\s+{_CUR2}\s*{_NUM2}", "P1"),
        # "alvo cai a R$ 73"
        (rf"{_KW_BODY}[^.;!?]{{0,45}}?\b{_BODY_VERBS}\s+(?:a|para)\s+{_CUR1}\s*{_NUM1}", "P3"),
        # "coloca R$ 15 no preço-alvo"
        (rf"\b(?:coloca|colocou|fixa|fixou|situa|situou|estabelece|estabeleceu)\s+{_CUR1}\s*{_NUM1}"
         rf"\s+(?:no|para\s+o|como)\s+{_KW_BODY}", "P5"),
        # "fixado em R$ 48" / "novo preço-alvo é de R$ 60" / "preço-alvo da WEG é R$ 90"
        (rf"{_KW_BODY}{_BODY_STOP}(?:\b(?:para|de|em|a|e)\b|[:])\s*{_CUR1}\s*{_NUM1}", "P4"),
    )
)

_DELTA_BEFORE_BODY = re.compile(
    rf"\b(?:corta|cortou|reduz|reduziu|eleva|elevou|sobe|subiu|aumenta|aumentou|ajusta|ajustou|"
    rf"baixa|baixou|rebaixa|rebaixou)\s+(?:o\s+|os\s+)?{_KW_BODY}[^.;!?]{{0,60}}?"
    rf"(?P<delta>\bem\s+(?:r\$|us\$|\$)\s*(?:{_BODY_NUM_TEXT}))",
    re.IGNORECASE,
)
_DELTA_AFTER_BODY = re.compile(
    rf"{_KW_BODY}[^.;!?]{{0,95}}?\b(?:reduzid|cortad|elevad|aumentad|ajustad|revisad|rebaixad|"
    rf"reduz|corta|eleva|aumenta|ajusta|sobe|subiu|baixa|baixou)\w*\s+"
    rf"(?P<delta>\bem\s+(?:r\$|us\$|\$)\s*(?:{_BODY_NUM_TEXT}))",
    re.IGNORECASE,
)
_DELTA_NOUN_BODY = re.compile(
    rf"\b(?:corte|reducao|aumento|ajuste|elevacao|revisao)\s+de\s+"
    rf"(?:r\$|us\$|\$)\s*(?:{_BODY_NUM_TEXT})",
    re.IGNORECASE,
)
_BODY_SUFFIX_TRAP_RE = re.compile(
    r"^\s*(?:%|pontos?\b|bilh|milh|trilh|bi\b|mi\b|em\s+(?:jcp|dividendos?|proventos?))",
    re.IGNORECASE,
)
_BODY_PREFIX_TRAP_RE = re.compile(
    r"(?:dividendos?|jcp|juros\s+sobre\s+capital|proventos?|lucros?|receitas?|ebitda|"
    r"valor\s+de\s+mercado|capex|dividas?|fluxo\s+de\s+caixa|fcf|faturamento|multas?|"
    r"provis(?:ao|oes)|custos?|patrimonio)\s+(?:de|em|a)?\s*(?:r\$|us\$|\$)?\s*$",
    re.IGNORECASE,
)
_BODY_INDEX_RE = re.compile(r"\b(?:ibovespa|ibov|msci|s&p|nasdaq|indice)\b", re.IGNORECASE)
_DISTRIBUTION_RE = re.compile(
    r"\b(?:dividendos?|jcp|juros\s+sobre\s+capital|proventos?|payout|cupom)\b", re.IGNORECASE
)
_REFERENCE_PRICE_RE = re.compile(
    r"\b(?:fechamento|cotacao|preco\s+atual|ultimo\s+pregao|ultima\s+sessao|"
    r"negociad[oa]s?\s+a)\b",
    re.IGNORECASE,
)
_P1_GAP_BLOCK_RE = re.compile(
    r"\b(?:negociad\w*|cotad\w*|cotac\w*|fechou|fechamento|caindo|subindo|"
    r"recuando|avancando|operando|acao|acoes|papel|papeis|mantid\w*|manteve|"
    r"reiter\w*|pregao|sessao|dividendo\w*|jcp|provento\w*|lucro\w*|receita\w*)\b",
    re.IGNORECASE,
)
_PRIOR_TARGET_KW = (
    r"(?:\b(?:pre[cç][a-z]{0,2}[\s-]*alvos?|alvos?)\s+(?:anterior(?:mente)?|antigo|previo|antes)\b"
    r"|\b(?:antigo|anterior|previo)\s+(?:pre[cç][a-z]{0,2}[\s-]*alvos?|alvos?)\b)"
)
_PRIOR_TARGET_QUALIFIER_RE = re.compile(_PRIOR_TARGET_KW, re.IGNORECASE)
_PRIOR_ONLY_RE = re.compile(
    rf"{_PRIOR_TARGET_KW}[^.;!?$]{{0,20}}?"
    rf"(?:\b(?:para|de|em|a|e|era|foi)\b|[:])\s*{_CUR1}\s*{_NUM1}",
    re.IGNORECASE,
)
_SAME_SENTENCE_NEW_RE = re.compile(
    rf"\bnov[oa]\b[^.;!?$]{{0,25}}?"
    rf"(?:\b(?:para|de|em|a|e|fica|passa|vai|foi)\b|[:])\s*{_CUR1}\s*{_NUM1}",
    re.IGNORECASE,
)
_BODY_CONCEPT_RE = re.compile(r"\bpreco[\s-]*teto\b|\bpreco\s+justo\b", re.IGNORECASE)
_CURR_NUM_RE = re.compile(
    r"(?P<cur>r\$|us\$|\$)\s*(?P<num>" + _BODY_NUM_TEXT + r")",
    re.IGNORECASE,
)
_CLAUSE_LEVEL_RE = re.compile(
    r"(?:\b(?:para|de|em|a|e)\b|[:])\s*"
    + _BODY_CUR.format(side="1")
    + r"\s*"
    + _BODY_NUM.replace("{side}", "1"),
    re.IGNORECASE,
)
_TRUNCATION_MARKERS = ("[…]", "[...]", "…")
_TEASER_RE = re.compile(
    r"leia tambem|veja tambem|confira tambem|mais lidas|saiba mais|compartilhar|publicidade|"
    r"– money times|– infomoney|- money times|- infomoney",
    re.IGNORECASE,
)
_BODY_HTML_TAGS = "script, style, figure, img, table, nav, footer, aside"
_BODY_ACTION_RE = re.compile(
    r"\b(?:eleva|corta|reduz|rebaixa|inicia|estreia|mantem|reitera|revisa|projeta|estima|"
    r"atualiza|cobertura|analisa)"
)
_BODY_UPSIDE_RE = re.compile(
    r"\b(?:potencial(?:\s+de\s+(?:alta|valoriza\w*|retorno))?|upside|"
    r"valoriza\w*\s+de\s+\d|render\s+\d|subir\s+\d|"
    r"(?:alta|retorno)\s+de\s+(?:ate\s+)?\d{1,3}%)"
)


def _positive(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _parse_pt_number(raw: str) -> float | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", text):
        text = text.replace(".", "")
    elif "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")
    return _positive(text)


def _currency_code(symbol: str | None, default: str = "BRL") -> str:
    folded = _fold_text(symbol).strip()
    if folded == "r$":
        return "BRL"
    if folded in {"us$", "$"}:
        return "USD"
    return default


def normalize_institution(raw_name: str | None) -> str | None:
    """Return canonical institution name if recognized, else cleaned original."""
    text = str(raw_name or "").strip()
    if not text:
        return None
    folded = _fold_text(text)
    for canonical, patterns in _INSTITUTION_PATTERNS:
        if any(pattern.search(folded) for pattern in patterns):
            return canonical
    return text


def detect_renowned_institution(headline: str, provider: str = "") -> str | None:
    """Return the first renowned institution explicitly mentioned in headline or publisher."""
    folded = _fold_text(headline)
    if not _ANY_INSTITUTION.search(folded):
        return _PROVIDER_INSTITUTION.get(_fold_text(provider).strip())
    matches: list[tuple[int, str]] = []
    for canonical, patterns in _INSTITUTION_PATTERNS:
        for pattern in patterns:
            found = pattern.search(folded)
            if found:
                matches.append((found.start(), canonical))
                break
    if matches:
        matches.sort(key=lambda pair: pair[0])
        return matches[0][1]
    return _PROVIDER_INSTITUTION.get(_fold_text(provider).strip())


def _normalize_grade(raw_grade: str | None) -> str | None:
    key = re.sub(r"[^a-z]", "", _fold_text(raw_grade))
    if not key:
        return None
    return _GRADE_MAP.get(key)


def _normalize_yahoo_action(price_target_action: str | None, action: str | None) -> str | None:
    for candidate in (price_target_action, action):
        key = re.sub(r"[^a-z]", "", _fold_text(candidate))
        if key in _YAHOO_ACTION_MAP:
            return _YAHOO_ACTION_MAP[key]
    return None


def _extract_pt_recommendation(folded: str) -> str | None:
    if re.search(r"\bcompra\s+forte\b|\bstrong\s+buy\b", folded):
        return "Compra forte"
    if re.search(r"\bvenda\s+forte\b|\bstrong\s+sell\b", folded):
        return "Venda forte"
    if re.search(r"\b(?:compra|outperform|overweight|top\s+pick)\b", folded):
        return "Compra"
    if re.search(r"\b(?:neutr[oa]|manter|hold|equal[\s-]*weight|market\s+perform)\b", folded):
        return "Neutro"
    if re.search(r"\b(?:venda|underperform|underweight)\b", folded):
        return "Venda"
    return None


def _extract_pt_action(folded: str) -> str | None:
    if re.search(r"\b(?:eleva|elevou|sobe|subiu|aumenta|aumentou|revisa\s+para\s+cima)\b", folded):
        return "Elevou"
    if re.search(r"\b(?:corta|cortou|reduz|reduziu|rebaixa|rebaixou|passa\s+a\s+tesoura)\b", folded):
        return "Reduziu"
    if re.search(r"\b(?:inicia|iniciou|estreia|estreou)\b", folded):
        return "Iniciou"
    if re.search(r"\b(?:mantem|manteve|reitera|reiterou|confirma|confirmou)\b", folded):
        return "Manteve"
    return None


def _host_of(candidate: str) -> str:
    try:
        return (urllib.parse.urlsplit(str(candidate or "").strip()).hostname or "").lower().removeprefix("www.")
    except ValueError:
        return ""


def _host_matches(host: str, domains) -> bool:
    return bool(host) and any(host == domain or host.endswith(f".{domain}") for domain in domains)


def _is_trusted_research_source(source_url: str = "", provider: str = "", link: str = "") -> bool:
    if is_trusted_news_source(source_url=source_url, provider=provider, link=link):
        return True
    hosts = [_host_of(source_url), _host_of(link)]
    if any(_host_matches(host, _TRUSTED_RESEARCH_SOURCES) for host in hosts):
        return True
    if _fold_text(provider).strip() in (
        _TRUSTED_RESEARCH_PROVIDER_NAMES.keys() | _PROVIDER_INSTITUTION.keys()
    ):
        # Provider names only vouch for a source when no URL contradicts them.
        return not _host_of(source_url)
    return False


def _headline_matches_ticker(headline: str, ticker: str, company_name: str | None = None) -> bool:
    upper = str(headline or "").upper()
    canonical = str(ticker or "").strip().upper()
    if canonical and re.search(rf"\b{re.escape(canonical)}\b", upper):
        return True
    folded = _fold_text(headline)
    prefix = canonical[:4]
    names: list[str] = []
    if prefix in _ISSUER_ALIASES:
        names.extend(_ISSUER_ALIASES[prefix])
    if canonical in TICKER_TO_COMPANY:
        names.append(_fold_text(TICKER_TO_COMPANY[canonical]))
    if company_name:
        first_token = _fold_text(company_name).split()[0] if _fold_text(company_name).split() else ""
        if len(first_token) >= 4:
            names.append(first_token)
    return any(name and re.search(rf"\b{re.escape(name)}\b", folded) for name in names)


def parse_headline_target(
    headline: str,
    ticker: str,
    *,
    provider: str = "",
    current_price: float | None = None,
    stock_currency: str = "BRL",
    company_name: str | None = None,
) -> dict | None:
    """Extract an institutional price target or revision from a Portuguese financial headline.

    Returns ``None`` if the headline does not clearly reference the stock and a
    renowned institution, or if it does not mention a price target.
    """
    raw_title = str(headline or "").strip()
    if not raw_title or not _headline_matches_ticker(raw_title, ticker, company_name):
        return None
    folded = _fold_text(raw_title)
    if not re.search(_TARGET_KW, folded):
        return None
    institution = detect_renowned_institution(raw_title, provider)
    if not institution:
        return None

    # Reject ambiguous multi-stock headlines when extracting a numeric price level
    # unless only the same issuer's share classes appear (e.g. PETR3; PETR4).
    mentioned_tickers = {match.group(0) for match in _B3_TICKER_RE.finditer(raw_title.upper())}
    same_issuer = all(code[:4] == ticker[:4] for code in mentioned_tickers)
    allow_numeric = same_issuer or len(mentioned_tickers) <= 1

    target_price: float | None = None
    prior_target: float | None = None
    currency = stock_currency

    if allow_numeric and not _DELTA_RE.search(folded):
        range_match = _RANGE_RE.search(folded)
        if range_match:
            prior_curr, prior_raw, new_curr, new_raw = range_match.groups()
            prior_target = _parse_pt_number(prior_raw)
            target_price = _parse_pt_number(new_raw)
            currency = _currency_code(new_curr or prior_curr, stock_currency)
        else:
            single_match = _SINGLE_RE.search(folded)
            if single_match:
                curr_sym, val_raw = single_match.groups()
                target_price = _parse_pt_number(val_raw)
                currency = _currency_code(curr_sym, stock_currency)

    # Sanity-check numeric target against current price in the same currency to avoid
    # misparsing dividends, percentages, or unrelated figures.
    if target_price is not None and current_price is not None and currency == stock_currency:
        if target_price < current_price * 0.15 or target_price > current_price * 5.0:
            target_price = None
            prior_target = None

    recommendation = _extract_pt_recommendation(folded)
    action = _extract_pt_action(folded)

    if target_price is None and recommendation is None and action is None:
        return None

    upside = (
        compute_target_upside(current_price, target_price)
        if target_price is not None and current_price is not None and currency == stock_currency
        else None
    )

    return {
        "ticker": ticker,
        "institution": institution,
        "target_price": target_price,
        "prior_target": prior_target,
        "currency": currency,
        "upside": upside,
        "recommendation": recommendation,
        "action": action,
        "headline": raw_title,
    }


def _fold_with_map(value: str) -> tuple[str, list[int]]:
    """Fold text while keeping a folded-index -> original-index map."""
    folded: list[str] = []
    mapping: list[int] = []
    for index, char in enumerate(str(value or "")):
        for piece in _fold_text(char):
            folded.append(piece)
            mapping.append(index)
    return "".join(folded), mapping


def _normalize_body_text(raw: str) -> str:
    """Strip HTML, truncation markers, and publisher teasers from a body/description."""
    text = str(raw or "")
    if not text.strip():
        return ""
    try:
        soup = BeautifulSoup(text, "html.parser")
        for node in soup.select(_BODY_HTML_TAGS):
            node.decompose()
        text = soup.get_text(" ", strip=True)
    except Exception:
        text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", html.unescape(text)).strip()
    for marker in _TRUNCATION_MARKERS:
        if text.endswith(marker):
            trimmed = text[: -len(marker)].rstrip()
            cut = max(trimmed.rfind(token) for token in ".!?")
            text = trimmed[: cut + 1] if cut >= 0 else ""
            break
    if text:
        match = _TEASER_RE.search(_fold_text(text))
        if match:
            # Only a teaser needs a folded offset translated back to the original.
            _, mapping = _fold_with_map(text)
            text = text[: mapping[match.start()]].rstrip(" -–—:").strip()
    return text


def _mentions_other_issuer(sentence: str, ticker: str) -> bool:
    root = str(ticker or "").strip().upper()[:4]
    return any(
        code[:4] != root
        for code in _B3_TICKER_RE.findall(str(sentence or "").upper())
    )


def _body_number_rejected(
    folded: str,
    sentence: str,
    start: int,
    end: int,
    ticker: str,
    company_name: str | None = None,
) -> bool:
    if _BODY_SUFFIX_TRAP_RE.match(folded[end:end + 25]):
        return True
    prefix = folded[max(0, start - 40): start]
    if _BODY_PREFIX_TRAP_RE.search(prefix):
        return True
    if _BODY_INDEX_RE.search(folded) and not _headline_matches_ticker(sentence, ticker, company_name):
        return True
    return False


def _mask_span(text: str, start: int, end: int) -> str:
    return text[:start] + (" " * (end - start)) + text[end:]


def _mask_body_deltas(folded: str) -> str:
    """Replace delta-only currency phrases with spaces so real target levels remain matchable."""
    masked = folded
    for pattern in (_DELTA_NOUN_BODY,):
        for match in pattern.finditer(masked):
            masked = _mask_span(masked, match.start(), match.end())
    for pattern in (_DELTA_BEFORE_BODY, _DELTA_AFTER_BODY):
        for match in pattern.finditer(masked):
            start, end = match.span("delta")
            masked = _mask_span(masked, start, end)
    return masked


def _clause_target_for_ticker(
    folded: str,
    masked: str,
    sentence: str,
    ticker: str,
    company_name: str | None = None,
) -> dict | None:
    """When a sentence lists multiple currency targets (e.g. WEG and Vale), pick the clause matching ticker."""
    if not re.search(_KW_BODY, folded):
        return None
    for match in _CLAUSE_LEVEL_RE.finditer(masked):
        num_start, num_end = match.span("num1")
        local_prefix = folded[max(0, num_start - 45): num_start]
        if not _headline_matches_ticker(local_prefix, ticker, company_name):
            continue
        target_number = _parse_pt_number(match.group("num1"))
        if target_number is None:
            continue
        if _body_number_rejected(folded, sentence, num_start, num_end, ticker, company_name):
            continue
        return {
            "target_price": target_number,
            "prior_target": None,
            "currency": _currency_code(match.group("cur1")),
        }
    return None


def _no_leading_amount(masked: str, num_start: int) -> bool:
    """True when no other currency amount precedes the level starting at ``num_start``."""
    return all(amount.start("num") >= num_start for amount in _CURR_NUM_RE.finditer(masked))


def _trailing_amounts_labelled(masked: str, num_end: int) -> bool:
    """True when every amount after the level is labelled as a distribution or reference price."""
    extras = [amount for amount in _CURR_NUM_RE.finditer(masked) if amount.start("num") >= num_end]
    if not extras:
        return False
    prev_end = num_end
    for amount in extras:
        gap = masked[prev_end:amount.start("cur")]
        if not (_DISTRIBUTION_RE.search(gap) or _REFERENCE_PRICE_RE.search(gap)):
            return False
        prev_end = amount.end("num")
    return True


def _mentions_other_issuer_name(
    folded_span: str,
    ticker: str,
    company_name: str | None = None,
) -> bool:
    """True when a target attribution span explicitly names another known B3 issuer."""
    canonical = str(ticker or "").strip().upper()
    root = canonical[:4]
    own_aliases: set[str] = set(_ISSUER_ALIASES.get(root, ()))
    if canonical in TICKER_TO_COMPANY:
        own_aliases.add(_fold_text(TICKER_TO_COMPANY[canonical]))
    if company_name:
        first = _fold_text(company_name).split()
        if first and len(first[0]) >= 4:
            own_aliases.add(first[0])
    for other_root, aliases in _ISSUER_ALIASES.items():
        if other_root == root:
            continue
        for alias in aliases:
            if not alias or alias in own_aliases:
                continue
            if alias == "vale":
                if re.search(r"\b(?:da|de|para)\s+vale\b(?!\s+a\s+pena)", folded_span):
                    return True
            elif re.search(rf"\b{re.escape(alias)}\b", folded_span):
                return True
    return False


def _body_sentence_prior(
    sentence: str,
    ticker: str,
    company_name: str | None = None,
) -> dict | None:
    """Extract a prior-only target hint ("Preço-alvo anterior: R$ 55")."""
    folded = _fold_text(sentence)
    if "$" not in folded or not _PRIOR_TARGET_QUALIFIER_RE.search(folded):
        return None
    if _mentions_other_issuer(sentence, ticker):
        return None
    match = _PRIOR_ONLY_RE.search(folded)
    if not match:
        return None
    prior_number = _parse_pt_number(match.group("num1"))
    if prior_number is None:
        return None
    start, end = match.span("num1")
    if _body_number_rejected(folded, sentence, start, end, ticker, company_name):
        return None
    return {
        "target_price": None,
        "prior_target": prior_number,
        "currency": _currency_code(match.group("cur1")),
        "_prior_only": True,
    }


def _body_sentence_target(
    sentence: str,
    ticker: str,
    company_name: str | None = None,
    *,
    single_issuer: bool = False,
) -> dict | None:
    """Extract one target level from a single sentence, rejecting known traps."""
    folded = _fold_text(sentence)
    if "$" not in folded or "alvo" not in folded or _BODY_CONCEPT_RE.search(folded):
        return None
    if _mentions_other_issuer(sentence, ticker):
        return None
    masked = _mask_body_deltas(folded)
    inline_prior: tuple[float, str] | None = None
    prior_match = _PRIOR_ONLY_RE.search(masked) if _PRIOR_TARGET_QUALIFIER_RE.search(folded) else None
    masked_no_prior = masked
    if prior_match is not None:
        p_num = _parse_pt_number(prior_match.group("num1"))
        p_start, p_end = prior_match.span("num1")
        if p_num is not None and not _body_number_rejected(
            folded, sentence, p_start, p_end, ticker, company_name
        ):
            inline_prior = (p_num, _currency_code(prior_match.group("cur1")))
        masked_no_prior = _mask_span(masked, prior_match.start(), prior_match.end())
    elif _PRIOR_TARGET_QUALIFIER_RE.search(folded):
        # Mask dangling prior qualifiers ("alvo anterior ... era ...") so they do not feed P4.
        for qual in _PRIOR_TARGET_QUALIFIER_RE.finditer(masked):
            masked_no_prior = _mask_span(masked_no_prior, qual.start(), qual.end())

    multi_currency = len(list(_CURR_NUM_RE.finditer(masked_no_prior))) >= 2

    for pattern, kind in _BODY_PATTERNS:
        source = folded if kind in {"P1", "P2"} else masked_no_prior
        match = pattern.search(source)
        if not match:
            continue
        if kind == "P1":
            gap = source[match.end("num1"):match.start("cur2")]
            if gap.strip(" ,") not in {"para", "a"}:
                if not re.search(r"\bpara\s*$", gap) or _P1_GAP_BLOCK_RE.search(gap):
                    continue
        groups = match.groupdict()
        target_number = _parse_pt_number(groups.get("num1"))
        prior_number = _parse_pt_number(groups.get("num2")) if groups.get("num2") else None
        if target_number is None or (groups.get("num2") and prior_number is None):
            return None
        if _mentions_other_issuer_name(
            folded[match.start():match.start("num1")], ticker, company_name
        ):
            if multi_currency:
                clause_hit = _clause_target_for_ticker(
                    folded, masked_no_prior, sentence, ticker, company_name
                )
                if clause_hit is not None:
                    return clause_hit
            return None
        if kind in {"P1", "P2"}:
            if _currency_code(groups.get("cur1")) != _currency_code(groups.get("cur2")):
                return None
        elif multi_currency:
            # Guard against cross-issuer sentences like "preço-alvo da WEG em R$ 90 e o da Vale em R$ 80".
            num_start = match.start("num1")
            local_prefix = folded[max(0, num_start - 45): num_start]
            if not _headline_matches_ticker(local_prefix, ticker, company_name):
                clause_hit = _clause_target_for_ticker(
                    folded, masked_no_prior, sentence, ticker, company_name
                )
                if clause_hit is not None:
                    return clause_hit
                # In a single-issuer sentence whose extra amounts all follow the level and are
                # labelled as a distribution or reference price, that level is still this ticker's target.
                if not (single_issuer
                        and _no_leading_amount(masked_no_prior, num_start)
                        and _trailing_amounts_labelled(masked_no_prior, match.end("num1"))):
                    return None
        spans = [match.span("num1")]
        if groups.get("num2"):
            spans.append(match.span("num2"))
        if any(
            _body_number_rejected(folded, sentence, start, end, ticker, company_name)
            for start, end in spans
        ):
            return None
        if kind == "P1":
            return {
                "target_price": prior_number,
                "prior_target": target_number,
                "currency": _currency_code(groups.get("cur2")),
            }
        if kind == "P2":
            return {
                "target_price": target_number,
                "prior_target": prior_number,
                "currency": _currency_code(groups.get("cur1")),
            }
        result_currency = _currency_code(groups.get("cur1"))
        attached_prior = (
            inline_prior[0]
            if inline_prior is not None and inline_prior[1] == result_currency
            else None
        )
        return {
            "target_price": target_number,
            "prior_target": attached_prior,
            "currency": result_currency,
        }
    if prior_match is not None:
        new_match = _SAME_SENTENCE_NEW_RE.search(masked_no_prior, prior_match.end())
        if new_match:
            new_number = _parse_pt_number(new_match.group("num1"))
            new_start, new_end = new_match.span("num1")
            if (
                new_number is not None
                and not _body_number_rejected(
                    folded, sentence, new_start, new_end, ticker, company_name
                )
                and not _mentions_other_issuer_name(
                    folded[prior_match.start():new_start], ticker, company_name
                )
            ):
                new_currency = _currency_code(new_match.group("cur1"))
                attached_prior = (
                    inline_prior[0]
                    if inline_prior is not None and inline_prior[1] == new_currency
                    else None
                )
                return {
                    "target_price": new_number,
                    "prior_target": attached_prior,
                    "currency": new_currency,
                }
    return None


def _select_text_candidate(
    title: str,
    text: str,
    ticker: str,
    company_name: str | None,
    doc_roots: set[str],
) -> dict | None:
    """Attribute a body sentence to the ticker using named, carried, or single-issuer scope."""
    if not text:
        return None
    title_matches = _headline_matches_ticker(title, ticker, company_name)
    ticker_root = str(ticker or "").strip().upper()[:4]
    single_issuer = (
        (len(doc_roots) == 1 and ticker_root in doc_roots)
        or (len(doc_roots) == 0 and title_matches)
    )
    # A sentence naming our ticker keeps the topic scope alive for the next two
    # sentences (resetting on any other issuer). A prior-only sentence inside
    # that scope supplies the prior_target of the immediately next target sentence.
    carry_remaining = 0
    pending_prior: dict | None = None
    carried = single = None
    for raw_sentence in re.split(r"(?<=[.!?])\s+", text):
        sentence = raw_sentence.strip()
        if not sentence:
            continue
        if _mentions_other_issuer(sentence, ticker):
            carry_remaining = 0
            pending_prior = None
            continue
        names_ticker = _headline_matches_ticker(sentence, ticker, company_name)
        parsed = _body_sentence_target(
            sentence, ticker, company_name, single_issuer=single_issuer
        )
        if parsed is not None:
            if pending_prior is not None:
                if (
                    parsed.get("prior_target") is None
                    and pending_prior.get("currency") == parsed.get("currency")
                ):
                    parsed = {**parsed, "prior_target": pending_prior["prior_target"]}
                pending_prior = None
            if names_ticker:
                return parsed
            if carried is None and carry_remaining > 0:
                carried = parsed
            if single_issuer and single is None:
                single = parsed
        else:
            prior_hint = _body_sentence_prior(sentence, ticker, company_name)
            if prior_hint is not None and (names_ticker or carry_remaining > 0 or single_issuer):
                pending_prior = prior_hint
            else:
                # Strict 1-sentence TTL: never let a prior target leak across unrelated prose.
                pending_prior = None
        if names_ticker:
            carry_remaining = 2
        elif carry_remaining > 0:
            carry_remaining -= 1
    return carried or single


def _same_target(left: float | None, right: float | None) -> bool:
    if left is None or right is None or right == 0:
        return False
    return abs(left - right) / abs(right) <= 0.005


def parse_target_text(
    title: str,
    body: str,
    ticker: str,
    *,
    provider: str = "",
    description: str = "",
    current_price: float | None = None,
    stock_currency: str = "BRL",
    company_name: str | None = None,
) -> dict | None:
    """Extract an institutional target from headline, RSS description, and article body.

    The headline is authoritative for numeric levels; the article body outranks
    the description, and body levels only supplement a compatible headline prior.
    """
    raw_title = str(title or "").strip()
    body_text = _normalize_body_text(body)
    description_text = _normalize_body_text(description)
    combined = " ".join(part for part in (raw_title, description_text, body_text) if part)
    doc_roots = {code[:4] for code in _B3_TICKER_RE.findall(combined.upper())}

    headline = parse_headline_target(
        raw_title,
        ticker,
        provider=provider,
        current_price=current_price,
        stock_currency=stock_currency,
        company_name=company_name,
    )
    body_candidate = _select_text_candidate(raw_title, body_text, ticker, company_name, doc_roots)
    description_candidate = _select_text_candidate(
        raw_title, description_text, ticker, company_name, doc_roots
    )

    target_price: float | None = None
    prior_target: float | None = None
    currency = stock_currency

    headline_target = headline.get("target_price") if headline else None
    if headline_target is not None:
        target_price = headline_target
        prior_target = headline.get("prior_target")
        currency = headline.get("currency") or stock_currency
        body_target = body_candidate.get("target_price") if body_candidate else None
        if body_target is not None and _same_target(body_target, headline_target):
            if prior_target is None and body_candidate.get("prior_target") is not None:
                prior_target = body_candidate["prior_target"]
    else:
        numeric_candidate = None
        if body_candidate and body_candidate.get("target_price") is not None:
            numeric_candidate = body_candidate
        elif description_candidate and description_candidate.get("target_price") is not None:
            numeric_candidate = description_candidate
        if numeric_candidate:
            target_price = numeric_candidate.get("target_price")
            prior_target = numeric_candidate.get("prior_target")
            currency = numeric_candidate.get("currency") or stock_currency
        elif headline:
            currency = headline.get("currency") or stock_currency

    institution = None
    if headline:
        institution = headline.get("institution")
    if not institution:
        institution = detect_renowned_institution(raw_title, provider)
    if not institution and body_text:
        institution = detect_renowned_institution(body_text, "")
    if not institution and description_text:
        institution = detect_renowned_institution(description_text, "")
    if not institution:
        return None

    ticker_root = str(ticker or "").strip().upper()[:4]
    if not (
        _headline_matches_ticker(raw_title, ticker, company_name)
        or ticker_root in doc_roots
        or body_candidate is not None
        or description_candidate is not None
    ):
        return None
    if (
        headline is None
        and body_candidate is None
        and description_candidate is None
        and not re.search(_KW_BODY, _fold_text(combined))
    ):
        return None

    recommendation = headline.get("recommendation") if headline else None
    action = headline.get("action") if headline else None
    if recommendation is None:
        recommendation = _extract_pt_recommendation(_fold_text(raw_title))
    if action is None:
        action = _extract_pt_action(_fold_text(raw_title))
    if recommendation is None and body_text:
        recommendation = _extract_pt_recommendation(_fold_text(body_text))
    if action is None and body_text:
        action = _extract_pt_action(_fold_text(body_text))
    if recommendation is None and description_text:
        recommendation = _extract_pt_recommendation(_fold_text(description_text))
    if action is None and description_text:
        action = _extract_pt_action(_fold_text(description_text))

    if target_price is not None and currency == stock_currency:
        if target_price < 0.5:
            target_price = None
            prior_target = None
        elif current_price is not None and (
            target_price < current_price * 0.15 or target_price > current_price * 5.0
        ):
            target_price = None
            prior_target = None
    if target_price is None and prior_target is not None:
        prior_target = None

    if target_price is None and recommendation is None and action is None:
        return None

    upside = (
        compute_target_upside(current_price, target_price)
        if target_price is not None and current_price is not None and currency == stock_currency
        else None
    )

    return {
        "ticker": ticker,
        "institution": institution,
        "target_price": target_price,
        "prior_target": prior_target,
        "currency": currency,
        "upside": upside,
        "recommendation": recommendation,
        "action": action,
        "headline": raw_title,
    }


def _fetch_yahoo_upgrades_downgrades(symbol: str) -> pd.DataFrame:
    """Fetch Yahoo Finance ``upgrades_downgrades`` DataFrame for one symbol."""
    import yfinance as yf

    frame = yf.Ticker(symbol).upgrades_downgrades
    return frame if isinstance(frame, pd.DataFrame) else pd.DataFrame()


def _parse_yahoo_upgrades_downgrades(
    frame: pd.DataFrame,
    ticker: str,
    current_price: float | None,
    currency: str,
    *,
    now: dt.datetime | None = None,
) -> list[dict]:
    if frame is None or frame.empty:
        return []
    now = now or dt.datetime.now(dt.timezone.utc)
    cutoff = now - dt.timedelta(days=MAX_AGE_DAYS)
    rows: list[dict] = []
    seen_institutions: set[str] = set()

    # Sort newest first if index is datetime-like.
    ordered = frame.sort_index(ascending=False)
    for idx, row in ordered.iterrows():
        try:
            grade_dt = pd.Timestamp(idx)
            if pd.isna(grade_dt):
                continue
            if grade_dt.tzinfo is None:
                grade_dt = grade_dt.tz_localize("UTC")
            else:
                grade_dt = grade_dt.tz_convert("UTC")
        except (TypeError, ValueError):
            continue
        if grade_dt < cutoff or grade_dt > now + dt.timedelta(days=1):
            continue

        institution = normalize_institution(row.get("Firm"))
        if not institution or institution in seen_institutions:
            continue

        target_price = _positive(row.get("currentPriceTarget"))
        prior_target = _positive(row.get("priorPriceTarget"))
        recommendation = _normalize_grade(row.get("ToGrade"))
        action = _normalize_yahoo_action(row.get("priceTargetAction"), row.get("Action"))

        if target_price is None:
            continue

        seen_institutions.add(institution)
        rows.append({
            "ticker": ticker,
            "institution": institution,
            "target_price": target_price,
            "prior_target": prior_target,
            "currency": currency,
            "upside": compute_target_upside(current_price, target_price) if current_price else None,
            "recommendation": recommendation,
            "action": action,
            "published_at": grade_dt.strftime("%Y-%m-%d"),
            "source": "Yahoo Finance",
            "source_url": None,
            "headline": None,
        })
        if len(rows) >= MAX_ITEMS_PER_TICKER:
            break
    return rows


_RSS_AMBIGUOUS_ALIASES = frozenset({"vale", "b3", "tim", "via", "weg"})


def _clean_rss_alias(raw: str) -> str | None:
    text = " ".join(str(raw or "").split()).strip(" .")
    tokens = text.split()
    while tokens and _fold_text(tokens[-1]).strip(".") in {"s.a", "s/a", "sa", "cia", "companhia"}:
        tokens.pop()
    alias = " ".join(tokens).strip(" .")
    folded = _fold_text(alias)
    if len(folded) < 4 or folded in _RSS_AMBIGUOUS_ALIASES:
        return None
    if not re.search(r"[a-zà-ÿ]", folded):
        return None
    return alias


def _rss_company_alias(ticker: str, company_name: str | None = None) -> str | None:
    """Unambiguous issuer alias for RSS recall, derived deterministically from the ticker.

    Ticker maps win over a caller-supplied company name so the fetch path and
    the cache-clear path (which only knows the ticker) build the same query.
    """
    canonical = str(ticker or "").strip().upper()
    if canonical in TICKER_TO_COMPANY:
        alias = _clean_rss_alias(TICKER_TO_COMPANY[canonical])
        if alias:
            return alias
    prefix = canonical[:4]
    # B3SA3's root is B3SA; the shared prefix logic above already uses [:4].
    for raw in _ISSUER_ALIASES.get(prefix, ()):
        alias = _clean_rss_alias(raw)
        if alias:
            return alias[:1].upper() + alias[1:] if alias.islower() else alias
    if company_name:
        alias = _clean_rss_alias(company_name)
        if alias:
            return alias
    return None


def _rss_query(ticker: str, company_name: str | None = None) -> str:
    canonical = str(ticker or "").strip().upper()
    alias = _rss_company_alias(canonical, company_name)
    if alias and _fold_text(alias) != _fold_text(canonical):
        return f'({canonical} OR "{alias}") "preço-alvo" when:180d'
    return f'{canonical} "preço-alvo" when:180d'


def _normalize_rss_query(query: str) -> str:
    """Canonical RSS query used as the L1/L2 cache key."""
    return " ".join(str(query or "").split())


def _fetch_google_news_rss(query: str) -> bytes:
    url = (
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote(query)
        + "&hl=pt-BR&gl=BR&ceid=BR:pt-419"
    )
    req = urllib.request.Request(url, headers={"User-Agent": _RSS_USER_AGENT, "Accept-Encoding": "gzip"})
    limit = 2 * 1024 * 1024
    with google_rss.call(urllib.request.urlopen, req, timeout=_RSS_TIMEOUT_SECONDS,
                         context=_news_tls_context(), retries=1) as response:
        raw = response.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("Google News RSS exceeds 2 MB")
        if response.headers.get("Content-Encoding", "").lower() == "gzip":
            raw = _gunzip_bounded(raw, limit)
            if raw is None:
                raise ValueError("Invalid or oversized compressed Google News RSS")
        return raw


_RSS_ROOTS = frozenset({"rss", "feed"})


def _validate_rss_payload(raw: bytes) -> bytes:
    """Reject malformed XML and HTML error pages before they reach the cache."""
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError("Google News RSS returned malformed XML") from exc
    tag = root.tag if isinstance(root.tag, str) else ""
    if tag.startswith("{"):
        tag = tag.rsplit("}", 1)[-1]
    if tag.lower() not in _RSS_ROOTS:
        raise ValueError(f"Google News RSS returned unexpected root element {tag!r}")
    return raw


@cache_data(
    ttl=3600,
    persist=True,
    max_entries=512,
    namespace=f"{__name__}.google_news_rss",
)
def _fetch_google_news_rss_cached(normalized_query: str) -> bytes:
    """Cache only valid public RSS/Atom payloads.

    Transport/HTTP failures and malformed payloads raise out of the fetcher and
    are therefore never stored, while a valid feed with zero items is an
    ordinary cached success.
    """
    return _validate_rss_payload(_fetch_google_news_rss(normalized_query))


@cache_data(
    ttl=86400,
    persist=True,
    max_entries=1024,
    namespace=f"{__name__}.google_news_url",
    cache_if=bool,
)
def _resolve_google_news_url_cached(link: str) -> str:
    """Resolve a Google News link once per input link, persisting successes."""
    return resolve_google_news_url(link)


@cache_data(
    ttl=21600,
    persist=True,
    max_entries=512,
    namespace=f"{__name__}.article_text",
    cache_if=bool,
)
def _article_text_cached(url: str, _deadline: float | None = None) -> str:
    """Extract publisher text for one resolved URL, caching only valid text."""
    try:
        if _deadline is None:
            deadline = ARTICLE_FETCH_DEADLINE
        else:
            deadline = min(ARTICLE_FETCH_DEADLINE, float(_deadline))
            if deadline <= 0:
                return ""
        return extract_article_text(
            url,
            deadline=deadline,
            min_chars=BODY_MIN_CHARS,
        )
    except Exception as exc:
        logger.debug("Article text unavailable for %s: %s", url, exc)
        return ""


_REAL_ARTICLE_TEXT_CACHED = _article_text_cached


def _article_body_cached(link: str, deadline: float | None = None) -> str:
    """Resolve Google News links first, then reuse cached publisher article text.

    ``deadline`` is a ``time.monotonic`` limit: it is checked before URL
    resolution and again before the publisher extraction, so a slow resolution
    that finishes too late never starts another HTTP request.
    """
    url = str(link or "").strip()
    if not url:
        return ""
    try:
        if google_news_article_id(url):
            if deadline is not None and time.monotonic() >= deadline:
                return ""
            resolved = _resolve_google_news_url_cached(url)
            if not resolved:
                return ""
            url = resolved
        if deadline is None:
            return _article_text_cached(url)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return ""
        fetch_deadline = min(ARTICLE_FETCH_DEADLINE, remaining)
        if _article_text_cached is _REAL_ARTICLE_TEXT_CACHED:
            return _article_text_cached(url, _deadline=fetch_deadline)
        return _article_text_cached(url)
    except Exception as exc:
        logger.debug("Article body unavailable for %s: %s", url, exc)
        return ""


def _clear_article_body_cache(include_l2: bool = False) -> None:
    _article_text_cached.clear(include_l2=include_l2)
    _resolve_google_news_url_cached.clear(include_l2=include_l2)


_article_body_cached.clear = _clear_article_body_cache


_OPEN_RESEARCH_SUBDOMAINS = frozenset({"einvestidor.estadao.com.br"})


def _is_open_research_url(candidate: str) -> bool:
    raw = str(candidate or "").strip()
    if not raw:
        return False
    try:
        parts = urllib.parse.urlsplit(raw)
    except ValueError:
        return False
    host = (parts.hostname or "").lower().removeprefix("www.")
    if not host:
        return False
    if _host_matches(host, _OPEN_RESEARCH_SUBDOMAINS):
        return True
    if _host_matches(host, ("estadao.com.br",)):
        path = (parts.path or "").lower()
        if path.startswith("/einvestidor"):
            return True
    return False


def _is_paywalled_research_entry(entry: dict) -> bool:
    urls = [str(entry.get(field, "") or "").strip() for field in ("source_url", "link")]
    if any(_is_open_research_url(url) for url in urls):
        return False
    if _fold_text(entry.get("provider", "")).strip() in _PAYWALLED_RESEARCH_PROVIDERS:
        return True
    hosts = [_host_of(url) for url in urls]
    return any(_host_matches(host, _PAYWALLED_RESEARCH_DOMAINS) for host in hosts)


def _is_unextractable_research_entry(entry: dict) -> bool:
    provider = _fold_text(entry.get("provider", "")).strip()
    if provider in _UNEXTRACTABLE_RESEARCH_PROVIDERS:
        return True
    hosts = [_host_of(entry.get(field, "")) for field in ("source_url", "link")]
    return any(_host_matches(host, _UNEXTRACTABLE_RESEARCH_DOMAINS) for host in hosts)


def _body_priority(entry: dict) -> tuple[int, int, int, dt.datetime]:
    folded = _fold_text(f"{entry.get('title', '')} {entry.get('description', '')}")
    has_keyword = 1 if re.search(_TARGET_KW, folded) else 0
    # Extractable outlets always outrank known 403/timeout hosts (tier 0) so
    # dead domains never starve open HTML outlets regardless of headline wording.
    if _is_paywalled_research_entry(entry):
        fetch_tier = 1
    elif _is_unextractable_research_entry(entry):
        fetch_tier = 0
    else:
        fetch_tier = 2
    extractable = 1 if fetch_tier > 0 else 0
    return (extractable, has_keyword, fetch_tier, entry["published"])


def _enrich_entries_with_bodies(
    entries: list[dict],
    ticker: str,
    current_price: float | None,
    stock_currency: str,
    company_name: str | None,
    body_fetcher=None,
    _deadline: float | None = None,
) -> None:
    """Fill missing numeric targets from a small, bounded set of article bodies."""
    # The budget covers queueing *and* execution, so it starts before any work
    # is submitted to the pool.
    deadline = (
        time.monotonic() + BODY_FETCH_BUDGET_SECONDS
        if _deadline is None
        else float(_deadline)
    )
    numeric_institutions = {
        entry["parsed"]["institution"]
        for entry in entries
        if entry.get("parsed") and entry["parsed"].get("target_price") is not None
    }
    if len(numeric_institutions) >= MAX_BODY_FETCHES_PER_TICKER:
        return

    selected: list[dict] = []
    for entry in entries:
        parsed = entry.get("parsed")
        if parsed and parsed.get("target_price") is not None:
            continue
        if not (
            _headline_matches_ticker(entry["title"], ticker, company_name)
            or _headline_matches_ticker(entry["description"], ticker, company_name)
        ):
            continue
        combined = f"{entry['title']} {entry['description']}"
        folded = _fold_text(combined)
        institution = (parsed or {}).get("institution") or detect_renowned_institution(
            combined, entry["provider"]
        )
        if institution and institution in numeric_institutions:
            continue
        has_keyword = bool(re.search(_TARGET_KW, folded))
        if not has_keyword and not (
            (_BODY_ACTION_RE.search(folded) or _BODY_UPSIDE_RE.search(folded))
            and institution
        ):
            continue
        selected.append(entry)
    if not selected:
        return

    selected.sort(key=_body_priority, reverse=True)
    deduped: list[dict] = []
    seen_institutions: set[str] = set()
    for entry in selected:
        parsed = entry.get("parsed")
        combined = f"{entry['title']} {entry['description']}"
        institution = (parsed or {}).get("institution") or detect_renowned_institution(
            combined, entry["provider"]
        )
        if institution is not None:
            if institution in seen_institutions:
                continue
            seen_institutions.add(institution)
        deduped.append(entry)
        if len(deduped) >= MAX_BODY_FETCHES_PER_TICKER:
            break
    selected = deduped

    def fetch(entry: dict) -> str:
        # Queued work that outlived the shared budget is skipped before it can
        # take a semaphore permit or touch the network.
        if time.monotonic() >= deadline:
            return ""
        link = str(entry.get("link") or "")
        if not link.startswith(("http://", "https://")):
            return ""
        if body_fetcher is not None:
            return body_fetcher(link)
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not _BODY_SEMAPHORE.acquire(timeout=remaining):
            return ""
        try:
            if time.monotonic() >= deadline:
                return ""
            return _article_body_cached(link, deadline=deadline)
        finally:
            _BODY_SEMAPHORE.release()

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=_BODY_FETCH_WORKERS)
    try:
        futures = {pool.submit(fetch, entry): entry for entry in selected}
        remaining = max(0.0, deadline - time.monotonic())
        # Parse ready articles while slower publishers are still downloading.
        # Each future updates its own entry, preserving the feed's ranking.
        for future in concurrent.futures.as_completed(futures, timeout=remaining):
            entry = futures[future]
            try:
                body = future.result()
            except Exception as exc:
                logger.debug("Article body fetch failed for %s: %s", entry.get("link"), exc)
                continue
            if not body:
                continue
            enriched = parse_target_text(
                entry["title"],
                body,
                ticker,
                provider=entry["provider"],
                description=entry["description"],
                current_price=current_price,
                stock_currency=stock_currency,
                company_name=company_name,
            )
            if enriched:
                entry["parsed"] = enriched
    except concurrent.futures.TimeoutError:
        pass
    finally:
        # Stragglers must never block the API request.
        pool.shutdown(wait=False, cancel_futures=True)


def _parse_rss_institutional_targets(
    xml_data: bytes,
    ticker: str,
    current_price: float | None,
    stock_currency: str,
    company_name: str | None = None,
    *,
    now: dt.datetime | None = None,
    fetch_bodies: bool = False,
    body_fetcher=None,
) -> list[dict]:
    if not xml_data:
        return []
    now = now or dt.datetime.now(dt.timezone.utc)
    cutoff = now - dt.timedelta(days=RSS_MAX_AGE_DAYS)
    try:
        root = ET.fromstring(xml_data)
    except ET.ParseError:
        return []

    def text(node, tag):
        child = node.find(tag)
        return child.text.strip() if child is not None and child.text else ""

    # Google changes the article path for every item, but trust depends only
    # on hosts and publisher. Keep direct publisher URLs distinct.
    google_sources: dict[tuple[str, str], bool] = {}
    entries: list[dict] = []
    for item in root.findall(".//item"):
        title = text(item, "title")
        link = text(item, "link")
        raw_date = text(item, "pubDate")
        source_node = item.find("source")
        provider = source_node.text.strip() if source_node is not None and source_node.text else ""
        source_url = (source_node.attrib.get("url") or "").strip() if source_node is not None else ""
        if provider and title.endswith(f" - {provider}"):
            title = title[: -len(f" - {provider}")]
        if link.startswith("https://news.google.com/rss/articles/"):
            key = (source_url, provider)
            if key not in google_sources:
                google_sources[key] = _is_trusted_research_source(source_url, provider, link)
            trusted = google_sources[key]
        else:
            trusted = _is_trusted_research_source(source_url, provider, link)
        if not trusted:
            continue
        try:
            published = email.utils.parsedate_to_datetime(raw_date)
            if published is None:
                continue
            if published.tzinfo is None:
                published = published.replace(tzinfo=dt.timezone.utc)
            published = published.astimezone(dt.timezone.utc)
        except (TypeError, ValueError, OverflowError):
            continue
        if published < cutoff or published > now + dt.timedelta(days=1):
            continue

        description = rss_snippet(title, text(item, "description"), provider)
        parsed = parse_target_text(
            title,
            "",
            ticker,
            provider=provider,
            description=description,
            current_price=current_price,
            stock_currency=stock_currency,
            company_name=company_name,
        )
        entries.append({
            "title": title,
            "link": link,
            "source_url": source_url,
            "provider": provider,
            "published": published,
            "description": description,
            "parsed": parsed,
        })

    if fetch_bodies or body_fetcher is not None:
        try:
            _enrich_entries_with_bodies(
                entries,
                ticker,
                current_price,
                stock_currency,
                company_name,
                body_fetcher=body_fetcher,
            )
        except Exception as exc:
            # Body enrichment must never discard headline/description results.
            logger.debug("Institutional target body enrichment failed for %s: %s", ticker, exc)

    candidates: list[tuple[dt.datetime, dict]] = []
    for entry in entries:
        parsed = entry.get("parsed")
        if not parsed:
            continue
        entry_parsed = dict(parsed)
        entry_parsed["published_at"] = entry["published"].strftime("%Y-%m-%d")
        canonical_provider = (
            _TRUSTED_RESEARCH_PROVIDER_NAMES.get(_fold_text(entry["provider"]).strip())
            or _TRUSTED_PROVIDER_NAMES.get(_fold_text(entry["provider"]).strip())
        )
        entry_parsed["source"] = canonical_provider or entry["provider"] or "Notícia financeira"
        entry_parsed["source_url"] = (
            entry["link"] if entry["link"].startswith(("http://", "https://")) else None
        )
        candidates.append((entry["published"], entry_parsed))

    # Prefer numeric targets first, then newest date, keeping at most one entry per institution.
    candidates.sort(key=lambda pair: (pair[1]["target_price"] is not None, pair[0]), reverse=True)
    result: list[dict] = []
    seen_institutions: set[str] = set()
    for _, entry in candidates:
        inst = entry["institution"]
        if inst in seen_institutions:
            continue
        seen_institutions.add(inst)
        result.append(entry)
        if len(result) >= MAX_ITEMS_PER_TICKER:
            break
    return result


class _PartialEvidence(list):
    """Headlines are usable, but a throttled article can be retried later."""


class _Uncacheable(_PartialEvidence):
    """Result marker: keep this value out of the parsed-evidence cache."""


def _cacheable_evidence(value) -> bool:
    return not isinstance(value, _PartialEvidence)


@cache_data(
    ttl=3600,
    persist=True,
    max_entries=512,
    namespace=f"{__name__}.institutional_evidence.v{PARSER_VERSION}",
    cache_if=_cacheable_evidence,
)
def _fetch_institutional_targets_cached(
    canonical: str,
    _resolved_currency: str = "BRL",
    _resolved_company: str | None = None,
    _resolved_class: str = "acao_br",
) -> list[dict]:
    """Raw institutional evidence keyed by ticker only.

    Private parameters are ignored by ``cache_data``'s key, the parser version
    lives in the namespace, and the live share price is never an input:
    date/currency/plausibility/upside are applied when the evidence is served.
    """
    items: list[dict] = []
    transport_failed = False
    symbol = provider_symbol(canonical)

    # 1. Yahoo Finance structured analyst upgrades/downgrades (strong coverage for US/REITs).
    if _resolved_class != "acao_br":
        try:
            frame = _fetch_yahoo_upgrades_downgrades(symbol)
            items = _parse_yahoo_upgrades_downgrades(frame, canonical, None, _resolved_currency)
        except Exception as exc:
            transport_failed = True
            logger.warning("Yahoo upgrades_downgrades unavailable for %s: %s", canonical, exc)

    # 2. Trusted Brazilian financial RSS reports for B3 equities.
    if not items and _resolved_class == "acao_br":
        try:
            xml_data = _fetch_google_news_rss_cached(
                _normalize_rss_query(_rss_query(canonical, _resolved_company))
            )
            fetch_bodies = os.environ.get(_BODY_FETCH_ENV, "1") != "0"
            started = time.monotonic()
            items = _parse_rss_institutional_targets(
                xml_data,
                canonical,
                None,
                _resolved_currency,
                company_name=_resolved_company,
                fetch_bodies=fetch_bodies,
            )
            if fetch_bodies and google_articles.limited_since(started):
                return _PartialEvidence(items)
        except Exception as exc:
            transport_failed = True
            logger.warning("Institutional target RSS unavailable for %s: %s", canonical, exc)

    # A transport failure is not evidence of "no targets": leave it uncached so
    # the next call retries, while a successful empty search is cached normally.
    return _Uncacheable(items) if transport_failed else items


def _published_within_max_age(entry: dict, now: dt.datetime) -> bool:
    """Re-check date eligibility because cached evidence can outlive its window."""
    published = str(entry.get("published_at") or "").strip()
    if not published:
        return True
    try:
        day = dt.date.fromisoformat(published[:10])
    except ValueError:
        return True
    max_age = MAX_AGE_DAYS if str(entry.get("source") or "") == "Yahoo Finance" else RSS_MAX_AGE_DAYS
    return day >= (now - dt.timedelta(days=max_age)).date()


def get_institutional_targets(
    ticker: str,
    current_price: float | None = None,
    currency: str | None = None,
    company_name: str | None = None,
    asset_class: str | None = None,
) -> dict:
    """Fetch per-institution price targets for an equity or REIT.

    Uses Yahoo Finance ``upgrades_downgrades`` when available (US/global stocks
    and REITs) and falls back to trusted Brazilian financial RSS reports for B3
    equities where Yahoo does not expose per-firm calls.
    """
    canonical = str(ticker or "").strip().upper()
    if not canonical or is_synthetic_fixed_income(canonical):
        return {"ticker": canonical, "items": [], "sources": [], "failed": False}

    meta = asset_metadata(canonical)
    resolved_class = asset_class or meta["asset_class"]
    resolved_currency = str(currency or meta["currency"] or "BRL").upper()
    resolved_company = company_name or meta.get("company")
    price = _positive(current_price)

    call_with_freshness = getattr(_fetch_institutional_targets_cached, "call_with_freshness", None)
    if call_with_freshness is None:  # plain test double without cache metadata
        raw_items, evidence_meta = (
            _fetch_institutional_targets_cached(
                canonical, resolved_currency, resolved_company, resolved_class
            ),
            {},
        )
    else:
        raw_items, evidence_meta = call_with_freshness(
            canonical, resolved_currency, resolved_company, resolved_class
        )
    # A transport/parse failure is not the same as a successful empty search:
    # keep the distinction in the output without changing the existing keys.
    provider_failed = isinstance(raw_items, _Uncacheable) or bool(evidence_meta.get("error"))
    now = dt.datetime.now(dt.timezone.utc)
    items: list[dict] = []
    for entry in raw_items:
        item = dict(entry)
        if not _published_within_max_age(item, now):
            continue
        target_price = _positive(item.get("target_price"))
        item["target_price"] = target_price
        item_currency = str(item.get("currency") or resolved_currency).upper()
        if target_price is not None and item_currency != resolved_currency:
            # Never compare a level quoted in another currency with this price.
            item["upside"] = None
        elif (
            target_price is not None
            and price is not None
            and (target_price < price * 0.15 or target_price > price * 5.0)
        ):
            item["target_price"] = None
            item["prior_target"] = None
            target_price = None
        if target_price is None and item.get("recommendation") is None and item.get("action") is None:
            continue
        item["upside"] = (
            compute_target_upside(price, target_price)
            if target_price is not None and price is not None and item_currency == resolved_currency
            else None
        )
        items.append(item)

    sources = list(dict.fromkeys(item["source"] for item in items if item.get("source")))
    return {
        "ticker": canonical,
        "items": items,
        "sources": sources,
        "failed": provider_failed,
    }


def _call_clear(function, *args, include_l2: bool) -> None:
    try:
        function.clear(*args, include_l2=include_l2)
    except TypeError:
        function.clear(*args)


def _normalize_target_tickers(tickers) -> list[str]:
    queue: list = []
    for entry in tickers:
        if entry is None:
            continue
        if isinstance(entry, str):
            queue.append(entry)
        else:
            queue.extend(entry)
    normalized: list[str] = []
    for entry in queue:
        canonical = str(entry or "").strip().upper()
        if canonical and canonical not in normalized:
            normalized.append(canonical)
    return normalized


def _evict_rss_query(ticker: str, *, include_l2: bool) -> None:
    """Evict every RSS query variant the fetch path may have used for ``ticker``."""
    keys = {
        _normalize_rss_query(_rss_query(ticker)),
        _normalize_rss_query(_rss_query(ticker, asset_metadata(ticker).get("company"))),
    }
    for key in sorted(keys):
        _call_clear(_fetch_google_news_rss_cached, key, include_l2=include_l2)


def clear_institutional_targets_for_tickers(tickers) -> None:
    """Drop RSS discovery and parsed evidence for ``tickers`` only.

    URL resolutions and publisher article text are keyed by link/URL and stay
    valid, so a consensus refresh reuses them instead of refetching.
    """
    selected = _normalize_target_tickers((tickers,))
    if not selected:
        return
    for ticker in selected:
        _evict_rss_query(ticker, include_l2=True)
        _call_clear(_fetch_institutional_targets_cached, ticker, include_l2=True)


def _clear_institutional_target_caches(*tickers, include_l2: bool = True, **kwargs) -> None:
    requested = list(tickers)
    if kwargs.get("tickers") is not None:
        requested.append(kwargs["tickers"])
    if requested:
        # An explicit selection never widens to a global clear, even when the
        # iterable is empty: only the parameterless form clears everything.
        for ticker in _normalize_target_tickers(requested):
            _evict_rss_query(ticker, include_l2=include_l2)
            _call_clear(_fetch_institutional_targets_cached, ticker, include_l2=include_l2)
        return
    _call_clear(_fetch_institutional_targets_cached, include_l2=include_l2)
    _call_clear(_article_body_cached, include_l2=include_l2)
    _call_clear(resolve_google_news_url, include_l2=include_l2)
    _call_clear(_fetch_google_news_rss_cached, include_l2=include_l2)


get_institutional_targets.clear = _clear_institutional_target_caches
