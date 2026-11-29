"""Institutional price targets from Yahoo Finance and trusted financial reports.

Sources:
- Yahoo Finance ``upgrades_downgrades`` for US/global equities and REITs.
- Public Google News RSS filtered to trusted Brazilian financial outlets and
  renowned banks/research houses for B3 equities where Yahoo does not publish
  per-firm target history.

Never fabricates target prices: if an institution's report does not state an
explicit target level in the headline, ``target_price`` stays ``None``.
"""
from __future__ import annotations

import datetime as dt
import email.utils
import logging
import math
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import pandas as pd

from utils.assets import asset_metadata, is_synthetic_fixed_income, provider_symbol
from utils.cache import cache_data
from utils.market_data import compute_target_upside
from utils.news import (
    TICKER_TO_COMPANY,
    _ISSUER_ALIASES,
    _TRUSTED_PROVIDER_NAMES,
    _fold_text,
    is_trusted_news_source,
)

logger = logging.getLogger(__name__)

MAX_AGE_DAYS = 365
MAX_ITEMS_PER_TICKER = 12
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

_NUM = r"(\d{1,4}(?:[.,]\d{1,2})?)"
_CURR = r"(r\$|us\$|\$)"
_TARGET_KW = r"preco[\s-]*alvo|alvo"

# "de R$ 53 para R$ 60" / "passa de R$ 53 para R$ 60" (require currency on both sides so "de R$ 55 para 2027" is not misread as a range)
_RANGE_RE = re.compile(
    rf"(?:{_TARGET_KW})[^.;]*?\bde\s+{_CURR}\s*{_NUM}\s+(?:para|a)\s+{_CURR}\s*{_NUM}",
    re.IGNORECASE,
)
# "corta/reduz/eleva/sobe/aumenta preço-alvo em R$ 8" -> delta, NOT a target level!
_DELTA_RE = re.compile(
    rf"\b(?:corta|cortou|reduz|reduziu|eleva|elevou|sobe|subiu|aumenta|aumentou|baixa|baixou)\s+(?:o\s+)?(?:{_TARGET_KW})\s+em\s+{_CURR}\s*{_NUM}",
    re.IGNORECASE,
)
# "preço-alvo para R$ 65" / "preço-alvo de R$ 55,00" / "preço-alvo em R$ 48" / "preço-alvo: R$ 42"
_SINGLE_RE = re.compile(
    rf"(?:{_TARGET_KW})[^.;]{{0,32}}?(?:\b(?:para|de|em|a)\b|[:])\s*{_CURR}\s*{_NUM}",
    re.IGNORECASE,
)
_B3_TICKER_RE = re.compile(r"\b[A-Z]{4}(?:3|4|5|6|11)\b")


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
    if "," in text and "." in text:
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


def _is_trusted_research_source(source_url: str = "", provider: str = "", link: str = "") -> bool:
    if is_trusted_news_source(source_url=source_url, provider=provider, link=link):
        return True
    for candidate in (source_url, link):
        try:
            host = (urllib.parse.urlsplit(str(candidate or "").strip()).hostname or "").lower().removeprefix("www.")
        except ValueError:
            host = ""
        if host and any(host == domain or host.endswith(f".{domain}") for domain in _INSTITUTION_PORTALS):
            return True
    return _fold_text(provider).strip() in _PROVIDER_INSTITUTION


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


def _fetch_google_news_rss(query: str) -> bytes:
    url = (
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote(query)
        + "&hl=pt-BR&gl=BR&ceid=BR:pt-419"
    )
    req = urllib.request.Request(url, headers={"User-Agent": _RSS_USER_AGENT})
    with urllib.request.urlopen(req, timeout=_RSS_TIMEOUT_SECONDS) as response:
        return response.read()


def _parse_rss_institutional_targets(
    xml_data: bytes,
    ticker: str,
    current_price: float | None,
    stock_currency: str,
    company_name: str | None = None,
    *,
    now: dt.datetime | None = None,
) -> list[dict]:
    if not xml_data:
        return []
    now = now or dt.datetime.now(dt.timezone.utc)
    cutoff = now - dt.timedelta(days=MAX_AGE_DAYS)
    try:
        root = ET.fromstring(xml_data)
    except ET.ParseError:
        return []

    def text(node, tag):
        child = node.find(tag)
        return child.text.strip() if child is not None and child.text else ""

    candidates: list[tuple[dt.datetime, dict]] = []
    for item in root.findall(".//item"):
        title = text(item, "title")
        link = text(item, "link")
        raw_date = text(item, "pubDate")
        source_node = item.find("source")
        provider = source_node.text.strip() if source_node is not None and source_node.text else ""
        source_url = (source_node.attrib.get("url") or "").strip() if source_node is not None else ""
        if provider and title.endswith(f" - {provider}"):
            title = title[: -len(f" - {provider}")]
        if not _is_trusted_research_source(source_url=source_url, provider=provider, link=link):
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

        parsed = parse_headline_target(
            title,
            ticker,
            provider=provider,
            current_price=current_price,
            stock_currency=stock_currency,
            company_name=company_name,
        )
        if not parsed:
            continue
        parsed["published_at"] = published.strftime("%Y-%m-%d")
        canonical_provider = _TRUSTED_PROVIDER_NAMES.get(_fold_text(provider).strip())
        parsed["source"] = canonical_provider or provider or "Notícia financeira"
        parsed["source_url"] = link if link.startswith(("http://", "https://")) else None
        candidates.append((published, parsed))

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


@cache_data(ttl=3600)
def _fetch_institutional_targets_cached(
    canonical: str,
    resolved_currency: str,
    resolved_company: str | None,
    resolved_class: str,
) -> list[dict]:
    items: list[dict] = []
    symbol = provider_symbol(canonical)

    # 1. Yahoo Finance structured analyst upgrades/downgrades (strong coverage for US/REITs).
    if resolved_class != "acao_br":
        try:
            frame = _fetch_yahoo_upgrades_downgrades(symbol)
            items = _parse_yahoo_upgrades_downgrades(frame, canonical, None, resolved_currency)
        except Exception as exc:
            logger.warning("Yahoo upgrades_downgrades unavailable for %s: %s", canonical, exc)

    # 2. Trusted Brazilian financial RSS reports for B3 equities.
    if not items and resolved_class == "acao_br":
        try:
            xml_data = _fetch_google_news_rss(f'{canonical} "preço-alvo" when:180d')
            items = _parse_rss_institutional_targets(
                xml_data,
                canonical,
                None,
                resolved_currency,
                company_name=resolved_company,
            )
        except Exception as exc:
            logger.warning("Institutional target RSS unavailable for %s: %s", canonical, exc)

    return items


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
        return {"ticker": canonical, "items": [], "sources": []}

    meta = asset_metadata(canonical)
    resolved_class = asset_class or meta["asset_class"]
    resolved_currency = str(currency or meta["currency"] or "BRL").upper()
    resolved_company = company_name or meta.get("company")
    price = _positive(current_price)

    raw_items = _fetch_institutional_targets_cached(
        canonical, resolved_currency, resolved_company, resolved_class
    )
    items: list[dict] = []
    for entry in raw_items:
        item = dict(entry)
        target_price = item.get("target_price")
        item_currency = str(item.get("currency") or resolved_currency).upper()
        if (
            target_price is not None
            and price is not None
            and item_currency == resolved_currency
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
    return {"ticker": canonical, "items": items, "sources": sources}


get_institutional_targets.clear = _fetch_institutional_targets_cached.clear
