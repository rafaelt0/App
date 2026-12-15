"""Conservative, offline event evidence extracted from folded news headlines.

The module is intentionally independent of the RSS parser, the backend and any
network transport.  It recognizes four bounded event families in Brazilian
Portuguese and English and reports whether two headlines describe the same
event.  When the evidence is incomplete or contradictory it returns ``None``
so callers keep both stories instead of hiding a distinct one.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import re
import unicodedata


FAMILY_EARNINGS = "earnings"
FAMILY_DIVIDEND = "dividend"
FAMILY_M_AND_A = "m_and_a"
FAMILY_POLICY = "policy"

__all__ = [
    "FAMILY_DIVIDEND",
    "FAMILY_EARNINGS",
    "FAMILY_M_AND_A",
    "FAMILY_POLICY",
    "EventEvidence",
    "SubjectMatcher",
    "are_events_compatible",
    "compile_subject_lookup",
    "extract_event_evidence",
    "fold_headline",
]


# ---------------------------------------------------------------------------
# Folding and phrase matching
# ---------------------------------------------------------------------------

_WHITESPACE = re.compile(r"\s+")


def fold_headline(value) -> str:
    """Lowercase, strip accents and collapse whitespace (idempotent)."""
    raw = str(value or "")
    if raw.isascii():
        # NFKD/composing-mark removal and typographic replacements are no-ops
        # on ASCII, so avoid the Unicode walk for the common already-folded title.
        return _WHITESPACE.sub(" ", raw.casefold()).strip()
    text = unicodedata.normalize("NFKD", raw).casefold()
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = (
        text.replace("–", "-").replace("—", "-").replace("\u2212", "-")
        .replace("’", "'")
    )
    return _WHITESPACE.sub(" ", text).strip()


@functools.lru_cache(maxsize=None)
def _term_pattern(term: str) -> re.Pattern:
    return re.compile(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])")


def _find_any(text: str, phrases) -> tuple[str, int, int] | None:
    """Earliest phrase match, preferring the longest phrase at the same start."""
    best = None
    for phrase in phrases:
        # Terms are literal. Only pay for boundary checks on possible hits.
        if phrase not in text:
            continue
        match = _term_pattern(phrase).search(text)
        if not match:
            continue
        key = (match.start(), -len(phrase))
        if best is None or key < best[0]:
            best = (key, phrase, match)
    if best is None:
        return None
    _, phrase, match = best
    return phrase, match.start(), match.end()


def _contains_any(text: str, phrases) -> bool:
    for phrase in phrases:
        if phrase in text and _term_pattern(phrase).search(text):
            return True
    return False


def _canonical_year(value) -> int | None:
    if value in (None, ""):
        return None
    year = int(value)
    if year < 100:
        year += 2000 if year <= 49 else 1900
    return year


def _canonical_number(raw: str, *, has_scale: bool = False) -> float:
    """Parse a locale number: comma decimal in PT, dot decimal in EN."""
    text = str(raw or "").strip()
    text = text.replace("\u2212", "-").replace("–", "-").replace("—", "-")
    if not text:
        return 0.0
    if "." in text and "," in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        tail = text.rsplit(",", 1)[1]
        if has_scale and len(tail) == 3:
            text = text.replace(",", "")
        else:
            text = text.replace(",", ".")
    elif "." in text:
        parts = text.split(".")
        if len(parts) > 2:
            text = "".join(parts[:-1]) + "." + parts[-1]
        elif not has_scale and len(parts[-1]) == 3 and parts[0] not in ("", "0"):
            text = "".join(parts)
    try:
        return float(text)
    except ValueError:
        return 0.0


def _format_number(value: float) -> str:
    return f"{value:.12g}"


# ---------------------------------------------------------------------------
# Subject lookup
# ---------------------------------------------------------------------------

def _subject_index(subject_lookup) -> dict[str, tuple[str, ...]]:
    if not subject_lookup:
        return {}
    items = subject_lookup.items() if hasattr(subject_lookup, "items") else subject_lookup
    index: dict[str, tuple[str, ...]] = {}
    for canonical, aliases in items:
        names = [str(canonical)]
        if isinstance(aliases, str):
            names.append(aliases)
        else:
            names.extend(str(alias) for alias in (aliases or ()))
        folded = {fold_headline(name) for name in names if fold_headline(name)}
        if folded:
            index[str(canonical)] = tuple(sorted(folded, key=len, reverse=True))
    return index


@dataclass(frozen=True)
class SubjectMatcher:
    """A reusable, single-pass subject matcher.

    One combined longest-first alternation replaces the hundreds of separate
    alias patterns that used to thrash ``re._cache``.  Because the longest
    alias wins at a position, ``"banco central europeu"`` is consumed whole and
    never also reports ``"banco central"``.
    """

    pattern: re.Pattern
    alias_to_subjects: tuple[tuple[str, tuple[str, ...]], ...]
    subject_aliases: tuple[tuple[str, tuple[str, ...]], ...]

    @functools.cached_property
    def _alias_map(self) -> dict[str, tuple[str, ...]]:
        return dict(self.alias_to_subjects)

    @functools.cached_property
    def _subject_index(self) -> dict[str, tuple[str, ...]]:
        return dict(self.subject_aliases)

    def find(self, text: str) -> dict[str, int]:
        """Canonical subject id -> earliest character position of any alias."""
        aliases = self._alias_map
        found: dict[str, int] = {}
        for match in self.pattern.finditer(text):
            for canonical in aliases.get(match.group(0), ()):
                position = match.start()
                if canonical not in found or position < found[canonical]:
                    found[canonical] = position
        return found

    def index(self) -> dict[str, tuple[str, ...]]:
        return dict(self._subject_index)


def compile_subject_lookup(subject_lookup) -> SubjectMatcher:
    """Compile a subject lookup into one reusable longest-first matcher."""
    index = _subject_index(subject_lookup)
    alias_map: dict[str, set[str]] = {}
    for canonical, aliases in index.items():
        for alias in aliases:
            alias_map.setdefault(alias, set()).add(canonical)
    ordered = sorted(alias_map, key=len, reverse=True)
    if ordered:
        pattern = re.compile(
            r"(?<![a-z0-9])(?:" + "|".join(re.escape(alias) for alias in ordered)
            + r")(?![a-z0-9])"
        )
    else:
        pattern = re.compile(r"(?!x)x")
    return SubjectMatcher(
        pattern=pattern,
        alias_to_subjects=tuple(
            sorted((alias, tuple(sorted(ids))) for alias, ids in alias_map.items())
        ),
        subject_aliases=tuple(sorted(index.items())),
    )


def _subject_lookup_key(subject_lookup):
    if not subject_lookup:
        return ()
    items = subject_lookup.items() if hasattr(subject_lookup, "items") else subject_lookup
    key = []
    for canonical, aliases in items:
        if isinstance(aliases, str):
            alias_values = (aliases,)
        else:
            alias_values = tuple(sorted(str(alias) for alias in (aliases or ())))
        key.append((str(canonical), alias_values))
    return tuple(sorted(key))


@functools.lru_cache(maxsize=64)
def _compile_subject_lookup_cached(key) -> SubjectMatcher:
    return compile_subject_lookup(key)


def _as_subject_matcher(subject_lookup) -> SubjectMatcher:
    if isinstance(subject_lookup, SubjectMatcher):
        return subject_lookup
    return _compile_subject_lookup_cached(_subject_lookup_key(subject_lookup))


# ---------------------------------------------------------------------------
# Public evidence type
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EventEvidence:
    """A typed event signature.

    ``subjects`` are canonical subject ids (issuer, bank or deal party).
    ``facts`` is an immutable, unique-key mapping of the event-specific facts
    that must agree for two headlines to describe the same event.
    """

    family: str
    subjects: frozenset[str]
    stage: str | None = None
    period: str | None = None
    facts: tuple[tuple[str, str], ...] = ()

    def fact(self, name: str) -> str | None:
        for key, value in self.facts:
            if key == name:
                return value
        return None

    def fact_map(self) -> dict[str, str]:
        return dict(self.facts)

    @property
    def instrument(self) -> str | None:
        return self.fact("instrument")

    @property
    def direction(self) -> str | None:
        return self.fact("direction")


def are_events_compatible(first: EventEvidence | None, second: EventEvidence | None) -> bool:
    """True only when both headlines carry the same, non-contradictory event."""
    if not isinstance(first, EventEvidence) or not isinstance(second, EventEvidence):
        return False
    if first.family != second.family:
        return False
    if first.subjects != second.subjects:
        return False
    if first.stage != second.stage:
        return False
    if (first.period or None) != (second.period or None):
        return False

    left, right = first.fact_map(), second.fact_map()
    for key in left.keys() & right.keys():
        if left[key] != right[key]:
            return False

    shared = set(left) & set(right)
    if first.family == FAMILY_EARNINGS and first.period:
        return True
    if first.family == FAMILY_POLICY:
        # Instrument + direction alone is insufficient: a 25 bp cut and a cut
        # "to 2%" are different decisions.  Require a shared rate or move size.
        return any(key in shared for key in ("rate_pct", "size_bps"))
    return bool(shared)


# ---------------------------------------------------------------------------
# Shared exclusions
# ---------------------------------------------------------------------------

_INCIDENT_TERMS = (
    "interrupcao", "interrompe", "paralisacao", "paralisa", "apagao", "acidente",
    "vazamento", "incendio", "explosao", "greve", "falha", "rompimento",
    "suspensao", "embargo", "outage", "shutdown", "fire", "leak", "strike",
    "accident", "recall", "explosion", "refinaria",
)

_REACTION_TERMS = (
    "acao sobe", "acoes sobem", "acao cai", "acoes caem", "papel sobe",
    "papel cai", "shares rise", "shares fall", "shares jump", "shares drop",
    "stock rises", "stock falls", "stock jumps", "stock drops", "reage",
    "reacao", "reagiu", "sobe apos", "cai apos", "dispara apos", "despenca apos",
    "rallies after", "slides after", "jumps after", "falls after",
)

_PREVIEW_TERMS = (
    "previsao", "previsoes", "previsto", "previstos", "preve", "preveem",
    "espera", "esperam", "esperado", "esperados", "expectativa", "expectativas",
    "estimativa", "estimativas", "estimado", "projecao", "projecoes", "projeta",
    "consenso", "analista", "analistas", "pode", "podem", "deve", "devem",
    "ira", "vao", "vai", "outlook", "forecast", "forecasts", "preview",
    "expects", "expected", "estimate", "estimates", "consensus", "ahead of",
    "o que esperar", "revisa", "revisao", "revisou", "upgrade", "downgrade",
    "preco-alvo", "price target", "sinaliza", "sinal", "priced in",
)

_SESSION_TERMS = (
    "ibovespa", "dow jones", "s&p 500", "nasdaq", "pregão", "pregao",
    "wall street", "mercado financeiro", "stocks close", "stock market today",
    "fecha em alta", "fecha em baixa", "closes higher", "closes lower",
    "rallies", "slides",
)

# Hedges, rumours and open negotiations are not confirmed events.
_SPECULATION_TERMS = (
    "pode", "podem", "poderia", "poderiam", "estuda", "estudam", "avalia",
    "avaliam", "planeja", "planejam", "cogita", "cogitam", "negocia",
    "negociam", "may", "could", "might", "considers", "weighs", "eyes",
    "mulls",
)

# Denials and cancellations are not affirmative event reports.
_DENIAL_TERMS = (
    "nao", "rejeita", "rejeitou", "nega", "negou", "cancela", "cancelou",
    "desiste", "desistiu", "suspende", "suspendeu", "veto", "vetou",
    "rejects", "rejected", "denies", "denied", "calls off", "scraps",
    "abandons", "fails to", "failed to",
)


# ---------------------------------------------------------------------------
# Earnings release
# ---------------------------------------------------------------------------

_EARNINGS_VERBS = (
    "registra", "registrou", "reporta", "reportou", "divulga", "divulgou",
    "apresenta", "apresentou", "anuncia", "anunciou", "lucra", "lucrou",
    "reports", "reported", "posts", "posted", "announces", "announced",
    "discloses", "disclosed", "delivers", "delivered",
)

_EARNINGS_NOUNS = (
    "lucro", "lucros", "prejuizo", "prejuizos", "resultado", "resultados",
    "balanco", "earnings", "profit", "profits", "loss", "losses", "revenue",
    "receita", "receitas", "results",
)

_ORDINAL_QUARTERS_PT = {"primeiro": 1, "segundo": 2, "terceiro": 3, "quarto": 4}
_ORDINAL_QUARTERS_EN = {"first": 1, "second": 2, "third": 3, "fourth": 4}


def _extract_period(text: str) -> str | None:
    periods = set()

    def add(quarter, year):
        quarter = int(quarter)
        canonical_year = _canonical_year(year)
        periods.add(f"{canonical_year}Q{quarter}" if canonical_year else f"Q{quarter}")

    for match in re.finditer(r"\b([1-4])t\s*(\d{2,4})?\b", text):
        add(match.group(1), match.group(2))
    for match in re.finditer(r"\b([1-4])q\s*(\d{2,4})?\b", text):
        add(match.group(1), match.group(2))
    for match in re.finditer(r"\bq\s*([1-4])\b(?:\s*(?:de\s*)?(\d{2,4}))?", text):
        add(match.group(1), match.group(2))
    for match in re.finditer(r"\b([1-4])\s*[oº]?\s*trimestre(?:\s+de)?\s*(\d{2,4})?\b", text):
        add(match.group(1), match.group(2))
    for match in re.finditer(
        r"\b(primeiro|segundo|terceiro|quarto)\s+trimestre(?:\s+de)?\s*(\d{2,4})?\b", text
    ):
        add(_ORDINAL_QUARTERS_PT[match.group(1)], match.group(2))
    for match in re.finditer(
        r"\b(first|second|third|fourth)\s+quarter(?:\s+(?:of\s+)?(\d{4}))?", text
    ):
        add(_ORDINAL_QUARTERS_EN[match.group(1)], match.group(2))
    for match in re.finditer(r"\b(?:fy|exercicio(?:\s+de)?)\s*(\d{2,4})\b", text):
        year = _canonical_year(match.group(1))
        periods.add(f"{year}FY")

    if len(periods) != 1:
        return None
    return periods.pop()


def _earnings_evidence(text: str, subjects: dict[str, int]) -> EventEvidence | None:
    if len(subjects) != 1:
        return None
    if not _contains_any(text, _EARNINGS_VERBS) or not _contains_any(text, _EARNINGS_NOUNS):
        # "lucra"/"lucrou" is a complete reporting verb on its own.
        if not _contains_any(text, ("lucra", "lucrou")):
            return None
    if _contains_any(text, _PREVIEW_TERMS) or _contains_any(text, _REACTION_TERMS):
        return None
    if _contains_any(text, _INCIDENT_TERMS):
        return None

    period = _extract_period(text)
    if not period:
        return None

    facts: dict[str, str] = {}
    has_profit = _contains_any(text, ("lucro", "lucros", "lucra", "lucrou", "profit", "profits"))
    has_loss = _contains_any(text, ("prejuizo", "prejuizos", "loss", "losses"))
    if has_profit and has_loss:
        return None
    if has_loss:
        facts["result"] = "loss"
    elif has_profit:
        facts["result"] = "profit"
    elif _contains_any(text, ("receita", "receitas", "revenue")):
        facts["result"] = "revenue"

    amounts = _extract_amount_facts(text)
    if amounts is None:
        return None
    facts.update(amounts)
    percentages = _extract_percentage_facts(text)
    if percentages is None:
        return None
    facts.update(percentages)

    return EventEvidence(
        FAMILY_EARNINGS,
        frozenset(subjects),
        stage="release",
        period=period,
        facts=tuple(sorted(facts.items())),
    )


# ---------------------------------------------------------------------------
# Dividend
# ---------------------------------------------------------------------------

_DIVIDEND_NOUNS = (
    "dividendo", "dividendos", "jcp", "provento", "proventos", "payout",
    "dividend", "dividends",
)

_DIVIDEND_PROPOSED = (
    "propoe", "propos", "propõe", "proposta", "propuseram", "proposes",
    "proposed", "proposal",
)
_DIVIDEND_APPROVED = (
    "aprova", "aprovou", "aprovaram", "aprovado", "aprovada", "approves",
    "approved", "declares", "declared", "declara", "declarou",
)
_DIVIDEND_EX_DATE = (
    "ex-dividendo", "ex dividendo", "ex-dividend", "data ex", "negociacao ex",
    "ex date", "sem direito a dividendo",
)
_DIVIDEND_PAID = (
    "paga", "pagou", "pagaram", "pagamento", "pago", "pagos", "pays", "paid",
    "payment", "payable",
)

_CURRENCY_CODES = {
    "r$": "BRL", "brl": "BRL", "us$": "USD", "$": "USD", "usd": "USD",
    "€": "EUR", "eur": "EUR", "£": "GBP", "gbp": "GBP",
}
_SCALE_FACTORS = {
    "mil": 1e3, "milhao": 1e6, "milhoes": 1e6, "mi": 1e6, "mn": 1e6,
    "bilhao": 1e9, "bilhoes": 1e9, "bi": 1e9, "bn": 1e9,
    "trilhao": 1e12, "trilhoes": 1e12, "tri": 1e12, "tn": 1e12,
    "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12,
}
_NUMBER = r"\d+(?:[.,]\d+)*"
_AMOUNT_RE = re.compile(
    rf"(?P<sign_before>[+-])?\s*"
    rf"(?P<currency>r\$|us\$|\$|brl|usd|eur|gbp|£|€)\s*"
    rf"(?P<sign_after>[+-])?\s*(?P<number>{_NUMBER})\s*"
    rf"(?P<scale>milhoes|milhao|bilhoes|bilhao|trilhoes|trilhao|thousand|million|billion|trillion|mil|tri|bi|bn|mi|mn|tn)?(?![a-z])"
)


def _amount_fact(match: re.Match) -> str:
    """Canonical ``CURRENCY:signed-value`` for one amount match."""
    currency = _CURRENCY_CODES.get(match.group("currency"), "UNK")
    sign = match.group("sign_before") or match.group("sign_after") or ""
    scale_word = match.group("scale") or ""
    scale = _SCALE_FACTORS.get(scale_word, 1.0)
    value = _canonical_number(sign + match.group("number"), has_scale=bool(scale_word)) * scale
    return f"{currency}:{_format_number(value)}"


def _extract_amount_facts(text: str) -> dict[str, str] | None:
    """A single monetary amount fact, or ``None`` when contradictory."""
    amounts = {_amount_fact(match) for match in _AMOUNT_RE.finditer(text)}
    if len(amounts) > 1:
        return None
    return {"amount": next(iter(amounts))} if amounts else {}

_MONTHS = {
    "janeiro": 1, "fevereiro": 2, "marco": 3, "abril": 4, "maio": 5,
    "junho": 6, "julho": 7, "agosto": 8, "setembro": 9, "outubro": 10,
    "novembro": 11, "dezembro": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12,
    "jan": 1, "fev": 2, "feb": 2, "mar": 3, "abr": 4, "apr": 4, "mai": 5,
    "jun": 6, "jul": 7, "ago": 8, "aug": 8, "set": 9, "sep": 9, "out": 10,
    "oct": 10, "nov": 11, "dez": 12, "dec": 12,
}


def _canonical_date(day, month, year) -> str | None:
    try:
        day, month = int(day), int(month)
    except (TypeError, ValueError):
        return None
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return None
    canonical_year = _canonical_year(year)
    if canonical_year:
        return f"{canonical_year:04d}-{month:02d}-{day:02d}"
    return f"{month:02d}-{day:02d}"


def _date_kind(text: str, start: int) -> str:
    context = text[max(0, start - 40):start]
    if re.search(r"\bex\b|ex-dividend|ex-dividendo|data ex", context):
        return "ex_date"
    if re.search(r"pagamento|paga|pagou|payable|payment|pays|paid", context):
        return "payment_date"
    return "date"


def _extract_dates(text: str) -> dict[str, str]:
    found: dict[str, set[str]] = {}

    def add(kind: str, value: str | None):
        if value:
            found.setdefault(kind, set()).add(value)

    for match in re.finditer(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", text):
        add(_date_kind(text, match.start()), _canonical_date(match.group(1), match.group(2), match.group(3)))
    for match in re.finditer(r"\b(\d{1,2})\s+de\s+([a-z]+)(?:\s+de\s+(\d{2,4}))?\b", text):
        month = _MONTHS.get(match.group(2))
        if month:
            add(_date_kind(text, match.start()), _canonical_date(match.group(1), month, match.group(3)))
    for match in re.finditer(r"\b([a-z]+)\s+(\d{1,2})(?:,\s*(\d{2,4}))?\b", text):
        month = _MONTHS.get(match.group(1))
        if month:
            add(_date_kind(text, match.start()), _canonical_date(match.group(2), month, match.group(3)))
    for match in re.finditer(r"\b(\d{1,2})\s+([a-z]{3,9})(?:\s+(\d{2,4}))?\b", text):
        month = _MONTHS.get(match.group(2))
        if month:
            add(_date_kind(text, match.start()), _canonical_date(match.group(1), month, match.group(3)))

    if any(len(values) > 1 for values in found.values()):
        return {}
    return {kind: next(iter(values)) for kind, values in found.items()}


def _extract_dividend_amounts(text: str) -> dict[str, str] | None:
    """Typed amounts: ``per_share`` and ``total``; ``None`` means contradictory."""
    amounts: dict[str, str] = {}
    for match in _AMOUNT_RE.finditer(text):
        scale_word = match.group("scale") or ""
        scale = _SCALE_FACTORS.get(scale_word, 1.0)
        following = text[match.end():match.end() + 40]
        preceding = text[max(0, match.start() - 25):match.start()]
        if re.search(r"\b(?:por acao|per share|/acao|a share|each share)\b", following):
            kind = "per_share"
        elif re.search(r"\btotal\b|\bno total\b", following + " " + preceding):
            kind = "total"
        elif scale >= 1e6:
            kind = "total"
        else:
            kind = "per_share"
        key = f"amount_{kind}"
        canonical = _amount_fact(match)
        if key in amounts and amounts[key] != canonical:
            return None
        amounts[key] = canonical
    return amounts


def _dividend_evidence(text: str, subjects: dict[str, int]) -> EventEvidence | None:
    if len(subjects) != 1 or not _contains_any(text, _DIVIDEND_NOUNS):
        return None

    if _contains_any(text, _DIVIDEND_EX_DATE):
        stage = "ex_date"
    elif _contains_any(text, _DIVIDEND_PAID) and not _contains_any(text, _DIVIDEND_APPROVED):
        stage = "paid"
    elif _contains_any(text, _DIVIDEND_APPROVED):
        stage = "approved"
    elif _contains_any(text, _DIVIDEND_PROPOSED):
        stage = "proposed"
    else:
        return None

    amounts = _extract_dividend_amounts(text)
    if amounts is None:
        return None
    facts = dict(amounts)
    facts.update(_extract_dates(text))
    if not facts:
        return None
    return EventEvidence(
        FAMILY_DIVIDEND,
        frozenset(subjects),
        stage=stage,
        facts=tuple(sorted(facts.items())),
    )


# ---------------------------------------------------------------------------
# Acquisition or merger
# ---------------------------------------------------------------------------

_MNA_TRIGGERS = (
    "adquire", "adquiriu", "adquirir", "adquirida", "adquirido", "aquisicao",
    "compra", "comprou", "comprar", "comprada", "comprado", "buyout",
    "acquires", "acquired", "acquire", "acquisition", "merger", "fusao",
    "merges", "merge", "takeover", "oferta", "bid", "combina", "combinacao",
    "combination",
)

_MNA_MERGER_TERMS = ("fusao", "merger", "merges", "merge", "se fundem", "combinacao", "combination")

_MNA_STAGES = (
    ("close", (
        "conclui", "concluiu", "concluida", "concluido", "finaliza", "finalizou",
        "finalizada", "finalizado", "completes", "completed", "closes", "closed",
        "consumada", "consumado",
    )),
    ("regulatory_approval", (
        "aprova", "aprovou", "aprovado", "aprovada", "aprovacao", "cade",
        "antitrust", "regulador", "regulator", "regulators", "regulatory",
        "clears", "cleared", "autoriza", "autorizado", "approves", "approved",
    )),
    ("agreement", (
        "acordo", "acerta", "acertou", "assina", "assinou", "fecha", "fechou",
        "agreement", "agrees", "agreed", "signs", "signed", "deal",
    )),
    ("offer", (
        "oferta", "propoe", "proposta", "bid", "offer", "offers", "negotiates",
        "negocia", "talks", "estuda", "considers", "mulls",
    )),
)


def _mna_stage(text: str) -> str | None:
    for stage, phrases in _MNA_STAGES:
        if _contains_any(text, phrases):
            return stage
    if _contains_any(text, _MNA_TRIGGERS):
        return "agreement"
    return None


def _mna_evidence(text: str, subjects: dict[str, int]) -> EventEvidence | None:
    trigger = _find_any(text, _MNA_TRIGGERS)
    if not trigger or not subjects:
        return None
    _, start, _ = trigger

    is_merger = _contains_any(text, _MNA_MERGER_TERMS)
    stage = _mna_stage(text)
    if not stage:
        return None

    if is_merger:
        if len(subjects) < 2:
            return None
        parties = "|".join(sorted(subjects))
        return EventEvidence(
            FAMILY_M_AND_A,
            frozenset(subjects),
            stage=stage,
            facts=(("parties", parties),),
        )

    reversed_roles = bool(re.search(
        r"\b(?:e|foi|sera)\s+(?:adquirida|adquirido|comprada|comprado)\b"
        r"|\b(?:is|was|will be)\s+(?:acquired|bought)\b"
        r"|\b(?:recebe|recebeu)\s+(?:oferta|proposta)\b"
        r"|\b(?:receives|received)\s+(?:an?\s+)?(?:offer|bid)\b"
        r"|\balvo de\b|\btarget of\b",
        text,
    ))

    before = sorted((position, subject) for subject, position in subjects.items() if position < start)
    after = sorted((position, subject) for subject, position in subjects.items() if position > start)

    if reversed_roles:
        target = before[-1][1] if before else None
        buyer = after[0][1] if after else None
    else:
        buyer = before[-1][1] if before else None
        target = after[0][1] if after else None

    if not buyer or not target or buyer == target:
        return None
    return EventEvidence(
        FAMILY_M_AND_A,
        frozenset(subjects),
        stage=stage,
        facts=tuple(sorted((("buyer", buyer), ("target", target)))),
    )


# ---------------------------------------------------------------------------
# Policy decision
# ---------------------------------------------------------------------------

_BANK_ALIASES = {
    "bcb": ("copom", "banco central", "banco central do brasil", "bcb"),
    "fed": ("fed", "federal reserve", "fomc"),
    "ecb": ("ecb", "bce", "banco central europeu"),
    "boe": ("boe", "bank of england"),
    "boj": ("boj", "bank of japan"),
}

_POLICY_HOLD = (
    "mantem", "manteve", "manter", "mantem estavel", "manteve estavel",
    "deixa", "deixou", "inalterada", "inalterado", "sem alteracao",
    "sem mudanca", "estavel", "holds", "held", "hold", "leaves unchanged",
    "left unchanged", "keeps", "kept", "unchanged", "maintains", "maintained",
    "steady", "no change",
)
_POLICY_CUT = (
    "corta", "cortou", "corte", "reduz", "reduziu", "reducao", "baixa",
    "baixou", "diminui", "diminuiu", "cuts", "cut", "lowers", "lowered",
    "reduces", "reduced", "trims", "trimmed",
)
_POLICY_HIKE = (
    "eleva", "elevou", "aumenta", "aumentou", "aumento", "sobe", "subiu",
    "alta", "hikes", "hiked", "raises", "raised", "increases", "increased",
    "lifts", "lifted",
)

_POLICY_EXCLUDE = _PREVIEW_TERMS + (
    "aposta", "apostas", "precifica", "chance", "probabilidade", "odds",
    "survey", "pesquisa", "focus", "boletim", "minutes", "ata", "comentario",
    "comenta", "avalia", "analisa", "acompanha", "monitora", "reage",
    "reacao", "priced in", "sinaliza", "sinal",
)

_PERCENT_RE = re.compile(
    r"([+-]?)\s*(\d+(?:[.,]\d+)?)\s*"
    r"(%|por cento|percent|pct|pontos? percentuais?|p\.?\s*p\.?|percentage points?|basis points?|pontos?-base|bps?)(?![a-z])"
)


def _extract_percentage_facts(text: str) -> dict[str, str] | None:
    """A single signed percentage fact, or ``None`` when contradictory."""
    values = {
        _format_number(_canonical_number(match.group(1) + match.group(2)))
        for match in _PERCENT_RE.finditer(text)
    }
    if len(values) > 1:
        return None
    return {"change_pct": next(iter(values))} if values else {}


def _bank_kind(subject: str, index: dict[str, tuple[str, ...]]) -> str:
    aliases = set(index.get(subject, ()))
    aliases.add(subject)
    for bank, names in _BANK_ALIASES.items():
        if subject in names or aliases & set(names):
            return bank
    return subject


def _policy_instrument(text: str, bank: str) -> str | None:
    if _contains_any(text, ("selic", "meta selic", "taxa selic")):
        return "selic"
    if _contains_any(text, ("fed funds", "federal funds")):
        return "fed_funds"
    if _contains_any(text, ("deposit rate", "taxa de deposito")):
        return "deposit_rate"
    if _contains_any(text, (
        "juros", "juro", "taxa", "taxas", "interest rate", "interest rates",
        "rate", "rates", "taxa basica",
    )):
        if bank == "bcb":
            return "selic"
        if bank == "fed":
            return "fed_funds"
        return "policy_rate"
    return None


def _policy_evidence(text: str, subjects: dict[str, int], index: dict[str, tuple[str, ...]]) -> EventEvidence | None:
    if _contains_any(text, _POLICY_EXCLUDE):
        return None
    banks = {_bank_kind(subject, index) for subject in subjects}
    if len(banks) != 1:
        return None
    bank = banks.pop()

    directions = set()
    if _contains_any(text, _POLICY_HOLD):
        directions.add("hold")
    if _contains_any(text, _POLICY_CUT):
        directions.add("cut")
    if _contains_any(text, _POLICY_HIKE):
        directions.add("hike")
    if len(directions) != 1:
        return None
    direction = directions.pop()

    instrument = _policy_instrument(text, bank)
    if not instrument:
        return None

    rates: set[str] = set()
    sizes: set[str] = set()
    for match in _PERCENT_RE.finditer(text):
        value = _canonical_number(match.group(1) + match.group(2))
        unit = match.group(3)
        before = text[max(0, match.start() - 25):match.start()]
        if unit in ("bp", "bps", "basis point", "basis points", "ponto-base", "pontos-base"):
            sizes.add(_format_number(value))
        elif unit in ("p.p.", "pp", "ponto percentual", "pontos percentuais",
                      "ponto percentual", "percentage point", "percentage points") or \
                unit.replace(" ", "").startswith("p.p"):
            sizes.add(_format_number(value * 100))
        else:
            if direction == "hold":
                rates.add(_format_number(value))
            elif re.search(r"\b(?:para|a|at|to)\s*$", before):
                rates.add(_format_number(value))
            elif re.search(r"\b(?:em|de|by|from)\s*$", before) and re.search(
                r"corte|reducao|aumento|alta|cut|hike|reduction|increase", text
            ):
                sizes.add(_format_number(value * 100))
            else:
                rates.add(_format_number(value))

    if len(rates) > 1 or len(sizes) > 1:
        return None
    if direction == "hold":
        if not rates or (sizes and any(size != "0" for size in sizes)):
            return None
    elif not rates and not sizes:
        return None

    facts = {"direction": direction, "instrument": instrument}
    if rates:
        facts["rate_pct"] = rates.pop()
    if sizes:
        facts["size_bps"] = sizes.pop()
    return EventEvidence(
        FAMILY_POLICY,
        frozenset({bank}),
        stage="decision",
        facts=tuple(sorted(facts.items())),
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def _event_cues(text: str, subjects: dict[str, int], index: dict[str, tuple[str, ...]]) -> set[str]:
    """Cheap family mentions used only to reject multi-event headlines."""
    cues: set[str] = set()
    earnings_verb = _contains_any(text, _EARNINGS_VERBS) or _contains_any(text, ("lucra", "lucrou"))
    if earnings_verb and _contains_any(text, _EARNINGS_NOUNS):
        cues.add(FAMILY_EARNINGS)
    if _contains_any(text, _DIVIDEND_NOUNS) and any(
        _contains_any(text, phrases)
        for phrases in (_DIVIDEND_EX_DATE, _DIVIDEND_PAID, _DIVIDEND_APPROVED, _DIVIDEND_PROPOSED)
    ):
        cues.add(FAMILY_DIVIDEND)
    if subjects and _find_any(text, _MNA_TRIGGERS):
        cues.add(FAMILY_M_AND_A)
    banks = {_bank_kind(subject, index) for subject in subjects}
    directions = {
        direction
        for direction, phrases in (
            ("hold", _POLICY_HOLD), ("cut", _POLICY_CUT), ("hike", _POLICY_HIKE)
        )
        if _contains_any(text, phrases)
    }
    if len(banks) == 1 and len(directions) == 1:
        cues.add(FAMILY_POLICY)
    return cues


def extract_event_evidence(folded_title: str, subject_lookup) -> EventEvidence | None:
    """Return typed evidence for one unambiguous event, else ``None``.

    ``subject_lookup`` is either a compiled :class:`SubjectMatcher` or the raw
    canonical-subject-id -> aliases mapping (an iterable of ``(id, aliases)``
    pairs also works; raw lookups are compiled and cached).  It should include
    issuers, share-class aliases and central banks relevant to the feed.
    """
    text = fold_headline(folded_title)
    if not text:
        return None
    matcher = _as_subject_matcher(subject_lookup)
    subjects = matcher.find(text)
    if not subjects:
        return None
    index = matcher.index()

    # A generic market-session or reaction headline is not an event report.
    if _contains_any(text, _SESSION_TERMS) and _contains_any(text, _REACTION_TERMS):
        return None

    # Hedges, denials and operational incidents are never one confirmed event.
    if _contains_any(text, _SPECULATION_TERMS):
        return None
    if _contains_any(text, _DENIAL_TERMS):
        return None
    if _contains_any(text, _INCIDENT_TERMS):
        return None

    # More than one event family in one headline is ambiguous; keep both stories.
    cues = _event_cues(text, subjects, index)
    if len(cues) > 1:
        return None
    has_profit_verb = _contains_any(text, ("lucra", "lucrou"))
    if not cues and not has_profit_verb:
        return None

    evidences = []
    if FAMILY_EARNINGS in cues or has_profit_verb:
        evidences.append(_earnings_evidence(text, subjects))
    if FAMILY_DIVIDEND in cues:
        evidences.append(_dividend_evidence(text, subjects))
    if FAMILY_M_AND_A in cues:
        evidences.append(_mna_evidence(text, subjects))
    if FAMILY_POLICY in cues:
        evidences.append(_policy_evidence(text, subjects, index))
    found = [item for item in evidences if item is not None]
    if len(found) != 1:
        return None
    return found[0]
