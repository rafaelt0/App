"""Framework-independent numerical parsing and financial lookup helpers."""

import datetime as dt
import math
import re

import pandas as pd


# A cell already written in scientific notation ("1e-05", "1.5e+20", "-3.2E-4"), optionally
# wrapped in a currency or a percent sign. No space around the exponent: "1,5 e 2" is two cells.
_SCIENTIFIC_RE = re.compile(
    r"(?:r\$|us\$|\$)?\s*[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)[eE][+-]?\d+\s*%?",
    re.IGNORECASE,
)
# In pt-BR a dot before exactly three digits groups thousands ("12.345" is 12,345;
# "0.123" stays a decimal because a thousands group never starts with zero).
_THOUSANDS_DOT_RE = re.compile(r"[+-]?[1-9]\d{0,2}(?:\.\d{3})+")


def _scientific_text(raw_text: str) -> str | None:
    """Return the cell in parseable scientific notation, or None when it is not one."""
    if not _SCIENTIFIC_RE.fullmatch(raw_text):
        return None
    return re.sub(r"[^\d.,+\-eE]", "", raw_text).replace(",", ".").replace("E", "e")


def normalize_numeric_text(value):
    """Normalize Brazilian or international numeric text to a parseable string."""
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, float):
        # Already numeric: keep the value instead of re-parsing its spelling, which would
        # turn 1e-05 into "1-05". Non-finite numbers have no parsable text.
        return repr(float(value)) if math.isfinite(value) else ""
    if isinstance(value, int):
        return repr(value)

    raw_text = str(value).strip()
    parenthetical_negative = raw_text.startswith("(") and raw_text.endswith(")")
    scientific = _scientific_text(raw_text[1:-1].strip() if parenthetical_negative else raw_text)
    if scientific is not None:
        if parenthetical_negative and not scientific.startswith("-"):
            return f"-{scientific}"
        return scientific

    text = re.sub(r"[^0-9,.\-]", "", raw_text)
    if not text:
        return None

    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif text.count(",") > 1:
        text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")
    elif text.count(".") > 1 or _THOUSANDS_DOT_RE.fullmatch(text):
        text = text.replace(".", "")
    if parenthetical_negative and not text.startswith("-"):
        text = f"-{text}"

    return text


def finite_number(value) -> float | None:
    """Return ``value`` as a finite float, or None when the source published no number."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def epoch_date(value) -> str | None:
    """UTC calendar date for a Yahoo epoch stamp, or None when it is missing or invalid."""
    epoch = finite_number(value)
    if epoch is None or epoch <= 0:
        return None
    try:
        return dt.datetime.fromtimestamp(epoch, dt.timezone.utc).date().isoformat()
    except (OSError, OverflowError, ValueError):
        return None


def get_ev_ebitda_context(setor: str):
    """Returns (alt_metric, reason) when EV/EBITDA doesn't apply, or None if it applies normally."""
    s = setor.lower() if setor else ""
    if any(k in s for k in ("banco", "crédito", "credito", "câmbio", "cambio", "intermediários financeiros", "intermediarios financeiros")):
        return (
            "P/L · P/VP",
            "Bancos: resultado financeiro é a atividade-fim — EV/EBITDA não se aplica.",
        )
    if any(k in s for k in ("seguro", "previdência", "previdencia", "resseguro")):
        return (
            "P/L · P/VP",
            "Seguradoras: lucro atrelado ao resultado financeiro (float) — EV/EBITDA não se aplica.",
        )
    if any(k in s for k in ("holding", "participação", "participacao")):
        return (
            "Desconto sobre NAV",
            "Holdings: receita de equivalência patrimonial — EBITDA é quase nulo ou negativo.",
        )
    if any(k in s for k in ("tecnologia", "software", "internet", "programas e serviços", "programas e servicos")):
        return (
            "EV/Sales",
            "Tech em crescimento: EBITDA frequentemente negativo pelo reinvestimento agressivo.",
        )
    if any(
        k in s
        for k in ("exploração", "exploracao", "pré-operacional", "pre-operacional")
    ):
        return (
            "EV/Recursos · DCF",
            "Empresa pré-operacional: sem receita, EBITDA estruturalmente negativo.",
        )
    return None


def extract_debt_metric(row, aliases):
    """Tenta extrair uma métrica testando vários nomes de coluna possíveis."""
    for name in aliases:
        if name in row.index:
            v = pd.to_numeric(normalize_numeric_text(row[name]), errors="coerce")
            if not pd.isna(v):
                return v
    return None


def format_large_br_currency(value):
    """Formata valor em R$ com sufixo B/M; ausente ou não finito vira '—'."""
    number = finite_number(value)
    if number is None:
        return "—"
    if abs(number) >= 1e9:
        return f"R$ {number / 1e9:,.2f} B"
    if abs(number) >= 1e6:
        return f"R$ {number / 1e6:,.2f} M"
    return f"R$ {number:,.2f}"


def format_large_number(value):
    """Formata número grande com sufixo B/M/K; ausente ou não finito vira '—'."""
    number = finite_number(value)
    if number is None:
        return "—"
    for scale, suffix, digits in ((1e9, "B", 2), (1e6, "M", 2), (1e3, "K", 1)):
        if abs(number) >= scale:
            return f"{number / scale:,.{digits}f} {suffix}"
    return f"{number:,.0f}"
