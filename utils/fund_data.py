"""Fund detail enrichment, fixed-income reference rates and Yahoo fund fields.

Sources, all read directly and never inferred:
- Fundamentus' FII detail page. The dedicated `fii_detalhes.php?papel=` endpoint
  currently answers HTTP 200 with a PHP fatal error, so the live
  `detalhes.php?papel=` page is used: it publishes the same FII block
  (vacância, cap rate, FFO yield, imóveis, segmento, gestão).
- Banco Central SGS series for the CDI annualized rate (4389) and the trailing
  12-month IPCA (13522), used only to describe modeled fixed-income terms.
- Yahoo Finance fields already present in the shared `info` payload.

Nothing here invents a value: a field the source omits stays None.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from typing import Any

import pandas as pd
import requests

from utils import http_client
from utils.cache import cache_data
from utils.formatting import epoch_date, finite_number

logger = logging.getLogger(__name__)

FUNDAMENTUS_DETAIL_URL = "https://www.fundamentus.com.br/detalhes.php"
FUNDAMENTUS_HEADERS = {"User-Agent": "Mozilla/5.0"}
FII_DETAIL_TTL = 6 * 3600
# Tests replace ``requests.get`` (sometimes on this module's imported name), so
# the pooled keep-alive transport is used only while the default client is in
# place; otherwise the patched callable keeps intercepting the request.
_DEFAULT_REQUESTS_GET = requests.get


def _http_get(url, **kwargs):
    """GET through the shared pooled session unless ``requests.get`` was patched."""
    if requests.get is _DEFAULT_REQUESTS_GET:
        return http_client.http_get(url, **kwargs)
    return requests.get(url, **kwargs)

# Banco Central SGS: CDI anualizado (base 252) and IPCA acumulado em 12 meses.
BCB_CDI_SERIES = 4389
BCB_IPCA_SERIES = 13522
_BCB_TIMEOUT_SECONDS = 8
# Same defaults `build_synthetic_fixed_income_prices` applies when the BCB series is unavailable.
MODEL_CDI_FALLBACK = 13.75
MODEL_IPCA_FALLBACK = 4.62


def _number(value: Any) -> float | None:
    """Parse a Fundamentus cell: '10,5%' -> 10.5, '2.031.742' -> 2031742.0, '-' -> None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return finite_number(value)
    text = re.sub(r"<[^>]+>", "", str(value or "")).strip()
    text = text.replace("%", "").replace("\xa0", "").replace(" ", "")
    if text in {"", "-", "—", "N/A", "nan", "None"}:
        return None
    if "," in text:
        text = text.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", text):
        text = text.replace(".", "")
    return finite_number(text)


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = re.sub(r"<[^>]+>", "", str(value)).strip()
    return None if text in {"", "-", "—", "N/A", "nan", "None"} else text


def _date(value: Any) -> str | None:
    text = _text(value)
    if not text:
        return None
    for pattern in ("%d/%m/%Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(text[:10], pattern).date().isoformat()
        except ValueError:
            continue
    return None


# ── FII / Fiagro / FI-Infra detail ─────────────────────────────────────────────


def _label_pairs(html: str) -> dict[str, str]:
    """Every Fundamentus label/value cell pair, keyed by the cleaned label text."""
    try:
        tables = pd.read_html(StringIO(html), decimal=",", thousands=".", flavor="lxml")
    except ValueError:
        return {}
    pairs: dict[str, str] = {}
    for table in tables:
        for row in table.itertuples(index=False, name=None):
            cells = ["" if pd.isna(cell) else str(cell) for cell in row]
            for index in range(0, len(cells) - 1, 2):
                label = cells[index].lstrip("?").strip()
                if label and label.lower() != "nan":
                    pairs[label] = cells[index + 1]
    return pairs


def parse_fii_detail_html(html: str) -> dict[str, Any] | None:
    """Map the Fundamentus FII detail block into B3Lab fields, or None when absent."""
    pairs = _label_pairs(html)
    if not _text(pairs.get("FII")) or not _text(pairs.get("Segmento")):
        return None
    detail = {
        "ticker": _text(pairs.get("FII")),
        "vacancy": _number(pairs.get("Vacância Média")),
        "cap_rate": _number(pairs.get("Cap Rate")),
        "ffo_yield": _number(pairs.get("FFO Yield")),
        "properties": _number(pairs.get("Qtd imóveis")),
        "properties_area_m2": _number(pairs.get("Área (m2)")),
        "units": _number(pairs.get("Qtd Unidades")),
        "segment": _text(pairs.get("Segmento")),
        "mandate": _text(pairs.get("Mandato")),
        "management": _text(pairs.get("Gestão")),
        # Fundamentus does not publish the manager today; kept ready for the label if it appears.
        "manager": _text(pairs.get("Gestora") or pairs.get("Gestor") or pairs.get("Administrador")),
        "nav_per_share": _number(pairs.get("VP/Cota")),
        "ffo_per_share": _number(pairs.get("FFO/Cota")),
        "dividend_per_share": _number(pairs.get("Dividendo/cota")),
        "market_value": _number(pairs.get("Valor de mercado")),
        "report_date": _date(pairs.get("Relatório")),
        "source": "Fundamentus · detalhes do FII",
    }
    if all(value is None for key, value in detail.items() if key != "source"):
        return None
    return detail


@cache_data(ttl=FII_DETAIL_TTL, stale=86400, cache_if=bool, max_entries=256, persist=True)
def get_fii_detail(ticker: str) -> dict[str, Any] | None:
    """Fetch one FII detail page; returns None on any source or parse failure."""
    try:
        response = _http_get(
            FUNDAMENTUS_DETAIL_URL,
            params={"papel": ticker},
            headers=FUNDAMENTUS_HEADERS,
            timeout=8,
        )
        response.raise_for_status()
        detail = parse_fii_detail_html(response.content.decode("iso-8859-1"))
        if detail is not None and str(detail.get("ticker") or "").upper() != str(ticker).upper():
            return None
    except (requests.RequestException, ValueError, AttributeError, ImportError) as exc:
        logger.warning("Fundamentus FII detail unavailable for %s: %s", ticker, exc)
        return None
    return detail


# ── Fixed-income reference rates ───────────────────────────────────────────────


def _bcb_points(series: int, window_days: int) -> list[tuple[dt.date, float]]:
    """Published SGS points in the window, oldest first. Empty when the source fails."""
    today = dt.date.today()
    start = today - dt.timedelta(days=window_days)
    try:
        response = _http_get(
            f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{series}/dados",
            params={"formato": "json", "dataInicial": f"{start:%d/%m/%Y}", "dataFinal": f"{today:%d/%m/%Y}"},
            timeout=_BCB_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list):
            raise ValueError("formato inesperado")
    except (requests.RequestException, ValueError, TypeError) as exc:
        logger.warning("BCB series %s unavailable: %s", series, exc)
        return []
    points = []
    for row in rows:
        try:
            observed = dt.datetime.strptime(str(row["data"]), "%d/%m/%Y").date()
            value = finite_number(str(row["valor"]).replace(",", "."))
        except (KeyError, TypeError, ValueError):
            continue
        if value is not None and observed <= today:
            points.append((observed, value))
    return sorted(points)


def _bcb_series(series: int, window_days: int) -> dict[str, Any] | None:
    """Latest published point of an SGS series, in percent, or None."""
    points = _bcb_points(series, window_days)
    if not points:
        return None
    observed, value = points[-1]
    return {"percent": value, "date": observed.isoformat(), "source": f"BCB SGS {series}"}


# Friday to Tuesday still covers a weekend plus one holiday.
_CDI_SESSION_GAP_DAYS = 4


@cache_data(ttl=3600, stale=86400, cache_if=bool, persist=True)
def get_cdi_annual_move() -> dict[str, Any] | None:
    """Annualized CDI in percent and its move in percentage points, or None.

    The BCB series is the only source. A failed request is None, never the
    model fallback. The change stays None when the prior print is not the
    previous session.
    """
    points = _bcb_points(BCB_CDI_SERIES, 21)
    if not points:
        return None
    observed, value = points[-1]
    change = None
    if len(points) >= 2:
        previous_day, previous = points[-2]
        gap = (observed - previous_day).days
        if 0 < gap <= _CDI_SESSION_GAP_DAYS:
            change = round(value - previous, 4)
    return {
        "price": value,
        "change": change,
        "currency": None,
        "digits": 2,
        "as_of": observed.isoformat(),
        "unit": "percent",
        "change_unit": "pp" if change is not None else None,
        "note": "a.a.",
        "source": f"BCB SGS {BCB_CDI_SERIES} · taxa ao ano, não é preço de mercado",
    }


@cache_data(ttl=3600, stale=86400, max_entries=4, persist=True)
def get_reference_rates() -> dict[str, dict[str, Any] | None]:
    """CDI annualized and trailing 12-month IPCA, each independently fail-soft."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        cdi = pool.submit(_bcb_series, BCB_CDI_SERIES, 30)
        ipca = pool.submit(_bcb_series, BCB_IPCA_SERIES, 200)
        return {"cdi": cdi.result(), "ipca": ipca.result()}


def synthetic_income_reference(spec: dict[str, Any]) -> dict[str, Any]:
    """Indexer and index rate behind a modeled fixed-income ticker, fallback included."""
    kind = str(spec.get("kind") or "")
    if kind in {"cdi_pct", "cdi_spread"}:
        reference = get_reference_rates().get("cdi")
        indexer, fallback_default = "CDI", MODEL_CDI_FALLBACK
    elif kind == "ipca_plus":
        reference = get_reference_rates().get("ipca")
        indexer, fallback_default = "IPCA", MODEL_IPCA_FALLBACK
    elif kind == "poupanca":
        return {
            "indexer": "Poupança (TR + 6,17% a.a.)", "index_rate": None, "index_rate_unit": None,
            "index_rate_date": None, "index_rate_source": "Premissa do modelo B3Lab", "index_rate_fallback": False,
        }
    elif kind == "usd_fixed":
        return {
            "indexer": "Prefixado (USD)", "index_rate": None, "index_rate_unit": None,
            "index_rate_date": None, "index_rate_source": "Premissa do modelo B3Lab", "index_rate_fallback": False,
        }
    else:
        return {
            "indexer": "Prefixado", "index_rate": None, "index_rate_unit": None,
            "index_rate_date": None, "index_rate_source": "Premissa do modelo B3Lab", "index_rate_fallback": False,
        }
    if reference is None:
        fallback_text = f"{fallback_default:.2f}".replace(".", ",")
        return {
            "indexer": indexer, "index_rate": fallback_default, "index_rate_unit": "% a.a.",
            "index_rate_date": None,
            "index_rate_source": f"Premissa do modelo B3Lab ({fallback_text}% a.a.)",
            "index_rate_fallback": True,
        }
    return {
        "indexer": indexer, "index_rate": reference["percent"], "index_rate_unit": "% a.a.",
        "index_rate_date": reference["date"], "index_rate_source": reference["source"],
        "index_rate_fallback": False,
    }


# ── Yahoo Finance fund profile ─────────────────────────────────────────────────


def yahoo_fund_block(
    info: dict[str, Any] | None,
    asset_class: str,
    *,
    distribution_yield: float | None = None,
) -> dict[str, Any] | None:
    """Yahoo fund/REIT fields, only those the payload actually carries."""
    if not isinstance(info, dict) or not info:
        return None
    quote_type = str(info.get("quoteType") or "").upper()
    fund_like = asset_class in {"etf", "reit", "fii"} or quote_type in {"ETF", "MUTUALFUND"}
    expense_ratio = finite_number(info.get("netExpenseRatio"))
    if expense_ratio is None:
        expense_ratio = finite_number(info.get("annualReportExpenseRatio"))
    total_assets = finite_number(info.get("totalAssets")) or finite_number(info.get("netAssets"))
    beta = finite_number(info.get("beta3Year")) or finite_number(info.get("beta"))
    leverage = None
    if asset_class == "reit":
        debt = finite_number(info.get("totalDebt"))
        cash = finite_number(info.get("totalCash"))
        ebitda = finite_number(info.get("ebitda"))
        market_cap = finite_number(info.get("marketCap"))
        net_debt_to_ebitda = None
        if debt is not None and ebitda is not None and ebitda > 0:
            net_debt_to_ebitda = (debt - (cash or 0.0)) / ebitda
        debt_to_market_cap = debt / market_cap if debt is not None and market_cap and market_cap > 0 else None
        if net_debt_to_ebitda is not None or debt_to_market_cap is not None:
            leverage = {"net_debt_to_ebitda": net_debt_to_ebitda, "debt_to_market_cap": debt_to_market_cap}
    block = {
        "fund_family": _text(info.get("fundFamily")),
        "category": _text(info.get("category")),
        "legal_type": _text(info.get("legalType")),
        "expense_ratio": expense_ratio,
        "total_assets": total_assets,
        "distribution_yield": distribution_yield,
        "beta": beta,
        "inception": epoch_date(info.get("fundInceptionDate")),
        "nav_price": finite_number(info.get("navPrice")),
        "leverage": leverage,
        # Yahoo does not publish BDR underlying or ratio; stay null instead of deriving them from price.
        "underlying": _text(info.get("underlyingSymbol") or info.get("underlyingExchangeSymbol")),
        "underlying_ratio": finite_number(info.get("underlyingRatio")),
        "source": "Yahoo Finance",
    }
    if not fund_like and not any(
        block[key] is not None for key in ("fund_family", "category", "expense_ratio", "total_assets", "inception")
    ):
        return None
    if all(value is None for key, value in block.items() if key != "source"):
        return None
    return block
