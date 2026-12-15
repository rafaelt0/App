"""Fundamentus sources and sector-relative fundamental calculations."""

from __future__ import annotations

import logging
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from io import StringIO

import numpy as np
import pandas as pd
from fundamentus import utils as fundamentus_utils
from scipy.stats import trim_mean
from utils.cache import cache_data
from utils.provider_limits import retry_after as parse_retry_after

from utils import db as _db
from utils import http_client
from utils.charts import CHART_ACCENT, CHART_DANGER, CHART_MUTED, CHART_POSITIVE
from utils.market_data import (
    clean_numeric_column,
    get_fii_market_data,
    get_full_market_data,
    get_reit_market_data,
    get_us_market_data,
)

logger = logging.getLogger(__name__)

FUNDAMENTUS_DETAIL_URL = "https://fundamentus.com.br/detalhes.php"
FUNDAMENTUS_TIMEOUT_SECONDS = 20
# Detail GETs are I/O-bound and rate-limited: four process-wide, shared by
# foreground analysis and idle warmup.
FUNDAMENTUS_DETAIL_WORKERS = 4
FUNDAMENTUS_DETAIL_SEMAPHORE = threading.BoundedSemaphore(FUNDAMENTUS_DETAIL_WORKERS)
FUNDAMENTUS_DETAIL_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows; U; Windows NT 6.1; rv:2.2) Gecko/20110201",
    "Accept": "text/html, text/plain, text/css, text/sgml, */*;q=0.01",
    "Accept-Encoding": "gzip, deflate",
}
# One transient transport failure is retried per ticker, never a whole batch.
DETAIL_FETCH_ATTEMPTS = 2
# A 429 asking to wait longer than this is not retried immediately: hammering a
# rate-limited upstream is worse than leaving the ticker for the next request.
DETAIL_RETRY_AFTER_MAX_SECONDS = 2
FUNDAMENTUS_DETAIL_TTL = 14400
FUNDAMENTUS_DETAIL_STALE = 72000

_detail_invalidation_epoch = 0
_detail_invalidation_lock = threading.Lock()


def _detail_epoch() -> int:
    with _detail_invalidation_lock:
        return _detail_invalidation_epoch


def _invalidate_detail_epoch() -> None:
    global _detail_invalidation_epoch
    with _detail_invalidation_lock:
        _detail_invalidation_epoch += 1


def _canonical_ticker(ticker) -> str:
    text = str(ticker or "").strip().upper()
    return text[:-3] if text.endswith(".SA") else text


# Same ordered substitutions as fundamentus.utils.from_pt_br. Collapse
# double underscores once, after translation, as in the pinned package.
_LABEL_TRANSLATION = str.maketrans("çâáãôóõêéîíûúÛÚ ", "caaaoooeeiiuuUU_", "?()$./")


def _detail_columns(html: str):
    """Keep pandas' HTML and numeric inference, skipping five intermediate frames."""
    # These are the same two parser stages used by read_html in our pinned
    # pandas. Fall back to the public API on upgrades and irregular tables.
    if pd.__version__ == "2.3.1":
        from pandas.io.html import _LxmlFrameParser
        from pandas.io.parsers import TextParser

        parser = _LxmlFrameParser(StringIO(html), re.compile(".+"), None, None, True, None, None)
        columns = []
        for head, rows, foot in parser.parse_tables():
            if head or foot or not rows or any(len(row) != len(rows[0]) for row in rows):
                break
            with TextParser(rows, header=None, decimal=",", thousands=".") as reader:
                index, _, data = reader._engine.read(None)
            if index is not None:
                break
            columns.append(data)
        else:
            return columns
    return [frame.to_dict("list") for frame in pd.read_html(
        StringIO(html), flavor="lxml", decimal=",", thousands=".",
    )]


def _parse_detail_html(html: str, ticker: str) -> pd.DataFrame | None:
    """Parse the five detail tables exactly like ``fundamentus==0.2.0``.

    The pinned scraper's conversion conventions and quirks (Portuguese labels,
    decimal/thousands conventions, percentage formatting, date conversion) are
    preserved so every cell matches the package output.
    """
    tables = _detail_columns(html)
    if len(tables) != 5:
        logger.debug("Fundamentus detail HTML rendered %d tables instead of 5", len(tables))
        return None

    # Skip header rows only after pandas has inferred each column's type.
    # Visit the left and right label/value pairs in the pinned scraper's order.
    hf = {}
    for number, (table, skip) in enumerate(zip(tables, (0, 0, 1, 1, 2))):
        if len(table[0]) < skip:
            return None
        for col in ((2, 4) if number == 2 else (0, 2)):
            for key, value in zip(table[col][skip:], table[col + 1][skip:]):
                if pd.isna(key):
                    continue
                if isinstance(key, str):
                    key = key.translate(_LABEL_TRANSLATION).replace("__", "_")
                if number == 2 and isinstance(value, str):
                    value = value.replace(".", "").replace(",", ".")
                if number == 4:
                    key = f"{key}_12m" if col == 0 else f"{key}_3m"
                hf[key] = value
    hf["Data_ult_cot"] = fundamentus_utils.dt_iso8601(hf["Data_ult_cot"])
    hf["Ult_balanco_processado"] = fundamentus_utils.dt_iso8601(hf["Ult_balanco_processado"])
    return pd.DataFrame(hf, index=[ticker])


def _fetch_detail_html(ticker: str):
    return http_client.http_get(
        FUNDAMENTUS_DETAIL_URL,
        params={"papel": ticker},
        headers=FUNDAMENTUS_DETAIL_HEADERS,
        http2=False,  # Concurrent HTTP/2 streams get reset by this origin.
        timeout=FUNDAMENTUS_TIMEOUT_SECONDS,
    )


def _should_retry_detail_error(exc: BaseException) -> bool:
    """Whether a failed detail GET is transient enough for its one retry.

    A permanent HTTP answer (404, 403, ...) is not retried; timeouts,
    connection errors (``requests`` exceptions inherit from ``OSError``) and
    429/5xx responses are.
    """
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status == 429 or status >= 500
    return isinstance(exc, (TimeoutError, ConnectionError, OSError))


def _fetch_detail_frame(ticker: str) -> pd.DataFrame | None:
    """Fetch one detail page, retrying a transient failure at most once."""
    for attempt in range(DETAIL_FETCH_ATTEMPTS):
        try:
            with FUNDAMENTUS_DETAIL_SEMAPHORE:
                response = _fetch_detail_html(ticker)
            html = response.text
        except Exception as exc:
            logger.warning(
                "Fundamentus detail request failed for %s (attempt %d/%d)",
                ticker,
                attempt + 1,
                DETAIL_FETCH_ATTEMPTS,
                exc_info=True,
            )
            if not _should_retry_detail_error(exc):
                return None
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status == 429:
                retry_after = parse_retry_after(getattr(exc.response, "headers", None), default=1)
                if retry_after > 0:
                    if retry_after > DETAIL_RETRY_AFTER_MAX_SECONDS:
                        logger.warning(
                            "Fundamentus asked to wait %ss for %s; skipping the immediate retry",
                            retry_after,
                            ticker,
                        )
                        return None
                    if attempt + 1 < DETAIL_FETCH_ATTEMPTS:
                        time.sleep(retry_after)
            continue
        try:
            return _parse_detail_html(html, ticker)
        except Exception:
            logger.warning("Fundamentus detail parse failed for %s", ticker, exc_info=True)
            return None
    return None


def _has_detail_rows(frame) -> bool:
    return isinstance(frame, pd.DataFrame) and not frame.empty


@cache_data(
    ttl=FUNDAMENTUS_DETAIL_TTL,
    stale=FUNDAMENTUS_DETAIL_STALE,
    max_entries=512,
    persist=True,
    cache_if=_has_detail_rows,
)
def get_fundamentus_detail(ticker: str) -> pd.DataFrame:
    """Fetch and parse one B3 ticker's detail page, cached by canonical ticker.

    Concurrent callers for the same ticker share one single-flight fetch, and a
    successful raw frame persists in SQLite L2 for the next process.
    """
    ticker = _canonical_ticker(ticker)
    started_epoch = _detail_epoch()
    frame = _fetch_detail_frame(ticker)
    if frame is None or frame.empty:
        return pd.DataFrame()
    if _detail_epoch() != started_epoch:
        # A global invalidation happened while this request was in flight: the
        # caller asked for fresh data, so never let the old answer repopulate L1/L2.
        logger.info("Discarding Fundamentus detail for %s fetched before cache invalidation", ticker)
        return pd.DataFrame()
    return frame


def warm_fundamentus_detail(ticker: str) -> bool:
    """Fetch one ticker synchronously when it is not fresh, never via SWR.

    Warmup is strictly serial: it checks ``peek`` first and, when the entry is
    missing or past its TTL, performs the detail GET itself and seeds the cache
    with the result. Returns ``True`` only when a usable frame was fetched and
    stored by this call.
    """
    canonical = _canonical_ticker(ticker)
    if not canonical:
        return False
    cached = get_fundamentus_detail.peek(canonical)
    if cached is not None:
        try:
            age = time.time() - float(cached[1])
        except (TypeError, ValueError, IndexError):
            age = None
        if age is not None and age < FUNDAMENTUS_DETAIL_TTL:
            return False
    started_epoch = _detail_epoch()
    frame = _fetch_detail_frame(canonical)
    if frame is None or frame.empty:
        return False
    if _detail_epoch() != started_epoch:
        logger.info("Discarding warmed Fundamentus detail for %s fetched before invalidation", canonical)
        return False
    return bool(
        get_fundamentus_detail.seed(
            frame,
            fetched_at=time.time(),
            max_age=FUNDAMENTUS_DETAIL_TTL + FUNDAMENTUS_DETAIL_STALE,
            args=(canonical,),
        )
    )

# Mapa de renomeação de colunas do fundamentus para identificadores internos
FUNDAMENTUS_RENAME = {
    "P/L": "PL",
    "P/VP": "PVP",
    "EV/EBITDA": "EV_EBITDA",
    "EV/EBIT": "EV_EBIT",
    "PSR": "PSR",
    "ROE": "ROE",
    "ROIC": "ROIC",
    "Mrg Ebit": "Marg_EBIT",
    "Mrg. Líq.": "Marg_Liquida",
    "Cresc. Rec.5a": "Cres_Rec_5a",
    "Dív.Líq/ Patrim.": "Div_Liq_Patrim",
    "Dív.Brut/ Patrim.": "Div_Liq_Patrim",
    "Liq. Corr.": "Liq_Corr",
    "Div.Yield": "Div_Yield",
    "Liq.2meses": "Liq_2meses",
    "Patrim. Líq": "Patrim_Liq",
}

# Múltiplos a comparar na seção de peers: (coluna interna, nome display, menor=melhor?, categoria)
MULTIPLES_CFG = [
    ("PL", "P/L", True, "Valuation"),
    ("PVP", "P/VP", True, "Valuation"),
    ("EV_EBITDA", "EV/EBITDA", True, "Valuation"),
    ("EV_EBIT", "EV/EBIT", True, "Valuation"),
    ("PSR", "PSR", True, "Valuation"),
    ("ROE", "ROE (%)", False, "Rentabilidade"),
    ("ROIC", "ROIC (%)", False, "Rentabilidade"),
    ("Marg_EBIT", "Margem EBIT (%)", False, "Rentabilidade"),
    ("Marg_Liquida", "Marg. Líq. (%)", False, "Rentabilidade"),
    ("Cres_Rec_5a", "Cresc. Receita (%)", False, "Crescimento"),
    ("Div_Liq_Patrim", "Dív. Líq./PL", True, "Saúde Financeira"),
    ("Liq_Corr", "Liq. Corrente", False, "Saúde Financeira"),
    ("Div_Yield", "Div. Yield (%)", False, "Dividendos"),
]
REAL_ESTATE_MULTIPLES_CFG = [
    ("PVP", "P/VP", True, "Valuation"),
    ("Div_Yield", "Div. Yield (%)", False, "Rendimentos"),
    ("Vacancia", "Vacância (%)", True, "Qualidade"),
]
REAL_ESTATE_CLASSES = frozenset({"fii", "reit"})
EQUITY_INFORMATIONAL_CATEGORIES = frozenset({"Dividendos"})
_ALL_MULTIPLES_CFG = list(dict.fromkeys(MULTIPLES_CFG + REAL_ESTATE_MULTIPLES_CFG))
COLS_NEEDED = list(dict.fromkeys(c[0] for c in _ALL_MULTIPLES_CFG))
# Campos auxiliares (não são múltiplos): liquidez para escolher a classe de ação
# representativa do emissor e patrimônio líquido para detectar patrimônio negativo.
LIQUIDITY_COL = "Liq_2meses"
EQUITY_COL = "Patrim_Liq"
AUX_COLS = (LIQUIDITY_COL, EQUITY_COL)
# Com patrimônio líquido negativo, P/VP e ROE deixam de ter significado econômico.
NEGATIVE_EQUITY_NULLED = ("PVP", "ROE")
# Múltiplos em que 0 é um valor real e não "não aplicável".
ZERO_IS_VALUE = {"Div_Yield", "Div_Liq_Patrim", "Vacancia"}
# Múltiplos de Valuation onde < 0 (prejuízo/patrimônio negativo) e >= 500x são tratados à parte.
VALUATION_LOWER_BETTER = frozenset({"PL", "PVP", "EV_EBITDA", "EV_EBIT", "PSR"})
LOSS_MAKING_VALUATION = {
    "PL": ("negative_earnings", "Prejuízo — P/L negativo (Valuation limitado a Neutro)"),
    "EV_EBITDA": ("negative_ebitda", "EBITDA negativo — EV/EBITDA não interpretável (Valuation limitado a Neutro)"),
    "EV_EBIT": ("negative_ebit", "EBIT negativo — EV/EBIT não interpretável (Valuation limitado a Neutro)"),
}
EXTREME_MULTIPLE_THRESHOLD = 500.0
DIVIDEND_TRAP_EQUITY_THRESHOLD = 0.20
DIVIDEND_TRAP_RE_THRESHOLD = 0.25
LOW_CONFIDENCE_MIN_PEERS = 5
# Proporção cortada em cada extremo da média aparada do setor.
TRIM_PROPORTION = 0.1

FINANCIAL_EXCLUDED_MULTIPLES = frozenset({
    "EV_EBITDA",
    "EV_EBIT",
    "PSR",
    "ROIC",
    "Marg_EBIT",
    "Div_Liq_Patrim",
    "Liq_Corr",
})
_FINANCIAL_SECTOR_TERMS = (
    "bancos",
    "seguradoras",
    "intermediarios financeiros",
    "previdencia e seguros",
    "servicos financeiros diversos",
    "holdings",
    "financeiro",
    "financial",
    "bank",
    "insurance",
    "capital markets",
    "credit services",
    "asset management",
)


def _fold_text(text: str | None) -> str:
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(text))
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.casefold().strip()


def is_financial_sector(setor: str | None, subsector: str | None = None) -> bool:
    """Return True when sector/subsector identifies a financial institution."""
    combined = f"{_fold_text(setor)} {_fold_text(subsector)}".strip()
    if not combined:
        return False
    return any(term in combined for term in _FINANCIAL_SECTOR_TERMS)


def _multiples_for_asset_class(asset_class: str) -> list[tuple[str, str, bool, str]]:
    if asset_class in REAL_ESTATE_CLASSES:
        return REAL_ESTATE_MULTIPLES_CFG
    return MULTIPLES_CFG


def _informational_categories_for(asset_class: str) -> frozenset[str]:
    if asset_class in REAL_ESTATE_CLASSES:
        return frozenset()
    return EQUITY_INFORMATIONAL_CATEGORIES


def _build_structured_alerts(
    *,
    asset_class: str,
    extreme_multiples: dict[str, tuple[str, float]],
    negative_multiples: dict[str, float],
    negative_equity: bool,
    dividend_yield: float | None,
    low_confidence: bool,
    categories_valid: int,
) -> list[dict]:
    alerts: list[dict] = []
    if negative_equity:
        alerts.append({
            "code": "negative_equity",
            "severity": "danger",
            "text": "Patrimônio líquido negativo — P/VP e ROE não interpretáveis.",
        })
    for mult, (code, message) in LOSS_MAKING_VALUATION.items():
        if mult in negative_multiples:
            alerts.append({
                "code": code,
                "severity": "danger",
                "metric": mult,
                "text": message,
            })
    for mult, (display_name, val) in extreme_multiples.items():
        alerts.append({
            "code": "extreme_multiple",
            "severity": "warning",
            "metric": display_name,
            "text": f"{display_name} extremo ({val:.1f}× ≥ 500×) — classificado no piso da distribuição (P0,0).",
        })
    dy_threshold = DIVIDEND_TRAP_RE_THRESHOLD if asset_class in REAL_ESTATE_CLASSES else DIVIDEND_TRAP_EQUITY_THRESHOLD
    if dividend_yield is not None and np.isfinite(dividend_yield) and dividend_yield > dy_threshold:
        alerts.append({
            "code": "dividend_trap",
            "severity": "warning",
            "metric": "Div. Yield (%)",
            "text": (
                f"Dividend Yield extremo ({dividend_yield * 100:.1f}%) — "
                "verifique sustentabilidade (possível armadilha de dividendo)."
            ),
        })
    if low_confidence and categories_valid >= 2:
        alerts.append({
            "code": "low_confidence",
            "severity": "info",
            "text": "Amostra reduzida em um ou mais pilares (< 5 pares no setor).",
        })
    return alerts


def build_analyst_synthesis(
    peers_raw: pd.DataFrame,
    ticker: str,
    setor: str,
    b3_data: pd.DataFrame,
    *,
    ranking: pd.DataFrame | None = None,
    ranking_rows: list[dict] | None = None,
    context: SectorContext | None = None,
    asset_class: str = "acao_br",
    subsector: str | None = None,
    source: str = "Fundamentus",
) -> dict:
    """Summarize a ticker's sector-relative fundamentals by category.

    Pass the already computed ``ranking`` (and the shared ``context``) when the
    caller ranks the whole batch: the ranking is a pure function of
    ``(peers, ticker, sector)`` and recomputing it here would repeat the whole
    peer-table cleanup for every ticker.
    """
    empty_result = {
        "pontos_positivos": [],
        "pontos_negativos": [],
        "alertas": [],
        "alertas_estruturados": [],
        "categorias": {},
        "informational": {},
        "categorias_percentil_exato": {},
        "indicadores_validos": 0,
        "categorias_validas": 0,
        "favorable_categories": 0,
        "low_confidence": False,
        "veredicto": "DADOS INSUFICIENTES",
        "cor_veredicto": CHART_MUTED,
        "fonte": source,
    }
    if (
        not isinstance(peers_raw, pd.DataFrame)
        or peers_raw.empty
        or not isinstance(b3_data, pd.DataFrame)
        or not {"Ticker", "Setor"}.issubset(b3_data.columns)
        or not isinstance(setor, str)
        or not setor.strip()
    ):
        return empty_result

    if ranking is None:
        ranking = compute_sector_ranking(
            peers_raw,
            ticker,
            setor.strip(),
            b3_data,
            context=context,
            asset_class=asset_class,
            subsector=subsector,
        )

    effective_class = str(ranking.attrs.get("asset_class") or asset_class)
    extreme_multiples = dict(ranking.attrs.get("extreme_multiples") or {})
    negative_multiples = dict(ranking.attrs.get("negative_multiples") or {})
    negative_equity = bool(ranking.attrs.get("negative_equity"))
    ticker_dy = ranking.attrs.get("dividend_yield")

    if ranking.empty:
        structured = _build_structured_alerts(
            asset_class=effective_class,
            extreme_multiples=extreme_multiples,
            negative_multiples=negative_multiples,
            negative_equity=negative_equity,
            dividend_yield=ticker_dy,
            low_confidence=False,
            categories_valid=0,
        )
        return {**empty_result, "alertas_estruturados": structured}

    cfg = _multiples_for_asset_class(effective_class)
    informational_names = _informational_categories_for(effective_class)
    raw_percentiles = dict(ranking.attrs.get("raw_percentiles") or {})
    eligible_by_category: dict[str, list[tuple[str, float, int, float, bool]]] = {}
    core_eligible_count = 0
    for row in ranking_rows if ranking_rows is not None else ranking.to_dict("records"):
        try:
            peers_num = float(row.get("Peers (n)"))
            val_num = float(row.get("Valor"))
            pct_num = float(row.get("Percentil"))
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(peers_num) and np.isfinite(val_num) and np.isfinite(pct_num)):
            continue
        if peers_num < 3:
            continue
        category_name = str(row.get("Categoria") or "")
        is_extreme = bool(row.get("Extremo"))
        if category_name not in informational_names:
            core_eligible_count += 1
        eligible_by_category.setdefault(category_name, []).append(
            (str(row.get("Múltiplo")), val_num, int(peers_num), pct_num, is_extreme)
        )

    loss_making_reasons = [
        LOSS_MAKING_VALUATION[m][1]
        for m in ("PL", "EV_EBITDA", "EV_EBIT")
        if m in negative_multiples
    ]

    positive_points = []
    negative_points = []
    neutral_points = []
    categories = {}
    informational = {}
    raw_category_percentiles = {}
    for category in dict.fromkeys(config[3] for config in cfg):
        category_rows = eligible_by_category.get(category)
        if not category_rows:
            continue

        raw_metric_values = [
            float(raw_percentiles.get(name, pct))
            for name, _val, _peers, pct, _ext in category_rows
        ]
        raw_category_pct = float(np.median(raw_metric_values))
        percentile = round(raw_category_pct, 1)
        if raw_category_pct >= 70:
            verdict = "Favorável"
        elif raw_category_pct >= 40:
            verdict = "Neutro"
        else:
            verdict = "Desfavorável"

        min_peers = min(peers_count - 1 for _name, _val, peers_count, _pct, _ext in category_rows)
        cat_low_confidence = min_peers < LOW_CONFIDENCE_MIN_PEERS
        capped = False
        cap_reason = None
        if category == "Valuation" and loss_making_reasons and verdict == "Favorável":
            verdict = "Neutro"
            capped = True
            cap_reason = loss_making_reasons[0]

        entry = {
            "percentil": percentile,
            "veredicto": verdict,
            "indicadores_validos": len(category_rows),
            "min_peers": min_peers,
            "low_confidence": cat_low_confidence,
            "capped": capped,
            "cap_reason": cap_reason,
        }

        if category in informational_names:
            informational[category] = entry
            continue

        categories[category] = entry
        raw_category_percentiles[category] = raw_category_pct

        for name, value, peers_count, metric_percentile, _is_extreme in category_rows:
            other_issuers = peers_count - 1
            raw_metric_pct = float(raw_percentiles.get(name, metric_percentile))
            is_percentage = name.endswith(" (%)")
            display_name = name[:-4] if is_percentage else name
            display_value = value * 100 if is_percentage else value
            formatted_value = (
                f"{display_value:g}%" if is_percentage else f"{display_value:g}"
            )
            label = (
                f"{display_name} {formatted_value} · "
                f"P{metric_percentile:.1f} · n={peers_count}"
            )
            tooltip = (
                f"{display_name}: valor {formatted_value}; "
                f"percentil {metric_percentile:.1f}; {other_issuers} outros emissores "
                f"do setor ({peers_count} observações, incluindo o ticker analisado)."
            )
            signal = (label, tooltip)
            if raw_metric_pct >= 70:
                positive_points.append(signal)
            elif raw_metric_pct >= 40:
                neutral_points.append(signal)
            else:
                negative_points.append(signal)

    categories_valid = len(categories)
    positive_categories = sum(
        category["veredicto"] == "Favorável" for category in categories.values()
    )
    negative_categories = sum(
        category["veredicto"] == "Desfavorável" for category in categories.values()
    )
    overall_low_confidence = any(cat["low_confidence"] for cat in categories.values())

    if categories_valid < 2:
        verdict, color = "DADOS INSUFICIENTES", CHART_MUTED
    elif positive_categories >= 2 and positive_categories > negative_categories:
        verdict, color = "ATRATIVO", CHART_POSITIVE
    elif negative_categories >= 2 and negative_categories > positive_categories:
        verdict, color = "FRACO", CHART_DANGER
    else:
        verdict, color = "NEUTRO", CHART_ACCENT

    structured_alerts = _build_structured_alerts(
        asset_class=effective_class,
        extreme_multiples=extreme_multiples,
        negative_multiples=negative_multiples,
        negative_equity=negative_equity,
        dividend_yield=ticker_dy,
        low_confidence=overall_low_confidence,
        categories_valid=categories_valid,
    )

    return {
        "pontos_positivos": positive_points,
        "pontos_negativos": negative_points,
        "alertas": neutral_points,
        "alertas_estruturados": structured_alerts,
        "categorias": categories,
        "informational": informational,
        "categorias_percentil_exato": raw_category_percentiles,
        "indicadores_validos": core_eligible_count,
        "categorias_validas": categories_valid,
        "favorable_categories": positive_categories,
        "low_confidence": overall_low_confidence,
        "veredicto": verdict,
        "cor_veredicto": color,
        "fonte": source,
    }


def get_fundamentus_data(tickers):
    """Busca dados fundamentalistas por ticker, com cache L1/L2 por papel.

    Selection-level batches are deliberately never cached: each unique ticker
    goes through the cached single-ticker loader (at most four concurrent
    GETs), so a partial batch can never mask a later per-ticker
    revalidation. Frames are concatenated as copies in the requested order, so
    a repeated ticker keeps its duplicate rows. A ticker that fails is omitted
    without clearing its successful siblings' entries.
    """
    requested = [_canonical_ticker(ticker) for ticker in tickers]
    unique = list(dict.fromkeys(requested))
    if not unique:
        raise RuntimeError("Nenhum ticker informado para o Fundamentus.")
    # Let the next wave download while the first parses and persists.
    # FUNDAMENTUS_DETAIL_SEMAPHORE still caps GETs across all requests.
    with ThreadPoolExecutor(max_workers=min(2 * FUNDAMENTUS_DETAIL_WORKERS, len(unique))) as pool:
        frames = dict(zip(unique, pool.map(get_fundamentus_detail, unique)))
    results = {ticker: frame for ticker, frame in frames.items() if _has_detail_rows(frame)}
    if not results:
        raise RuntimeError(
            f"Nenhum dado retornado pelo Fundamentus para: {', '.join(requested)}. "
            "Verifique se os tickers estão corretos."
        )
    missing = [ticker for ticker in unique if ticker not in results]
    if missing:
        logger.warning(
            "fundamentus returned partial data for %s; keeping successful sibling entries",
            ", ".join(missing),
        )
    return pd.concat([results[ticker] for ticker in requested if ticker in results])


def clear_fundamentus_cache() -> int:
    """Clear process (L1) and persistent (L2) Fundamentus caches.

    The monotonic epoch is bumped first so a detail fetch that started before
    this call cannot write its stale answer back into L1/L2 afterwards.
    """
    _invalidate_detail_epoch()
    get_fundamentus_detail.clear(include_l2=True)
    get_full_market_data.clear(include_l2=True)
    get_sector_peers.clear(include_l2=True)
    # Legacy selection-level entries used the ``fund_`` L2 prefix.
    return _db.cache_clear_prefix("fund_")



@cache_data(
    ttl=3600,
    persist=True,
    cache_if=lambda df: isinstance(df, pd.DataFrame) and not df.empty,
)
def get_sector_peers():
    """Fetch the whole-market snapshot; ranking applies sector membership.

    An empty frame means the source failed, so ``cache_if`` never stores it as
    a successful snapshot.
    """
    try:
        raw = get_full_market_data()
        df2 = pd.DataFrame(index=raw.index)
        for src, dest in FUNDAMENTUS_RENAME.items():
            if src in raw.columns and dest not in df2.columns:
                df2[dest] = raw[src]
        df2 = df2[~df2.index.duplicated(keep="first")]
        return df2
    except Exception:
        logger.warning("get_sector_peers failed", exc_info=True)
        return pd.DataFrame()


_US_PEERS_RENAME = {
    "pl": "PL",
    "pvp": "PVP",
    "evebitda": "EV_EBITDA",
    "evebit": "EV_EBIT",
    "psr": "PSR",
    "roe": "ROE",
    "mrgebit": "Marg_EBIT",
    "mrgliq": "Marg_Liquida",
    "c5y": "Cres_Rec_5a",
    "divbpatr": "Div_Liq_Patrim",
    "liqc": "Liq_Corr",
    "dy": "Div_Yield",
    "liq2m": "Liq_2meses",
    "patrliq": "Patrim_Liq",
}

_REIT_PEERS_RENAME = {
    "pvp": "PVP",
    "dy": "Div_Yield",
    "liq2m": "Liq_2meses",
    "patrliq": "Patrim_Liq",
}


def _empty_universe() -> pd.DataFrame:
    return pd.DataFrame(columns=["Ticker", "Setor"])


def get_us_sector_peers() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Build canonical US equity peer table and normalized GICS universe from live Yahoo/Nasdaq data."""
    from utils.assets import normalize_us_sector

    default_source = "Yahoo Finance · Ações EUA"
    try:
        raw = get_us_market_data()
        if not isinstance(raw, pd.DataFrame) or raw.empty:
            return pd.DataFrame(), _empty_universe(), default_source
        # Exclude REIT ETFs (e.g. XLRE, SCHH, REET) from individual REIT peer groups.
        if "setor" in raw.columns:
            is_etf = raw["setor"].fillna("").astype(str).str.contains(r"\betf\b", case=False, regex=True)
            raw = raw.loc[~is_etf]
        if raw.empty:
            return pd.DataFrame(), _empty_universe(), default_source
        df2 = pd.DataFrame(index=raw.index)
        for src, dest in _US_PEERS_RENAME.items():
            if src in raw.columns:
                df2[dest] = raw[src]
        df2.index = [_canonical_ticker(tk) for tk in df2.index]
        df2 = df2[~df2.index.duplicated(keep="first")]

        if "sector_gics" in raw.columns:
            sectors = raw["sector_gics"].fillna("").astype(str).str.strip()
        else:
            sectors = pd.Series("", index=raw.index, dtype=object)
        if "setor" in raw.columns:
            fallback_sectors = raw["setor"].map(normalize_us_sector)
            sectors = sectors.where(sectors.ne(""), fallback_sectors)

        universe = pd.DataFrame({
            "Ticker": [_canonical_ticker(tk) for tk in raw.index],
            "Setor": sectors.to_numpy(),
        })
        universe = universe[universe["Setor"].astype(str).str.strip().ne("")].drop_duplicates(subset=["Ticker"]).reset_index(drop=True)
        sector_map = universe.set_index("Ticker")["Setor"].to_dict()
        df2["Setor"] = [sector_map.get(tk, "") for tk in df2.index]
        # Non-physical FII segments (paper/CRI/FOF) report 0,00% vacancy as N/A.
        if "Vacancia" in df2.columns:
            non_physical = df2["Setor"].map(
                lambda s: any(
                    term in str(s).casefold()
                    for term in ("títulos", "titulos", "papel", "cri", "fof", "fundo de fundos", "recebíveis", "recebiveis")
                )
            )
            df2.loc[non_physical, "Vacancia"] = pd.NA
        if "fetched_at" in raw.attrs:
            df2.attrs["fetched_at"] = raw.attrs["fetched_at"]
        source_label = str(raw.attrs.get("source") or default_source)
        return df2, universe, source_label
    except Exception:
        logger.warning("get_us_sector_peers failed", exc_info=True)
        return pd.DataFrame(), _empty_universe(), default_source


def get_fii_sector_peers() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Build canonical B3 FII peer table and segment universe from live Fundamentus FIIs data."""
    source_label = "Fundamentus · FIIs"
    try:
        raw = get_fii_market_data()
        if not isinstance(raw, pd.DataFrame) or raw.empty:
            return pd.DataFrame(), _empty_universe(), source_label
        df2 = pd.DataFrame(index=raw.index)
        if "pvp" in raw.columns:
            df2["PVP"] = raw["pvp"]
        if "dy" in raw.columns:
            # get_fii_market_data returns DY in percentage points; peer tables store fractions.
            df2["Div_Yield"] = pd.to_numeric(raw["dy"], errors="coerce") / 100.0
        if "vacancia" in raw.columns:
            df2["Vacancia"] = pd.to_numeric(raw["vacancia"], errors="coerce") / 100.0
        if "liq2m" in raw.columns:
            df2["Liq_2meses"] = raw["liq2m"]
        df2.index = [_canonical_ticker(tk) for tk in df2.index]
        df2 = df2[~df2.index.duplicated(keep="first")]

        sectors = (
            raw["setor"].fillna("").astype(str).str.strip()
            if "setor" in raw.columns
            else pd.Series("", index=raw.index, dtype=object)
        )
        universe = pd.DataFrame({
            "Ticker": [_canonical_ticker(tk) for tk in raw.index],
            "Setor": sectors.to_numpy(),
        })
        universe = universe[universe["Setor"].astype(str).str.strip().ne("")].drop_duplicates(subset=["Ticker"]).reset_index(drop=True)
        sector_map = universe.set_index("Ticker")["Setor"].to_dict()
        df2["Setor"] = [sector_map.get(tk, "") for tk in df2.index]
        # Non-physical FII segments (paper/CRI/FOF) report 0,00% vacancy as N/A.
        if "Vacancia" in df2.columns:
            non_physical = df2["Setor"].map(
                lambda s: any(
                    term in str(s).casefold()
                    for term in ("títulos", "titulos", "papel", "cri", "fof", "fundo de fundos", "recebíveis", "recebiveis")
                )
            )
            df2.loc[non_physical, "Vacancia"] = pd.NA
        if "fetched_at" in raw.attrs:
            df2.attrs["fetched_at"] = raw.attrs["fetched_at"]
        return df2, universe, source_label
    except Exception:
        logger.warning("get_fii_sector_peers failed", exc_info=True)
        return pd.DataFrame(), _empty_universe(), source_label


def get_reit_sector_peers() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Build canonical US REIT peer table and normalized segment universe from live Yahoo/Nasdaq data."""
    from utils.assets import normalize_reit_sector

    default_source = "Yahoo Finance · REITs EUA"
    try:
        raw = get_reit_market_data()
        if not isinstance(raw, pd.DataFrame) or raw.empty:
            return pd.DataFrame(), _empty_universe(), default_source
        # Exclude REIT ETFs (e.g. XLRE, SCHH, REET) from individual REIT peer groups.
        if "setor" in raw.columns:
            is_etf = raw["setor"].fillna("").astype(str).str.contains(r"\betf\b", case=False, regex=True)
            raw = raw.loc[~is_etf]
        if raw.empty:
            return pd.DataFrame(), _empty_universe(), default_source
        df2 = pd.DataFrame(index=raw.index)
        for src, dest in _REIT_PEERS_RENAME.items():
            if src in raw.columns:
                df2[dest] = raw[src]
        df2.index = [_canonical_ticker(tk) for tk in df2.index]
        df2 = df2[~df2.index.duplicated(keep="first")]

        if "sector_gics" in raw.columns:
            sectors = raw["sector_gics"].fillna("").astype(str).str.strip()
        else:
            sectors = pd.Series("", index=raw.index, dtype=object)
        if "setor" in raw.columns:
            fallback_sectors = raw["setor"].map(normalize_reit_sector)
            sectors = sectors.where(sectors.ne(""), fallback_sectors)

        universe = pd.DataFrame({
            "Ticker": [_canonical_ticker(tk) for tk in raw.index],
            "Setor": sectors.to_numpy(),
        })
        universe = universe[universe["Setor"].astype(str).str.strip().ne("")].drop_duplicates(subset=["Ticker"]).reset_index(drop=True)
        sector_map = universe.set_index("Ticker")["Setor"].to_dict()
        df2["Setor"] = [sector_map.get(tk, "") for tk in df2.index]
        # Non-physical FII segments (paper/CRI/FOF) report 0,00% vacancy as N/A.
        if "Vacancia" in df2.columns:
            non_physical = df2["Setor"].map(
                lambda s: any(
                    term in str(s).casefold()
                    for term in ("títulos", "titulos", "papel", "cri", "fof", "fundo de fundos", "recebíveis", "recebiveis")
                )
            )
            df2.loc[non_physical, "Vacancia"] = pd.NA
        if "fetched_at" in raw.attrs:
            df2.attrs["fetched_at"] = raw.attrs["fetched_at"]
        source_label = str(raw.attrs.get("source") or default_source)
        return df2, universe, source_label
    except Exception:
        logger.warning("get_reit_sector_peers failed", exc_info=True)
        return pd.DataFrame(), _empty_universe(), default_source


def inject_ticker_row(
    peers_df: pd.DataFrame,
    universe_df: pd.DataFrame,
    ticker: str,
    sector: str,
    metrics: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return copies of ``(peers_df, universe_df)`` with ``ticker`` injected/supplemented.

    Allows dynamically searched tickers (outside the catalog) to be ranked
    against live same-market sector peers without mutating cached frames.
    """
    canonical = _canonical_ticker(ticker)
    clean_sector = str(sector or "").strip()
    if not canonical or not clean_sector:
        return peers_df, universe_df

    valid_cols = set(COLS_NEEDED) | set(AUX_COLS)
    filtered_metrics = {
        k: v for k, v in (metrics or {}).items()
        if k in valid_cols and v is not None and not (isinstance(v, float) and not np.isfinite(v))
    }

    updated_peers = peers_df.copy() if isinstance(peers_df, pd.DataFrame) else pd.DataFrame()
    if not updated_peers.empty:
        updated_peers.attrs = dict(peers_df.attrs)
    for col in filtered_metrics:
        if col not in updated_peers.columns:
            updated_peers[col] = pd.NA

    if canonical in updated_peers.index:
        for col, val in filtered_metrics.items():
            if pd.isna(updated_peers.loc[canonical, col]):
                updated_peers.loc[canonical, col] = val
    elif filtered_metrics:
        new_row = {col: pd.NA for col in updated_peers.columns}
        new_row.update(filtered_metrics)
        if "Setor" in updated_peers.columns:
            new_row["Setor"] = clean_sector
        updated_peers = pd.concat([updated_peers, pd.DataFrame([new_row], index=[canonical])])
        if isinstance(peers_df, pd.DataFrame):
            updated_peers.attrs = dict(peers_df.attrs)

    updated_universe = (
        universe_df.copy()
        if isinstance(universe_df, pd.DataFrame) and {"Ticker", "Setor"}.issubset(universe_df.columns)
        else _empty_universe()
    )
    existing_mask = updated_universe["Ticker"] == canonical
    if existing_mask.any():
        if updated_universe.loc[existing_mask, "Setor"].astype(str).str.strip().eq("").all():
            updated_universe.loc[existing_mask, "Setor"] = clean_sector
    else:
        updated_universe = pd.concat(
            [updated_universe, pd.DataFrame([{"Ticker": canonical, "Setor": clean_sector}])],
            ignore_index=True,
        )
    return updated_peers, updated_universe


_US_DUAL_CLASS_ISSUERS = {
    "GOOGL": "GOOG",
    "GOOG": "GOOG",
    "FOXA": "FOX",
    "FOX": "FOX",
    "NWSA": "NWS",
    "NWS": "NWS",
}


def _issuer_of(ticker, asset_class: str = "acao_br") -> str:
    """Issuer key shared by a company's share classes across markets."""
    canonical = _canonical_ticker(ticker)
    if asset_class == "acao_br":
        root = re.sub(r"\d+$", "", canonical)
        return root[:4]
    if asset_class in {"acao_us", "reit"}:
        if canonical in _US_DUAL_CLASS_ISSUERS:
            return _US_DUAL_CLASS_ISSUERS[canonical]
        return re.sub(r"-[A-Z]$", "", canonical)
    return canonical


def _issuer_roots(index, asset_class: str = "acao_br") -> np.ndarray:
    return np.array([_issuer_of(ticker, asset_class) for ticker in index], dtype=object)


def _share_class_order(frame, asset_class):
    """Rank share classes once per sector, before filtering by available metric."""
    tickers = frame.index.to_numpy()
    keys = [str(ticker).strip().upper() for ticker in tickers]
    if LIQUIDITY_COL in frame.columns:
        liquidity = frame[LIQUIDITY_COL].to_numpy(dtype=float)
        usable = np.isfinite(liquidity) & (liquidity >= 0)
        priority = np.where(usable, -liquidity, np.inf)
    else:
        priority = np.zeros(len(tickers))
    order = sorted(range(len(tickers)), key=lambda i: (priority[i], keys[i]))
    issuers = _issuer_roots(tickers, asset_class=asset_class)
    return order, issuers, tickers


def _sector_membership(b3_data) -> dict:
    """Sector -> tickers of the listed-stocks frame, so a ranking does not refilter it."""
    if not isinstance(b3_data, pd.DataFrame) or not {"Ticker", "Setor"}.issubset(b3_data.columns):
        return {}
    grouped = b3_data.groupby("Setor", sort=False)["Ticker"].agg(list)
    return {sector: tickers for sector, tickers in grouped.items()}


class SectorContext:
    """Reusable per-``(peers, b3_data)`` state for a batch of sector rankings.

    ``compute_sector_ranking`` runs once per ticker. Everything that only
    depends on the peer table — numeric cleaning, the negative-equity and
    outlier masks, the sector membership map, and per-sector one-class
    selections — is computed once and shared, which is what makes a 20-ticker
    analysis cheap.
    """

    __slots__ = (
        "peers",
        "columns",
        "sectors",
        "asset_class",
        "extreme_multiples",
        "negative_multiples",
        "negative_equity_tickers",
        "known_tickers",
        "_sector_one_class",
        "_sector_frames",
    )

    def __init__(
        self,
        peers,
        columns,
        sectors,
        *,
        asset_class: str = "acao_br",
        extreme_multiples: dict[str, dict[str, float]] | None = None,
        negative_multiples: dict[str, dict[str, float]] | None = None,
        negative_equity_tickers: set[str] | None = None,
        known_tickers: set[str] | None = None,
    ):
        self.peers = peers
        self.columns = columns
        self.sectors = sectors
        self.asset_class = asset_class
        self.extreme_multiples = extreme_multiples or {}
        self.negative_multiples = negative_multiples or {}
        self.negative_equity_tickers = negative_equity_tickers or set()
        self.known_tickers = known_tickers or set()
        self._sector_one_class: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._sector_frames = {}

    @property
    def empty(self) -> bool:
        return (self.peers is None or self.peers.empty) and not self.known_tickers

    def sector_one_class(self, multiple: str, setor: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One share class per issuer chosen after limiting ``peers`` to ``setor``."""
        key = (multiple, setor)
        cached = self._sector_one_class.get(key)
        if cached is not None:
            return cached
        members = self.sectors.get(setor) if setor in self.sectors else None
        if self.peers is None or self.peers.empty or not members or multiple not in self.columns:
            empty = np.array([], dtype=object)
            result = (empty, empty, np.array([], dtype=float))
        else:
            if setor not in self._sector_frames:
                frame = self.peers.loc[self.peers.index.isin(members)]
                self._sector_frames[setor] = frame, _share_class_order(frame, self.asset_class)
            frame, (order, issuers, tickers) = self._sector_frames[setor]
            values = frame[multiple].to_numpy(dtype=float)
            # A less liquid class can supply a metric the preferred class lacks.
            available = ~np.isnan(values)
            chosen = {}
            for pos in order:
                if available[pos]:
                    chosen.setdefault(issuers[pos], pos)
            positions = list(chosen.values())
            result = issuers[positions], tickers[positions], values[positions]
        self._sector_one_class[key] = result
        return result


EMPTY_SECTOR_CONTEXT = SectorContext(None, (), {})


def sector_context(peers_raw, b3_data, *, asset_class: str = "acao_br") -> SectorContext:
    """Clean the whole-market peer table once for every ticker in an analysis."""
    if not isinstance(peers_raw, pd.DataFrame) or peers_raw.empty:
        return EMPTY_SECTOR_CONTEXT
    cols_available = [c for c in COLS_NEEDED if c in peers_raw.columns]
    aux_available = [c for c in AUX_COLS if c in peers_raw.columns]
    if not cols_available and not aux_available:
        return EMPTY_SECTOR_CONTEXT
    source = peers_raw.loc[~peers_raw.index.duplicated(keep="first")]
    # Work on owned numeric buffers. Build the frame once after all exclusions
    # instead of allocating a Series and reindexing a mask for each rule.
    values = {
        col: clean_numeric_column(source[col]).to_numpy(dtype=float, copy=True)
        for col in cols_available + aux_available
    }
    negative_equity = np.zeros(len(source), dtype=bool)
    if "PVP" in values:
        negative_equity |= values["PVP"] < 0
    if EQUITY_COL in values:
        negative_equity |= values[EQUITY_COL] <= 0
    negative_equity_tickers = set(source.index[negative_equity])
    for mult in NEGATIVE_EQUITY_NULLED:
        if mult in values:
            values[mult][negative_equity] = np.nan

    extreme_multiples: dict[str, dict[str, float]] = {}
    negative_multiples: dict[str, dict[str, float]] = {}
    has_value = np.zeros(len(source), dtype=bool)
    for mult in cols_available:
        column = values[mult]
        # Capture alerts before removing outliers from the peer distribution.
        if mult in VALUATION_LOWER_BETTER:
            extreme = column >= EXTREME_MULTIPLE_THRESHOLD
            negative = column < 0
            for pos in np.flatnonzero(extreme):
                extreme_multiples.setdefault(source.index[pos], {})[mult] = float(column[pos])
            if mult in LOSS_MAKING_VALUATION:
                for pos in np.flatnonzero(negative):
                    negative_multiples.setdefault(source.index[pos], {})[mult] = float(column[pos])
            column[negative | extreme] = np.nan
        elif mult == "Vacancia":
            column[column < 0] = np.nan
        if mult not in ZERO_IS_VALUE:
            column[column == 0] = np.nan
        has_value |= ~np.isnan(column)

    known_tickers = set(source.index)
    peers_df = pd.DataFrame(values, index=source.index).loc[has_value]
    return SectorContext(
        peers_df,
        tuple(cols_available),
        _sector_membership(b3_data),
        asset_class=asset_class,
        extreme_multiples=extreme_multiples,
        negative_multiples=negative_multiples,
        negative_equity_tickers=negative_equity_tickers,
        known_tickers=known_tickers,
    )


def compute_sector_ranking(
    peers_raw: pd.DataFrame,
    ticker: str,
    setor: str,
    b3_data: pd.DataFrame,
    *,
    context: SectorContext | None = None,
    asset_class: str = "acao_br",
    subsector: str | None = None,
) -> pd.DataFrame:
    """Rank one ticker's multiples against its same-market sector peers.

    Returns one row per available multiple with at least one comparable peer in
    the same sector: Categoria, Múltiplo, Valor, Mediana Setor, Média Setor,
    Peers (n), Percentil, Veredicto, Extremo.
    """
    context = context if context is not None else sector_context(peers_raw, b3_data, asset_class=asset_class)
    if context.empty:
        return pd.DataFrame()
    effective_class = context.asset_class if context is not None else asset_class
    if ticker not in context.known_tickers and (context.peers is None or ticker not in context.peers.index):
        return pd.DataFrame()

    peers_df = context.peers
    in_cleaned = peers_df is not None and ticker in peers_df.index
    cfg = _multiples_for_asset_class(effective_class)
    financial = (effective_class not in REAL_ESTATE_CLASSES) and is_financial_sector(setor, subsector)
    excluded = FINANCIAL_EXCLUDED_MULTIPLES if financial else frozenset()

    ticker_issuer = _issuer_of(ticker, effective_class)
    ticker_extremes = context.extreme_multiples.get(ticker, {})
    ticker_negatives = {
        m: v for m, v in context.negative_multiples.get(ticker, {}).items() if m not in excluded
    }
    ticker_neg_equity = ticker in context.negative_equity_tickers
    ticker_dy = (
        float(peers_df.loc[ticker, "Div_Yield"])
        if in_cleaned and "Div_Yield" in context.columns and pd.notna(peers_df.loc[ticker, "Div_Yield"])
        else None
    )

    rows = []
    raw_percentiles: dict[str, float] = {}
    emitted_extremes: dict[str, tuple[str, float]] = {}

    for mult, name, lower_better, categoria in cfg:
        if mult in excluded or mult not in context.columns:
            continue

        is_extreme = False
        if in_cleaned and pd.notna(peers_df.loc[ticker, mult]):
            val = float(peers_df.loc[ticker, mult])
        elif mult in ticker_extremes:
            val = float(ticker_extremes[mult])
            is_extreme = True
        else:
            continue

        # One share class per issuer, chosen after restricting to the same sector;
        # the ticker's own issuer never competes with itself.
        issuers, _labels, values = context.sector_one_class(mult, setor)
        peer_values = values[issuers != ticker_issuer]

        n_peers = peer_values.size
        if n_peers == 0:
            # Sem peers comparáveis no setor não há percentil setorial; a linha não é emitida.
            continue
        if mult == "Vacancia" and val == 0.0 and np.all(peer_values == 0.0):
            # All-zero vacancy across an entire segment means physical vacancy is not applicable.
            continue

        if is_extreme:
            pct = 0.0
            veredicto = "Desfavorável"
            # Peer median/mean computed on peer_values only so the >= 500x outlier doesn't skew them.
            mediana = float(np.median(peer_values))
            media = float(trim_mean(peer_values, TRIM_PROPORTION))
            emitted_extremes[mult] = (name, val)
        else:
            if lower_better:
                beaten = (peer_values > val).sum()
            else:
                beaten = (peer_values < val).sum()
            ties = (peer_values == val).sum()
            pct = float((beaten + 0.5 * ties) / n_peers * 100)
            observed = np.append(peer_values, val)
            mediana = float(np.median(observed))
            media = float(trim_mean(observed, TRIM_PROPORTION))
            if pct >= 70:
                veredicto = "Favorável"
            elif pct >= 40:
                veredicto = "Neutro"
            else:
                veredicto = "Desfavorável"

        raw_percentiles[name] = pct
        decimals = 4 if name.endswith(" (%)") else 2
        rows.append(
            {
                "Categoria": categoria,
                "Múltiplo": name,
                "Valor": round(val, decimals),
                "Mediana Setor": round(mediana, decimals),
                "Média Setor": round(media, decimals),
                "Peers (n)": n_peers + 1,
                "Percentil": round(pct, 1),
                "Veredicto": veredicto,
                "Extremo": is_extreme,
            }
        )

    result = pd.DataFrame(rows)
    result.attrs["raw_percentiles"] = raw_percentiles
    result.attrs["asset_class"] = effective_class
    result.attrs["financial_sector"] = financial
    result.attrs["extreme_multiples"] = emitted_extremes
    result.attrs["negative_multiples"] = ticker_negatives
    result.attrs["negative_equity"] = ticker_neg_equity
    result.attrs["dividend_yield"] = ticker_dy
    return result
