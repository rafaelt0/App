"""Fundamentus sources and sector-relative fundamental calculations."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from io import StringIO

import numpy as np
import pandas as pd
from fundamentus import utils as fundamentus_utils
from scipy.stats import trim_mean
from utils.cache import cache_data

from utils import db as _db
from utils import http_client
from utils.charts import CHART_ACCENT, CHART_DANGER, CHART_MUTED, CHART_POSITIVE
from utils.market_data import clean_numeric_column, get_full_market_data

logger = logging.getLogger(__name__)

FUNDAMENTUS_DETAIL_URL = "http://fundamentus.com.br/detalhes.php"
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


def _parse_detail_html(html: str, ticker: str) -> pd.DataFrame | None:
    """Parse the five detail tables exactly like ``fundamentus==0.2.0``.

    The pinned scraper's conversion helpers and its quirks (Portuguese labels,
    decimal/thousands conventions, percentage formatting, date conversion) are
    reused verbatim so every cell matches the package output.
    """
    tables = pd.read_html(StringIO(html), flavor="lxml", decimal=",", thousands=".")
    if len(tables) != 5:
        logger.debug("Fundamentus detail HTML rendered %d tables instead of 5", len(tables))
        return None

    # Table 0: header/summary; Table 1: valor de mercado; Table 2: indicadores;
    # Table 3: balanço patrimonial; Table 4: DRE (12m / 3m).
    t0 = tables[0]
    t1 = tables[1]
    t2 = tables[2].drop(0)
    t3 = tables[3].drop(0)
    t4 = tables[4].drop([0, 1])

    # Batch Portuguese label normalization into one Series pass instead of 9 separate regex passes.
    raw_label_groups = [
        list(t0[0]), list(t0[2]),
        list(t1[0]), list(t1[2]),
        list(t2[2]), list(t2[4]),
        list(t3[0]), list(t3[2]),
        list(t4[0]), list(t4[2]),
    ]
    flat_labels = [item for grp in raw_label_groups for item in grp]
    clean_labels = list(fundamentus_utils.from_pt_br(pd.Series(flat_labels, dtype=object)))

    # Batch decimal formatting for Table 2 indicator columns into one pass.
    t2_v1 = list(t2[3])
    t2_v2 = list(t2[5])
    clean_t2_vals = list(fundamentus_utils.fmt_dec(pd.Series(t2_v1 + t2_v2, dtype=object)))
    n_t2 = len(t2_v1)

    # Apply Table 4 suffixes (_12m / _3m) to the last two label groups.
    n_t4_0 = len(raw_label_groups[-2])
    n_t4_2 = len(raw_label_groups[-1])
    t4_start = len(clean_labels) - n_t4_0 - n_t4_2
    for idx in range(t4_start, t4_start + n_t4_0):
        if pd.notna(clean_labels[idx]):
            clean_labels[idx] = f"{clean_labels[idx]}_12m"
    for idx in range(t4_start + n_t4_0, len(clean_labels)):
        if pd.notna(clean_labels[idx]):
            clean_labels[idx] = f"{clean_labels[idx]}_3m"

    keys = clean_labels
    vals = (
        list(t0[1]) + list(t0[3])
        + list(t1[1]) + list(t1[3])
        + clean_t2_vals[:n_t2] + clean_t2_vals[n_t2:]
        + list(t3[1]) + list(t3[3])
        + list(t4[1]) + list(t4[3])
    )

    # The pinned package keeps only rows with a non-NaN label, preserving its
    # key/value alignment (and its behavior for missing cells) exactly.
    hf = OrderedDict()
    for i, k in enumerate(keys):
        if pd.notna(k):
            hf[k] = vals[i]
    hf["Data_ult_cot"] = fundamentus_utils.dt_iso8601(hf["Data_ult_cot"])
    hf["Ult_balanco_processado"] = fundamentus_utils.dt_iso8601(hf["Ult_balanco_processado"])
    return pd.DataFrame(hf, index=[ticker])


def _fetch_detail_html(ticker: str):
    return http_client.http_get(
        FUNDAMENTUS_DETAIL_URL,
        params={"papel": ticker},
        headers=FUNDAMENTUS_DETAIL_HEADERS,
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


def _retry_after_seconds(exc: BaseException) -> int | None:
    """Integer ``Retry-After`` seconds advertised by an HTTP error, if any."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    try:
        seconds = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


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
                retry_after = _retry_after_seconds(exc)
                if retry_after is not None:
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
    ("Div_Yield", "Div. Yield (%)", False, "Yield"),
]
COLS_NEEDED = [c[0] for c in MULTIPLES_CFG]
# Campos auxiliares (não são múltiplos): liquidez para escolher a classe de ação
# representativa do emissor e patrimônio líquido para detectar patrimônio negativo.
LIQUIDITY_COL = "Liq_2meses"
EQUITY_COL = "Patrim_Liq"
AUX_COLS = (LIQUIDITY_COL, EQUITY_COL)
# Com patrimônio líquido negativo, P/VP e ROE deixam de ter significado econômico.
NEGATIVE_EQUITY_NULLED = ("PVP", "ROE")
# Único múltiplo em que 0 é um valor real (não pagou dividendos) e não "não aplicável".
ZERO_IS_VALUE = {"Div_Yield"}
# Proporção cortada em cada extremo da média aparada do setor.
TRIM_PROPORTION = 0.1


def build_analyst_synthesis(
    peers_raw: pd.DataFrame,
    ticker: str,
    setor: str,
    b3_data: pd.DataFrame,
    *,
    ranking: pd.DataFrame | None = None,
    context: SectorContext | None = None,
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
        "categorias": {},
        "categorias_percentil_exato": {},
        "indicadores_validos": 0,
        "categorias_validas": 0,
        "veredicto": "DADOS INSUFICIENTES",
        "cor_veredicto": CHART_MUTED,
        "fonte": "comparação setorial",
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
        ranking = compute_sector_ranking(peers_raw, ticker, setor.strip(), b3_data, context=context)
    if ranking.empty:
        return empty_result

    raw_percentiles = dict(ranking.attrs.get("raw_percentiles") or {})
    eligible_by_category: dict[str, list[tuple[str, float, int, float]]] = {}
    eligible_count = 0
    for row in ranking.to_dict("records"):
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
        eligible_count += 1
        eligible_by_category.setdefault(str(row.get("Categoria") or ""), []).append(
            (str(row.get("Múltiplo")), val_num, int(peers_num), pct_num)
        )

    positive_points = []
    negative_points = []
    neutral_points = []
    categories = {}
    raw_category_percentiles = {}
    for category in dict.fromkeys(config[3] for config in MULTIPLES_CFG):
        category_rows = eligible_by_category.get(category)
        if not category_rows:
            continue

        raw_metric_values = [
            float(raw_percentiles.get(name, pct))
            for name, _val, _peers, pct in category_rows
        ]
        raw_category_pct = float(np.median(raw_metric_values))
        percentile = round(raw_category_pct, 1)
        if raw_category_pct >= 70:
            verdict = "Favorável"
        elif raw_category_pct >= 40:
            verdict = "Neutro"
        else:
            verdict = "Desfavorável"
        categories[category] = {
            "percentil": percentile,
            "veredicto": verdict,
            "indicadores_validos": len(category_rows),
        }
        raw_category_percentiles[category] = raw_category_pct

        for name, value, peers_count, metric_percentile in category_rows:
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
    if categories_valid < 2:
        verdict, color = "DADOS INSUFICIENTES", CHART_MUTED
    elif positive_categories >= 2 and positive_categories > negative_categories:
        verdict, color = "ATRATIVO", CHART_POSITIVE
    elif negative_categories >= 2 and negative_categories > positive_categories:
        verdict, color = "FRACO", CHART_DANGER
    else:
        verdict, color = "NEUTRO", CHART_ACCENT

    return {
        "pontos_positivos": positive_points,
        "pontos_negativos": negative_points,
        "alertas": neutral_points,
        "categorias": categories,
        "categorias_percentil_exato": raw_category_percentiles,
        "indicadores_validos": eligible_count,
        "categorias_validas": categories_valid,
        "veredicto": verdict,
        "cor_veredicto": color,
        "fonte": "comparação setorial",
    }


def get_fundamentus_data(tickers):
    """Busca dados fundamentalistas por ticker, com cache L1/L2 por papel.

    Selection-level batches are deliberately never cached: each unique ticker
    goes through the cached single-ticker loader (at most four concurrent
    workers), so a partial batch can never mask a later per-ticker
    revalidation. Frames are concatenated as copies in the requested order, so
    a repeated ticker keeps its duplicate rows. A ticker that fails is omitted
    without clearing its successful siblings' entries.
    """
    requested = [_canonical_ticker(ticker) for ticker in tickers]
    unique = list(dict.fromkeys(requested))
    if not unique:
        raise RuntimeError("Nenhum ticker informado para o Fundamentus.")
    with ThreadPoolExecutor(max_workers=min(FUNDAMENTUS_DETAIL_WORKERS, len(unique))) as pool:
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
    return pd.concat([results[ticker].copy() for ticker in requested if ticker in results])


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
            if src in raw.columns:
                df2[dest] = raw[src]
        df2 = df2[~df2.index.duplicated(keep="first")]
        return df2
    except Exception:
        logger.warning("get_sector_peers failed", exc_info=True)
        return pd.DataFrame()


def _issuer_of(ticker) -> str:
    """Issuer key shared by a company's share classes (PETR3, PETR4 -> PETR, TAEE11 -> TAEE)."""
    root = re.sub(r"\d+$", "", str(ticker).strip().upper())
    return root[:4]


def _issuer_roots(index) -> np.ndarray:
    return np.array([_issuer_of(ticker) for ticker in index], dtype=object)


def _share_class_arrays(frame: pd.DataFrame, multiple: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One share class per issuer among the rows reporting ``multiple``.

    Returns ``(issuers, labels, values)`` choosing the class with highest usable
    liquidity (finite and non-negative), then deterministic ascending ticker
    order for equal or missing liquidity.
    """
    positions = np.flatnonzero(frame[multiple].notna().to_numpy())
    if positions.size == 0:
        empty = np.array([], dtype=object)
        return empty, empty, np.array([], dtype=float)
    tickers = frame.index.to_numpy()[positions]
    ticker_keys = [str(ticker).strip().upper() for ticker in tickers]
    if LIQUIDITY_COL in frame.columns:
        liquidity = frame[LIQUIDITY_COL].to_numpy(dtype=float)[positions]
        usable = np.isfinite(liquidity) & (liquidity >= 0)
        # Missing or non-usable liquidity sorts after every usable class.
        liq_keys = np.where(usable, -liquidity, np.inf)
    else:
        liq_keys = np.zeros(positions.size, dtype=float)
    order = sorted(range(positions.size), key=lambda idx: (float(liq_keys[idx]), ticker_keys[idx]))
    ordered = positions[order]
    issuers = _issuer_roots(frame.index)
    seen_issuers: set[str] = set()
    chosen_list: list[int] = []
    for pos in ordered:
        iss = issuers[pos]
        if iss not in seen_issuers:
            seen_issuers.add(iss)
            chosen_list.append(pos)
    chosen = np.array(chosen_list, dtype=int)
    return issuers[chosen], frame.index.to_numpy()[chosen], frame[multiple].to_numpy(dtype=float)[chosen]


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

    __slots__ = ("peers", "columns", "sectors", "_sector_one_class", "_sector_frames")

    def __init__(self, peers, columns, sectors):
        self.peers = peers
        self.columns = columns
        self.sectors = sectors
        self._sector_one_class: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._sector_frames: dict[str, pd.DataFrame] = {}

    @property
    def empty(self) -> bool:
        return self.peers is None or self.peers.empty

    def sector_one_class(self, multiple: str, setor: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One share class per issuer chosen after limiting ``peers`` to ``setor``."""
        key = (multiple, setor)
        cached = self._sector_one_class.get(key)
        if cached is not None:
            return cached
        members = self.sectors.get(setor) if setor in self.sectors else None
        if self.empty or not members or multiple not in self.columns:
            empty = np.array([], dtype=object)
            result = (empty, empty, np.array([], dtype=float))
        else:
            sector_frame = self._sector_frames.get(setor)
            if sector_frame is None:
                in_sector = self.peers.index.isin(members)
                sector_frame = self.peers.loc[in_sector]
                self._sector_frames[setor] = sector_frame
            result = _share_class_arrays(sector_frame, multiple)
        self._sector_one_class[key] = result
        return result


EMPTY_SECTOR_CONTEXT = SectorContext(None, (), {})


def sector_context(peers_raw, b3_data) -> SectorContext:
    """Clean the whole-market peer table once for every ticker in an analysis."""
    if not isinstance(peers_raw, pd.DataFrame) or peers_raw.empty:
        return EMPTY_SECTOR_CONTEXT
    cols_available = [c for c in COLS_NEEDED if c in peers_raw.columns]
    aux_available = [c for c in AUX_COLS if c in peers_raw.columns]
    peers_df = peers_raw[cols_available + aux_available].copy()
    peers_df = peers_df[~peers_df.index.duplicated(keep="first")]
    for col in cols_available + aux_available:
        peers_df[col] = clean_numeric_column(peers_df[col])

    # Patrimônio líquido negativo (P/VP < 0 ou Patrim. Líq. <= 0) torna P/VP e
    # ROE sem sentido; a linha sai dessas distribuições, ticker e peers incluídos.
    negative_equity = np.zeros(len(peers_df), dtype=bool)
    if "PVP" in peers_df.columns:
        negative_equity |= (peers_df["PVP"] < 0).to_numpy()
    if EQUITY_COL in peers_df.columns:
        negative_equity |= (peers_df[EQUITY_COL] <= 0).to_numpy()
    for mult in NEGATIVE_EQUITY_NULLED:
        if mult in peers_df.columns:
            peers_df.loc[negative_equity, mult] = pd.NA

    # Fundamentus usa 0 para indicar "não aplicável" na maioria dos múltiplos;
    # Div. Yield = 0 é um pagador nulo real e permanece na distribuição.
    # Remove também outliers absurdos nos múltiplos onde menor = melhor.
    for mult, _name, lower_better, _categoria in MULTIPLES_CFG:
        if mult not in peers_df.columns:
            continue
        if mult not in ZERO_IS_VALUE:
            peers_df.loc[peers_df[mult] == 0, mult] = pd.NA
        if lower_better:
            peers_df.loc[
                (peers_df[mult].notna())
                & ((peers_df[mult] < 0) | (peers_df[mult] >= 500)),
                mult,
            ] = pd.NA

    has_value = peers_df[cols_available].notna().any(axis=1).to_numpy()
    peers_df = peers_df[has_value]
    return SectorContext(peers_df, tuple(cols_available), _sector_membership(b3_data))


def compute_sector_ranking(
    peers_raw: pd.DataFrame,
    ticker: str,
    setor: str,
    b3_data: pd.DataFrame,
    *,
    context: SectorContext | None = None,
) -> pd.DataFrame:
    """Rank one ticker's multiples against its Fundamentus sector peers.

    `peers_raw` is the (uncleaned) output of `get_sector_peers` — raw string
    columns for the whole B3. `b3_data` is the acoes-listadas-b3.csv frame
    (columns Ticker/Setor), used to restrict peers to the same sector. Pass the
    shared `context` to rank many tickers of the same batch without re-cleaning
    the peer table for each one.

    Returns one row per available multiple in MULTIPLES_CFG with at least one
    comparable peer in the same sector: Múltiplo, Valor, Mediana Setor,
    Média Setor, Peers (n), Percentil, Veredicto.

    - Percentil is the share of sector peers this ticker outperforms on that
      multiple, with ties counted as half (midrank). The ticker's own issuer is
      excluded from the peers, so the best peer-relative value is 100.
    - Peers (n) counts the ticker plus its comparable peers (one share class per
      issuer, the most liquid one).
    - Mediana Setor and Média Setor (10% trimmed mean) describe the same sector
      observations, including the ticker.

    Empty DataFrame if the ticker has no usable data.
    """
    context = context if context is not None else sector_context(peers_raw, b3_data)
    if context.empty:
        return pd.DataFrame()
    peers_df = context.peers
    if ticker not in peers_df.index:
        return pd.DataFrame()

    ticker_issuer = _issuer_of(ticker)
    rows = []
    raw_percentiles: dict[str, float] = {}
    for mult, name, lower_better, categoria in MULTIPLES_CFG:
        if mult not in context.columns or pd.isna(peers_df.loc[ticker, mult]):
            continue
        val = float(peers_df.loc[ticker, mult])
        # One share class per issuer, chosen after restricting to the same sector;
        # the ticker's own issuer never competes with itself.
        issuers, _labels, values = context.sector_one_class(mult, setor)
        peer_values = values[issuers != ticker_issuer]

        n_peers = peer_values.size
        if n_peers == 0:
            # Sem peers comparáveis no setor não há percentil setorial; a linha não é emitida.
            continue
        if lower_better:
            beaten = (peer_values > val).sum()
        else:
            beaten = (peer_values < val).sum()
        ties = (peer_values == val).sum()
        pct = float((beaten + 0.5 * ties) / n_peers * 100)

        observed = np.append(peer_values, val)

        if pct >= 70:
            veredicto = "Favorável"
        elif pct >= 40:
            veredicto = "Neutro"
        else:
            veredicto = "Desfavorável"

        raw_percentiles[name] = pct
        rows.append(
            {
                "Categoria": categoria,
                "Múltiplo": name,
                "Valor": round(val, 2),
                "Mediana Setor": round(float(np.median(observed)), 2),
                "Média Setor": round(float(trim_mean(observed, TRIM_PROPORTION)), 2),
                "Peers (n)": n_peers + 1,
                "Percentil": round(pct, 1),
                "Veredicto": veredicto,
            }
        )

    result = pd.DataFrame(rows)
    result.attrs["raw_percentiles"] = raw_percentiles
    return result
