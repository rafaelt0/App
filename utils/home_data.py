"""Fundamentus sources and sector-relative fundamental calculations."""

from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor

import fundamentus
import fundamentus.detalhes as fundamentus_detalhes
import numpy as np
import pandas as pd
import requests
from scipy.stats import trim_mean
from utils.cache import cache_data

from utils import db as _db
from utils import http_client
from utils.charts import CHART_ACCENT, CHART_DANGER, CHART_MUTED, CHART_POSITIVE
from utils.market_data import (
    FUNDAMENTUS_REQUEST_LOCK,
    clean_numeric_column,
    get_full_market_data,
)

logger = logging.getLogger(__name__)

# The detail scraper calls requests.get() without a timeout, so a stalled
# connection could hold FUNDAMENTUS_REQUEST_LOCK indefinitely. The scraper's
# module-level client is swapped for a bounded proxy during the serialized call.
FUNDAMENTUS_TIMEOUT_SECONDS = 20
# Tests replace ``requests.get`` (sometimes by swapping this module's ``requests``
# attribute entirely), so the shared pooled session is used only while the
# default client is in place.
_DEFAULT_REQUESTS_GET = requests.get


class _BoundedRequests:
    """Proxy that gives the Fundamentus detail scraper's untimed GET an explicit timeout."""

    def get(self, url, **kwargs):
        kwargs.setdefault("timeout", FUNDAMENTUS_TIMEOUT_SECONDS)
        if requests.get is _DEFAULT_REQUESTS_GET:
            response = http_client.http_get(url, **kwargs)
            # The scraper checks ``from_cache`` on the requests-cache session it
            # installs; the pooled transport always answers from the network.
            response.from_cache = False
            return response
        return requests.get(url, **kwargs)


def _fetch_one(ticker):
    try:
        with FUNDAMENTUS_REQUEST_LOCK:
            original = fundamentus_detalhes.requests
            fundamentus_detalhes.requests = _BoundedRequests()
            try:
                return fundamentus.get_papel(ticker)
            finally:
                fundamentus_detalhes.requests = original
    except Exception:
        logger.warning("fundamentus fetch failed for ticker=%s", ticker, exc_info=True)
        return None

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
    ranking = ranking.copy()
    for column in ("Valor", "Percentil", "Peers (n)"):
        ranking[column] = pd.to_numeric(ranking[column], errors="coerce")
    eligible = ranking[
        (ranking["Peers (n)"] >= 3)
        & ranking["Valor"].notna()
        & ranking["Percentil"].notna()
    ].copy()

    positive_points = []
    negative_points = []
    neutral_points = []
    categories = {}
    raw_category_percentiles = {}
    for category in dict.fromkeys(config[3] for config in MULTIPLES_CFG):
        category_rows = eligible[eligible["Categoria"] == category]
        if category_rows.empty:
            continue

        raw_metric_values = [
            float(raw_percentiles.get(str(name), float(pct)))
            for name, pct in category_rows[["Múltiplo", "Percentil"]].itertuples(index=False, name=None)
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

        for name, value, peers_count, metric_percentile in category_rows[
            ["Múltiplo", "Valor", "Peers (n)", "Percentil"]
        ].itertuples(index=False, name=None):
            name = str(name)
            value = float(value)
            peers_count = int(peers_count)
            other_issuers = peers_count - 1
            metric_percentile = float(metric_percentile)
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
        "indicadores_validos": len(eligible),
        "categorias_validas": categories_valid,
        "veredicto": verdict,
        "cor_veredicto": color,
        "fonte": "comparação setorial",
    }


@cache_data(ttl=3600, persist=True)
def get_fundamentus_data(tickers):
    """Busca dados fundamentalistas com SQLite cache (4h) + retry automático."""
    cache_key = f"fund_{'_'.join(sorted(tickers))}"
    cached = _db.cache_get(cache_key, ttl=14400)
    if cached:
        try:
            df = pd.read_json(cached)
            if not df.empty:
                return df
        except Exception:
            logger.debug("get_fundamentus_data cache parse failed for key=%s", cache_key, exc_info=True)
    last_exc = None
    for attempt in range(3):
        try:
            with ThreadPoolExecutor(max_workers=min(len(tickers), 5)) as ex:
                raw = list(ex.map(_fetch_one, tickers))
            results = [r for r in raw if r is not None and not r.empty]
            if not results:
                raise RuntimeError(
                    f"Nenhum dado retornado pelo Fundamentus para: {', '.join(tickers)}. "
                    "Verifique se os tickers estão corretos."
                )
            result = pd.concat(results)
            if len(results) == len(tickers):
                _db.cache_set(cache_key, result.to_json())
            else:
                logger.warning(
                    "fundamentus returned partial data for %s; skipping cache",
                    tickers,
                )
            return result
        except Exception as exc:
            last_exc = exc
            logger.warning("fundamentus fetch attempt %d/3 failed for %s: %s", attempt + 1, tickers, exc)
            if attempt < 2:
                time.sleep(1)
                continue
    raise last_exc


def clear_fundamentus_cache() -> int:
    """Clear process (L1) and persistent (L2) Fundamentus caches."""
    get_fundamentus_data.clear(include_l2=True)
    get_full_market_data.clear(include_l2=True)
    get_sector_peers.clear(include_l2=True)
    return _db.cache_clear_prefix("fund_")



@cache_data(ttl=3600, persist=True)
def get_sector_peers():
    """Fetch the whole-market snapshot; ranking applies sector membership."""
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
    duplicated = pd.Series(issuers[ordered]).duplicated(keep="first").to_numpy()
    chosen = ordered[~duplicated]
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

    __slots__ = ("peers", "columns", "sectors", "_sector_one_class")

    def __init__(self, peers, columns, sectors):
        self.peers = peers
        self.columns = columns
        self.sectors = sectors
        self._sector_one_class: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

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
            in_sector = self.peers.index.isin(members)
            result = _share_class_arrays(self.peers.loc[in_sector], multiple)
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
