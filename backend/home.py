"""Home fundamentals, consensus and source catalog. Detail units deliberately differ from peers."""
from concurrent.futures import ThreadPoolExecutor
import copy
import datetime as dt
import logging
import math
import threading
import uuid
from typing import Literal

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import Field, StrictInt, field_validator

from backend.hot_cache import HotJsonCache, encode_json_bytes
from backend.serialization import StrictModel, clean_json, csv_response
from backend.state import artifact, begin, publish, session
from utils.assets import (
    ASSET_CLASSES, ASSET_CLASS_LABELS, ASSET_INDICATORS, EQUITY_CLASSES, EXTRA_ASSETS_BY_TICKER, asset_metadata, get_extra_asset_fundamentals, get_full_universe,
    get_nasdaq_target_data, is_valid_asset_ticker, load_fii_market_data, market_asset_detail, normalize_reit_sector, normalize_ticker,
    normalize_us_sector, parse_fixed_income_asset, provider_symbol,
    search_yahoo_assets, supports_share_allocation, uses_market_quote,
)
from utils.formatting import extract_debt_metric, get_ev_ebitda_context, normalize_numeric_text
from utils.home_data import (EMPTY_SECTOR_CONTEXT, LOW_CONFIDENCE_MIN_PEERS, build_analyst_synthesis, clear_fundamentus_cache,
                             compute_sector_ranking, get_fii_sector_peers, get_fundamentus_data, get_fundamentus_detail,
                             get_reit_sector_peers, get_sector_peers, get_us_sector_peers, inject_ticker_row, is_financial_sector, sector_context)
from utils.market_data import (clean_numeric_column, compute_target_upside, get_fii_market_data, get_liquidity_by_ticker,
                               get_class_changes, get_listed_stocks, get_reit_market_data, get_universe_changes, get_market_target_data,
                               get_sorted_tickers_by_liquidity, get_us_market_data, get_yahoo_info, get_yahoo_quotes)
from utils.treasury_data import TREASURY_TITLES
from utils.equity_history import get_equity_history
from utils.home_candles import CANDLE_MONTHS, get_home_candles
from utils.institutional_targets import get_institutional_targets

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/home", tags=["home"])
catalog_router = APIRouter(prefix="/api", tags=["catalog"])
_UNIVERSE_CHANGES_HOT_CACHE = HotJsonCache(max_age=60.0)
# One body per cache, so every non-B3 class keeps its own pre-serialized response.
_CLASS_CHANGES_HOT_CACHES = {item["key"]: HotJsonCache(max_age=60.0) for item in ASSET_CLASSES if item["key"] != "acao_br"}
CLASS_CHANGES_SOURCE = "Yahoo Finance · fechamento ajustado, com atraso"
CLASS_LIQUIDITY_SOURCE = "Yahoo Finance · valor médio negociado em ~2 meses"
EXPORT_FIELDS = ["Empresa", "Setor", "Subsetor", "Classe", "Moeda", "Fonte",
                 "Cotacao", "Data_ult_cot", "Min_52_sem", "Max_52_sem", "Vol_med_2m", "Valor_de_mercado",
                 "Marg_Liquida", "Marg_EBIT", "ROE", "ROIC", "Div_Yield", "Cres_Rec_5a",
                 "PL", "EV_EBITDA", "EV_EBIT", "PVP", "Div_Liq_Patrim", "Liquidez_Corr"]
# Flattened from the detail frame's `Tesouro` mapping when at least one selected title has official data.
TREASURY_EXPORT_FIELDS = {
    "buy_price": "Tesouro_PU_Compra", "sell_price": "Tesouro_PU_Venda",
    "buy_rate": "Tesouro_Taxa_Compra", "sell_rate": "Tesouro_Taxa_Venda",
    "rate_unit": "Tesouro_Unidade_Taxa", "maturity": "Tesouro_Vencimento",
    "quote_date": "Tesouro_Data_Cotacao", "source": "Tesouro_Fonte",
}
DEBT_ALERT = 3
DEBT_WARNING = 1.5
LIQUIDITY_ALERT = 1
LIQUIDITY_WARNING = 1.5
HEALTH_SUMMARY = (f"Endividamento e liquidez da empresa. Dívida Líquida/PL acima de {DEBT_ALERT}× e liquidez corrente abaixo de {LIQUIDITY_ALERT}× "
                  "são sinais de alerta; dívida líquida negativa indica caixa líquido.")
INDICATORS = [
    ("pl", "PL", "P/L", "multiple", "Valoração", "Preço/Lucro: preço dividido pelo lucro por ação dos últimos 12 meses. Múltiplo menor pode indicar desconto, mas depende do setor e do ciclo."),
    ("pvp", "PVP", "P/VP", "multiple", "Valoração", "Preço/Valor Patrimonial: compara o preço de mercado com o valor contábil. <1 pode indicar desconto."),
    ("ev_ebitda", "EV_EBITDA", "EV/EBITDA", "multiple", "Valoração", "Enterprise Value / EBITDA dos últimos 12 meses: múltiplo que considera a dívida líquida. Menor pode indicar desconto, conforme o setor."),
    ("roe", "ROE", "ROE", "percent", "Rentabilidade", "Return on Equity: lucro dos últimos 12 meses para cada R$ de patrimônio. Acima de 15% costuma ser considerado bom, mas o referencial varia por setor."),
    ("roic", "ROIC", "ROIC", "percent", "Rentabilidade", "Return on Invested Capital: eficiência no uso de todo o capital (próprio + dívida) nos últimos 12 meses. Referência varia por setor."),
    ("net_margin", "Marg_Liquida", "Margem Líquida", "percent", "Rentabilidade", "Percentual da receita que vira lucro líquido. Quanto maior, mais lucrativa a empresa."),
    ("ebit_margin", "Marg_EBIT", "Margem EBIT", "percent", "Rentabilidade", "Margem operacional antes de juros e impostos. Mede a eficiência operacional."),
    ("dy", "Div_Yield", "Dividend Yield", "percent", "Crescimento e dividendos","Proventos pagos nos últimos 12 meses (dividendos e JCP, antes do IR) divididos pelo preço atual. Retorno bruto e passado; não garante proventos futuros."),
    ("growth", "Cres_Rec_5a", "Crescimento Receita (5 anos)", "percent", "Crescimento e dividendos","Taxa de crescimento anual composta da receita nos últimos 5 anos. Referência varia por setor."),
]
MARKET = [("price", "Cotacao"), ("low_52w", "Min_52_sem"), ("high_52w", "Max_52_sem"),
          ("volume_2m", "Vol_med_2m"), ("market_cap", "Valor_de_mercado")]
# History and consensus only apply to equities and REITs.
ENRICH_CLASSES = EQUITY_CLASSES | {"reit"}
SYNTHESIS_CLASSES = frozenset({"acao_br", "acao_us", "fii", "reit"})
STAGE_WORKERS = 8
MAX_CONSENSUS_WORKERS = 8


def empty_consensus() -> dict:
    """The established empty consensus shape used while enrichment is pending."""
    return {
        "rows": [],
        "failed_tickers": [],
        "institutional_failed_tickers": [],
        "has_targets": False,
        "source": "Yahoo Finance",
        "institutions": [],
        "excluded_institutions": [],
        "has_institutional_targets": False,
        "institutional_sources": [],
    }


def enrichment_state(history_tickers, consensus_tickers, state: str = "pending") -> dict:
    return {
        "state": state,
        "history_tickers": list(history_tickers),
        "consensus_tickers": list(consensus_tickers),
    }


class HomeRequest(StrictModel):
    tickers: list[str] = Field(min_length=1, max_length=20)
    revision: StrictInt = Field(ge=0)
    mode: Literal["full", "core"] = "full"


class EnrichRequest(StrictModel):
    revision: StrictInt = Field(ge=0)


class SuggestionsRequest(StrictModel):
    sectors: list[str] = Field(default_factory=list)
    asset_class: str = "acao_br"

    @field_validator("asset_class")
    @classmethod
    def known_class(cls, value: str) -> str:
        if value not in ASSET_CLASS_LABELS:
            raise ValueError("Classe de ativo desconhecida.")
        return value


def positive(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def numeric(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    normalized = normalize_numeric_text(value)
    if normalized is None:
        return None
    if isinstance(normalized, (int, float)) and not isinstance(normalized, bool):
        return float(normalized) if math.isfinite(normalized) else None
    try:
        parsed = float(normalized)
    except (ValueError, TypeError):
        return None
    return parsed if math.isfinite(parsed) else None


def recommendation(key, score):
    labels = {"strongbuy": "Compra forte", "buy": "Compra", "hold": "Manter", "underperform": "Abaixo da média", "sell": "Venda", "strongsell": "Venda forte"}
    normalized = str(key or "").lower().replace("_", "").replace("-", "")
    if normalized in labels:
        return labels[normalized]
    if normalized and normalized != "none":
        return str(key).replace("_", " ").title()
    value = positive(score)
    if value is None or value > 5:
        return "—"
    return "Compra forte" if value <= 1.5 else "Compra" if value <= 2.5 else "Manter" if value <= 3.5 else "Abaixo da média" if value <= 4.5 else "Venda"


def consensus_eligible(tickers, asset_classes=None):
    return [
        ticker for ticker in tickers
        if (asset_classes[ticker] if asset_classes is not None else asset_metadata(ticker)["asset_class"]) in ENRICH_CLASSES
    ]


def _market_error() -> dict:
    return {"_error": "Yahoo Finance indisponível"}


def _parallel_map(function, items, prefix):
    items = list(items)
    if not items:
        return []
    if len(items) == 1:
        return [function(items[0])]
    with ThreadPoolExecutor(max_workers=min(MAX_CONSENSUS_WORKERS, len(items)),
                            thread_name_prefix=prefix) as pool:
        return list(pool.map(function, items))


def fetch_consensus_markets(eligible, *, refresh=False, skip_yahoo=None):
    """Fetch every eligible ticker's Yahoo target block in one parallel wave."""
    skip_yahoo = set(skip_yahoo or ())

    def _market_one(ticker):
        if not refresh and ticker in skip_yahoo:
            return ticker, _market_error()
        return ticker, get_market_target_data(ticker) or {}

    return dict(_parallel_map(_market_one, eligible, "home-market"))


def _apply_skip_yahoo(markets, eligible, skip_yahoo):
    """Mark Nasdaq-backed tickers unavailable without discarding prefetched siblings."""
    skip_yahoo = set(skip_yahoo or ())
    adjusted = dict(markets)
    for ticker in eligible:
        if ticker in skip_yahoo:
            adjusted[ticker] = _market_error()
    return adjusted


def _institutional_inputs(ticker, asset_classes, company_names):
    meta = asset_metadata(ticker)
    return {
        "currency": str(meta["currency"]).upper(),
        "company_name": (company_names or {}).get(ticker) or meta.get("company"),
        "asset_class": asset_classes[ticker] if asset_classes is not None else meta["asset_class"],
    }


def _fetch_institutional_one(ticker, asset_classes=None, company_names=None):
    inputs = _institutional_inputs(ticker, asset_classes, company_names)
    try:
        return get_institutional_targets(ticker, **inputs) or {"items": [], "sources": []}
    except Exception:
        logger.warning("Institutional targets unavailable for %s", ticker, exc_info=True)
        return {"items": [], "sources": [], "failed": True}


_CURRENCY_ALIASES = {"R$": "BRL", "US$": "USD", "$": "USD", "€": "EUR", "£": "GBP"}


def _normalize_currency(value):
    """ISO code for equivalent currency spellings ("R$"/"BRL", "US$"/"USD"), else the upper-cased text."""
    text = "".join(str(value or "").split()).upper()
    return _CURRENCY_ALIASES.get(text, text)


def finalize_institutional(inst, *, price, currency, price_source=None):
    """Apply the resolved quote's currency, plausibility band and upside to evidence.

    Raw evidence is fetched without a live price (its cache key is price-free);
    this join is the only place a ticker's final quote decides what is usable.
    A target quoted in a currency other than the ticker's quote currency (e.g.
    a US$ ADR target for a BRL stock) is flagged ``excluded_from_consensus`` and
    never gets an upside over this quote, so it cannot enter a BRL range/mean.
    """
    inst = inst or {}
    quote_currency = _normalize_currency(currency)
    items = []
    for entry in inst.get("items") or []:
        item = dict(entry)
        target = positive(item.get("target_price"))
        item["target_price"] = target
        item_currency = _normalize_currency(item.get("currency") or quote_currency)
        item["currency"] = item_currency
        excluded = bool(item_currency and quote_currency and item_currency != quote_currency)
        item["excluded_from_consensus"] = excluded
        item["potential_base_price"] = price
        item["potential_base_source"] = price_source
        item["potential_base_currency"] = quote_currency or None
        if target is not None and excluded:
            item["upside"] = None
        elif target is not None and price is not None and (target < price * 0.15 or target > price * 5.0):
            item["target_price"] = None
            item["prior_target"] = None
            item["upside"] = None
            target = None
        else:
            item["upside"] = (
                compute_target_upside(price, target)
                if target is not None and price is not None and not excluded
                else None
            )
        if target is None and item.get("recommendation") is None and item.get("action") is None:
            continue
        items.append(item)
    sources = list(dict.fromkeys(item["source"] for item in items if item.get("source") and not item.get("excluded_from_consensus")))
    return {**inst, "items": items, "sources": sources}


_TARGET_KEYS = ("target_low", "target_mean", "target_median", "target_high")


def _with_nasdaq_targets(ticker, market):
    """Fill a missing Yahoo target block (outage, rate limit or Nasdaq-backed core) from Nasdaq.

    Only US stocks and REITs have a Nasdaq consensus; every other market is returned unchanged.
    Yahoo values that did arrive (quote, company name) are kept; Nasdaq only fills the gaps.
    """
    market = market or {}
    if any(positive(market.get(key)) is not None for key in _TARGET_KEYS):
        return market
    try:
        fallback = get_nasdaq_target_data(ticker) or {}
    except Exception:
        logger.warning("Nasdaq consensus unavailable for %s", ticker, exc_info=True)
        fallback = {}
    if not fallback:
        return market
    merged = {key: value for key, value in market.items() if key != "_error"}
    for key, value in fallback.items():
        if merged.get(key) is None:
            merged[key] = value
    merged["source"] = fallback.get("source", "Nasdaq")
    # The quote and the targets may come from different providers. Mirror the price precedence used downstream (price, then regular_price) and
    # name the provider of whichever merged field actually supplies the quote.
    market_source = market.get("price_source") or market.get("source") or "Yahoo Finance"
    fallback_source = fallback.get("source") or "Nasdaq"
    quote_source = market_source
    for key in ("price", "regular_price"):
        if positive(merged.get(key)) is not None:
            from_market = positive(market.get(key)) is not None
            quote_source = market_source if from_market else fallback_source
            if not from_market:
                merged["price_as_of"] = fallback.get("price_as_of")
            break
    merged["price_source"] = quote_source
    merged["quote_source"] = quote_source
    merged["targets_source"] = fallback.get("source", "Nasdaq")
    return merged


def _join_consensus_ticker(ticker, market, inst, reference_prices=None, company_names=None, reference_sources=None):
    meta = asset_metadata(ticker)
    market = _with_nasdaq_targets(ticker, market)
    market_price = positive(market.get("price")) or positive(market.get("regular_price"))
    reference_price = positive((reference_prices or {}).get(ticker))
    price = market_price or reference_price
    # The upside base is whichever quote actually fed the calculation: the
    # market block's own price when present, otherwise the core reference
    # quote (whose source the caller passes in).
    if market_price is not None:
        price_source = market.get("price_source") or market.get("quote_source") or market.get("source") or "Yahoo Finance"
    elif reference_price is not None:
        price_source = (reference_sources or {}).get(ticker)
    else:
        price_source = market.get("price_source") or market.get("quote_source") or market.get("source") or "Yahoo Finance"
    currency = _normalize_currency(market.get("currency") or meta["currency"])
    return ticker, market, finalize_institutional(inst, price=price, currency=currency, price_source=price_source)


def fetch_institutional_targets(eligible, markets, asset_classes=None, reference_prices=None, company_names=None, reference_sources=None):
    """Research institutions per ticker; each ticker only waits on its own Yahoo quote."""
    def _fetch_one(ticker):
        market = markets.get(ticker) or {}
        inst = _fetch_institutional_one(ticker, asset_classes, company_names)
        return _join_consensus_ticker(ticker, market, inst, reference_prices, company_names, reference_sources)

    return _parallel_map(_fetch_one, eligible, "home-institutional")


def fetch_consensus_concurrently(eligible, *, refresh=False, skip_yahoo=None, asset_classes=None,
                                 reference_prices=None, company_names=None, reference_sources=None):
    """Run Yahoo markets and institutional research at the same time, per ticker."""
    eligible = list(eligible)
    if not eligible:
        return []
    skip_yahoo = set(skip_yahoo or ())
    market_pool = ThreadPoolExecutor(max_workers=min(MAX_CONSENSUS_WORKERS, len(eligible)),
                                     thread_name_prefix="home-market")
    institutional_pool = ThreadPoolExecutor(max_workers=min(MAX_CONSENSUS_WORKERS, len(eligible)),
                                            thread_name_prefix="home-institutional")
    try:
        def _market_one(ticker):
            if not refresh and ticker in skip_yahoo:
                return _market_error()
            return get_market_target_data(ticker) or {}

        market_futures = {ticker: market_pool.submit(_market_one, ticker) for ticker in eligible}
        institutional_futures = {
            ticker: institutional_pool.submit(_fetch_institutional_one, ticker, asset_classes, company_names)
            for ticker in eligible
        }
        return [
            _join_consensus_ticker(
                ticker,
                market_futures[ticker].result(),
                institutional_futures[ticker].result(),
                reference_prices,
                company_names,
                reference_sources,
            )
            for ticker in eligible
        ]
    finally:
        market_pool.shutdown(wait=False, cancel_futures=True)
        institutional_pool.shutdown(wait=False, cancel_futures=True)


def assemble_consensus(fetched):
    rows, failed, institutional_failed, has_targets = [], [], [], False
    institutions, excluded_institutions, institutional_sources = [], [], []
    for ticker, market, inst in fetched:
        if "_error" in market:
            failed.append(ticker)
            market = {}
        if inst.get("failed") and ticker not in institutional_failed:
            institutional_failed.append(ticker)
        price = positive(market.get("price")) or positive(market.get("regular_price"))
        # Row upside is always measured over this market-block price; name its
        # source and date so the UI can state the base without recomputing it.
        # The quote source is tracked separately from the targets source: with
        # a Nasdaq target fallback over a Yahoo quote, "source" names Nasdaq
        # while the price (and the potential base) is Yahoo's.
        row_source = market.get("source") or "Yahoo Finance"
        quote_source = market.get("price_source") or market.get("quote_source") or row_source
        row_currency = _normalize_currency(market.get("currency") or asset_metadata(ticker)["currency"])
        targets = {key: positive(market.get(key)) for key in ("target_low", "target_mean", "target_median", "target_high")}
        has_targets |= any(value is not None for value in targets.values())
        count = positive(market.get("analyst_count"))
        for item in inst.get("items") or []:
            item_currency = _normalize_currency(item.get("currency"))
            excluded = bool(item.get("excluded_from_consensus")
                            or (item_currency and row_currency and item_currency != row_currency))
            item = {**item, "currency": item_currency or row_currency,
                    "excluded_from_consensus": excluded}
            if item.get("potential_base_source") is None and price is not None \
                    and item.get("potential_base_price") == price:
                item["potential_base_source"] = quote_source
            if excluded:
                # Foreign-currency targets stay visible, but outside the
                # consensus list that feeds the range/mean/median reading.
                excluded_institutions.append(item)
            else:
                institutions.append(item)
                if item.get("source") and item["source"] not in institutional_sources:
                    institutional_sources.append(item["source"])
        rows.append({"ticker": ticker, "company": market.get("company_name") or ticker,
                     "source": row_source,
                     "currency": row_currency, "price": price,
                     "price_source": quote_source,
                     "price_as_of": market.get("price_as_of") or market.get("as_of") or market.get("last_quote_date"),
                     **targets,
                     "potential_base_price": price,
                     "potential_base_source": quote_source if price is not None else None,
                     "potential_base_currency": row_currency,
                     "upside": compute_target_upside(price, targets["target_mean"]),
                     "analyst_count": int(count) if count else None,
                     "recommendation": recommendation(market.get("recommendation"), market.get("recommendation_mean"))})
    has_institutional_targets = any(item.get("target_price") is not None for item in institutions)
    consensus_sources = list(dict.fromkeys(row["source"] for row in rows)) or ["Yahoo Finance"]
    return {
        "rows": rows,
        "failed_tickers": failed,
        "institutional_failed_tickers": institutional_failed,
        "has_targets": has_targets,
        "source": " · ".join(consensus_sources),
        "institutions": institutions,
        "excluded_institutions": excluded_institutions,
        "has_institutional_targets": has_institutional_targets,
        "institutional_sources": institutional_sources,
    }


def _clear_cached(source, *args):
    clear = getattr(source, "clear", None)
    if clear is None:
        return
    try:
        clear(*args, include_l2=True)
    except TypeError:
        clear(*args)


def consensus(tickers, refresh=False, asset_classes=None, skip_yahoo=None, reference_prices=None,
              company_names=None, markets=None, reference_sources=None):
    eligible = consensus_eligible(tickers, asset_classes)

    if refresh:
        # Selective invalidation: only this selection's discovery/evidence and
        # Yahoo target inputs are dropped; shared URL resolutions and article
        # bodies stay valid. L2 must be cleared too, otherwise a persisted Yahoo
        # target survives an explicit refresh.
        if eligible and hasattr(get_institutional_targets, "clear"):
            get_institutional_targets.clear(eligible)
        # Evict in selection order so a refresh is reproducible regardless of thread timing.
        for ticker in eligible:
            _clear_cached(get_market_target_data, ticker)
            _clear_cached(get_yahoo_info, provider_symbol(ticker))

    if markets is None:
        fetched = fetch_consensus_concurrently(
            eligible,
            refresh=refresh,
            skip_yahoo=skip_yahoo,
            asset_classes=asset_classes,
            reference_prices=reference_prices,
            company_names=company_names,
            reference_sources=reference_sources,
        )
    else:
        provided = markets if refresh else _apply_skip_yahoo(markets, eligible, skip_yahoo)
        fetched = fetch_institutional_targets(
            eligible,
            provided,
            asset_classes=asset_classes,
            reference_prices=reference_prices,
            company_names=company_names,
            reference_sources=reference_sources,
        )
    return assemble_consensus(fetched)



def health(row):
    debt = clean_json(extract_debt_metric(row, ["Div_Liq_Patrim"]))
    debt = debt / 100 if debt is not None else None  # Fundamentus hundredths; negative = net cash
    liquidity = clean_json(extract_debt_metric(row, ["Liquidez_Corr"]))
    liquidity = liquidity / 100 if liquidity is not None else None
    ev = clean_json(extract_debt_metric(row, ["EV_EBIT", "EV/EBIT"]))
    ev = ev / 100 if ev is not None else None
    metrics, diagnostics = [], []
    if debt is not None:
        debt_text = f"{debt:.2f}".replace(".", ",")
        if debt < 0:
            status = "positive"
            text = f"Dívida Líquida/PL de {debt_text}×: caixa líquido — a empresa tem mais caixa do que dívida líquida."
        else:
            status = "negative" if debt > DEBT_ALERT else "warning" if debt > DEBT_WARNING else "positive"
            text = f"Dívida Líquida/PL de {debt_text}× " + ("é elevada — verifique capacidade de pagamento" if debt > DEBT_ALERT else "é moderada — monitorar" if debt > DEBT_WARNING else "é saudável")
        metrics.append({"label": "Dív. Líquida/PL", "value": debt, "unit": "multiple", "status": status})
        diagnostics.append({"status": status, "text": text})
    if liquidity is not None:
        liquidity_text = f"{liquidity:.2f}".replace(".", ",")
        status = "negative" if liquidity < LIQUIDITY_ALERT else "warning" if liquidity < LIQUIDITY_WARNING else "positive"
        metrics.append({"label": "Liquidez Corrente", "value": liquidity, "unit": "multiple", "status": status})
        text = f"Liquidez Corrente {liquidity_text}× " + ("< 1 — risco de dificuldade de caixa" if liquidity < LIQUIDITY_ALERT else "— margem estreita" if liquidity < LIQUIDITY_WARNING else "— empresa com boa folga de caixa")
        diagnostics.append({"status": status, "text": text})
    if ev is not None:
        metric = {"label": "EV / EBIT", "value": ev, "unit": "multiple", "digits": 1,
                  "status": "negative" if ev > 20 else "warning" if ev > 12 else "positive"}
        if ev <= 0:
            metric.update(status="neutral", help="EBIT negativo — múltiplo não interpretável.")
        metrics.append(metric)
    return {"metrics": metrics, "diagnostics": diagnostics}


def indicator_metric(key, label, unit, help_text, value, sector, negative_equity=False):
    metric = {"label": label, "value": value, "unit": unit, "digits": 2, "help": help_text, "status": "neutral", "classification": None}
    if value is None:  # missing source data stays null: no classification, no colour
        return metric
    if key == "ev_ebitda" and abs(value) < .01:
        context = get_ev_ebitda_context(sector)
        metric.update(value=None, classification=context[0] if context else "N/D", help=context[1] if context else "Dado não disponível para este ticker via Fundamentus.")
    elif key in ("pvp", "roe") and negative_equity:
        metric["classification"] = "Patrimônio líquido negativo — indicador não interpretável"
    elif key == "pl" and value < 0:
        metric["classification"] = "Prejuízo — múltiplo não interpretável"
    elif key == "ev_ebitda" and value < 0:
        metric["classification"] = "EBITDA negativo — múltiplo não interpretável"
    elif key in ("roe", "roic", "net_margin", "ebit_margin", "growth"):
        high, low = (12, 5) if key == "roic" else (10, 0) if key == "growth" else (15, 5)
        strong = "Alta" if "margin" in key else "Forte"
        weak = "Baixa" if "margin" in key else "Negativo" if key == "growth" else "Fraco"
        middle = "Média" if "margin" in key else "Moderado"
        metric.update(classification=strong if value > high else weak if value < low else middle,
                      status="positive" if value > high else "negative" if value < low else "neutral")
    elif key == "dy":
        metric.update(classification="Alto" if value > 6 else "Baixo" if value < 2 else "Moderado", status="positive" if value > 4 else "neutral")
    return metric


def normalize_detail(frame):
    result = frame.copy()
    result.index = [str(value).replace(".SA", "").strip().upper() for value in result.index]
    return result


def _extract_peer_metrics_from_row(row, asset_class: str) -> dict:
    """Convert one detail-frame row into canonical peer-table units (ratios and fractions)."""
    metrics: dict[str, float] = {}
    for src, dest in (
        ("PL", "PL"),
        ("PVP", "PVP"),
        ("EV_EBITDA", "EV_EBITDA"),
        ("EV_EBIT", "EV_EBIT"),
        ("PSR", "PSR"),
        ("Div_Liq_Patrim", "Div_Liq_Patrim"),
        ("Liquidez_Corr", "Liq_Corr"),
    ):
        val = numeric(row.get(src))
        if val is not None:
            metrics[dest] = val / 100.0
    for src, dest in (
        ("ROE", "ROE"),
        ("ROIC", "ROIC"),
        ("Marg_Liquida", "Marg_Liquida"),
        ("Marg_EBIT", "Marg_EBIT"),
        ("Div_Yield", "Div_Yield"),
        ("Cres_Rec_5a", "Cres_Rec_5a"),
    ):
        val = numeric(row.get(src))
        if val is not None:
            metrics[dest] = val / 100.0
    liq = numeric(row.get("Vol_med_2m"))
    if liq is not None:
        metrics["Liq_2meses"] = liq
    if asset_class == "fii":
        fund = row.get("Fundo")
        if isinstance(fund, dict):
            vac = numeric(fund.get("vacancy"))
            if vac is not None:
                metrics["Vacancia"] = vac / 100.0
    return metrics


def _unpack_peer_bundle(bundle, default_source: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    if bundle is None:
        return pd.DataFrame(), pd.DataFrame(columns=["Ticker", "Setor"]), default_source
    peers_df, univ_df, source_label = bundle
    peers_df = peers_df if isinstance(peers_df, pd.DataFrame) else pd.DataFrame()
    univ_df = univ_df if isinstance(univ_df, pd.DataFrame) else pd.DataFrame(columns=["Ticker", "Setor"])
    return peers_df, univ_df, str(source_label or default_source)


def _sector_lookup_from_universe(univ_df: pd.DataFrame) -> dict[str, str]:
    if not isinstance(univ_df, pd.DataFrame) or univ_df.empty or not {"Ticker", "Setor"}.issubset(univ_df.columns):
        return {}
    return univ_df.drop_duplicates("Ticker").set_index("Ticker")["Setor"].to_dict()


def build_analysis(
    raw,
    peers,
    tickers,
    universe,
    *,
    b3_rankings=None,
    b3_metadata=None,
    us_peers=None,
    fii_peers=None,
    reit_peers=None,
):
    raw = normalize_detail(raw)
    latest = raw[~raw.index.duplicated(keep="last")]
    indicator_columns = [source for _, source, *_ in INDICATORS if source in raw] + (["Empresa"] if "Empresa" in raw else [])
    indicator_frame = raw[indicator_columns].drop_duplicates(keep="last")
    indicator_frame = indicator_frame[~indicator_frame.index.duplicated(keep="last")]
    companies = []
    sector_lookup = _sector_lookup_from_universe(universe)
    us_df, us_univ, us_source = _unpack_peer_bundle(us_peers, "Yahoo Finance · Ações EUA")
    fii_df, fii_univ, fii_source = _unpack_peer_bundle(fii_peers, "Fundamentus · FIIs")
    reit_df, reit_univ, reit_source = _unpack_peer_bundle(reit_peers, "Yahoo Finance · REITs EUA")
    us_sector_lookup = _sector_lookup_from_universe(us_univ)
    fii_sector_lookup = _sector_lookup_from_universe(fii_univ)
    reit_sector_lookup = _sector_lookup_from_universe(reit_univ)
    # Clean each whole-market peer table once: the ranking for each ticker only reads from it.
    peer_context = sector_context(peers, universe) if b3_rankings is None else None
    us_context = sector_context(us_df, us_univ, asset_class="acao_us") if not us_df.empty else EMPTY_SECTOR_CONTEXT
    fii_context = sector_context(fii_df, fii_univ, asset_class="fii") if not fii_df.empty else EMPTY_SECTOR_CONTEXT
    reit_context = sector_context(reit_df, reit_univ, asset_class="reit") if not reit_df.empty else EMPTY_SECTOR_CONTEXT
    for ticker in tickers:
        present = ticker in latest.index
        row = latest.loc[ticker] if present else pd.Series(dtype=object)
        ind_row = indicator_frame.loc[ticker] if ticker in indicator_frame.index else pd.Series(dtype=object)
        meta = b3_metadata[ticker] if b3_metadata and ticker in b3_metadata else asset_metadata(ticker, universe)
        asset_class = row["Classe"] if pd.notna(row.get("Classe")) else meta["asset_class"]
        source_name = row["Fonte"] if pd.notna(row.get("Fonte")) else "Fundamentus" if ticker in sector_lookup else None
        sector = str(row["Setor"]) if pd.notna(row.get("Setor")) else meta["sector"]
        subsector_raw = row.get("Subsetor")
        subsector = str(subsector_raw).strip() if pd.notna(subsector_raw) and str(subsector_raw).strip() else None
        applicable = ASSET_INDICATORS[asset_class]
        indicators, metric_groups, indicator_available = {}, {}, {}
        for key, source, label, unit, group, help_text in INDICATORS:
            if key not in applicable:
                continue
            value = numeric(ind_row.get(source))
            if value is not None and unit == "multiple":
                value /= 100
            if source_name == "Fundamentus" and key in ("net_margin", "ebit_margin") and value == 0:
                value = None  # Fundamentus prints 0,0% for banks and insurers, where margins do not apply
            indicators[key] = value
            negative_equity = indicators.get("pvp") is not None and indicators["pvp"] < 0
            if asset_class not in EQUITY_CLASSES:
                if key == "dy":
                    label, group, help_text = "Rendimento distribuído (12m)", "Rendimentos", "Proventos dos últimos 12 meses divididos pelo preço. Não representa retorno total ou futuro."
                metric = {"label": label, "unit": unit, "value": value, "help": help_text, "classification": None, "status": "neutral"}
            else:
                metric = indicator_metric(key, label, unit, help_text, value, sector, negative_equity)
            metric_groups.setdefault(group, []).append(metric)
            indicator_available[key] = metric["value"] is not None

        eligible = asset_class in SYNTHESIS_CLASSES
        target_peers = pd.DataFrame()
        target_univ = universe
        target_ctx = None
        target_sector = ""
        target_source = source_name or ""
        if asset_class == "acao_br":
            raw_local = sector_lookup.get(ticker, "")
            target_sector = raw_local.strip() if isinstance(raw_local, str) else ""
            target_peers = peers if isinstance(peers, pd.DataFrame) else pd.DataFrame()
            target_univ = universe
            target_ctx = peer_context
            target_source = "Fundamentus"
        elif asset_class == "acao_us":
            raw_us_sector = us_sector_lookup.get(ticker) or normalize_us_sector(row.get("Setor") if pd.notna(row.get("Setor")) else sector)
            target_sector = raw_us_sector.strip() if isinstance(raw_us_sector, str) else ""
            target_source = us_source
            if not us_df.empty and target_sector:
                if ticker not in us_df.index and present:
                    target_peers, target_univ = inject_ticker_row(
                        us_df, us_univ, ticker, target_sector, _extract_peer_metrics_from_row(row, "acao_us"),
                    )
                    target_ctx = None
                else:
                    target_peers, target_univ, target_ctx = us_df, us_univ, us_context
        elif asset_class == "fii":
            fund_seg = (row.get("Fundo") or {}).get("segment") if isinstance(row.get("Fundo"), dict) else None
            raw_fii_sector = fii_sector_lookup.get(ticker) or fund_seg or (row.get("Setor") if pd.notna(row.get("Setor")) else sector)
            target_sector = str(raw_fii_sector or "").strip()
            target_source = fii_source
            if not fii_df.empty and target_sector:
                if ticker not in fii_df.index and present:
                    target_peers, target_univ = inject_ticker_row(
                        fii_df, fii_univ, ticker, target_sector, _extract_peer_metrics_from_row(row, "fii"),
                    )
                    target_ctx = None
                else:
                    target_peers, target_univ, target_ctx = fii_df, fii_univ, fii_context
        elif asset_class == "reit":
            raw_reit_sector = reit_sector_lookup.get(ticker) or normalize_reit_sector(
                row.get("Setor") if pd.notna(row.get("Setor")) else sector,
                subsector,
            )
            target_sector = str(raw_reit_sector or "").strip()
            target_source = reit_source
            if not reit_df.empty and target_sector:
                if ticker not in reit_df.index and present:
                    target_peers, target_univ = inject_ticker_row(
                        reit_df, reit_univ, ticker, target_sector, _extract_peer_metrics_from_row(row, "reit"),
                    )
                    target_ctx = None
                else:
                    target_peers, target_univ, target_ctx = reit_df, reit_univ, reit_context

        if eligible and not target_peers.empty and target_sector:
            # The subsector arrives with the detail page. Recompute if it
            # changes which financial-sector multiples must be excluded.
            ranking = b3_rankings.get(ticker) if asset_class == "acao_br" and b3_rankings else None
            if ranking is None or (
                "financial_sector" in ranking.attrs
                and ranking.attrs["financial_sector"] != is_financial_sector(target_sector, subsector)
            ):
                if asset_class == "acao_br" and target_ctx is None:
                    peer_context = target_ctx = sector_context(peers, universe)
                ranking = compute_sector_ranking(
                    target_peers,
                    ticker,
                    target_sector,
                    target_univ,
                    context=target_ctx,
                    asset_class=asset_class,
                    subsector=subsector,
                )
            # Materialize the small mixed-type ranking once for both consumers.
            ranking_rows = [dict(zip(ranking.columns, values)) for values in ranking.to_numpy(dtype=object)]
            synthesis = build_analyst_synthesis(
                target_peers,
                ticker,
                target_sector,
                target_univ,
                ranking=ranking,
                ranking_rows=ranking_rows,
                context=target_ctx,
                asset_class=asset_class,
                subsector=subsector,
                source=target_source,
            )
        else:
            ranking = pd.DataFrame()
            synthesis = build_analyst_synthesis(
                pd.DataFrame(),
                ticker,
                "",
                universe,
                asset_class=asset_class,
                subsector=subsector,
                source=target_source or source_name or "",
            )

        raw_percentiles = dict(ranking.attrs.get("raw_percentiles") or {}) if not ranking.empty else {}
        raw_categories = synthesis.get("categorias_percentil_exato") or {}
        api_categories = {
            category: {
                **entry,
                "percentil_exato": float(raw_categories.get(category, entry["percentil"])),
            }
            for category, entry in synthesis["categorias"].items()
        }
        api_informational = {}
        for category, entry in (synthesis.get("informational") or {}).items():
            exact = raw_percentiles.get("Div. Yield (%)", entry["percentil"]) if category == "Dividendos" else entry["percentil"]
            api_informational[category] = {**entry, "percentil_exato": float(exact)}

        informational_names = set(api_informational.keys())
        details = []
        if not ranking.empty:
            for detail in ranking_rows:
                if detail["Peers (n)"] < 3 or pd.isna(detail["Valor"]) or pd.isna(detail["Percentil"]):
                    continue
                is_percent = detail["Múltiplo"].endswith(" (%)")
                peers_count = int(detail["Peers (n)"]) - 1
                details.append({
                    "label": detail["Múltiplo"],
                    "value": round(detail["Valor"] * 100, 2) if is_percent else detail["Valor"],
                    "unit": "percent" if is_percent else "multiple",
                    "median": round(detail["Mediana Setor"] * 100, 2) if is_percent else detail["Mediana Setor"],
                    "mean": round(detail["Média Setor"] * 100, 2) if is_percent else detail["Média Setor"],
                    "peers": peers_count,
                    "observations": int(detail["Peers (n)"]),
                    "percentile": detail["Percentil"],
                    "percentile_raw": float(raw_percentiles.get(detail["Múltiplo"], detail["Percentil"])),
                    "verdict": detail["Veredicto"],
                    "category": detail["Categoria"],
                    "low_confidence": peers_count < LOW_CONFIDENCE_MIN_PEERS,
                    "extreme": bool(detail.get("Extremo", False)),
                    "informational": detail["Categoria"] in informational_names,
                })
        price_unit = row.get("Unidade_cotacao")
        quote_pair = row.get("Par_cotacao")
        volume_window = row.get("Janela_volume")
        contract = row.get("Contrato")
        fund = row.get("Fundo")
        treasury = row.get("Tesouro")
        history = row.get("Historico")
        companies.append({"ticker": ticker, "available": present, "asset_class": asset_class, "source": source_name,
                          "fixed_income": row.get("fixed_income"),
                          "identity": {"company": row.get("Empresa", meta["company"]), "sector": sector or None, "subsector": row.get("Subsetor")},
                          "market": {**{key: numeric(row.get(source)) for key, source in MARKET}, "last_quote_date": row.get("Data_ult_cot"),
                                     "price_source": source_name if isinstance(source_name, str) and source_name else None,
                                     "price_as_of": row.get("Data_ult_cot"),
                                     "currency": str(row["Moeda"]) if pd.notna(row.get("Moeda")) else meta["currency"],
                                     "price_unit": price_unit if price_unit in {"money", "points"} else "money",
                                     "quote_pair": quote_pair if isinstance(quote_pair, str) else None,
                                     "volume_24h": numeric(row.get("Volume_24h")),
                                     "session_volume": numeric(row.get("Volume_sessao")),
                                     "volume_window": volume_window if isinstance(volume_window, str) else None,
                                     "contract": contract if isinstance(contract, dict) else None},
                          "fund": fund if isinstance(fund, dict) else None,
                          "treasury": treasury if isinstance(treasury, dict) else None,
                          "history": history if isinstance(history, dict) else None,
                          "indicators": indicators, "indicator_available": indicator_available,
                          "metric_groups": metric_groups, "indicators_available": any(indicator_available.values()),
                          "health": health(row) if asset_class in EQUITY_CLASSES else {"metrics": [], "diagnostics": []},
                          "synthesis": {
                              **synthesis,
                              "eligible": eligible,
                              "asset_class": asset_class,
                              "source": synthesis.get("fonte") or target_source or source_name or None,
                              "categorias": api_categories,
                              "informational": api_informational,
                              "alerts": list(synthesis.get("alertas_estruturados") or []),
                              "low_confidence": bool(synthesis.get("low_confidence", False)),
                              "sector": target_sector or sector or None,
                              "details": details,
                              "favorable_categories": sum(c["veredicto"] == "Favorável" for c in synthesis["categorias"].values()),
                          }})
    shown = set().union(*(ASSET_INDICATORS[company["asset_class"]] for company in companies))
    fund_yields = any(company["asset_class"] in {"fii", "reit", "etf"} for company in companies)
    sources = dict.fromkeys(company["source"] for company in companies if company["available"])
    return clean_json({"requested_tickers": tickers, "missing_tickers": [t for t in tickers if t not in latest.index],
                       "companies": companies, "health_summary": HEALTH_SUMMARY, "comparison_indicators": [{"key": key, "label": "Proventos / preço (12m)" if key == "dy" and fund_yields else label, "unit": unit} for key, _, label, unit, *_ in INDICATORS if key in shown],
                       "sources": {"fundamentals": " / ".join(sources), "peer_units": "fractions", "detail_percentages": "percentage_points", "detail_multiples": "ratio (scraper /100 correction)"}})


def _extra_fundamentals_frame(tickers: list[str], b3_stocks: dict[str, dict], *,
                              include_history: bool = True,
                              fii_table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Convert non-Fundamentus assets (FIIs, US stocks, REITs, Títulos/RF, ETFs) into build_analysis detail schema."""
    quote_only = {ticker for ticker in tickers if uses_market_quote(ticker)}
    needs_fii = any(ticker not in b3_stocks and asset_metadata(ticker)["asset_class"] == "fii" for ticker in tickers)
    if needs_fii and fii_table is None:
        fii_table = load_fii_market_data()
    fii_table = fii_table if needs_fii and fii_table is not None else pd.DataFrame()
    detail_tickers = [ticker for ticker in tickers if ticker not in quote_only]

    def _load_detail(ticker):
        return ticker, get_extra_asset_fundamentals(
            ticker,
            fii_table=fii_table,
            b3_stock=b3_stocks.get(ticker),
            include_history=include_history,
        )

    def _load_quote_info(ticker):
        try:
            return ticker, get_yahoo_info(provider_symbol(ticker)) or {}
        except Exception as exc:
            logger.warning("Yahoo Finance info unavailable for %s: %s", ticker, exc)
            return ticker, {}

    if len(detail_tickers) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(detail_tickers))) as pool:
            details = dict(pool.map(_load_detail, detail_tickers))
    else:
        details = dict(_load_detail(ticker) for ticker in detail_tickers)
    # Quote-only assets carry unit, volume and contract metadata in Yahoo's info payload;
    # fetch it once per ticker in parallel instead of serially inside the row loop.
    if len(quote_only) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(quote_only))) as pool:
            quote_info = dict(pool.map(_load_quote_info, sorted(quote_only)))
    else:
        quote_info = dict(_load_quote_info(ticker) for ticker in quote_only)
    fii_quotes = {ticker for ticker, detail in details.items() if detail.get("source") == "Fundamentus · FIIs"}
    quote_tickers = quote_only | fii_quotes | {ticker for ticker, data in details.items()
                                               if not data.get("available") and ticker not in TREASURY_TITLES
                                               and parse_fixed_income_asset(ticker) is None}
    symbols = {ticker: provider_symbol(ticker) for ticker in quote_tickers}
    quotes = get_yahoo_quotes(tuple(sorted(set(symbols.values())))) if symbols else {}
    rows = []
    index = []
    for ticker in tickers:
        quote = quotes.get(symbols.get(ticker))
        if ticker in fii_quotes:
            data = details[ticker]
            if quote and quote["currency"] == "BRL":
                data = {**data, **quote, "source": "Fundamentus · FIIs / Yahoo Finance"}
        elif ticker in symbols:
            data = market_asset_detail(ticker, quote, allow_nasdaq=ticker in quote_only,
                                       b3_stock=b3_stocks.get(ticker), info=quote_info.get(ticker))
        else:
            data = details[ticker]
        if not data.get("available"):
            continue
        ind = data.get("indicators") or {}
        hlth = data.get("health") or {}
        def _scaled(val):
            return val * 100.0 if val is not None else None
        rows.append({
            "Empresa": data.get("company") or ticker,
            "Setor": data.get("sector") or "",
            "Subsetor": data.get("subsector") or "",
            "Classe": data["asset_class"],
            "Fonte": data["source"],
            "fixed_income": data.get("fixed_income"),
            "Remuneracao_modelo": (data.get("fixed_income") or {}).get("label"),
            "Taxa_modelo": (data.get("fixed_income") or {}).get("rate"),
            "Unidade_taxa_modelo": (data.get("fixed_income") or {}).get("unit"),
            "Moeda": data.get("currency") or "BRL",
            "Cotacao": data.get("price"),
            "Min_52_sem": data.get("low_52w"),
            "Max_52_sem": data.get("high_52w"),
            "Vol_med_2m": data.get("volume_2m"),
            "Valor_de_mercado": data.get("market_cap"),
            "Data_ult_cot": data.get("last_quote_date"),
            "Unidade_cotacao": data.get("price_unit") or "money",
            "Par_cotacao": data.get("quote_pair"),
            "Volume_24h": data.get("volume_24h"),
            "Volume_sessao": data.get("session_volume"),
            "Janela_volume": data.get("volume_window"),
            "Contrato": data.get("contract"),
            "Fundo": data.get("fund"),
            "Tesouro": data.get("treasury"),
            "Historico": data.get("history"),
            "PL": _scaled(ind.get("pl")),
            "PVP": _scaled(ind.get("pvp")),
            "EV_EBITDA": _scaled(ind.get("ev_ebitda")),
            "PSR": _scaled(ind.get("psr")),
            "ROE": ind.get("roe"),
            "ROIC": ind.get("roic"),
            "Marg_Liquida": ind.get("net_margin"),
            "Marg_EBIT": ind.get("ebit_margin"),
            "Div_Yield": ind.get("dy"),
            "Cres_Rec_5a": ind.get("growth"),
            "Div_Liq_Patrim": _scaled(hlth.get("debt_equity")),
            "Liquidez_Corr": _scaled(hlth.get("current_ratio")),
            "EV_EBIT": _scaled(hlth.get("ev_ebit")),
        })
        index.append(ticker)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows, index=index)


def load_histories(tickers):
    """Fetch history once per provider symbol while preserving each display identity."""
    groups: dict[str, list[str]] = {}
    for ticker in tickers:
        groups.setdefault(provider_symbol(ticker), []).append(ticker)
    if not groups:
        return {}

    def _one(item):
        symbol, display = item
        return symbol, get_equity_history(display[0], symbol)

    if len(groups) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(groups)), thread_name_prefix="home-history") as pool:
            fetched = dict(pool.map(_one, groups.items()))
    else:
        fetched = dict(_one(item) for item in groups.items())
    histories = {}
    for symbol, block in fetched.items():
        for ticker in groups[symbol]:
            item = dict(block) if isinstance(block, dict) else block
            if isinstance(item, dict):
                item["ticker"] = ticker
            histories[ticker] = item
    return histories


FRESHNESS_SECTIONS = ("fundamentals", "peers", "history", "consensus")


def source_section(name: str) -> str | None:
    if name.startswith("fundamentus_detail"):
        return "fundamentals"
    if name.startswith(("sector_peers", "us_sector_peers", "fii_sector_peers", "reit_sector_peers")):
        return "peers"
    if name.startswith("history"):
        return "history"
    if name.startswith(("yahoo_targets", "yahoo_info")):
        return "consensus"
    return None


def _stale_timestamps(entries):
    return [item.get("fetched_at") for item in entries.values()
            if item.get("stale") and item.get("fetched_at")]


def merge_freshness(*blocks):
    sources = {}
    for block in blocks:
        sources.update((block or {}).get("sources") or {})
    sections: dict[str, dict] = {name: {} for name in FRESHNESS_SECTIONS}
    for name, item in sources.items():
        section = source_section(name)
        if section is not None:
            sections[section][name] = item
    stale = any(item.get("stale") for item in sources.values())
    # Only stale sources may age the aggregate: a fresh source's timestamp says
    # nothing about how old the stale data being shown is.
    stamps = _stale_timestamps(sources)
    result = {"stale": stale, "fetched_at": min(stamps) if stamps else None, "sources": sources}
    for name, entries in sections.items():
        section_stamps = _stale_timestamps(entries)
        result[name] = {
            "stale": any(item.get("stale") for item in entries.values()),
            "fetched_at": min(section_stamps) if section_stamps else None,
        }
    return result


def freshness_block(pairs):
    sources = {}
    for name, function, arguments in pairs:
        getter = getattr(function, "freshness", None)
        if getter is None:
            continue
        try:
            meta = getter(*arguments)
        except Exception:
            continue
        if not meta or meta.get("fetched_at") is None:
            continue
        sources[name] = {"stale": bool(meta.get("stale")), "fetched_at": meta.get("fetched_at")}
    return merge_freshness({"sources": sources})


def core_freshness(b3_tickers, *, has_us: bool = False, has_fii: bool = False, has_reit: bool = False):
    pairs = [("sector_peers", get_sector_peers, ())] if b3_tickers else []
    if has_us:
        us_source = get_us_sector_peers if hasattr(get_us_sector_peers, "freshness") else get_us_market_data
        pairs.append(("us_sector_peers", us_source, ()))
    if has_fii:
        fii_source = get_fii_sector_peers if hasattr(get_fii_sector_peers, "freshness") else get_fii_market_data
        pairs.append(("fii_sector_peers", fii_source, ()))
    if has_reit:
        reit_source = get_reit_sector_peers if hasattr(get_reit_sector_peers, "freshness") else get_reit_market_data
        pairs.append(("reit_sector_peers", reit_source, ()))
    pairs += [(f"fundamentus_detail:{ticker}", get_fundamentus_detail, (ticker,)) for ticker in b3_tickers]
    return freshness_block(pairs)


def enrichment_freshness(history_tickers, consensus_tickers):
    pairs = []
    for ticker in history_tickers:
        pairs.append((f"history:{ticker}", get_equity_history, (ticker, provider_symbol(ticker))))
    for ticker in consensus_tickers:
        pairs.append((f"yahoo_targets:{ticker}", get_market_target_data, (ticker,)))
        pairs.append((f"yahoo_info:{ticker}", get_yahoo_info, (provider_symbol(ticker),)))
    return freshness_block(pairs)


def reassemble_rows(frame, order):
    """Restore requested row order while keeping every duplicate source row."""
    if frame is None or frame.empty:
        return frame
    buckets: dict[str, list[int]] = {}
    for position, ticker in enumerate(frame.index):
        buckets.setdefault(ticker, []).append(position)
    positions = []
    for ticker in order:
        bucket = buckets.get(ticker)
        if bucket:
            positions.append(bucket.pop(0))
    leftovers = sorted(position for bucket in buckets.values() for position in bucket)
    return frame.iloc[positions + leftovers]


def export_frame(raw, result):
    """Build the exact CSV frame owned by the core artifact (stable through enrichment)."""
    export_fields = list(EXPORT_FIELDS)
    for column, default in (("Classe", "acao_br"), ("Moeda", "BRL"), ("Fonte", "Fundamentus")):
        if column in raw:
            raw[column] = raw[column].fillna(default)
    indicator_fields = {source for _, source, *_ in INDICATORS}
    applicable_fields = {source for key, source, *_ in INDICATORS
                         if any(key in company["indicators"] for company in result["companies"])}
    export_fields = [field for field in export_fields
                     if field not in indicator_fields or field in applicable_fields]
    if any(company["fixed_income"] for company in result["companies"]):
        export_fields += ["Remuneracao_modelo", "Taxa_modelo", "Unidade_taxa_modelo"]
    if "Tesouro" in raw and raw["Tesouro"].apply(lambda value: isinstance(value, dict) and bool(value)).any():
        treasury = raw["Tesouro"].apply(lambda value: value if isinstance(value, dict) else {})
        for key, column in TREASURY_EXPORT_FIELDS.items():
            raw[column] = treasury.map(lambda value, key=key: value.get(key))
        export_fields += list(TREASURY_EXPORT_FIELDS.values())
    return raw[[column for column in export_fields if column in raw]].copy()


def enrichable_tickers(result):
    history = [company["ticker"] for company in result["companies"] if company["asset_class"] in ENRICH_CLASSES]
    consensus_tickers = [
        company["ticker"] for company in result["companies"] if company["asset_class"] in ENRICH_CLASSES
    ]
    return history, consensus_tickers


def consensus_skip_yahoo(result):
    """Tickers whose core fundamentals already came from Nasdaq: Yahoo has no target block."""
    return {
        company["ticker"]
        for company in result["companies"]
        if company["asset_class"] in ENRICH_CLASSES and company["source"] == "Nasdaq"
    }


def complete_enrichment(result, *, histories=None, markets=None):
    """Fill history and consensus on a core result: one pipeline for full and /enrich."""
    history_tickers, consensus_tickers = enrichable_tickers(result)
    asset_classes = {company["ticker"]: company["asset_class"] for company in result["companies"]}
    reference_prices = {company["ticker"]: company["market"]["price"] for company in result["companies"]}
    reference_sources = {company["ticker"]: company.get("source") for company in result["companies"]}
    company_names = {company["ticker"]: company["identity"]["company"] for company in result["companies"]}
    skip_yahoo = consensus_skip_yahoo(result)

    if histories is not None and markets is not None:
        # Both were launched at t=0; fill gaps, then consolidate consensus once.
        missing_history = [ticker for ticker in history_tickers if ticker not in histories]
        if missing_history:
            histories.update(load_histories(missing_history))
        missing_markets = [ticker for ticker in consensus_tickers if ticker not in markets]
        if missing_markets:
            markets.update(fetch_consensus_markets(missing_markets, skip_yahoo=skip_yahoo))
        consensus_result = (
            consensus(
                consensus_tickers,
                asset_classes=asset_classes,
                skip_yahoo=skip_yahoo,
                reference_prices=reference_prices,
                company_names=company_names,
                markets=markets,
                reference_sources=reference_sources,
            )
            if consensus_tickers else empty_consensus()
        )
    else:
        # Progressive enrichment: history and consensus start together, and
        # consensus overlaps each ticker's Yahoo market with its institutions.
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="home-enrich") as pool:
            history_future = pool.submit(load_histories, history_tickers) if history_tickers else None
            consensus_future = pool.submit(
                consensus,
                consensus_tickers,
                asset_classes=asset_classes,
                skip_yahoo=skip_yahoo,
                reference_prices=reference_prices,
                company_names=company_names,
                reference_sources=reference_sources,
            ) if consensus_tickers else None
            histories = history_future.result() if history_future is not None else {}
            consensus_result = consensus_future.result() if consensus_future is not None else empty_consensus()

    for company in result["companies"]:
        if company["ticker"] in history_tickers and company["ticker"] in histories:
            company["history"] = histories[company["ticker"]]
    result["consensus"] = consensus_result
    result["enrichment"] = enrichment_state(history_tickers, consensus_tickers, "complete")
    result["freshness"] = merge_freshness(
        result.get("freshness"), enrichment_freshness(history_tickers, consensus_tickers),
    )
    return result


def validate_selection(ctx, body, universe_frame=None):
    tickers = [normalize_ticker(t) for t in body.tickers]
    if len(set(tickers)) != len(tickers):
        raise HTTPException(422, "A seleção contém tickers repetidos.")
    with ctx.lock:
        if body.revision != ctx.revision or tickers != ctx.selection:
            raise HTTPException(409, "A seleção mudou; clique em Analisar novamente.")
    listed = universe_frame if universe_frame is not None else get_listed_stocks()
    known = set(listed["Ticker"])
    if any(not is_valid_asset_ticker(t, known) for t in tickers):
        raise HTTPException(422, "A seleção contém ativos inválidos.")
    return tickers


@catalog_router.get("/universe")
def universe():
    try:
        frame = get_listed_stocks()
        stocks = get_full_universe(frame)
        return clean_json({"source": "multi_asset_catalog", "stocks": stocks,
                           "sectors": sorted(frame["Setor"].dropna().unique()),
                           "asset_classes": list(ASSET_CLASSES),
                           "selection_limit": 20, "sector_autopick_limit": 8})
    except (OSError, ValueError) as exc:
        raise HTTPException(503, f"Não foi possível carregar a lista de ativos: {exc}") from exc


@catalog_router.get("/universe/search")
def universe_search(q: str = "", asset_class: str = ""):
    query = str(q or "").strip()
    b3_frame = get_listed_stocks()
    catalog = get_full_universe(b3_frame)
    if asset_class:
        catalog = [item for item in catalog if item.get("asset_class") == asset_class]
    if not query:
        return clean_json({"items": catalog[:30], "query": query})

    needle = query.casefold()
    results: list[dict] = []
    seen: set[str] = set()

    # 1. Dynamic fixed-income expression (e.g. "CDB-112CDI", "IPCA+7.5", "PRE-13.5", "TESOURO-IPCA-2040")
    fi = parse_fixed_income_asset(query)
    if fi is not None and (not asset_class or asset_class == "titulo"):
        t = fi["ticker"]
        seen.add(t)
        results.append({
            "ticker": t,
            "company": fi["company"],
            "legal_name": fi["company"],
            "sector": fi["sector"],
            "asset_class": "titulo",
            "currency": fi["currency"],
            "supports_shares": False,
        })

    # 2. Local multi-asset catalog matches
    scored = []
    for item in catalog:
        t = item["ticker"]
        if t in seen:
            continue
        t_low = t.casefold()
        c_low = str(item.get("company") or "").casefold()
        s_low = str(item.get("sector") or "").casefold()
        rank = (0 if t_low == needle else
                1 if t_low.startswith(needle) else
                2 if c_low.startswith(needle) else
                3 if needle in c_low else
                4 if needle in s_low else -1)
        if rank >= 0:
            scored.append((rank, item))
    scored.sort(key=lambda pair: pair[0])
    for _, item in scored[:16]:
        seen.add(item["ticker"])
        results.append(item)

    # 3. Live Yahoo Finance search for any global ticker not yet covered
    if len(query) >= 2 and len(results) < 12:
        for remote in search_yahoo_assets(query):
            if asset_class and remote.get("asset_class") != asset_class:
                continue
            if remote["ticker"] not in seen:
                seen.add(remote["ticker"])
                results.append({
                    "ticker": remote["ticker"],
                    "company": remote["company"],
                    "legal_name": remote.get("legal_name", remote["company"]),
                    "sector": remote["sector"],
                    "asset_class": remote["asset_class"],
                    "currency": remote["currency"],
                    "supports_shares": supports_share_allocation(remote["ticker"]),
                })

    # 4. Direct custom ticker fallback if the user typed a valid symbol code
    candidate = normalize_ticker(query)
    if candidate not in seen and is_valid_asset_ticker(candidate) and len(candidate) >= 1:
        meta = asset_metadata(candidate, b3_frame)
        if not asset_class or meta.get("asset_class") == asset_class:
            results.append({
                "ticker": meta["ticker"],
                "company": meta["company"],
                "legal_name": meta["legal_name"],
                "sector": meta["sector"],
                "asset_class": meta["asset_class"],
                "currency": meta["currency"],
                "supports_shares": supports_share_allocation(meta["ticker"]),
            })

    return clean_json({"items": results[:20], "query": query})


@catalog_router.get("/universe/liquidity")
def universe_liquidity():
    tickers = get_listed_stocks()["Ticker"].tolist()
    try:
        series = get_liquidity_by_ticker()
        liquidity = series.reindex(tickers)
    except Exception as exc:
        raise HTTPException(503, f"Não foi possível carregar a liquidez da Fundamentus: {exc}") from exc
    return clean_json({"source": "Fundamentus · liquidez média diária em 2 meses (R$)", "fetched_at": series.attrs.get("fetched_at"), "liquidity": liquidity.to_dict()})


@catalog_router.get("/universe/changes")
async def universe_changes(request: Request, asset_class: str = "acao_br"):
    if asset_class not in ASSET_CLASS_LABELS:
        raise HTTPException(422, "Classe de ativo desconhecida.")
    if asset_class != "acao_br":
        return await _class_changes_response(request, asset_class)

    def _build():
        tickers = tuple(get_listed_stocks()["Ticker"])
        try:
            result = get_universe_changes(tickers)
        except Exception as exc:
            raise HTTPException(503, f"Não foi possível carregar as variações do Yahoo Finance: {exc}") from exc
        return clean_json({"source": "Yahoo Finance · fechamento ajustado, com atraso", "unit": "fraction", **result})

    return await _UNIVERSE_CHANGES_HOT_CACHE.respond_async(
        request,
        providers=(get_universe_changes, get_listed_stocks),
        build=_build,
        extra_key=id(get_listed_stocks),
    )


async def _class_changes_response(request: Request, asset_class: str):
    def _build():
        try:
            result = get_class_changes(asset_class)
        except Exception as exc:
            raise HTTPException(503, f"Não foi possível carregar as variações do Yahoo Finance: {exc}") from exc
        return clean_json({"source": CLASS_CHANGES_SOURCE, "liquidity_source": CLASS_LIQUIDITY_SOURCE,
                           "unit": "fraction", **result})

    return await _CLASS_CHANGES_HOT_CACHES[asset_class].respond_async(
        request, providers=(get_class_changes,), build=_build, extra_key=(asset_class, id(get_class_changes)))


def _class_suggestions(body: SuggestionsRequest):
    all_sectors = not body.sectors or "Todos" in body.sectors
    members = [item["ticker"] for item in EXTRA_ASSETS_BY_TICKER.values()
               if item["asset_class"] == body.asset_class and item.get("yahoo_symbol")
               and (all_sectors or item["sector"] in body.sectors)]
    try:
        liquidity = get_class_changes(body.asset_class).get("liquidity") or {}
    except Exception as exc:
        raise HTTPException(503, f"Não foi possível carregar o valor negociado do Yahoo Finance: {exc}") from exc
    ranked = sorted(members, key=lambda ticker: (liquidity.get(ticker) is None, -(liquidity.get(ticker) or 0), ticker))
    autopick = [ticker for ticker in ranked if liquidity.get(ticker) is not None][:8]
    return {"tickers": ranked, "count": len(ranked), "autopick": autopick, "source": CLASS_LIQUIDITY_SOURCE}


@catalog_router.post("/universe/suggestions")
def suggestions(body: SuggestionsRequest):
    if body.asset_class != "acao_br":
        return _class_suggestions(body)
    frame = get_listed_stocks()
    matching = frame if not body.sectors or "Todos" in body.sectors else frame[frame["Setor"].isin(body.sectors)]
    tickers = list(dict.fromkeys(get_sorted_tickers_by_liquidity(matching["Ticker"].tolist())))
    return {"tickers": tickers, "count": len(tickers), "autopick": tickers[:8], "source": "Fundamentus · ordenação por liquidez"}


@catalog_router.post("/fundamentus/refresh")
def refresh_fundamentus():
    removed = clear_fundamentus_cache()
    get_fii_market_data.clear(include_l2=True)
    get_sorted_tickers_by_liquidity.clear(include_l2=True)
    return {"removed": removed, "scope": "global Fundamentus; consenso Yahoo não alterado"}


@router.post("/analyze")
def analyze(body: HomeRequest, request: Request):
    ctx = session(request)
    # Load the local universe once: validation, classification, and metadata share it.
    universe_frame = get_listed_stocks()
    tickers = validate_selection(ctx, body, universe_frame)
    generation = begin(ctx, "home", body.revision)
    # Orchestration stages only submit/join work; every provider call runs on its
    # own bounded I/O pool, so a stage can never wait on child work queued to the
    # same saturated pool.
    stages = ThreadPoolExecutor(max_workers=STAGE_WORKERS, thread_name_prefix="home-stage")
    try:
        # Classify before launching any I/O.
        b3_set = set(universe_frame["Ticker"])
        metadata = {ticker: asset_metadata(ticker, universe_frame) for ticker in tickers}
        initial_classes = {ticker: entry["asset_class"] for ticker, entry in metadata.items()}
        b3_tickers = [ticker for ticker in tickers if ticker in b3_set and initial_classes[ticker] == "acao_br"]
        b3_selected = set(b3_tickers)
        non_b3_tickers = [ticker for ticker in tickers if ticker not in b3_selected]
        quote_only = [ticker for ticker in non_b3_tickers if uses_market_quote(ticker)]
        quote_set = set(quote_only)
        detail_non_b3 = [ticker for ticker in non_b3_tickers if ticker not in quote_set]

        def _load_b3_detail(batch):
            try:
                return get_fundamentus_data(batch)
            except OSError:
                raise
            except Exception:
                logger.warning("Fundamentus detail unavailable for %s", ", ".join(batch), exc_info=True)
                return None

        def _safe_sector_peers():
            try:
                frame = get_sector_peers()
            except Exception:
                logger.warning("get_sector_peers failed", exc_info=True)
                frame = None
            peers = frame if isinstance(frame, pd.DataFrame) else pd.DataFrame()
            # B3 peer values and sectors are independent of the detail downloads.
            context = sector_context(peers, universe_frame)
            sectors = _sector_lookup_from_universe(universe_frame)
            rankings = {}
            for ticker in b3_tickers:
                sector = sectors.get(ticker)
                if isinstance(sector, str) and sector.strip() and not peers.empty:
                    rankings[ticker] = compute_sector_ranking(
                        peers, ticker, sector.strip(), universe_frame, context=context,
                    )
            return peers, rankings

        def _safe_peer_bundle(loader, default_source: str):
            try:
                return _unpack_peer_bundle(loader(), default_source)
            except Exception:
                logger.warning("%s failed", getattr(loader, "__name__", "peer_loader"), exc_info=True)
                return pd.DataFrame(), pd.DataFrame(columns=["Ticker", "Setor"]), default_source

        needs_us_peers = any(initial_classes[ticker] == "acao_us" for ticker in tickers)
        needs_fii_peers = any(initial_classes[ticker] == "fii" for ticker in tickers)
        needs_reit_peers = any(initial_classes[ticker] == "reit" for ticker in tickers)

        # Every independent stage starts at t=0.
        peers_future = stages.submit(_safe_sector_peers) if b3_tickers else None
        us_peers_future = (
            stages.submit(_safe_peer_bundle, get_us_sector_peers, "Yahoo Finance · Ações EUA")
            if needs_us_peers else None
        )
        fii_peers_future = (
            stages.submit(_safe_peer_bundle, get_fii_sector_peers, "Fundamentus · FIIs")
            if needs_fii_peers else None
        )
        reit_peers_future = (
            stages.submit(_safe_peer_bundle, get_reit_sector_peers, "Yahoo Finance · REITs EUA")
            if needs_reit_peers else None
        )
        detail_future = stages.submit(_load_b3_detail, b3_tickers) if b3_tickers else None
        non_b3_future = (stages.submit(_extra_fundamentals_frame, detail_non_b3, {}, include_history=False)
                         if detail_non_b3 else None)
        quote_future = (stages.submit(_extra_fundamentals_frame, quote_only, {}, include_history=False)
                        if quote_only else None)
        initial_enrichable = [ticker for ticker in tickers if initial_classes[ticker] in ENRICH_CLASSES]
        history_future = markets_future = None
        if body.mode == "full":
            # Full mode gets the same t=0 parallelism for its enrichment stages.
            # Institutional evidence is not prefetched with provisional metadata:
            # consensus starts it next to each ticker's resolved Yahoo market.
            if initial_enrichable:
                history_future = stages.submit(load_histories, initial_enrichable)
                markets_future = stages.submit(fetch_consensus_markets, initial_enrichable)

        # Join the core stages.
        detail = detail_future.result() if detail_future is not None else None
        frames = []
        covered_b3 = set()
        if detail is not None and not detail.empty:
            frames.append(detail)
            covered_b3 = set(normalize_detail(detail).index)
        non_b3_frames = []
        for future in (non_b3_future, quote_future):
            if future is not None:
                frame = future.result()
                if frame is not None and not frame.empty:
                    non_b3_frames.append(frame)
        if non_b3_frames:
            # The two stages finish independently; restore the requested
            # non-B3 order (keeping duplicate source rows) for the CSV.
            frames.append(reassemble_rows(pd.concat(non_b3_frames), non_b3_tickers))
        missing_b3 = [ticker for ticker in b3_tickers if ticker not in covered_b3]
        if missing_b3:
            fallback_b3 = {ticker: metadata[ticker] for ticker in missing_b3}
            fallback_raw = _extra_fundamentals_frame(missing_b3, fallback_b3, include_history=False)
            if not fallback_raw.empty:
                frames.append(fallback_raw)
        raw = pd.concat(frames) if frames else pd.DataFrame()
        if raw is None or raw.empty:
            source = "A Fundamentus" if not non_b3_tickers and not missing_b3 else "A fonte de dados"
            raise HTTPException(503, f"{source} não retornou dados para os ativos selecionados. Tente novamente.")

        # Dynamic Yahoo classification may reveal acao_us/fii/reit tickers not known upfront.
        resolved_classes = set(raw["Classe"].dropna().astype(str)) if "Classe" in raw.columns else set()
        if "acao_us" in resolved_classes and us_peers_future is None:
            us_peers_future = stages.submit(_safe_peer_bundle, get_us_sector_peers, "Yahoo Finance · Ações EUA")
        if "fii" in resolved_classes and fii_peers_future is None:
            fii_peers_future = stages.submit(_safe_peer_bundle, get_fii_sector_peers, "Fundamentus · FIIs")
        if "reit" in resolved_classes and reit_peers_future is None:
            reit_peers_future = stages.submit(_safe_peer_bundle, get_reit_sector_peers, "Yahoo Finance · REITs EUA")

        peers, rankings = peers_future.result() if peers_future is not None else (pd.DataFrame(), {})
        us_peers_bundle = us_peers_future.result() if us_peers_future is not None else None
        fii_peers_bundle = fii_peers_future.result() if fii_peers_future is not None else None
        reit_peers_bundle = reit_peers_future.result() if reit_peers_future is not None else None
        result = build_analysis(
            raw,
            peers,
            tickers,
            universe_frame,
            b3_rankings=rankings,
            b3_metadata={ticker: metadata[ticker] for ticker in b3_tickers},
            us_peers=us_peers_bundle,
            fii_peers=fii_peers_bundle,
            reit_peers=reit_peers_bundle,
        )
        history_tickers, consensus_tickers = enrichable_tickers(result)
        for company in result["companies"]:
            if company["ticker"] in history_tickers:
                company["history"] = None
        result["id"] = uuid.uuid4().hex
        result["revision"] = body.revision
        result["consensus"] = empty_consensus()
        result["freshness"] = core_freshness(
            b3_tickers,
            has_us=us_peers_bundle is not None,
            has_fii=fii_peers_bundle is not None,
            has_reit=reit_peers_bundle is not None,
        )

        if body.mode == "full":
            histories = history_future.result() if history_future is not None else {}
            markets = markets_future.result() if markets_future is not None else {}
            complete_enrichment(result, histories=histories, markets=markets)
        else:
            pending = bool(history_tickers or consensus_tickers)
            result["enrichment"] = enrichment_state(
                history_tickers, consensus_tickers, "pending" if pending else "complete",
            )

        raw_export = export_frame(raw, result)
        publish(ctx, "home", body.revision, generation, {
            "id": result["id"],
            "result": result,
            "export": raw_export,
            "generation": generation,
            "mode": body.mode,
        })
        return Response(encode_json_bytes(clean_json(result)), media_type="application/json")
    except HTTPException:
        raise
    except OSError as exc:
        # One transient provider I/O error must never wipe every visitor's shared caches.
        logger.exception("Home I/O failure")
        raise HTTPException(503, f"Erro de leitura ao buscar dados. Tente novamente em instantes. Detalhe técnico: {exc}") from exc
    except Exception as exc:
        logger.exception("Home analysis failed")
        raise HTTPException(503, "Não foi possível concluir a análise agora. A fonte de dados pode estar temporariamente indisponível. Verifique a seleção e tente novamente.") from exc
    finally:
        stages.shutdown(wait=False, cancel_futures=True)


@router.post("/{id}/enrich")
def enrich_home(id: str, body: EnrichRequest, request: Request):
    """Complete one core artifact's history/consensus under the same id."""
    ctx = session(request)
    with ctx.lock:
        if body.revision != ctx.revision:
            raise HTTPException(409, "A seleção mudou; clique em Analisar novamente.")
        saved = ctx.artifacts.get("home")
        if not saved or saved.get("id") != id:
            raise HTTPException(404, "Resultado indisponível nesta sessão. Execute a análise novamente.")
        result = saved["result"]
        if result.get("revision") != body.revision or result.get("requested_tickers") != ctx.selection:
            raise HTTPException(409, "A seleção mudou; clique em Analisar novamente.")
        generation = ctx.generations.get("home", 0)
        if saved.get("generation") not in (None, generation):
            raise HTTPException(409, "Esta análise ficou desatualizada. Execute novamente para a seleção atual.")
        enrichment = result.get("enrichment") or {}
        if enrichment.get("state") == "complete":
            return clean_json(result)
        start_published_consensus_gen = saved.get("published_consensus_generation", 0)
        run = ctx.enrichment_runs.get(id)
        if run is None:
            run = {"event": threading.Event(), "result": None, "error": None, "waiters": 0}
            ctx.enrichment_runs[id] = run
            leader = True
        else:
            run["waiters"] += 1
            leader = False
        snapshot = copy.deepcopy(result)

    if not leader:
        # Coalesce onto the leader's single in-flight computation.
        run["event"].wait()
        if run["error"] is not None:
            raise run["error"]
        if run["result"] is None:
            raise HTTPException(503, "Não foi possível concluir o enriquecimento agora. Tente novamente.")
        return run["result"]

    try:
        history_tickers = list(enrichment.get("history_tickers") or [])
        merged = complete_enrichment(snapshot)

        with ctx.lock:
            if body.revision != ctx.revision or ctx.selection != merged.get("requested_tickers"):
                raise HTTPException(409, "A seleção mudou; clique em Analisar novamente.")
            current = ctx.artifacts.get("home")
            if (not current or current.get("id") != id
                    or current.get("generation") not in (None, ctx.generations.get("home", 0))):
                raise HTTPException(409, "Esta análise ficou desatualizada. Execute novamente para a seleção atual.")
            if current.get("published_consensus_generation", 0) > start_published_consensus_gen:
                # An explicit consensus refresh published while this enrichment was
                # running: keep its consensus block but still publish the history.
                merged["consensus"] = current["result"].get("consensus", merged["consensus"])
                merged["freshness"] = merge_freshness(
                    current["result"].get("freshness"), enrichment_freshness(history_tickers, []),
                )
            current["result"] = merged
        run["result"] = clean_json(merged)
        return run["result"]
    except HTTPException as exc:
        run["error"] = exc
        raise
    except Exception as exc:
        logger.exception("Home enrichment failed")
        error = HTTPException(503, "Não foi possível concluir o enriquecimento agora. Tente novamente.")
        run["error"] = error
        raise error from exc
    finally:
        # Wake waiters before dropping the entry so a request arriving in the
        # gap still joins this completed run instead of recomputing it.
        run["event"].set()
        with ctx.lock:
            if ctx.enrichment_runs.get(id) is run:
                del ctx.enrichment_runs[id]


@router.get("/{id}/candles")
def home_candles(id: str, request: Request, ticker: str = Query(min_length=1, max_length=32), months: int = 3):
    """Daily OHLC candles for one equity or REIT of this session's current Home analysis."""
    if months not in CANDLE_MONTHS:
        raise HTTPException(422, "Período inválido para o gráfico.")
    ctx = session(request)
    with ctx.lock:
        saved = ctx.artifacts.get("home")
        if not saved or saved.get("id") != id:
            raise HTTPException(404, "Resultado indisponível nesta sessão. Execute a análise novamente.")
        company = next((item for item in saved["result"]["companies"] if item["ticker"] == ticker), None)
        if company is None or company.get("asset_class") not in ENRICH_CLASSES:
            raise HTTPException(404, "Este ativo não tem gráfico de cotações nesta análise.")
        quote_currency = (company.get("market") or {}).get("currency")
    # Network outside the owner lock: a slow provider never blocks the session.
    result = get_home_candles(ticker, provider_symbol(ticker), months)
    if result.get("currency") is None:
        result["currency"] = quote_currency
    return clean_json(result)


@router.post("/consensus/refresh")
def refresh_consensus(body: HomeRequest, request: Request):
    ctx = session(request)
    tickers = validate_selection(ctx, body)
    with ctx.lock:
        current = ctx.artifacts.get("home")
        if not current or current["result"]["requested_tickers"] != tickers or current["result"]["revision"] != body.revision:
            raise HTTPException(409, "Clique em Analisar antes de atualizar os consensos.")
        artifact_id = current.get("id")
        artifact_revision = current["result"].get("revision")
        home_generation = current.get("generation")
        asset_classes = {item["ticker"]: item["asset_class"] for item in current["result"]["companies"]}
        reference_prices = {item["ticker"]: item["market"]["price"] for item in current["result"]["companies"]}
        reference_sources = {item["ticker"]: item.get("source") for item in current["result"]["companies"]}
        company_names = {item["ticker"]: item["identity"]["company"] for item in current["result"]["companies"]}
        # Claim the generation before the I/O: a slower older refresh must never
        # publish over one that started later and already finished.
        consensus_gen = begin(ctx, "home-consensus", body.revision)
    result = consensus(
        tickers,
        refresh=True,
        asset_classes=asset_classes,
        reference_prices=reference_prices,
        company_names=company_names,
        reference_sources=reference_sources,
    )
    cleaned = clean_json(result)
    with ctx.lock:
        if body.revision != ctx.revision:
            raise HTTPException(409, "A seleção mudou; clique em Analisar novamente.")
        current = ctx.artifacts.get("home")
        if (not current or current.get("id") != artifact_id
                or current.get("generation") != home_generation
                or current["result"].get("revision") != artifact_revision
                or home_generation not in (None, ctx.generations.get("home", 0))
                or consensus_gen != ctx.generations.get("home-consensus")):
            raise HTTPException(409, "Esta análise ficou desatualizada. Execute novamente para a seleção atual.")
        # Write the refreshed block back into the same artifact and record the
        # published generation so a late enrichment cannot overwrite it.
        current["result"]["consensus"] = cleaned
        current["published_consensus_generation"] = consensus_gen
    return cleaned


@router.get("/current")
def current_analysis(request: Request):
    ctx = session(request)
    with ctx.lock:
        saved = ctx.artifacts.get("home")
        if not saved or saved["result"]["revision"] != ctx.revision or saved["result"]["requested_tickers"] != ctx.selection:
            return None
        return clean_json(saved["result"])


@router.get("/{id}/fundamentals.csv")
def fundamentals_csv(id: str, request: Request):
    saved = artifact(session(request), "home", id)
    tickers = saved["result"]["requested_tickers"]
    prefix = "ativos" if "Classe" in saved["export"] else "fundamentus"
    return csv_response(saved["export"], f"{prefix}_{'+'.join(tickers)}_{dt.date.today().isoformat()}.csv")
