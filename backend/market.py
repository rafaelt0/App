"""Read-only market strip, delayed quotes, and bounded price prefetching."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import datetime
import logging
import threading
import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import Field

from backend.hot_cache import HotJsonCache
from backend.serialization import StrictModel, clean_json
from backend.state import session
from utils import db, l2_cache, market_strip as strip_module, market_tape
from utils.assets import (
    TREASURY_TITLES,
    is_synthetic_fixed_income,
    is_valid_asset_ticker,
    normalize_ticker,
    provider_symbol,
)
from utils.market_data import get_listed_stocks, monitor_quotes
from utils.market_strip import market_strip

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/market", tags=["market"])
prefetch_router = APIRouter(prefix="/api/prefetch", tags=["prefetch"])
_MAX_MONITOR_QUOTES = 100
_STRIP_HOT_CACHE = HotJsonCache(max_age=60.0)
_DEFAULT_MARKET_STRIP = market_strip

# Bounded speculative prefetch state: caps concurrency, queue depth, and
# per-symbol frequency so user clicks warm L2 without ever flooding Yahoo.
_PREFETCH_MAX_TICKERS = 10
_PREFETCH_COOLDOWN_SECONDS = 60.0
_PREFETCH_MAX_PENDING = 8
_PREFETCH_RECENT_CAP = 256
_prefetch_lock = threading.Lock()
_prefetch_recent: dict[tuple[str, int], float] = {}
_prefetch_in_flight = 0
_prefetch_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="b3lab-prefetch")


def _strip_providers():
    return (
        strip_module.get_market_quotes,
        strip_module.get_macro_series,
        strip_module.get_focus_annual,
        strip_module.get_focus_inflation_12m,
        strip_module.get_tesouro_rates,
    )


@router.get("/strip")
async def read_market_strip(request: Request):
    if market_strip is not _DEFAULT_MARKET_STRIP:
        return clean_json(market_strip())
    return await _STRIP_HOT_CACHE.respond_async(
        request,
        providers=_strip_providers(),
        build=lambda: clean_json(market_strip()),
        extra_key=datetime.date.today().isoformat(),
    )


@router.post("/strip/refresh")
async def refresh_market_strip():
    """Fetch every strip source again, even within its TTL. GET then serves the result."""
    try:
        result = await asyncio.to_thread(market_strip, refresh=True)
        return clean_json(result)
    except strip_module.StripUnavailable as exc:
        raise HTTPException(503, "Não foi possível atualizar Macro e índices. Tente novamente.") from exc
    finally:
        # A pending GET must not cache older values or hide a failed collection.
        _STRIP_HOT_CACHE.clear()


class TapeConfigRequest(StrictModel):
    items: list[str] = Field(max_length=market_tape.MAX_ITEMS)


def _tape_items(uid: str) -> tuple[list[str], bool]:
    try:
        saved = db.strip_get(uid)
    except Exception as exc:
        logger.warning("strip_get failed for uid=%s", uid, exc_info=True)
        raise HTTPException(503, "Não foi possível ler a faixa de cotações salva.") from exc
    return (list(market_tape.DEFAULT_ITEMS), True) if saved is None else (saved, saved == market_tape.DEFAULT_ITEMS)


def _tape_config(uid: str, items: list[str] | None = None, universe=None) -> dict:
    is_default = items is not None and items == market_tape.DEFAULT_ITEMS
    if items is None:
        items, is_default = _tape_items(uid)
    return {**market_tape.config_payload(items, universe), "is_default": is_default}


@router.get("/tape/config")
def read_tape_config(request: Request):
    return _tape_config(session(request).uid)


@router.put("/tape/config")
def save_tape_config(body: TapeConfigRequest, request: Request):
    universe = market_tape.listed_universe() if body.items else None
    try:
        items = market_tape.normalize_items(body.items, universe)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    ctx = session(request)
    if not db.strip_set(ctx.uid, items):
        raise HTTPException(503, "Não foi possível salvar a faixa de cotações.")
    return _tape_config(ctx.uid, items, universe)


@router.get("/tape")
def read_tape(request: Request):
    """The owner's ordered tape with live quotes shared per symbol across owners."""
    items, _ = _tape_items(session(request).uid)
    return clean_json(market_tape.build_tape(items))


def _is_degraded_quotes(result: dict, requested_count: int) -> bool:
    """True when missing tickers indicate a Yahoo/provider failure rather than an isolated delisted symbol."""
    missing = result.get("missing") or []
    if not missing:
        return False
    quotes = result.get("quotes") or {}
    if not quotes:
        return True
    has_yahoo_quote = any(
        isinstance(quote, dict)
        and quote.get("unit", "money") == "money"
        and quote.get("source") in (None, "Yahoo Finance")
        for quote in quotes.values()
    )
    if not has_yahoo_quote:
        return True
    return len(missing) * 2 >= requested_count


@router.get("/quotes")
def read_market_quotes(tickers: str = ""):
    """Delayed last price and daily change for the home monitor's quick list."""
    requested = []
    for part in tickers.split(","):
        ticker = normalize_ticker(part)
        if ticker and ticker not in requested:
            requested.append(ticker)
    if not requested:
        raise HTTPException(422, "Informe os ativos da cotação.")
    if len(requested) > _MAX_MONITOR_QUOTES:
        raise HTTPException(422, "A consulta aceita no máximo 100 ativos.")
    result = clean_json(monitor_quotes(tuple(requested)))
    if _is_degraded_quotes(result, len(requested)):
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    return result


class PrefetchPricesRequest(StrictModel):
    tickers: list[str] = Field(min_length=1, max_length=_PREFETCH_MAX_TICKERS)
    lookback_days: int = Field(default=730, ge=30, le=1825)


def _run_prefetch(yahoo_symbols: tuple[str, ...], start_date: datetime.date, end_date: datetime.date) -> None:
    global _prefetch_in_flight
    try:
        if l2_cache.database_path() is None:
            return
        l2_cache.get_ohlcv_incremental(
            yahoo_symbols,
            start_date=start_date,
            end_date=end_date,
            auto_adjust=True,
        )
    except Exception:
        logger.debug("Speculative price prefetch failed for %s", ", ".join(yahoo_symbols), exc_info=True)
    finally:
        with _prefetch_lock:
            _prefetch_in_flight = max(0, _prefetch_in_flight - 1)


_DEFAULT_RUN_PREFETCH = _run_prefetch


def reset_prefetch_state() -> None:
    """Clear cooldown tracking (used by deterministic tests)."""
    with _prefetch_lock:
        _prefetch_recent.clear()


@prefetch_router.post("/prices")
def prefetch_prices(body: PrefetchPricesRequest):
    """Fire-and-forget speculative OHLCV L2 warmup for user-selected tickers."""
    global _prefetch_in_flight
    universe = set(get_listed_stocks()["Ticker"])
    normalized: list[str] = []
    for raw in body.tickers:
        ticker = normalize_ticker(raw)
        if not is_valid_asset_ticker(ticker, universe):
            raise HTTPException(422, "A solicitação contém códigos de ativos inválidos.")
        if ticker not in normalized:
            normalized.append(ticker)

    if _run_prefetch is _DEFAULT_RUN_PREFETCH and l2_cache.database_path() is None:
        return JSONResponse(
            {"accepted": [], "skipped": normalized, "queued": False},
            status_code=202,
        )

    now = time.monotonic()
    to_fetch: list[str] = []
    yahoo_symbols: list[str] = []
    skipped: list[str] = []

    with _prefetch_lock:
        if len(_prefetch_recent) > _PREFETCH_RECENT_CAP:
            cutoff = now - _PREFETCH_COOLDOWN_SECONDS
            stale_keys = [k for k, ts in _prefetch_recent.items() if ts < cutoff]
            for k in stale_keys:
                _prefetch_recent.pop(k, None)

        if _prefetch_in_flight >= _PREFETCH_MAX_PENDING:
            return JSONResponse(
                {"accepted": [], "skipped": normalized, "queued": False},
                status_code=202,
            )

        for ticker in normalized:
            if ticker in TREASURY_TITLES or is_synthetic_fixed_income(ticker):
                skipped.append(ticker)
                continue
            symbol = provider_symbol(ticker)
            if not symbol:
                skipped.append(ticker)
                continue
            cache_key = (symbol, body.lookback_days)
            last_seen = _prefetch_recent.get(cache_key)
            if last_seen is not None and (now - last_seen) < _PREFETCH_COOLDOWN_SECONDS:
                skipped.append(ticker)
                continue
            _prefetch_recent[cache_key] = now
            to_fetch.append(ticker)
            yahoo_symbols.append(symbol)

        if yahoo_symbols:
            _prefetch_in_flight += 1

    if yahoo_symbols:
        end_date = datetime.date.today()
        start_date = end_date - datetime.timedelta(days=body.lookback_days)
        _prefetch_pool.submit(_run_prefetch, tuple(yahoo_symbols), start_date, end_date)

    return JSONResponse(
        {"accepted": to_fetch, "skipped": skipped, "queued": bool(yahoo_symbols)},
        status_code=202,
    )
