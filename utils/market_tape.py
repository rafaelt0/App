"""The customizable, live-updating market tape.

An owner's tape is an ordered list of item ids: lowercase catalog keys for the
curated indices, FX and commodities, or uppercase tickers. Quotes come from
Yahoo's spark endpoint through a process-local per-symbol cache shared by every
owner, so polling never hits Yahoo once per visitor. A symbol Yahoo does not
answer stays in place as unavailable; nothing is ever filled in.
"""

import datetime
import threading

from utils import market_data, market_hours
from utils.assets import (
    EXTRA_ASSETS_BY_TICKER,
    is_synthetic_fixed_income,
    is_valid_asset_ticker,
    normalize_ticker,
    provider_symbol,
)
from utils.market_data import QUOTE_STALE_SECONDS, get_listed_stocks
from utils.market_strip import INDICES, STOCKS

MAX_ITEMS = 30
FRESH_SECONDS = 20
LIVE_REFRESH_SECONDS = 30
IDLE_REFRESH_SECONDS = 300

# id, label, Yahoo symbol, unit, currency, digits, note
_CURATED = {entry[0]: entry for entry in INDICES if entry[0] in {"ibov", "usd", "spx", "brent"}}
_CURATED.update({
    "eur": ("eur", "Euro", "EURBRL=X", "money", "BRL", 3, None),
    "nasdaq": ("nasdaq", "Nasdaq Composite", "^IXIC", "number", None, 0, None),
    "dji": ("dji", "Dow Jones", "^DJI", "number", None, 0, None),
    "gold": ("gold", "Ouro", "GC=F", "money", "USD", 2, "onça troy"),
    "btc": ("btc", "Bitcoin", "BTC-USD", "money", "USD", 0, None),
})
CATALOG = tuple(_CURATED.values())
DEFAULT_ITEMS = ["ibov", "SMAL11", "XFIX11", "usd", "spx", "brent", *STOCKS]
_TICKER_NOTES = {entry[0]: entry[6] for entry in INDICES if entry[6] and entry[0] not in _CURATED}

# A short lock guards the cache dict; symbols being fetched are tracked in _inflight so unrelated misses never queue behind one another.
_lock = threading.Lock()
_inflight: dict[str, threading.Event] = {}
FETCH_WAIT_SECONDS = 10
_cache: dict[str, dict] = {}
MAX_CACHED_SYMBOLS = 3000
# Yahoo spells the dollar both ways; the catalog key wins.
_SYMBOL_ALIASES = {"USDBRL=X": "BRL=X"}
_CATALOG_BY_SYMBOL = {entry[2]: entry[0] for entry in CATALOG}


def _now():
    return datetime.datetime.now(datetime.timezone.utc)


def reset_cache():
    with _lock:
        _cache.clear()


def cache_size():
    with _lock:
        return len(_cache)


def _canonical_symbol(symbol):
    return _SYMBOL_ALIASES.get(symbol, symbol)


def listed_universe():
    return set(get_listed_stocks()["Ticker"])


def resolve_item(item_id, universe=None):
    """Static description of a tape item, or None when it is not a Yahoo-quoted asset.

    Pass ``universe`` when resolving many items so the listed set is built once.
    """
    curated = _CURATED.get(item_id)
    if curated is not None:
        key, label, symbol, unit, currency, digits, note = curated
        return {"key": key, "label": label, "symbol": symbol, "unit": unit, "currency": currency,
                "digits": digits, "note": note, "kind": "catalog"}
    ticker = normalize_ticker(item_id)
    if universe is None:
        universe = listed_universe()
    if not ticker or ticker != str(item_id) or not is_valid_asset_ticker(ticker, universe):
        return None
    entry = EXTRA_ASSETS_BY_TICKER.get(ticker)
    if is_synthetic_fixed_income(ticker) or (entry is not None and entry["yahoo_symbol"] is None):
        return None
    symbol = provider_symbol(ticker, universe)
    return {"key": ticker, "label": ticker, "symbol": symbol, "unit": "number" if symbol.startswith("^") else "money",
            "currency": None, "digits": None, "note": _TICKER_NOTES.get(ticker), "kind": "ticker"}


def normalize_items(raw_items, universe=None):
    """Canonical ids for a submitted list; ValueError carries a pt-BR message.

    A raw ticker that is a catalog symbol (USDBRL=X, ^BVSP, BTC-USD) becomes the
    catalog key, and two ids for the same Yahoo symbol count as duplicates.
    """
    if len(raw_items) > MAX_ITEMS:
        raise ValueError(f"A faixa aceita no máximo {MAX_ITEMS} itens.")
    items, symbols = [], set()
    if universe is None and raw_items:
        universe = listed_universe()
    for raw in raw_items:
        text = str(raw or "").strip()
        item_id = text if text in _CURATED else normalize_ticker(text)
        info = resolve_item(item_id, universe)
        if info is None:
            raise ValueError(f"Ativo indisponível ou código inválido: {text or 'vazio'}.")
        catalog_key = _CATALOG_BY_SYMBOL.get(_canonical_symbol(info["symbol"]))
        if catalog_key is not None:
            item_id, info = catalog_key, resolve_item(catalog_key, universe)
        symbol = _canonical_symbol(info["symbol"])
        if symbol in symbols:
            raise ValueError(f"Item repetido na faixa: {info['label']}.")
        symbols.add(symbol)
        items.append(item_id)
    return items


def config_payload(items, universe=None):
    if universe is None and items:
        universe = listed_universe()
    resolved = [(item_id, resolve_item(item_id, universe) or {}) for item_id in items]
    return {
        "items": [{"id": item_id, "label": info.get("label", item_id), "kind": info.get("kind", "ticker")}
                  for item_id, info in resolved],
        "default": list(DEFAULT_ITEMS),
        "max": MAX_ITEMS,
        "catalog": [{"id": key, "label": label, "symbol": symbol, "note": note}
                    for key, label, symbol, _unit, _currency, _digits, note in CATALOG],
    }


def _epoch(now):
    return now.timestamp()


def _prune(now_epoch):
    """Drop entries past the stale window, then the oldest beyond the size cap. Caller holds _lock."""
    for symbol in [s for s, e in _cache.items() if now_epoch - (e.get("fetched_at") or e.get("attempted_at", 0)) > QUOTE_STALE_SECONDS]:
        del _cache[symbol]
    for symbol in sorted(_cache, key=lambda s: _cache[s].get("attempted_at", 0))[:max(0, len(_cache) - MAX_CACHED_SYMBOLS)]:
        del _cache[symbol]


def _expired(symbols, now_epoch):
    return [symbol for symbol in dict.fromkeys(symbols)
            if now_epoch - _cache.get(symbol, {}).get("attempted_at", -1e18) >= FRESH_SECONDS]


def _refresh(symbols, now):
    """Fetch the expired symbols nobody else is fetching in one batch, and wait for the rest."""
    stamp_now = lambda: _epoch(_now() if now is None else now)  # noqa: E731
    with _lock:
        expired = _expired(symbols, stamp_now())
        mine = [symbol for symbol in expired if symbol not in _inflight]
        waiting = [_inflight[symbol] for symbol in expired if symbol in _inflight]
        flight = threading.Event()
        for symbol in mine:
            _inflight[symbol] = flight
    if mine:
        try:
            failed = []
            try:
                fetched = market_data.get_yahoo_spark_entries(tuple(mine), failed)
            except Exception:  # a provider fault must not break the poll; stale values are served instead
                fetched, failed = {}, list(mine)
            stamp = stamp_now()  # stamped after the provider returned
            with _lock:
                for symbol in mine:
                    entry = _cache.setdefault(symbol, {"entry": None, "fetched_at": None})
                    entry["attempted_at"] = stamp
                    if symbol in fetched:
                        entry.update(entry=fetched[symbol], fetched_at=stamp, ok=True)
                    elif symbol in failed:
                        entry["ok"] = False  # the call failed: keep serving the last value, marked stale
                    else:
                        # Yahoo answered without this symbol: never keep showing a number for it.
                        entry.update(entry=None, fetched_at=None, ok=True)
                _prune(stamp)
        finally:
            with _lock:
                for symbol in mine:
                    _inflight.pop(symbol, None)
            flight.set()
    for other in dict.fromkeys(waiting):
        other.wait(FETCH_WAIT_SECONDS)


# Pence, cents and agorot quotes: Yahoo's minor-unit code -> (major currency, divisor).
_MINOR_UNITS = {"GBp": ("GBP", 100), "GBX": ("GBP", 100), "ZAc": ("ZAR", 100), "ILA": ("ILS", 100)}


def _item(info, cached, now):
    fetched_at = cached.get("fetched_at") if cached else None
    entry = cached.get("entry") if cached else None
    if entry is not None and _epoch(now) - fetched_at > QUOTE_STALE_SECONDS:
        entry = None
    move = entry["move"] if entry else None
    meta = entry["meta"] if entry else None
    price, currency = (move["price"], move["currency"]) if move else (None, None)
    minor = False
    if currency in _MINOR_UNITS:
        currency, divisor = _MINOR_UNITS[currency]
        price = price / divisor
        minor = True
    digits = info["digits"] if info["digits"] is not None else (move["digits"] if move else 2)
    if minor:
        digits = min(6, digits + 2)
    return {
        "key": info["key"], "label": info["label"], "symbol": info["symbol"],
        "value": price, "available": move is not None,
        "unit": info["unit"], "currency": info["currency"] or currency,
        "digits": digits, "change": move["change"] if move else None,
        "change_unit": "fraction", "change_note": "dia", "note": info["note"],
        "as_of": move["as_of"] if move else None, "source": "Yahoo Finance",
        "fetched_at": datetime.datetime.fromtimestamp(fetched_at, datetime.timezone.utc).isoformat() if move else None,
        "stale": bool(move and cached and not cached.get("ok")),
        "market": (meta or {}).get("exchangeTimezoneName"),
        "open": market_hours.is_open(info["symbol"], meta, now),
    }


def build_tape(item_ids, now=None):
    """The ordered tape payload for an owner's ids, refreshing only expired symbols."""
    given = now
    now = now or _now()
    universe = listed_universe() if item_ids else None
    infos = [info for info in (resolve_item(item_id, universe) for item_id in item_ids) if info is not None]
    _refresh([info["symbol"] for info in infos], given)
    with _lock:
        items = [_item(info, dict(_cache.get(info["symbol"], {})) or None, now) for info in infos]
    available = [item for item in items if item["available"]]
    live = any(item["open"] for item in items)
    return {
        "items": items,
        "missing": [item["label"] for item in items if not item["available"]],
        "live": live,
        "refresh_seconds": LIVE_REFRESH_SECONDS if live else IDLE_REFRESH_SECONDS,
        "updated_at": min((item["fetched_at"] for item in available), default=None),
        "stale": any(item["stale"] for item in items),
    }
