"""Whether the market behind a Yahoo symbol is trading right now.

Yahoo's own regular trading period is the primary signal when it describes the
exchange-local day of the instant being judged. Otherwise a weekly schedule by
symbol kind decides, in the exchange time zone. Holidays are only reflected
when Yahoo's trading period covers them. Unknown symbol kinds count as closed.
"""

import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_WEEKDAYS = frozenset(range(5))
_T = datetime.time
# suffix -> (time zone, open, close), Monday to Friday.
_EXCHANGES = {
    ".SA": ("America/Sao_Paulo", _T(10), _T(17)),
    ".L": ("Europe/London", _T(8), _T(16, 30)),
    ".DE": ("Europe/Berlin", _T(9), _T(17, 30)),
    ".PA": ("Europe/Paris", _T(9), _T(17, 30)),
    ".TO": ("America/Toronto", _T(9, 30), _T(16)),
    ".T": ("Asia/Tokyo", _T(9), _T(15)),
    ".HK": ("Asia/Hong_Kong", _T(9, 30), _T(16)),
}
# Known non-US indices follow their own exchange; any other ^ index (^RUT, ^VIX, ^NDX, ^SOX) is US.
_INDEX_EXCHANGES = {"^FTSE": ".L", "^GDAXI": ".DE", "^FCHI": ".PA", "^N225": ".T", "^HSI": ".HK", "^GSPTSE": ".TO"}
# Crypto pairs trade around the clock; other hyphenated symbols (BRK-B) are US share classes.
_CRYPTO_SUFFIXES = ("-USD", "-USDT", "-BRL", "-EUR", "-GBP", "-BTC", "-ETH")


def _zone(name):
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, TypeError, ValueError):
        return None


def _regular_period(meta):
    period = meta.get("currentTradingPeriod") if isinstance(meta, dict) else None
    regular = period.get("regular") if isinstance(period, dict) else None
    if not isinstance(regular, dict):
        return None
    try:
        return float(regular["start"]), float(regular["end"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def _from_yahoo(meta, now):
    """True/False when Yahoo's period covers today's exchange-local day, else None."""
    period = _regular_period(meta)
    zone = _zone(meta.get("exchangeTimezoneName")) if isinstance(meta, dict) else None
    if period is None or zone is None:
        return None
    try:
        start, end = (datetime.datetime.fromtimestamp(value, zone) for value in period)
    except (OverflowError, OSError, ValueError):
        return None
    if start.date() != now.astimezone(zone).date() or end <= start:
        return None
    return start <= now.astimezone(zone) < end


def _weekday_session(zone_name, opens, closes, now):
    local = now.astimezone(ZoneInfo(zone_name))
    return local.weekday() in _WEEKDAYS and opens <= local.time() < closes


def _fx_open(now):
    """Sunday 22:00 UTC to Friday 22:00 UTC."""
    utc = now.astimezone(datetime.timezone.utc)
    weekday, hour = utc.weekday(), utc.hour
    if weekday == 5:
        return False
    if weekday == 6:
        return hour >= 22
    if weekday == 4:
        return hour < 22
    return True


def _futures_open(now):
    """Sunday 18:00 to Friday 17:00 New York, with a 17:00-18:00 daily break."""
    local = now.astimezone(ZoneInfo("America/New_York"))
    weekday, hour = local.weekday(), local.hour
    if weekday == 5 or (weekday == 4 and hour >= 17) or (weekday == 6 and hour < 18):
        return False
    return hour != 17


def _is_us_symbol(symbol):
    if symbol.startswith("^"):
        return symbol != "^BVSP" and symbol not in _INDEX_EXCHANGES
    return "." not in symbol and "=" not in symbol


def is_open(symbol, meta, now_utc):
    """Whether ``symbol``'s market is open at the timezone-aware instant ``now_utc``."""
    symbol = str(symbol or "").upper()
    from_yahoo = _from_yahoo(meta, now_utc)
    # Futures and FX run nearly around the clock; Yahoo's "regular" window for them is not the session.
    if from_yahoo is not None and not symbol.endswith(("=X", "=F") + _CRYPTO_SUFFIXES):
        return from_yahoo
    if symbol.endswith(_CRYPTO_SUFFIXES):
        return True
    if symbol.endswith("=X"):
        return _fx_open(now_utc)
    if symbol.endswith("=F"):
        return _futures_open(now_utc)
    if symbol == "^BVSP":
        return _weekday_session("America/Sao_Paulo", _T(10), _T(17), now_utc)
    if _is_us_symbol(symbol):
        return _weekday_session("America/New_York", _T(9, 30), _T(16), now_utc)
    exchange = _INDEX_EXCHANGES.get(symbol)
    for suffix, (zone, opens, closes) in _EXCHANGES.items():
        if symbol.endswith(suffix) if exchange is None else suffix == exchange:
            return _weekday_session(zone, opens, closes, now_utc)
    return False
