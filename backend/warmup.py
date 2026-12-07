"""Keeps shared market caches warm so visitors never wait on a cold fetch.

The Yahoo download for the whole universe costs tens of seconds of CPU on the
host. Priming at boot and touching the caches during B3 hours moves that cost
off the request path; the caches' stale windows cover the remaining gaps.
"""

import datetime
import logging
import os
import threading
import time
from zoneinfo import ZoneInfo

from backend import snapshot
from backend.news import _market_headlines
from utils.home_data import get_sector_peers
from utils.market_data import (
    get_fii_market_data,
    get_liquidity_by_ticker,
    get_listed_stocks,
    get_universe_changes,
    get_us_market_data,
)
from utils.market_strip import market_strip
from utils.portfolio_data import get_benchmark_prices, get_selic_rate
from utils.treasury_data import get_treasury_history

logger = logging.getLogger(__name__)
BRASILIA = ZoneInfo("America/Sao_Paulo")
INTERVAL_SECONDS = 240
# Regular session with margin for the opening auction and the closing call.
SESSION_HOURS = (datetime.time(9, 45), datetime.time(18, 30))
# Default Portfolio lookback, so the first analysis finds a primed IBOVESPA series.
BENCHMARK_LOOKBACK_DAYS = 730


def _warm_market_strip() -> None:
    market_strip()


def _warm_us_equities() -> None:
    get_us_market_data()


def _warm_universe_changes() -> None:
    """Heatmap changes for the whole B3; its own thread so it never queues behind US equities."""
    get_universe_changes(tuple(get_listed_stocks()["Ticker"]))


def _warm_liquidity() -> None:
    get_liquidity_by_ticker()


def _warm_fiis() -> None:
    get_fii_market_data()


def _warm_headlines() -> None:
    _market_headlines()


def _warm_treasury() -> None:
    get_treasury_history()


def _warm_selic() -> None:
    """Prime the BCB Selic series independently from IBOVESPA."""
    get_selic_rate()


def _warm_benchmark() -> None:
    """Prime the IBOVESPA history for the default Portfolio lookback."""
    get_benchmark_prices(datetime.date.today() - datetime.timedelta(days=BENCHMARK_LOOKBACK_DAYS))


def _warm_sector_peers() -> None:
    get_sector_peers()


# Each group gets its own thread. The strip and the universe changes are cheap and
# feed the shell/heatmap, so they start first; US equities and the bulk B3 download
# stay serialized by the Yahoo lock but never block the heatmap warm-up.
TASKS = (
    ("market strip", _warm_market_strip),
    ("universe changes", _warm_universe_changes),
    ("US equities", _warm_us_equities),
    ("liquidity", _warm_liquidity),
    ("FIIs", _warm_fiis),
    ("headlines", _warm_headlines),
    ("Tesouro Direto", _warm_treasury),
    ("Selic", _warm_selic),
    ("benchmark", _warm_benchmark),
    ("sector peers", _warm_sector_peers),
)


def in_session(now: datetime.datetime) -> bool:
    local = now.astimezone(BRASILIA)
    return local.weekday() < 5 and SESSION_HOURS[0] <= local.time() <= SESSION_HOURS[1]


def warm() -> None:
    """Touch each market data cache: fills a missing entry, or starts a background refresh of a stale one.

    Each provider group has its own thread, so priming costs the slowest group
    instead of their sum. Yahoo stays serialized by its own lock.
    """
    threads = [threading.Thread(target=_warm_one, args=(name, task), name=f"warm-{name}", daemon=True)
               for name, task in TASKS]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def _warm_one(name, task) -> None:
    try:
        task()
    except Exception:
        logger.warning("Cache warm-up of %s failed", name, exc_info=True)


def _persist_snapshot() -> None:
    """Refresh the optional local snapshot so a dev restart hydrates without providers."""
    path = os.environ.get("B3LAB_SNAPSHOT_PATH", "").strip()
    if not path:
        return
    try:
        summary = snapshot.save_snapshot_file(path, skip_empty=True)
    except Exception:
        logger.warning("Local snapshot could not be written to %s", path, exc_info=True)
        return
    if not summary.get("written", True):
        logger.info("Local snapshot at %s kept unchanged (no usable datasets exported)", path)
        return
    logger.info("Local snapshot updated at %s (%d datasets, %.1f KB)", path,
                len(summary.get("exported", ())), summary.get("size_bytes", 0) / 1024)


def run(stopping: threading.Event) -> None:
    started = time.monotonic()
    warm()
    _persist_snapshot()
    logger.info("Shared market caches primed in %.1fs", time.monotonic() - started)
    while not stopping.wait(INTERVAL_SECONDS):
        if in_session(datetime.datetime.now(datetime.timezone.utc)):
            warm()
            _persist_snapshot()


def start() -> threading.Event:
    stopping = threading.Event()
    threading.Thread(target=run, args=(stopping,), name="cache-warmup", daemon=True).start()
    return stopping
