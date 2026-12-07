"""Keeps shared market caches warm so visitors never wait on a cold fetch.

Priming at boot and touching the caches during B3 hours moves the provider cost
off the request path. Groups wrapped with ``cache_data(persist=True)`` hydrate
from the L2 SQLite store as soon as they are touched, so a restart answers from
disk and only the entries that are missing or stale reach upstream. The Yahoo
happy path is lock-free and concurrent over the shared pooled HTTP transport,
so the strip, heatmap, benchmark and US equities do not queue behind one
another; the caches' stale windows cover the remaining gaps.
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


# Each group gets its own thread. On the happy path Yahoo requests are lock-free
# and concurrent over the pooled HTTP transport, and persisted groups hydrate
# from L2 without touching a provider; only missing/stale entries fetch, and a
# stale entry refreshes in the background. The strip and the universe changes
# are cheap and feed the shell/heatmap, so they start first.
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
    """Touch each market data cache, hydrating L2 entries before any provider call.

    Each provider group has its own thread, so priming costs the slowest group
    instead of their sum. Persisted groups answer from the L2 SQLite store on a
    restart (a stale one answers immediately and revalidates in the background),
    and the remaining groups fetch concurrently without the Yahoo download lock.
    Per-group timings are logged at DEBUG; the total is logged at INFO.
    """
    started = time.monotonic()
    timings: dict[str, float] = {}
    guard = threading.Lock()
    threads = [
        threading.Thread(
            target=_warm_one,
            args=(name, task, timings, guard),
            name=f"warm-{name}",
            daemon=True,
        )
        for name, task in TASKS
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    elapsed = time.monotonic() - started
    slowest = max(timings.items(), key=lambda item: item[1], default=None)
    if slowest is None:
        logger.info("Shared market caches primed in %.2fs (no tasks)", elapsed)
    else:
        logger.info(
            "Shared market caches primed in %.2fs (%d groups, slowest: %s %.2fs)",
            elapsed, len(timings), slowest[0], slowest[1],
        )


def _warm_one(name, task, timings=None, guard=None) -> None:
    started = time.monotonic()
    try:
        task()
    except Exception:
        logger.warning("Cache warm-up of %s failed", name, exc_info=True)
    finally:
        elapsed = time.monotonic() - started
        logger.debug("Cache warm-up of %s finished in %.0f ms", name, elapsed * 1000)
        if timings is not None:
            if guard is None:
                timings[name] = elapsed
            else:
                with guard:
                    timings[name] = elapsed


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
    logger.info("Warm-up pass finished in %.1fs (shared caches primed, snapshot persisted)",
                time.monotonic() - started)
    while not stopping.wait(INTERVAL_SECONDS):
        if in_session(datetime.datetime.now(datetime.timezone.utc)):
            warm()
            _persist_snapshot()


def start() -> threading.Event:
    stopping = threading.Event()
    threading.Thread(target=run, args=(stopping,), name="cache-warmup", daemon=True).start()
    return stopping
