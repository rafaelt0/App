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
from utils import home_data, http_client, l2_cache, yahoo_http
from utils.home_data import get_fundamentus_detail, get_sector_peers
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
# Low-priority liquid B3 universe seeder parameters.
SEED_EQUITY_LIMIT = 120
SEED_FII_LIMIT = 20
SEED_BATCH_SIZE = 6
SEED_BATCH_PAUSE_SECONDS = 1.5
SEED_YIELD_PAUSE_SECONDS = 0.5
SEED_FRESH_TTL_SECONDS = 18 * 3600
POST_CLOSE_TIME = datetime.time(18, 35)
# The eight Home shortcut equities, primed one detail at a time on idle boots.
HOME_SHORTCUT_TICKERS = ("WEGE3", "PETR4", "VALE3", "ITUB4", "RENT3", "ABEV3", "EGIE3", "RADL3")
SHORTCUT_WARMUP_ENV = "B3LAB_DISABLE_SHORTCUT_WARMUP"
SHORTCUT_FRESH_SECONDS = 4 * 3600
SHORTCUT_YIELD_PAUSE_SECONDS = 0.5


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


def _is_live_request_active() -> bool:
    try:
        from backend import app as app_module

        return bool(app_module.live_request_active())
    except Exception:
        return False


def _shortcut_detail_fetcher():
    """The serial warm path, never the SWR loader that can spawn background fetches."""
    return getattr(home_data, "warm_fundamentus_detail", None)


def warm_home_shortcuts(
    stopping: threading.Event | None = None,
    *,
    tickers=HOME_SHORTCUT_TICKERS,
    yield_check=None,
    fetcher=None,
    pause: float = SHORTCUT_YIELD_PAUSE_SECONDS,
) -> dict[str, int]:
    """Prime the eight Home shortcut details on idle, one ticker at a time.

    Uses the synchronous warm loader (at most one detail permit at a time),
    skips entries that are already fresh, and yields before each ticker
    whenever a live user request is active. Never touches RSS, article bodies
    or all-universe history.
    """
    if os.environ.get(SHORTCUT_WARMUP_ENV, "").strip() == "1":
        return {"fetched": 0, "skipped": 0}
    fetch = fetcher if fetcher is not None else _shortcut_detail_fetcher()
    if fetch is None:
        return {"fetched": 0, "skipped": 0}
    is_busy = yield_check or _is_live_request_active
    fetched = skipped = 0
    for ticker in tickers:
        if stopping is not None and stopping.is_set():
            break
        while is_busy():
            if stopping is not None:
                if stopping.wait(pause):
                    return {"fetched": fetched, "skipped": skipped}
            else:
                time.sleep(max(0.0, pause))
        entry = None
        peek = getattr(fetch, "peek", None) or getattr(get_fundamentus_detail, "peek", None)
        if peek is not None:
            try:
                entry = peek(ticker)
            except Exception:
                entry = None
        if entry is not None:
            fetched_at = entry[1] if isinstance(entry, tuple) and len(entry) > 1 else None
            try:
                age = time.time() - float(fetched_at)
            except (TypeError, ValueError):
                age = None
            if age is not None and age < SHORTCUT_FRESH_SECONDS:
                skipped += 1
                continue
        try:
            fetch(ticker)
            fetched += 1
        except Exception:
            logger.debug("Home shortcut warm-up failed for %s", ticker, exc_info=True)
    return {"fetched": fetched, "skipped": skipped}


def _liquid_seed_symbols() -> list[str]:
    """Return Yahoo symbols for the top liquid B3 equities and major FIIs."""
    symbols: list[str] = []
    seen: set[str] = set()

    def _add(ticker: object) -> None:
        text = str(ticker or "").strip().upper()
        if not text:
            return
        sym = text if text.endswith(".SA") else f"{text}.SA"
        if sym not in seen:
            seen.add(sym)
            symbols.append(sym)

    try:
        liquidity = get_liquidity_by_ticker()
        if liquidity is not None and len(liquidity):
            ranked = liquidity.dropna().sort_values(ascending=False)
            for ticker in ranked.index[:SEED_EQUITY_LIMIT]:
                _add(ticker)
    except Exception:
        logger.debug("Liquid seeder could not read Fundamentus liquidity; falling back to listed stocks", exc_info=True)

    if not symbols:
        try:
            listed = get_listed_stocks()
            if listed is not None and "Ticker" in listed:
                for ticker in listed["Ticker"].head(SEED_EQUITY_LIMIT):
                    _add(ticker)
        except Exception:
            logger.debug("Liquid seeder could not read listed stocks", exc_info=True)

    try:
        fiis = get_fii_market_data()
        if fiis is not None and not fiis.empty:
            if "liq2m" in fiis.columns:
                fii_ranked = fiis.sort_values("liq2m", ascending=False)
            elif "Liquidez" in fiis.columns:
                fii_ranked = fiis.sort_values("Liquidez", ascending=False)
            else:
                fii_ranked = fiis
            tickers = fii_ranked["Ticker"] if "Ticker" in fii_ranked.columns else fii_ranked.index
            for ticker in list(tickers)[:SEED_FII_LIMIT]:
                _add(ticker)
    except Exception:
        logger.debug("Liquid seeder could not read FII catalog", exc_info=True)

    return symbols


def seed_liquid_universe(
    stopping: threading.Event,
    *,
    symbols: list[str] | None = None,
    batch_size: int = SEED_BATCH_SIZE,
    batch_pause: float = SEED_BATCH_PAUSE_SECONDS,
    yield_check=None,
    fetcher=None,
) -> dict[str, int]:
    """Trickle-seed liquid B3 OHLCV history into L2 in small, yield-friendly batches.

    Skips symbols already fresh in ``b3_cache.db``, yields immediately whenever
    a live user request is active, and stops cleanly on ``stopping`` or Yahoo
    429 rate-limiting.
    """
    if l2_cache.database_path() is None:
        return {"seeded": 0, "skipped": 0, "batches": 0}

    targets = list(symbols) if symbols is not None else _liquid_seed_symbols()
    if not targets:
        return {"seeded": 0, "skipped": 0, "batches": 0}

    is_busy = yield_check if yield_check is not None else _is_live_request_active
    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=BENCHMARK_LOOKBACK_DAYS)
    now = time.time()

    try:
        metas = l2_cache._read_metas(targets)
    except Exception:
        metas = {}

    pending: list[str] = []
    skipped = 0
    for sym in targets:
        meta = metas.get(sym)
        if meta is not None:
            try:
                last_synced = float(meta[3])
                stored_min = datetime.date.fromisoformat(str(meta[1])[:10])
                if stored_min <= start_date and (now - last_synced) < SEED_FRESH_TTL_SECONDS:
                    skipped += 1
                    continue
            except (TypeError, ValueError):
                pass
        pending.append(sym)

    seeded = 0
    batches = 0
    size = max(1, int(batch_size))
    for offset in range(0, len(pending), size):
        if stopping.is_set() or yahoo_http._is_rate_limited():
            break
        # Yield immediately while any live user request is running.
        while is_busy():
            if stopping.wait(SEED_YIELD_PAUSE_SECONDS):
                return {"seeded": seeded, "skipped": skipped, "batches": batches}
        batch = pending[offset : offset + size]
        try:
            l2_cache.get_ohlcv_incremental(
                batch,
                start_date=start_date,
                end_date=end_date,
                auto_adjust=True,
                fresh_ttl=SEED_FRESH_TTL_SECONDS,
                fetcher=fetcher,
            )
            seeded += len(batch)
            batches += 1
        except Exception:
            logger.debug("Liquid seeder batch failed for %s", ", ".join(batch), exc_info=True)
        if offset + size < len(pending) and batch_pause > 0:
            if stopping.wait(batch_pause):
                break

    logger.info(
        "Liquid B3 universe seeder finished (%d seeded in %d batches, %d already warm)",
        seeded, batches, skipped,
    )
    return {"seeded": seeded, "skipped": skipped, "batches": batches}


def _after_b3_close(now: datetime.datetime) -> bool:
    local = now.astimezone(BRASILIA)
    return local.weekday() < 5 and local.time() >= POST_CLOSE_TIME


def run(stopping: threading.Event) -> None:
    started = time.monotonic()
    http_client.prewarm_hosts()
    warm()
    _persist_snapshot()
    logger.info("Warm-up pass finished in %.1fs (shared caches primed, snapshot persisted)",
                time.monotonic() - started)
    # Kick off low-priority liquid universe seeding in its own daemon thread so
    # periodic in-session warmups are never delayed.
    threading.Thread(
        target=seed_liquid_universe,
        args=(stopping,),
        name="universe-seeder",
        daemon=True,
    ).start()
    last_post_close_seed: datetime.date | None = None
    while not stopping.wait(INTERVAL_SECONDS):
        now = datetime.datetime.now(datetime.timezone.utc)
        if in_session(now):
            warm()
            _persist_snapshot()
        elif _after_b3_close(now):
            local_day = now.astimezone(BRASILIA).date()
            if last_post_close_seed != local_day:
                last_post_close_seed = local_day
                seed_liquid_universe(stopping)


def start() -> threading.Event:
    stopping = threading.Event()
    threading.Thread(target=run, args=(stopping,), name="cache-warmup", daemon=True).start()
    # One low-priority idle pass over the Home shortcut details; it yields to
    # live traffic and can be disabled for cold-start benchmarks.
    threading.Thread(
        target=warm_home_shortcuts,
        args=(stopping,),
        name="home-shortcut-warmup",
        daemon=True,
    ).start()
    return stopping
