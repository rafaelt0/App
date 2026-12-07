import copy
import datetime
import functools
import hashlib
import inspect
import logging
import math
import numbers
import pickle
import threading
import time
from collections import OrderedDict


logger = logging.getLogger(__name__)
_caches = []


def cache_data(ttl=3600, max_entries=128, stale=0, error_stale=None, *, cache_if=None):
    """Memoize by arguments for ``ttl`` seconds, one computation per key at a time.

    With ``stale`` > 0, an entry up to ``ttl + stale`` seconds old is returned
    immediately while one background thread recomputes it, so readers wait
    only when no usable entry exists. If provided, ``cache_if`` selects which
    results to store.

    When a recomputation raises, the last known-good value is still returned
    while it is within ``error_stale`` seconds past the stale window (default:
    ``stale``), so an upstream outage does not discard data the caller can
    label honestly. ``cached.freshness()`` reports the served entry's real
    fetch time, age, staleness and last error without changing the value each
    decorated function returns.

    ``cached.seed(value, *, fetched_at, ...)`` hydrates an entry with its real
    upstream fetch time, extending the stale-while-revalidate window to
    ``max_age`` so a cold process can serve snapshot data immediately.
    ``cached.peek(...)`` returns a copy of the stored value and its fetch time
    without serving, reordering or refreshing anything.
    """
    fallback_window = stale if error_stale is None else error_stale

    def decorate(function):
        signature = inspect.signature(function)
        entries = OrderedDict()
        served = {}
        pending = {}
        lock = threading.RLock()
        generation = 0

        # entry = (monotonic fetched_at, wall fetched_at, value, serve window, error window, seeded)
        def key_for(args, kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = {key: value for key, value in bound.arguments.items() if not key.startswith("_")}
            return hashlib.sha256(pickle.dumps(values, protocol=5)).digest()

        def put(key, entry):
            entries[key] = entry
            entries.move_to_end(key)
            served.pop(key, None)
            while len(entries) > max_entries:
                dropped, _ = entries.popitem(last=False)
                served.pop(dropped, None)

        def store(key, value, started_generation):
            with lock:
                if generation == started_generation:
                    put(key, (time.monotonic(), time.time(), copy.deepcopy(value), ttl + stale, fallback_window, False))

        def compute(key, event, started_generation, args, kwargs):
            try:
                value = function(*args, **kwargs)
                if cache_if is not None and not cache_if(value):
                    return value
                store(key, value, started_generation)
                return value
            finally:
                with lock:
                    pending.pop(key, None)
                    event.set()

        def revalidate(*arguments):
            try:
                compute(*arguments)
            except Exception:
                logger.warning("Background refresh of %s failed; keeping the stale entry", function.__qualname__, exc_info=True)

        def _meta_from_entry(entry, is_stale, error):
            if entry is None:
                return {"fetched_at": None, "age_seconds": None, "stale": bool(is_stale), "error": error}
            return {
                "fetched_at": datetime.datetime.fromtimestamp(entry[1], datetime.timezone.utc).isoformat(),
                "age_seconds": max(0.0, time.monotonic() - entry[0]),
                "stale": bool(is_stale),
                "error": error,
            }

        def freshness(*args, **kwargs):
            """Metadata for the entry behind the last returned value, never recomputed."""
            key = key_for(args, kwargs)
            with lock:
                entry = entries.get(key)
                state = served.get(key) or {}
                return _meta_from_entry(entry, state.get("stale"), state.get("error"))

        def seed(value, *, fetched_at, max_age=259200, args=(), kwargs=None, cancel=None):
            """Hydrate a key with its real upstream fetch time, bounded strictly by ``max_age``.

            Never overwrites an existing entry with an equal or newer ``fetched_at`` so a
            late hydration worker cannot clobber fresher live data. If ``cancel`` is set
            before commit, the entry is discarded.
            """
            if cancel is not None and cancel.is_set():
                return False
            if not isinstance(fetched_at, numbers.Real) or isinstance(fetched_at, bool):
                return False
            if not isinstance(max_age, numbers.Real) or isinstance(max_age, bool):
                return False
            try:
                fetched = float(fetched_at)
                ceiling = float(max_age)
            except (TypeError, ValueError, OverflowError):
                return False
            if not math.isfinite(fetched) or not math.isfinite(ceiling) or ceiling <= 0:
                return False
            now_wall = time.time()
            if now_wall - fetched > ceiling:
                return False
            if cache_if is not None and not cache_if(value):
                return False
            effective = min(fetched, now_wall)
            now_mono = time.monotonic()
            key = key_for(args, kwargs or {})
            copied = copy.deepcopy(value)

            def _commit() -> bool:
                with lock:
                    if cancel is not None and cancel.is_set():
                        return False
                    existing = entries.get(key)
                    if existing is not None and existing[1] >= effective:
                        return False
                    put(key, (
                        now_mono - (now_wall - effective),
                        effective,
                        copied,
                        ceiling,
                        0,
                        True,
                    ))
                return True

            if cancel is not None and hasattr(cancel, "commit"):
                return bool(cancel.commit(_commit))
            return _commit()

        def peek(*args, **kwargs):
            """Return ``(copy of value, fetched_at)`` without serving or refreshing."""
            key = key_for(args, kwargs)
            with lock:
                entry = entries.get(key)
                if entry is None:
                    return None
                return copy.deepcopy(entry[2]), entry[1]

        def call_with_freshness(*args, **kwargs):
            """Return ``(value, meta)`` atomically from the exact entry that answered."""
            key = key_for(args, kwargs)
            while True:
                with lock:
                    entry = entries.get(key)
                    age = None if entry is None else time.monotonic() - entry[0]
                    if age is not None and age < entry[3]:
                        entries.move_to_end(key)
                        is_stale = age >= ttl
                        served[key] = {"stale": is_stale, "error": None}
                        meta = _meta_from_entry(entry, is_stale, None)
                        value = copy.deepcopy(entry[2])
                        if is_stale and key not in pending:
                            event = pending[key] = threading.Event()
                            threading.Thread(target=revalidate, args=(key, event, generation, args, kwargs),
                                             name=f"refresh-{function.__name__}", daemon=True).start()
                        return value, meta
                    # Keep the expired entry while it is recomputed: if the provider
                    # raises, it is the only honest value left to answer with.
                    event = pending.get(key)
                    if event is None:
                        event = pending[key] = threading.Event()
                        started_generation = generation
                        break
                event.wait()
            try:
                value = compute(key, event, started_generation, args, kwargs)
                with lock:
                    entry = entries.get(key)
                    meta = _meta_from_entry(entry, False, None)
                return value, meta
            except Exception as exc:
                with lock:
                    entry = entries.get(key)
                    age = None if entry is None else time.monotonic() - entry[0]
                    usable = entry is not None and age is not None and (
                        age < entry[3] if entry[5] else age <= entry[3] + entry[4]
                    )
                    if usable:
                        err_text = f"{function.__qualname__}: {exc}"
                        served[key] = {"stale": True, "error": err_text}
                        meta = _meta_from_entry(entry, True, err_text)
                        value = copy.deepcopy(entry[2])
                if not usable:
                    raise
                logger.warning("Recompute of %s failed; serving the cached entry from %.0fs ago",
                               function.__qualname__, age, exc_info=exc)
                return value, meta

        @functools.wraps(function)
        def cached(*args, **kwargs):
            value, _ = call_with_freshness(*args, **kwargs)
            return value

        cached.call_with_freshness = call_with_freshness

        def clear(*args, **kwargs):
            nonlocal generation
            with lock:
                generation += 1
                if args or kwargs:
                    key = key_for(args, kwargs)
                    entries.pop(key, None)
                    served.pop(key, None)
                else:
                    entries.clear()
                    served.clear()

        cached.clear = clear
        cached.freshness = freshness
        cached.seed = seed
        cached.peek = peek
        _caches.append(clear)
        return cached
    return decorate


def clear_all():
    for clear in _caches:
        clear()
