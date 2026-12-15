import copy
import datetime
import functools
import hashlib
import inspect
import logging
import math
import numbers
import pickle
import sys
import threading
import time
from collections import OrderedDict

from utils import l2_cache


logger = logging.getLogger(__name__)
_caches = []

_IMMUTABLE_TYPES = frozenset((
    type(None), bool, int, float, str, bytes, datetime.date, datetime.datetime,
))


def _all_immutable(values):
    """True when every value is an immutable scalar, so a C-level copy is safe."""
    kinds = set(map(type, values))
    if kinds <= _IMMUTABLE_TYPES:
        return True
    numpy = sys.modules.get("numpy")
    generic = getattr(numpy, "generic", None)
    if generic is None:
        return False
    return all(kind in _IMMUTABLE_TYPES or issubclass(kind, generic) for kind in kinds)


class _CycleDetected(Exception):
    """Internal signal: a container repeats within one copy branch."""


def _fast_copy(value):
    """Clone a cached value while preserving mutation isolation.

    Primitives are shared, numeric pandas objects use their native C/NumPy deep
    copy, and plain dicts/lists/tuples/sets are cloned recursively. Containers
    whose values are all immutable use the C-level ``.copy()`` instead of a
    Python walk. Dict keys are shared (hashable keys are treated as immutable).

    Object-dtype arrays and pandas objects can hold mutable Python objects.
    Frames with only immutable scalar cells need just the native buffer copy.
    Recursive copies track each container’s ``id()`` in the current branch. A repeated container
    means the structure has a cycle, so the whole value falls back to
    ``copy.deepcopy`` (which preserves the cycle) instead of recursing forever.

    pandas and numpy are read from ``sys.modules`` so importing this module
    never imports them and never pays for them when a cache entry does not
    contain one.
    """
    try:
        return _copy_value(value, None)
    except (_CycleDetected, RecursionError):
        return _safe_deepcopy(value)


def _safe_deepcopy(value):
    """Deep-copy ``value`` safely, including nested object arrays and object DataFrames/Series."""
    return _deepcopy_with_object_arrays(value, {})


def _deepcopy_with_object_arrays(value, memo):
    marker = id(value)
    if marker in memo:
        return memo[marker]
    pandas = sys.modules.get("pandas")
    dataframe = getattr(pandas, "DataFrame", None)
    series = getattr(pandas, "Series", None)
    if dataframe is not None and isinstance(value, dataframe):
        cloned = value.copy(deep=True)
        memo[marker] = cloned
        for position in range(cloned.shape[1]):
            column = cloned.iloc[:, position]
            if column.dtype == object:
                cloned.isetitem(
                    position,
                    series(
                        [_deepcopy_with_object_arrays(item, memo) for item in column],
                        index=cloned.index,
                        name=column.name,
                        dtype=object,
                    ),
                )
        return cloned
    if series is not None and isinstance(value, series):
        if value.dtype == object:
            cloned = series(
                [None] * len(value),
                index=value.index,
                name=value.name,
                dtype=object,
            )
            memo[marker] = cloned
            backing = cloned._values
            for position, item in enumerate(value):
                backing[position] = _deepcopy_with_object_arrays(item, memo)
            return cloned
        cloned = value.copy(deep=True)
        memo[marker] = cloned
        return cloned
    numpy = sys.modules.get("numpy")
    ndarray = getattr(numpy, "ndarray", None)
    if ndarray is not None and isinstance(value, ndarray) and value.dtype == object:
        cloned = numpy.empty(value.shape, dtype=object)
        memo[marker] = cloned
        source = value.ravel()
        target = cloned.ravel()
        for position in range(source.size):
            target[position] = _deepcopy_with_object_arrays(source[position], memo)
        return cloned
    kind = type(value)
    if kind is list:
        cloned = []
        memo[marker] = cloned
        cloned.extend(_deepcopy_with_object_arrays(item, memo) for item in value)
        return cloned
    if kind is dict:
        cloned = {}
        memo[marker] = cloned
        for k, v in value.items():
            cloned[_deepcopy_with_object_arrays(k, memo)] = _deepcopy_with_object_arrays(v, memo)
        return cloned
    if kind is tuple:
        cloned = tuple(_deepcopy_with_object_arrays(item, memo) for item in value)
        memo[marker] = cloned
        return cloned
    return copy.deepcopy(value, memo)


def _copy_value(value, seen):
    kind = type(value)
    if kind in _IMMUTABLE_TYPES:
        return value

    if kind is dict:
        if _all_immutable(value.values()):
            return value.copy()
        if seen is None:
            seen = set()
        marker = id(value)
        if marker in seen:
            raise _CycleDetected
        seen.add(marker)
        try:
            return {
                key: item if type(item) in _IMMUTABLE_TYPES else _copy_value(item, seen)
                for key, item in value.items()
            }
        finally:
            seen.discard(marker)
    if kind is list:
        if _all_immutable(value):
            return value.copy()
        if seen is None:
            seen = set()
        marker = id(value)
        if marker in seen:
            raise _CycleDetected
        seen.add(marker)
        try:
            return [
                item if type(item) in _IMMUTABLE_TYPES else _copy_value(item, seen)
                for item in value
            ]
        finally:
            seen.discard(marker)
    if kind is tuple:
        if _all_immutable(value):
            return value
        if seen is None:
            seen = set()
        marker = id(value)
        if marker in seen:
            raise _CycleDetected
        seen.add(marker)
        try:
            copied = tuple(
                item if type(item) in _IMMUTABLE_TYPES else _copy_value(item, seen)
                for item in value
            )
        finally:
            seen.discard(marker)
        if all(new is old for new, old in zip(copied, value)):
            return value
        return copied
    if kind is set:
        if _all_immutable(value):
            return value.copy()
        if seen is None:
            seen = set()
        marker = id(value)
        if marker in seen:
            raise _CycleDetected
        seen.add(marker)
        try:
            return {_copy_value(item, seen) for item in value}
        finally:
            seen.discard(marker)

    pandas = sys.modules.get("pandas")
    dataframe = getattr(pandas, "DataFrame", None)
    series = getattr(pandas, "Series", None)
    if dataframe is not None and isinstance(value, dataframe):
        manager = getattr(value, "_mgr", None)
        if manager is not None:
            # A pandas deep copy isolates the buffers. Only mutable object
            # cells need a second, recursive copy (common quotes are scalars).
            needs_recursive_copy = any(
                block.dtype == object
                and any(type(item) not in _IMMUTABLE_TYPES for item in block.values.flat)
                for block in manager.blocks
            )
        else:  # pragma: no cover - defensive fallback for exotic pandas builds
            needs_recursive_copy = any(dtype == object for dtype in value.dtypes)
        if not needs_recursive_copy:
            return value.copy(deep=True)
        if seen:
            raise _CycleDetected
        return _safe_deepcopy(value)
    if series is not None and isinstance(value, series):
        if value.dtype == object:
            if seen:
                raise _CycleDetected
            return _safe_deepcopy(value)
        return value.copy(deep=True)

    numpy = sys.modules.get("numpy")
    ndarray = getattr(numpy, "ndarray", None)
    generic = getattr(numpy, "generic", None)
    if ndarray is not None and isinstance(value, ndarray):
        if value.dtype.hasobject:
            if seen:
                raise _CycleDetected
            if value.dtype == object:
                return _copy_object_array(value)
            return copy.deepcopy(value)
        return value.copy()
    if generic is not None and isinstance(value, generic):
        return value

    return copy.deepcopy(value)


def _copy_object_array(value):
    """Deep-copy an object ndarray element by element, preserving cycles.

    ``numpy.ndarray.__deepcopy__`` does not memoize the array itself, so an
    array that references itself would recurse forever. Seeding the memo with
    the destination array makes a self-reference resolve to the copy.
    """
    import numpy as np

    cloned = np.empty(value.shape, dtype=object)
    memo = {id(value): cloned}
    source = value.ravel()
    target = cloned.ravel()
    for position in range(source.size):
        target[position] = copy.deepcopy(source[position], memo)
    return cloned


def cache_data(ttl=3600, max_entries=128, stale=0, error_stale=None, *, cache_if=None,
               persist=False, namespace=None, persist_max_age=None):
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

    With ``persist=True`` entries are also written through to the dedicated
    SQLite L2 store and rehydrated (with their real ``fetched_at``) after an
    L1 clear or process restart. ``namespace`` defaults to this function's
    module and qualified name, while ``persist_max_age`` bounds the L2 entry
    lifetime (default: at least one day). L2 retention never extends the L1
    serving window: a hydrated entry older than ``ttl + stale`` is not a normal
    hit, it can only answer a failed recomputation while it is still inside
    ``ttl + stale + error_stale``.
    """
    fallback_window = stale if error_stale is None else error_stale
    l2_max_age = (
        float(persist_max_age)
        if persist_max_age is not None
        else max(ttl + stale, 86400)
    )

    def decorate(function):
        signature = inspect.signature(function)
        namespace_name = namespace or f"{function.__module__}.{function.__qualname__}"
        entries = OrderedDict()
        served = {}
        pending = {}
        lock = threading.RLock()
        # Serializes persistent writes with an L2 clear so a compute that began
        # before ``clear(include_l2=True)`` can never repopulate the store.
        l2_lock = threading.Lock()
        generation = 0
        version_counter = 0

        # entry = (monotonic fetched_at, wall fetched_at, value, serve window, error window, seeded,
        #          monotonic time its fetch started)
        def key_for(args, kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = {key: value for key, value in bound.arguments.items() if not key.startswith("_")}
            return hashlib.sha256(pickle.dumps(values, protocol=5)).digest()

        def put(key, entry):
            nonlocal version_counter
            entries[key] = entry
            entries.move_to_end(key)
            served.pop(key, None)
            version_counter += 1
            while len(entries) > max_entries:
                dropped, _ = entries.popitem(last=False)
                served.pop(dropped, None)

        def store(key, value, started_generation, started_at):
            with lock:
                if generation != started_generation:
                    return
                wall_now = time.time()
                copied = _fast_copy(value)
                entry = (time.monotonic(), wall_now, copied, ttl + stale, fallback_window, False, started_at)
                put(key, entry)
            if not persist:
                return entry
            with l2_lock:
                # The L1 write above and this L2 write are separated by I/O, so
                # re-check the generation under the writer lock: a clear that
                # bumped it in between must win, and its L2 delete runs after
                # any write admitted here.
                with lock:
                    if generation != started_generation:
                        return
                try:
                    l2_cache.kv_put(namespace_name, key, copied, wall_now, l2_max_age)
                except Exception:
                    logger.warning("L2 write-through of %s failed", function.__qualname__, exc_info=True)
            return entry

        def hydrate_from_l2(key, expected_generation):
            """Load a persisted entry into L1 while preserving its real fetch time.

            Lock order is strictly ``l2_lock`` -> ``lock`` (matching ``store``
            and ``clear(include_l2=True)``) so a concurrent explicit refresh can
            never leave a stale L2 value behind in L1.
            """
            if not persist:
                return None
            with l2_lock:
                with lock:
                    if generation != expected_generation:
                        return None
                    existing = entries.get(key)
                    if existing is not None:
                        return existing
                try:
                    found = l2_cache.kv_get(namespace_name, key)
                except Exception:
                    logger.warning("L2 hydration of %s failed", function.__qualname__, exc_info=True)
                    return None
                if not found:
                    return None
                value, fetched_at = found
                wall_now = time.time()
                try:
                    fetched = float(fetched_at)
                except (TypeError, ValueError, OverflowError):
                    return None
                if not math.isfinite(fetched):
                    return None
                effective = min(fetched, wall_now)
                age = wall_now - effective
                # L2 disk retention is deliberately wider than the L1 serving
                # window. An entry past ``ttl + stale`` is not a normal hit; it may
                # only back a failed recomputation while it is still inside the
                # documented error window.
                serve_window = ttl + stale
                if age > serve_window + fallback_window:
                    return None
                if cache_if is not None and not cache_if(value):
                    return None
                mono_now = time.monotonic()
                entry = (
                    mono_now - age,
                    effective,
                    _fast_copy(value),
                    serve_window,
                    fallback_window,
                    False,
                    mono_now - age,
                )
                with lock:
                    if generation != expected_generation:
                        return None
                    existing = entries.get(key)
                    if existing is not None:
                        return existing
                    put(key, entry)
                    return entry

        def compute(key, event, started_generation, args, kwargs, *, allow_fallback=False):
            started_at = time.monotonic()
            try:
                value = function(*args, **kwargs)
                if cache_if is not None and not cache_if(value):
                    return value, _meta_from_entry(None, False, None)
                entry = store(key, value, started_generation, started_at)
                return value, _meta_from_entry(entry, False, None)
            except Exception as exc:
                if not allow_fallback:
                    raise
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
                        value = _fast_copy(entry[2])
                if not usable:
                    raise
                logger.warning("Recompute of %s failed; serving the cached entry from %.0fs ago",
                               function.__qualname__, age, exc_info=exc)
                return value, meta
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
            copied = _fast_copy(value)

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
                        now_mono - (now_wall - effective),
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
                return _fast_copy(entry[2]), entry[1]

        def call_with_freshness(*args, fetched_after=None, **kwargs):
            """Return ``(value, meta)`` atomically from the exact entry that answered.

            With ``fetched_after`` (a ``time.monotonic()`` instant), only an entry
            whose fetch began at or after it may answer; otherwise this call
            fetches again even within ``ttl``, falling back like any recompute.
            """
            key = key_for(args, kwargs)
            l2_checked = False
            while True:
                need_l2 = False
                gen_before = 0
                with lock:
                    entry = entries.get(key)
                    if entry is None and persist and not l2_checked:
                        l2_checked = True
                        need_l2 = True
                        gen_before = generation
                if need_l2:
                    hydrate_from_l2(key, gen_before)
                with lock:
                    entry = entries.get(key)
                    age = None if entry is None else time.monotonic() - entry[0]
                    if age is not None and age < entry[3] and (fetched_after is None or entry[6] >= fetched_after):
                        entries.move_to_end(key)
                        error = served.get(key, {}).get("error")
                        is_stale = age >= ttl or bool(error)
                        served[key] = {"stale": is_stale, "error": error}
                        meta = _meta_from_entry(entry, is_stale, error)
                        value = _fast_copy(entry[2])
                        if age >= ttl and key not in pending:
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
            return compute(key, event, started_generation, args, kwargs, allow_fallback=True)

        @functools.wraps(function)
        def cached(*args, **kwargs):
            value, _ = call_with_freshness(*args, **kwargs)
            return value

        cached.call_with_freshness = call_with_freshness

        def clear(*args, include_l2=False, **kwargs):
            nonlocal generation
            key = key_for(args, kwargs) if (args or kwargs) else None

            def _clear_l1():
                nonlocal generation, version_counter
                generation += 1
                version_counter += 1
                if key is not None:
                    entries.pop(key, None)
                    served.pop(key, None)
                else:
                    entries.clear()
                    served.clear()

            if include_l2:
                # Delete L2 before clearing L1 under ``l2_lock`` -> ``lock`` so a
                # concurrent reader cannot rehydrate the old disk value into L1
                # after L1 is emptied, and no earlier compute can write behind it.
                with l2_lock:
                    try:
                        l2_cache.kv_delete(namespace_name, key)
                    except Exception:
                        logger.warning("L2 clear of %s failed", function.__qualname__, exc_info=True)
                    with lock:
                        _clear_l1()
            else:
                with lock:
                    _clear_l1()

        def version():
            """Monotonic (generation, writes, size) token for downstream response caches."""
            return (generation, version_counter, len(entries))

        cached.clear = clear
        cached.freshness = freshness
        cached.seed = seed
        cached.peek = peek
        cached.version = version
        _caches.append(clear)
        return cached
    return decorate


def clear_all(include_l2=False):
    for clear in _caches:
        if include_l2:
            clear(include_l2=True)
        else:
            clear()
