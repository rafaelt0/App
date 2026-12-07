/**
 * Lightweight module-level client cache for the B3Lab Next.js app.
 *
 * Two scopes, both in-memory for the lifetime of the browser tab:
 *
 * - Revision scope (`getRevisionCache` / `setRevisionCache`): payloads owned by the anonymous
 *   session. An entry is only served for the revision it was stored under, so a session
 *   mutation (new selection, new portfolio run) invalidates it immediately without a global flush.
 * - TTL scope (`getTtlCache` / `setTtlCache`): public market data (quick quotes, universe
 *   changes, headlines, screener config/results). An expired entry is still returned with
 *   `fresh: false` so callers can render it immediately and revalidate in the background
 *   (stale-while-revalidate) instead of flashing a blank loading state.
 *
 * Both stores are bounded and evict the least recently used entry, so navigating between
 * pages for hours cannot grow memory without limit. No external dependency, no storage API.
 */

type RevisionEntry = { revision: number; value: unknown };
type TtlEntry = { value: unknown; storedAt: number };

/** Maximum entries kept per scope; the least recently used entry is evicted first. */
export const CLIENT_CACHE_MAX_ENTRIES = 64;

const revisionStore = new Map<string, RevisionEntry>();
const ttlStore = new Map<string, TtlEntry>();

/** Reads an entry and moves it to the most-recently-used position (Map keeps insertion order). */
function touch<T>(store: Map<string, T>, key: string): T | undefined {
  const entry = store.get(key);
  if (entry === undefined) return undefined;
  store.delete(key);
  store.set(key, entry);
  return entry;
}

function trim(store: Map<string, unknown>): void {
  while (store.size > CLIENT_CACHE_MAX_ENTRIES) {
    const oldest = store.keys().next();
    if (oldest.done) return;
    store.delete(oldest.value);
  }
}

/** Returns the payload stored for this exact session revision, or `undefined` on a miss. */
export function getRevisionCache<T>(key: string, revision: number): T | undefined {
  const entry = touch(revisionStore, key);
  if (!entry) return undefined;
  // A newer revision invalidates the previous payload: drop it instead of keeping dead data.
  if (entry.revision !== revision) {
    revisionStore.delete(key);
    return undefined;
  }
  return entry.value as T;
}

/** Stores a payload for the given session revision, replacing any previous revision for the key. */
export function setRevisionCache<T>(key: string, revision: number, value: T): void {
  revisionStore.delete(key);
  revisionStore.set(key, { revision, value });
  trim(revisionStore);
}

export type TtlCacheHit<T> = { value: T; fresh: boolean; storedAt: number };

/**
 * Returns the cached value with its freshness. An expired entry is still returned
 * (`fresh: false`) so the UI can keep showing it while a background request runs.
 */
export function getTtlCache<T>(key: string, maxAgeMs: number): TtlCacheHit<T> | undefined {
  const entry = touch(ttlStore, key);
  if (!entry) return undefined;
  const age = Date.now() - entry.storedAt;
  return { value: entry.value as T, fresh: age <= maxAgeMs, storedAt: entry.storedAt };
}

/** Stores a value in the TTL scope, stamping it with the current time. */
export function setTtlCache<T>(key: string, value: T): void {
  ttlStore.delete(key);
  ttlStore.set(key, { value, storedAt: Date.now() });
  trim(ttlStore);
}

/**
 * Drops cached entries from both scopes. With a prefix, only keys that start with it are
 * dropped (for example `invalidateCache("screener:")`); without one, both scopes are cleared.
 */
export function invalidateCache(prefix?: string): void {
  if (prefix === undefined) {
    revisionStore.clear();
    ttlStore.clear();
    return;
  }
  for (const key of [...revisionStore.keys()]) {
    if (key.startsWith(prefix)) revisionStore.delete(key);
  }
  for (const key of [...ttlStore.keys()]) {
    if (key.startsWith(prefix)) ttlStore.delete(key);
  }
}
