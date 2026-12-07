import assert from "node:assert/strict";
import { beforeEach, describe, it } from "node:test";
import {
  CLIENT_CACHE_MAX_ENTRIES,
  getRevisionCache,
  getTtlCache,
  invalidateCache,
  setRevisionCache,
  setTtlCache,
} from "./clientCache.ts";

beforeEach(() => invalidateCache());

describe("revision-scoped cache", () => {
  it("returns the payload stored for the same revision", () => {
    setRevisionCache("portfolio:snapshot", 7, { total: 0.18 });
    assert.deepEqual(getRevisionCache("portfolio:snapshot", 7), { total: 0.18 });
  });

  it("misses after the session revision changes and drops the stale entry", () => {
    setRevisionCache("portfolio:snapshot", 7, { total: 0.18 });
    assert.equal(getRevisionCache("portfolio:snapshot", 8), undefined);
    // The stale payload is evicted, so returning to the old revision stays a miss.
    assert.equal(getRevisionCache("portfolio:snapshot", 7), undefined);
  });

  it("replaces the payload when a key is written under a newer revision", () => {
    setRevisionCache("news:feed", 3, { articles: 12 });
    setRevisionCache("news:feed", 4, { articles: 15 });
    assert.deepEqual(getRevisionCache("news:feed", 4), { articles: 15 });
    // A read under the superseded revision cannot resurrect the old payload.
    assert.equal(getRevisionCache("news:feed", 3), undefined);
    assert.equal(getRevisionCache("news:feed", 4), undefined);
  });

  it("misses on unknown keys", () => {
    assert.equal(getRevisionCache("missing", 1), undefined);
  });
});

describe("ttl-scoped cache", () => {
  it("reports a fresh entry inside the window", () => {
    setTtlCache("home:quotes", { PETR4: 38.4 });
    const hit = getTtlCache("home:quotes", 60_000);
    assert.ok(hit);
    assert.equal(hit.fresh, true);
    assert.deepEqual(hit.value, { PETR4: 38.4 });
    assert.equal(typeof hit.storedAt, "number");
    assert.ok(hit.storedAt > 0);
  });

  it("keeps an expired entry available as stale-while-revalidate", () => {
    setTtlCache("home:headlines", ["a", "b"]);
    const hit = getTtlCache("home:headlines", -1);
    assert.ok(hit);
    assert.equal(hit.fresh, false);
    assert.deepEqual(hit.value, ["a", "b"]);
  });

  it("misses on unknown keys", () => {
    assert.equal(getTtlCache("missing", 60_000), undefined);
  });
});

describe("invalidation", () => {
  it("clears only the matching prefix across both scopes", () => {
    setRevisionCache("screener:results", 1, ["PETR4"]);
    setTtlCache("screener:config", { columns: [] });
    setTtlCache("home:quotes", { VALE3: 61.2 });
    invalidateCache("screener:");
    assert.equal(getRevisionCache("screener:results", 1), undefined);
    assert.equal(getTtlCache("screener:config", 60_000), undefined);
    assert.deepEqual(getTtlCache("home:quotes", 60_000)?.value, { VALE3: 61.2 });
  });

  it("clears everything without a prefix", () => {
    setRevisionCache("a", 1, 1);
    setTtlCache("b", 2);
    invalidateCache();
    assert.equal(getRevisionCache("a", 1), undefined);
    assert.equal(getTtlCache("b", 60_000), undefined);
  });
});

describe("bounded size", () => {
  it("evicts the least recently used entry instead of growing without limit", () => {
    for (let index = 0; index < CLIENT_CACHE_MAX_ENTRIES + 10; index++) {
      setTtlCache(`ttl:${index}`, index);
      setRevisionCache(`rev:${index}`, 1, index);
    }
    assert.equal(getTtlCache("ttl:0", 60_000), undefined);
    assert.equal(getRevisionCache("rev:0", 1), undefined);
    assert.equal(getTtlCache(`ttl:${CLIENT_CACHE_MAX_ENTRIES + 9}`, 60_000)?.value, CLIENT_CACHE_MAX_ENTRIES + 9);
    assert.equal(getRevisionCache(`rev:${CLIENT_CACHE_MAX_ENTRIES + 9}`, 1), CLIENT_CACHE_MAX_ENTRIES + 9);
  });

  it("keeps a recently read entry when older entries are evicted", () => {
    setTtlCache("keep", "kept");
    for (let index = 0; index < CLIENT_CACHE_MAX_ENTRIES - 1; index++) {
      setTtlCache(`filler:${index}`, index);
    }
    // Reading moves "keep" to the most-recently-used position before the next insert.
    assert.equal(getTtlCache("keep", 60_000)?.value, "kept");
    setTtlCache("newest", "new");
    assert.equal(getTtlCache("keep", 60_000)?.value, "kept");
    assert.equal(getTtlCache("filler:0", 60_000), undefined);
  });
});
