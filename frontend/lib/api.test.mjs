import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import { api, ApiError, subscribeActivity } from "./api.ts";

const realFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = realFetch;
});

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("in-flight GET deduplication", () => {
  it("shares one fetch between concurrent identical GETs", async () => {
    let calls = 0;
    const payload = { tickers: ["PETR4", "VALE3"] };
    globalThis.fetch = async () => {
      calls += 1;
      return jsonResponse(payload);
    };

    const first = api("/api/universe");
    const second = api("/api/universe");
    const [a, b] = await Promise.all([first, second]);

    assert.equal(calls, 1);
    assert.deepEqual(a, payload);
    assert.deepEqual(b, payload);
  });

  it("shares one fetch between concurrent identical public GETs with a query string", async () => {
    let calls = 0;
    const payload = { quotes: [{ ticker: "PETR4", price: 38.5 }] };
    globalThis.fetch = async () => {
      calls += 1;
      return jsonResponse(payload);
    };

    const [a, b] = await Promise.all([
      api("/api/market/quotes?tickers=PETR4"),
      api("/api/market/quotes?tickers=PETR4"),
    ]);

    assert.equal(calls, 1);
    assert.deepEqual(a, payload);
    assert.deepEqual(b, payload);
  });

  it("keeps different queries on the same public route separate", async () => {
    let calls = 0;
    globalThis.fetch = async () => {
      calls += 1;
      return jsonResponse({ call: calls });
    };

    const [petr, vale] = await Promise.all([
      api("/api/market/quotes?tickers=PETR4"),
      api("/api/market/quotes?tickers=VALE3"),
    ]);

    assert.equal(calls, 2);
    assert.deepEqual(petr, { call: 1 });
    assert.deepEqual(vale, { call: 2 });
  });

  it("never coalesces owned session GETs", async () => {
    let calls = 0;
    globalThis.fetch = async () => {
      calls += 1;
      const call = calls;
      // Hold the first request open so the second would join it if owned GETs were coalesced.
      await new Promise(resolve => setTimeout(resolve, 5));
      return jsonResponse({ call, revision: call });
    };

    const [first, second] = await Promise.all([api("/api/session"), api("/api/session")]);

    assert.equal(calls, 2);
    assert.deepEqual(first, { call: 1, revision: 1 });
    assert.deepEqual(second, { call: 2, revision: 2 });
  });

  it("never coalesces owned GETs started around a mutation", async () => {
    let calls = 0;
    globalThis.fetch = async () => {
      calls += 1;
      const call = calls;
      await new Promise(resolve => setTimeout(resolve, 5));
      return jsonResponse({ call, revision: call });
    };

    const before = api("/api/session");
    const mutation = api("/api/portfolio", { weights: { PETR4: 1 } }, "PUT");
    const after = api("/api/session");
    const [stale, , fresh] = await Promise.all([before, mutation, after]);

    assert.equal(calls, 3);
    assert.deepEqual(stale, { call: 1, revision: 1 });
    assert.deepEqual(fresh, { call: 3, revision: 3 });
  });

  it("fetches fresh data again after the in-flight entry settles", async () => {
    let calls = 0;
    globalThis.fetch = async () => {
      calls += 1;
      return jsonResponse({ call: calls });
    };

    assert.deepEqual(await api("/api/universe"), { call: 1 });
    assert.deepEqual(await api("/api/universe"), { call: 2 });
    assert.equal(calls, 2);
  });

  it("propagates ApiError to every coalesced caller and cleans up", async () => {
    let calls = 0;
    globalThis.fetch = async () => {
      calls += 1;
      return jsonResponse({ detail: "Serviço em manutenção" }, 503);
    };

    const results = await Promise.allSettled([api("/api/universe"), api("/api/universe")]);

    assert.equal(calls, 1);
    for (const result of results) {
      assert.equal(result.status, "rejected");
      assert.ok(result.reason instanceof ApiError);
      assert.equal(result.reason.status, 503);
      assert.equal(result.reason.message, "Serviço em manutenção");
    }

    globalThis.fetch = async () => {
      calls += 1;
      return jsonResponse({ ok: true });
    };
    assert.deepEqual(await api("/api/universe"), { ok: true });
    assert.equal(calls, 2);
  });

  it("propagates a network rejection to every coalesced caller and cleans up", async () => {
    let calls = 0;
    const failure = new TypeError("fetch failed");
    globalThis.fetch = async () => {
      calls += 1;
      throw failure;
    };

    const results = await Promise.allSettled([api("/api/universe"), api("/api/universe")]);

    assert.equal(calls, 1);
    for (const result of results) {
      assert.equal(result.status, "rejected");
      assert.equal(result.reason, failure);
    }

    globalThis.fetch = async () => {
      calls += 1;
      return jsonResponse({ ok: true });
    };
    assert.deepEqual(await api("/api/universe"), { ok: true });
    assert.equal(calls, 2);
  });
});

describe("non-GET requests", () => {
  it("never deduplicates requests with a body", async () => {
    let calls = 0;
    const methods = [];
    globalThis.fetch = async (_path, init) => {
      calls += 1;
      methods.push(init.method);
      return jsonResponse({ ok: true });
    };

    await Promise.all([
      api("/api/portfolio/run", { weights: { PETR4: 1 } }),
      api("/api/portfolio/run", { weights: { VALE3: 1 } }),
    ]);

    assert.equal(calls, 2);
    assert.deepEqual(methods, ["POST", "POST"]);
  });

  it("never deduplicates explicit PUT, PATCH, or DELETE calls", async () => {
    let calls = 0;
    globalThis.fetch = async () => {
      calls += 1;
      return jsonResponse({ ok: true });
    };

    await Promise.all([
      api("/api/watchlist", undefined, "PUT"),
      api("/api/watchlist", undefined, "PUT"),
      api("/api/watchlist", undefined, "PATCH"),
      api("/api/watchlist", undefined, "PATCH"),
      api("/api/watchlist", undefined, "DELETE"),
      api("/api/watchlist", undefined, "DELETE"),
    ]);

    assert.equal(calls, 6);
  });

  it("deduplicates an explicit GET method with no body", async () => {
    let calls = 0;
    globalThis.fetch = async () => {
      calls += 1;
      return jsonResponse({ ok: true });
    };

    await Promise.all([api("/api/universe", undefined, "GET"), api("/api/universe", undefined, "GET")]);

    assert.equal(calls, 1);
  });
});

describe("activity tracking", () => {
  it("reports a single true -> false cycle when coalesced GETs succeed", async () => {
    let release;
    globalThis.fetch = () => new Promise(resolve => {
      release = () => resolve(jsonResponse({ ok: true }));
    });
    const states = [];
    const unsubscribe = subscribeActivity(active => states.push(active));

    try {
      const first = api("/api/universe");
      const second = api("/api/universe");
      assert.deepEqual(states, [false, true]);

      release();
      await Promise.all([first, second]);
      assert.deepEqual(states, [false, true, false]);
    } finally {
      unsubscribe();
    }
  });

  it("returns to idle when every coalesced GET fails", async () => {
    globalThis.fetch = async () => jsonResponse({ detail: "Falha" }, 500);
    const states = [];
    const unsubscribe = subscribeActivity(active => states.push(active));

    try {
      const results = await Promise.allSettled([api("/api/universe"), api("/api/universe")]);
      assert.equal(results.every(result => result.status === "rejected"), true);
      assert.deepEqual(states, [false, true, false]);
    } finally {
      unsubscribe();
    }
  });
});

it("explains a plain-text rate limit and carries the retry delay through to the screener", async () => {
  globalThis.fetch = async () => new Response("Too Many Requests", {
    status: 429, headers: { "Retry-After": "30" },
  });
  await assert.rejects(api("/api/screener/query", {}), {
    status: 429, message: "Muitas solicitações. Tente novamente em 30 s.",
  });
});

it("preserves an HTTP-date retry delay when a 429 includes a JSON detail", async t => {
  const now = Date.UTC(2026, 11, 12);
  t.mock.method(Date, "now", () => now);
  globalThis.fetch = async () => Response.json({ detail: "Too Many Requests" }, {
    status: 429, headers: { "Retry-After": new Date(now + 30000).toUTCString() },
  });
  await assert.rejects(api("/api/screener/config"), {
    status: 429, message: "Muitas solicitações. Tente novamente em 30 s.",
  });
});
