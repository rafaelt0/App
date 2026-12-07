import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  applyOptimisticSelection,
  applyOptimisticWatchlist,
  reconcileSession,
  replayPendingOps,
  rollbackSession,
} from "./optimistic.ts";

const MAX_SELECTION = 20;

const session = (overrides = {}) => ({
  selection: ["PETR4", "VALE3"],
  revision: 7,
  watchlist: ["ITUB4"],
  portfolio_ready: false,
  simulation_ready: false,
  restored: false,
  ...overrides,
});

describe("applyOptimisticWatchlist", () => {
  it("appends a new ticker at the end without mutating the source list", () => {
    const watchlist = ["ITUB4", "BBDC4"];
    const next = applyOptimisticWatchlist(watchlist, "PETR4");
    assert.deepEqual(next, ["ITUB4", "BBDC4", "PETR4"]);
    assert.deepEqual(watchlist, ["ITUB4", "BBDC4"]);
    assert.notEqual(next, watchlist);
  });

  it("removes an existing ticker and keeps the remaining order", () => {
    assert.deepEqual(applyOptimisticWatchlist(["ITUB4", "PETR4", "BBDC4"], "PETR4"), ["ITUB4", "BBDC4"]);
  });

  it("removes every duplicate of the toggled ticker", () => {
    assert.deepEqual(applyOptimisticWatchlist(["PETR4", "ITUB4", "PETR4"], "PETR4"), ["ITUB4"]);
  });

  it("round-trips back to the original list", () => {
    const watchlist = ["ITUB4", "PETR4"];
    assert.deepEqual(applyOptimisticWatchlist(applyOptimisticWatchlist(watchlist, "VALE3"), "VALE3"), watchlist);
  });

  it("accepts an empty watchlist and rejects an empty ticker", () => {
    assert.deepEqual(applyOptimisticWatchlist([], "PETR4"), ["PETR4"]);
    assert.throws(() => applyOptimisticWatchlist([], ""), TypeError);
  });
});

describe("applyOptimisticSelection", () => {
  it("applies an array update and deduplicates while preserving order", () => {
    assert.deepEqual(applyOptimisticSelection(["PETR4"], ["VALE3", "PETR4", "VALE3"], MAX_SELECTION), ["VALE3", "PETR4"]);
  });

  it("passes the current selection to a callback and keeps it readonly from the caller side", () => {
    const current = ["PETR4"];
    const next = applyOptimisticSelection(current, selection => [...selection, "VALE3"], MAX_SELECTION);
    assert.deepEqual(next, ["PETR4", "VALE3"]);
    assert.deepEqual(current, ["PETR4"]);
  });

  it("supports removing a ticker through a callback", () => {
    assert.deepEqual(
      applyOptimisticSelection(["PETR4", "VALE3"], selection => selection.filter(ticker => ticker !== "PETR4"), MAX_SELECTION),
      ["VALE3"],
    );
  });

  it("clamps the result to MAX_SELECTION instead of leaking an over-full list", () => {
    const many = Array.from({ length: MAX_SELECTION + 5 }, (_, index) => `T${index}`);
    const next = applyOptimisticSelection([], many, MAX_SELECTION);
    assert.equal(next.length, MAX_SELECTION);
    assert.deepEqual(next, many.slice(0, MAX_SELECTION));
  });

  it("floors a fractional limit and honours a zero limit", () => {
    assert.equal(applyOptimisticSelection([], ["A", "B", "C"], 2.9).length, 2);
    assert.deepEqual(applyOptimisticSelection(["PETR4"], ["VALE3"], 0), []);
  });

  it("rejects a limit that is negative or not finite", () => {
    assert.throws(() => applyOptimisticSelection([], ["A"], -1), RangeError);
    assert.throws(() => applyOptimisticSelection([], ["A"], Number.NaN), RangeError);
    assert.throws(() => applyOptimisticSelection([], ["A"], Number.POSITIVE_INFINITY), RangeError);
  });

  it("propagates the full-selection guard raised by the callback", () => {
    const full = Array.from({ length: MAX_SELECTION }, (_, index) => `T${index}`);
    assert.throws(
      () => applyOptimisticSelection(full, selection => {
        if (selection.length >= MAX_SELECTION) throw new Error("Seleção cheia: remova um ativo para adicionar outro.");
        return [...selection, "NOVA3"];
      }, MAX_SELECTION),
      /Seleção cheia/,
    );
  });

  it("rejects a non-list update and invalid tickers", () => {
    assert.throws(() => applyOptimisticSelection([], "PETR4", MAX_SELECTION), TypeError);
    assert.throws(() => applyOptimisticSelection([], [42], MAX_SELECTION), TypeError);
    assert.throws(() => applyOptimisticSelection([], [""], MAX_SELECTION), TypeError);
  });
});

describe("reconcileSession", () => {
  it("keeps the authoritative revision and every untouched field", () => {
    const server = session({ revision: 11 });
    const next = reconcileSession(server, { watchlist: ["ITUB4", "PETR4"] });
    assert.equal(next.revision, 11);
    assert.deepEqual(next.watchlist, ["ITUB4", "PETR4"]);
    assert.deepEqual(next.selection, server.selection);
    assert.equal(next.portfolio_ready, false);
    assert.notEqual(next.watchlist, server.watchlist);
    assert.notEqual(next.selection, server.selection);
  });

  it("never mutates the authoritative session", () => {
    const server = session();
    reconcileSession(server, { selection: ["BBDC4"], watchlist: [] });
    assert.deepEqual(server.selection, ["PETR4", "VALE3"]);
    assert.deepEqual(server.watchlist, ["ITUB4"]);
    assert.equal(server.revision, 7);
  });

  it("ignores extra pending keys so only the authoritative revision survives", () => {
    const next = reconcileSession(session({ revision: 7 }), { selection: ["BBDC4"], watchlist: ["BBDC4"], revision: 99 });
    assert.equal(next.revision, 7);
  });
});

describe("optimistic rollback", () => {
  it("restores the authoritative watchlist after a failed favorite", () => {
    const server = session();
    const optimistic = { ...server, watchlist: applyOptimisticWatchlist(server.watchlist, "PETR4") };
    assert.deepEqual(optimistic.watchlist, ["ITUB4", "PETR4"]);
    const restored = rollbackSession(server);
    assert.ok(restored);
    assert.deepEqual(restored.watchlist, server.watchlist);
    assert.deepEqual(restored.selection, server.selection);
    assert.equal(restored.revision, server.revision);
  });

  it("restores the authoritative selection after a failed setSelection", () => {
    const server = session({ revision: 12 });
    const optimistic = { ...server, selection: applyOptimisticSelection(server.selection, selection => [...selection, "BBDC4"], MAX_SELECTION) };
    assert.deepEqual(optimistic.selection, ["PETR4", "VALE3", "BBDC4"]);
    const restored = rollbackSession(server);
    assert.ok(restored);
    assert.deepEqual(restored.selection, server.selection);
    assert.equal(restored.revision, 12);
  });

  it("handles a missing authoritative snapshot", () => {
    assert.equal(rollbackSession(null), null);
  });
});

describe("replayPendingOps & queued response orders", () => {
  it("keeps a pending favorite visible after an earlier selection write succeeds", () => {
    const confirmed = session({ selection: [], watchlist: [], revision: 1 });
    const pending = [
      { id: 1, kind: "selection", update: current => [...current, "PETR4"] },
      { id: 2, kind: "watchlist", ticker: "VALE3" },
    ];
    const beforeFirstConfirm = replayPendingOps(confirmed, pending, MAX_SELECTION);
    assert.deepEqual(beforeFirstConfirm.selection, ["PETR4"]);
    assert.deepEqual(beforeFirstConfirm.watchlist, ["VALE3"]);

    const serverAfterSelection = session({ selection: ["PETR4"], watchlist: [], revision: 2 });
    const afterFirstConfirm = replayPendingOps(serverAfterSelection, pending.slice(1), MAX_SELECTION);
    assert.equal(afterFirstConfirm.revision, 2);
    assert.deepEqual(afterFirstConfirm.selection, ["PETR4"]);
    assert.deepEqual(afterFirstConfirm.watchlist, ["VALE3"]);
  });

  it("derives the second queued selection from confirmed state when the first write rejects", async () => {
    let server = session({ selection: [], watchlist: [], revision: 1 });
    let pending = [];
    let nextId = 0;
    let queue = Promise.resolve();
    const sentPayloads = [];

    function deferred() {
      let resolve, reject;
      const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
      return { promise, resolve, reject };
    }

    const firstReq = deferred();
    const secondReq = deferred();
    const requests = [firstReq, secondReq];

    function enqueueSelection(update) {
      const id = ++nextId;
      pending = [...pending, { id, kind: "selection", update }];
      const next = queue.then(async () => {
        const tickers = applyOptimisticSelection(server.selection, update, MAX_SELECTION);
        sentPayloads.push({ tickers, revision: server.revision });
        const req = requests.shift();
        try {
          const updated = await req.promise;
          pending = pending.filter(op => op.id !== id);
          server = updated;
          return updated;
        } catch (err) {
          pending = pending.filter(op => op.id !== id);
          throw err;
        }
      });
      queue = next.then(() => {}, () => {});
      return next;
    }

    const p1 = enqueueSelection(cur => [...cur, "PETR4"]);
    const p2 = enqueueSelection(cur => [...cur, "VALE3"]);
    assert.deepEqual(replayPendingOps(server, pending, MAX_SELECTION).selection, ["PETR4", "VALE3"]);

    firstReq.reject(new Error("network fail"));
    await assert.rejects(p1, /network fail/);

    secondReq.resolve(session({ selection: ["VALE3"], watchlist: [], revision: 2 }));
    await p2;

    assert.deepEqual(sentPayloads, [
      { tickers: ["PETR4"], revision: 1 },
      { tickers: ["VALE3"], revision: 1 },
    ]);
    assert.deepEqual(replayPendingOps(server, pending, MAX_SELECTION).selection, ["VALE3"]);
  });
});
