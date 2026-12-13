import assert from "node:assert/strict";
import test from "node:test";
import { createStripLoader, type MarketState } from "./marketStrip.ts";

type Strip = MarketState["strip"] & {};
const strip = (updated_at: string, extra: Partial<Strip> = {}): Strip => ({ items: [], missing: [], updated_at, ...extra });

/** A fake provider whose requests settle only when the test says so, in any order. */
function harness() {
  const calls: { manual: boolean; resolve: (value: Strip) => void; reject: (reason: Error) => void }[] = [];
  const states: MarketState[] = [];
  const loader = createStripLoader(manual => new Promise<Strip>((resolve, reject) => { calls.push({ manual, resolve, reject }); }), state => { states.push(state); });
  const last = () => states.at(-1)!;
  return { calls, loader, last };
}

test("an automatic load publishes the collected strip", async () => {
  const { calls, loader, last } = harness();
  const done = loader.load();
  calls[0].resolve(strip("10:00"));
  await done;
  assert.equal(calls[0].manual, false);
  assert.deepEqual(last(), { strip: strip("10:00"), error: null, refreshing: false });
});

test("an automatic failure keeps the previous values and flags the failure", async () => {
  const { calls, loader, last } = harness();
  const first = loader.load(); calls[0].resolve(strip("10:00")); await first;
  const second = loader.load(); calls[1].reject(new Error("Falha na coleta automática.")); await second;
  assert.equal(last().strip?.updated_at, "10:00");
  assert.equal(last().error, "Falha na coleta automática.");
});

test("manual refresh reports progress, keeps values visible and sends one request for repeated clicks", async () => {
  const { calls, loader, last } = harness();
  const first = loader.load(); calls[0].resolve(strip("10:00")); await first;
  const a = loader.refresh();
  const b = loader.refresh();
  assert.equal(calls.length, 2);
  assert.equal(calls[1].manual, true);
  assert.equal(last().refreshing, true);
  assert.equal(last().strip?.updated_at, "10:00");
  calls[1].resolve(strip("10:03", { stale: true, missing: ["IPCA"] }));
  await Promise.all([a, b]);
  assert.deepEqual(last(), { strip: strip("10:03", { stale: true, missing: ["IPCA"] }), error: null, refreshing: false });
});

test("automatic loads do not start while a manual refresh is in flight", async () => {
  const { calls, loader } = harness();
  const manual = loader.refresh();
  const auto = loader.load();
  assert.equal(calls.length, 1);
  calls[0].resolve(strip("10:03"));
  await Promise.all([manual, auto]);
});

test("an older automatic response does not replace a newer manual result", async () => {
  const { calls, loader, last } = harness();
  const auto = loader.load();
  const manual = loader.refresh();
  calls[1].resolve(strip("10:03")); await manual;
  calls[0].resolve(strip("09:55")); await auto;
  assert.equal(last().strip?.updated_at, "10:03");
});

test("an older automatic failure does not flag a newer manual success", async () => {
  const { calls, loader, last } = harness();
  const auto = loader.load();
  const manual = loader.refresh();
  calls[1].resolve(strip("10:03")); await manual;
  calls[0].reject(new Error("Falha antiga.")); await auto;
  assert.equal(last().error, null);
  assert.equal(last().strip?.updated_at, "10:03");
});

test("a failed manual refresh keeps values, allows a retry, and a later success clears the warning", async () => {
  const { calls, loader, last } = harness();
  const first = loader.load(); calls[0].resolve(strip("10:00")); await first;
  const failed = loader.refresh(); calls[1].reject(new Error("O serviço está temporariamente indisponível.")); await failed;
  assert.deepEqual(last(), { strip: strip("10:00"), error: "O serviço está temporariamente indisponível.", refreshing: false });
  const retry = loader.refresh();
  assert.equal(calls.length, 3);
  calls[2].resolve(strip("10:05")); await retry;
  assert.deepEqual(last(), { strip: strip("10:05"), error: null, refreshing: false });
});

test("network failures show a Portuguese message instead of the browser error", async () => {
  const { calls, loader, last } = harness();
  const request = loader.refresh();
  calls[0].reject(new TypeError("Failed to fetch"));
  await request;
  assert.equal(last().error, "Não foi possível atualizar os indicadores.");
});

test("a cached automatic response does not dismiss a manual failure", async () => {
  const { calls, loader, last } = harness();
  const first = loader.load(); calls[0].resolve(strip("10:00")); await first;
  const manual = loader.refresh(); calls[1].reject(new Error("Falha.")); await manual;
  const cached = loader.load(); calls[2].resolve(strip("10:00")); await cached;
  assert.equal(last().error, "Falha.");
  const next = loader.load(); calls[3].resolve(strip("10:05")); await next;
  assert.equal(last().error, null);
});

test("a stale first snapshot keeps the warning after an early manual failure", async () => {
  const { calls, loader, last } = harness();
  const initial = loader.load();
  const manual = loader.refresh(); calls[1].reject(new Error("Falha.")); await manual;
  calls[0].resolve(strip("10:00")); await initial;
  const cached = loader.load(); calls[2].resolve(strip("10:00", { stale: true })); await cached;
  assert.equal(last().error, "Falha.");
  assert.equal(last().strip?.updated_at, "10:00");
});
