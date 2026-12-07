import assert from "node:assert/strict";
import test from "node:test";
import {
  ASSET_CLASS_FILTERS,
  clampActiveIndex,
  filterAndRankStocks,
  paginateItems,
  parseBatchTickers,
} from "./tickerSearch.ts";

type TestStock = {
  ticker: string;
  company: string;
  sector: string;
  liquidity: number | null;
  asset_class?: "acao_br" | "fii" | "acao_us" | "reit" | "titulo" | "etf" | "outros";
  currency?: string;
};

function makeUniverse(count = 25): TestStock[] {
  const base: TestStock[] = [
    { ticker: "PETR4", company: "Petrobras PN", sector: "Petróleo", liquidity: 900_000_000, asset_class: "acao_br", currency: "BRL" },
    { ticker: "VALE3", company: "Vale ON", sector: "Mineração", liquidity: 850_000_000, asset_class: "acao_br", currency: "BRL" },
    { ticker: "ITUB4", company: "Itaú Unibanco PN", sector: "Bancos", liquidity: 800_000_000, asset_class: "acao_br", currency: "BRL" },
    { ticker: "BBAS3", company: "Banco do Brasil ON", sector: "Bancos", liquidity: 750_000_000, asset_class: "acao_br", currency: "BRL" },
    { ticker: "HGLG11", company: "CSHG Logística FII", sector: "Logística", liquidity: 40_000_000, asset_class: "fii", currency: "BRL" },
    { ticker: "AAPL", company: "Apple Inc.", sector: "Tecnologia", liquidity: 5_000_000_000, asset_class: "acao_us", currency: "USD" },
    { ticker: "MSFT", company: "Microsoft Corp.", sector: "Tecnologia", liquidity: 4_500_000_000, asset_class: "acao_us", currency: "USD" },
    { ticker: "BTC-USD", company: "Bitcoin", sector: "Cripto", liquidity: 3_000_000_000, asset_class: "outros", currency: "USD" },
  ];
  for (let i = base.length; i < count; i++) {
    const code = `STK${String(i).padStart(2, "0")}3`;
    base.push({
      ticker: code,
      company: `Empresa ${i}`,
      sector: "Indústria",
      liquidity: 10_000_000 - i * 1000,
      asset_class: "acao_br",
      currency: "BRL",
    });
  }
  return base;
}

test("ASSET_CLASS_FILTERS uses concise Global label for outros", () => {
  const outros = ASSET_CLASS_FILTERS.find(item => item.key === "outros");
  assert.equal(outros?.label, "Global");
});

test("filterAndRankStocks returns full matching universe without 10-12 item cutoff", () => {
  const universe = makeUniverse(25);
  const all = filterAndRankStocks(universe, "", "", [], []);
  assert.equal(all.length, 25);

  const b3Only = filterAndRankStocks(universe, "", "acao_br", [], []);
  assert.equal(b3Only.length, 21);
});

test("filterAndRankStocks puts watchlist first when query is empty and filters favorites", () => {
  const universe = makeUniverse(12);
  const prioritized = filterAndRankStocks(universe, "", "", ["HGLG11", "MSFT"], []);
  assert.deepEqual(prioritized.slice(0, 2).map(s => s.ticker), ["HGLG11", "MSFT"]);

  const favOnly = filterAndRankStocks(universe, "", "favorites", ["HGLG11", "MSFT"], []);
  assert.deepEqual(favOnly.map(s => s.ticker), ["HGLG11", "MSFT"]);

  const favFilteredByQuery = filterAndRankStocks(universe, "micro", "favorites", ["HGLG11", "MSFT"], []);
  assert.deepEqual(favFilteredByQuery.map(s => s.ticker), ["MSFT"]);
});

test("filterAndRankStocks keeps already-selected items in results and merges remote hits", () => {
  const universe = makeUniverse(8);
  const remote: TestStock[] = [
    { ticker: "NVDA", company: "NVIDIA Corp.", sector: "Tecnologia", liquidity: null, asset_class: "acao_us", currency: "USD" },
  ];
  const results = filterAndRankStocks(universe, "NVDA", "", [], remote);
  assert.ok(results.some(s => s.ticker === "NVDA"));
  assert.equal(results.filter(s => s.ticker === "NVDA").length, 1);
});

test("paginateItems slices pages cleanly and clamps out-of-range page numbers", () => {
  const items = Array.from({ length: 23 }, (_, i) => i + 1);
  const p1 = paginateItems(items, 1, 10);
  assert.equal(p1.page, 1);
  assert.equal(p1.totalPages, 3);
  assert.equal(p1.total, 23);
  assert.equal(p1.startIndex, 0);
  assert.deepEqual(p1.items, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);

  const p3 = paginateItems(items, 3, 10);
  assert.equal(p3.page, 3);
  assert.equal(p3.startIndex, 20);
  assert.deepEqual(p3.items, [21, 22, 23]);

  const clampedHigh = paginateItems(items, 99, 10);
  assert.equal(clampedHigh.page, 3);
  assert.deepEqual(clampedHigh.items, [21, 22, 23]);

  const empty = paginateItems([], 2, 10);
  assert.equal(empty.page, 1);
  assert.equal(empty.totalPages, 1);
  assert.deepEqual(empty.items, []);
});

test("clampActiveIndex preserves current index and clamps when list shrinks", () => {
  assert.equal(clampActiveIndex(4, 10), 4);
  assert.equal(clampActiveIndex(4, 3), 2);
  assert.equal(clampActiveIndex(0, 0), -1);
  assert.equal(clampActiveIndex(-1, 5), -1);
});

test("parseBatchTickers parses comma and space separated ticker lists and skips selected", () => {
  const universe = makeUniverse(8);
  const parsed = parseBatchTickers("PETR4, VALE3, ITUB4, PETR4", universe, ["VALE3"], 20);
  assert.ok(parsed);
  assert.deepEqual(parsed.allTickers, ["PETR4", "VALE3", "ITUB4"]);
  assert.deepEqual(parsed.alreadySelected, ["VALE3"]);
  assert.deepEqual(parsed.addable.map(s => s.ticker), ["PETR4", "ITUB4"]);
  assert.equal(parsed.truncatedCount, 0);

  const spaced = parseBatchTickers("PETR4 AAPL HGLG11", universe, [], 20);
  assert.ok(spaced);
  assert.deepEqual(spaced.addable.map(s => s.ticker), ["PETR4", "AAPL", "HGLG11"]);
});

test("parseBatchTickers respects MAX_SELECTION remaining capacity", () => {
  const universe = makeUniverse(8);
  const selection = Array.from({ length: 19 }, (_, i) => `OLD${i}3`);
  const parsed = parseBatchTickers("PETR4, VALE3, ITUB4", universe, selection, 20);
  assert.ok(parsed);
  assert.deepEqual(parsed.addable.map(s => s.ticker), ["PETR4"]);
  assert.equal(parsed.truncatedCount, 2);
});

test("parseBatchTickers ignores normal multi-word company searches", () => {
  const universe = makeUniverse(8);
  assert.equal(parseBatchTickers("Banco do Brasil", universe, [], 20), null);
  assert.equal(parseBatchTickers("Petrobras PN", universe, [], 20), null);
  assert.equal(parseBatchTickers("PETR4", universe, [], 20), null);
});
