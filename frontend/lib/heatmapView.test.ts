import assert from "node:assert/strict";
import test from "node:test";
import { heatmapClickAction, heatmapView, labelFits, sectorDetailItems } from "./heatmapView.ts";
import { nestedSquarify } from "./treemap.ts";

const stocks = [
  { ticker: "A", sector: "Telecom", liquidity: 100 },
  { ticker: "B", sector: "Telecom", liquidity: 0 },
  { ticker: "C", sector: "Telecom", liquidity: null },
  { ticker: "D", sector: "Energia", liquidity: 500 },
  { ticker: "E", sector: "", liquidity: null },
].map(stock => ({ ...stock, company: stock.ticker }));
const tiles = (view: ReturnType<typeof heatmapView>) =>
  nestedSquarify(view.groups, { x: 0, y: 0, w: 900, h: 420 }, 15).flatMap(group => group.items);

test("sector detail includes every member and only its own missing changes", () => {
  const view = heatmapView(stocks, "Telecom", "equal", ticker => ticker === "A" ? 0 : null);
  assert.deepEqual(tiles(view).map(item => item.ticker), ["A", "B", "C"]);
  assert.equal(view.items.length, 3);
  assert.equal(view.missing, 2);
  assert.equal(view.unsized, 0);
});

test("liquidity only sizes positive tiles, keeping zero and absent weights in sector detail", () => {
  const view = heatmapView(stocks, "Telecom", "liquidity", () => null);
  assert.deepEqual(view.items.map(item => item.ticker), ["A", "B", "C"]);
  assert.deepEqual(tiles(view).map(item => [item.ticker, item.value]), [["A", 100]]);
  assert.equal(view.unsized, 2);
});

test("an unclassified sector with no weights stays discoverable and never expands to other sectors", () => {
  const view = heatmapView(stocks, "Setor não informado", "liquidity", () => null);
  assert.deepEqual(view.names, ["Energia", "Setor não informado", "Telecom"]);
  assert.deepEqual(view.items.map(item => item.ticker), ["E"]);
  assert.deepEqual(tiles(view), []);
  const overview = heatmapView(stocks, "", "liquidity", () => null);
  assert.deepEqual(tiles(overview).map(item => item.ticker), ["D", "A"]);
});

test("a liquidity tile without room for its entire ticker needs a list entry", () => {
  assert.equal(labelFits({ ticker: "A", w: 20, h: 100 }), false);
  assert.equal(labelFits({ ticker: "PETR4", w: 80, h: 25 }), false);
  assert.equal(labelFits({ ticker: "USDBRL=X", w: 44, h: 40 }), false);
  assert.equal(labelFits({ ticker: "USDBRL=X", w: 100, h: 80 }), true);
});

const click = (overrides: Partial<Parameters<typeof heatmapClickAction>[0]>) => heatmapClickAction({
  ticker: "PETR4", selection: [], ready: false, busy: false, selecting: false, maxSelection: 12, ...overrides,
});

test("clicking a stock with an empty selection adds it and analyzes", () => {
  assert.equal(click({ selection: [] }), "add_and_analyze");
});

test("clicking a new stock with an existing selection adds it and analyzes", () => {
  assert.equal(click({ selection: ["VALE3"] }), "add_and_analyze");
});

test("clicking an already-selected stock triggers a stale analysis or scrolls to a ready result", () => {
  assert.equal(click({ ticker: "PETR4", selection: ["PETR4"], ready: false }), "analyze");
  assert.equal(click({ ticker: "PETR4", selection: ["PETR4"], ready: true }), "scroll");
  assert.equal(click({ ticker: "PETR4", selection: ["PETR4"], ready: false, busy: true }), "scroll");
  assert.equal(click({ ticker: "PETR4", selection: ["PETR4"], ready: false, selecting: true }), "scroll");
});

test("a full selection or busy state blocks adding a new ticker but still allows a selected one", () => {
  const selection = ["A", "B", "C"];
  assert.equal(click({ selection, maxSelection: 3 }), "blocked");
  assert.equal(click({ selection: ["A"], busy: true }), "blocked");
  assert.equal(click({ selection: ["A"], selecting: true }), "blocked");
  assert.equal(click({ ticker: "A", selection, ready: true, maxSelection: 3 }), "scroll");
  assert.equal(click({ ticker: "A", selection, ready: false, maxSelection: 3 }), "analyze");
});

test("zoomed sector detail lists only tiles without a fitting label, sorted by value", () => {
  const laid = [{
    items: [
      { ticker: "PETR4", w: 100, h: 80 },
      { ticker: "VALE3", w: 30, h: 20 },
    ],
  }];
  const items = [
    { ticker: "VALE3", value: 50 },
    { ticker: "PETR4", value: 100 },
    { ticker: "ITUB4", value: 20 },
  ];
  assert.deepEqual(sectorDetailItems(laid, items, "Bancos").map(item => item.ticker), ["VALE3", "ITUB4"]);
  assert.deepEqual(sectorDetailItems(laid, items, ""), []);
});
