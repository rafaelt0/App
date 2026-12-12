import assert from "node:assert/strict";
import test from "node:test";
import { heatmapView, labelFits } from "./heatmapView.ts";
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
