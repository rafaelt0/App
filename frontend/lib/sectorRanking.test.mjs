import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { rankSectors, UNKNOWN_SECTOR } from "./sectorRanking.ts";

const stock = (ticker, value, change, liquidity = value) => ({
  ticker,
  company: `${ticker} SA`,
  value,
  change,
  liquidity,
});

const close = (actual, expected, epsilon = 1e-9) => {
  assert.ok(Math.abs(actual - expected) < epsilon, `${actual} is not within ${epsilon} of ${expected}`);
};

describe("rankSectors", () => {
  it("sorts sectors by descending total value", () => {
    const ranking = rankSectors(new Map([
      ["Tecido, Vestuário e Calçados", [stock("CAMB3", 60, 0.01), stock("SOMA3", 40, -0.02)]],
      ["Bancos", [stock("ITUB4", 300, 0.005)]],
      ["Energia", [stock("PETR4", 150, null)]],
    ]));
    assert.deepEqual(ranking.map(row => row.sector), ["Bancos", "Energia", "Tecido, Vestuário e Calçados"]);
    assert.deepEqual(ranking.map(row => row.totalValue), [300, 150, 100]);
    assert.deepEqual(ranking.map(row => row.count), [1, 1, 2]);
  });

  it("derives shares that add up to one across every sector", () => {
    const ranking = rankSectors(new Map([
      ["Bancos", [stock("ITUB4", 300, 0.01)]],
      ["Energia", [stock("PETR4", 120, -0.01)]],
      ["Papel e Celulose", [stock("SUZB3", 60, 0)]],
    ]));
    const sum = ranking.reduce((total, row) => total + row.share, 0);
    close(sum, 1);
    close(ranking[0].share, 300 / 480);
    close(ranking[1].share, 120 / 480);
    close(ranking[2].share, 60 / 480);
  });

  it("value-weights the average change and ignores null changes", () => {
    const ranking = rankSectors(new Map([
      ["Bancos", [stock("ITUB4", 300, -0.01), stock("BBDC4", 100, 0.02), stock("SANB11", 200, null)]],
    ]));
    close(ranking[0].weightedChange, (300 * -0.01 + 100 * 0.02) / 400);
  });

  it("returns null when every change in the sector is missing", () => {
    const ranking = rankSectors(new Map([
      ["Energia", [stock("PETR4", 150, null), stock("ELET3", 50, null)]],
    ]));
    assert.equal(ranking[0].weightedChange, null);
  });

  it("flags the unclassified bucket as unknown and keeps named sectors known", () => {
    const ranking = rankSectors(new Map([
      [UNKNOWN_SECTOR, [stock("XPTO3", 80, 0.01)]],
      ["Bancos", [stock("ITUB4", 120, 0.01)]],
    ]));
    const unknown = ranking.find(row => row.sector === UNKNOWN_SECTOR);
    const banks = ranking.find(row => row.sector === "Bancos");
    assert.equal(unknown?.known, false);
    assert.equal(banks?.known, true);
  });

  it("keeps up to three highest-value tickers per sector", () => {
    const ranking = rankSectors(new Map([
      ["Bancos", [stock("ITUB4", 100, 0), stock("BBDC4", 300, 0), stock("SANB11", 200, 0), stock("BBAS3", 150, 0)]],
    ]));
    assert.deepEqual(ranking[0].topTickers, ["BBDC4", "SANB11", "BBAS3"]);
  });

  it("handles an empty map and zero-weight sectors without NaN", () => {
    assert.deepEqual(rankSectors(new Map()), []);
    const ranking = rankSectors(new Map([["Vazio", [stock("ZERO3", 0, 0.01)]]]));
    assert.equal(ranking[0].share, 0);
    assert.equal(ranking[0].weightedChange, null);
  });
});
