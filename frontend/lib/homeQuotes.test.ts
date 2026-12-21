import assert from "node:assert/strict";
import test from "node:test";
import { classQuotesUnavailable, normalizeQuotes, shouldCacheQuickQuotes, type MonitorQuote } from "./homeQuotes.ts";

const yahooQuote = (price: number): MonitorQuote => ({
  price,
  change: 0.01,
  currency: "USD",
  digits: 2,
  as_of: "2026-12-18",
  source: "Yahoo Finance",
  unit: "money",
});

test("shouldCacheQuickQuotes rejects empty and mixed Yahoo-failure payloads across asset classes", () => {
  const empty = normalizeQuotes({ quotes: {}, unquoted: [], missing: ["AAPL", "MSFT"] });
  assert.equal(shouldCacheQuickQuotes(empty, 2), false);

  const mixedFailure = normalizeQuotes({
    quotes: {
      "CDB-110CDI": { price: 110, change: null, unit: "percent", source: "Taxa contratada do título" },
      "TESOURO-SELIC": { price: 16000, change: 0.0005, unit: "money", source: "Tesouro Transparente" },
    },
    unquoted: [],
    missing: ["WEGE3", "HGLG11", "AAPL", "O", "BOVA11", "BTC-USD"],
  });
  assert.equal(shouldCacheQuickQuotes(mixedFailure, 8), false);

  const partialFailure = normalizeQuotes({
    quotes: { AAPL: yahooQuote(230) },
    unquoted: [],
    missing: ["MSFT", "NVDA"],
  });
  assert.equal(shouldCacheQuickQuotes(partialFailure, 3), false);

  const healthyWithDelisted = normalizeQuotes({
    quotes: { HGLG11: yahooQuote(143.75), AAPL: yahooQuote(230), O: yahooQuote(60) },
    unquoted: [],
    missing: ["BCFF11"],
  });
  assert.equal(shouldCacheQuickQuotes(healthyWithDelisted, 4), true);
});

test("classQuotesUnavailable flags any class whose quotable tickers all failed without flagging a single delisted symbol", () => {
  const partialFii = { HGLG11: yahooQuote(143.75) };
  assert.equal(classQuotesUnavailable(["HGLG11", "BCFF11"], partialFii, new Set(), new Set(["BCFF11"])), false);

  const onlyLocal = {
    "CDB-110CDI": { price: 110, change: null, unit: "percent" as const, source: "Taxa contratada do título" },
  };
  const missingAllYahoo = new Set(["AAPL", "MSFT", "O", "BOVA11", "BTC-USD", "HGLG11", "WEGE3"]);
  assert.equal(classQuotesUnavailable(["AAPL", "MSFT"], onlyLocal, new Set(), missingAllYahoo), true);
  assert.equal(classQuotesUnavailable(["O"], onlyLocal, new Set(), missingAllYahoo), true);
  assert.equal(classQuotesUnavailable(["BOVA11"], onlyLocal, new Set(), missingAllYahoo), true);
  assert.equal(classQuotesUnavailable(["BTC-USD"], onlyLocal, new Set(), missingAllYahoo), true);
  assert.equal(classQuotesUnavailable(["CDB-110CDI"], onlyLocal, new Set(), missingAllYahoo), false);
});
