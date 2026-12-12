import assert from "node:assert/strict";
import test from "node:test";
import { HOME_CLASSES, HOME_CLASS_STORAGE_KEY, readHomeClass, saveHomeClass } from "./homeAssetClass.ts";

const memory = (initial: Record<string, string> = {}) => {
  const data = { ...initial };
  return { getItem: (key: string) => data[key] ?? null, setItem: (key: string, value: string) => { data[key] = value; } };
};
const throwing = { getItem: () => { throw new Error("blocked"); }, setItem: () => { throw new Error("blocked"); } };

test("classes follow the shared order with short tab and long dropdown labels", () => {
  assert.deepEqual(HOME_CLASSES.map(item => item.key), ["acao_br", "fii", "acao_us", "reit", "titulo", "etf", "outros"]);
  assert.deepEqual(HOME_CLASSES.map(item => item.tab), ["Ações B3", "FIIs", "Ações EUA", "REITs", "Títulos e RF", "ETFs e BDRs", "Outros"]);
  assert.deepEqual(HOME_CLASSES.map(item => item.label), ["Ações B3", "FIIs", "Ações EUA", "REITs", "Títulos e Renda Fixa", "ETFs, BDRs e Fundos", "Cripto, Commodities e Global"]);
});

test("readHomeClass returns a saved class and falls back to acao_br", () => {
  assert.equal(readHomeClass(memory({ [HOME_CLASS_STORAGE_KEY]: "fii" })), "fii");
  assert.equal(readHomeClass(memory({ [HOME_CLASS_STORAGE_KEY]: "bogus" })), "acao_br");
  assert.equal(readHomeClass(memory()), "acao_br");
  assert.equal(readHomeClass(null), "acao_br");
  assert.equal(readHomeClass(throwing), "acao_br");
});

test("saveHomeClass round-trips and never throws", () => {
  const storage = memory();
  saveHomeClass(storage, "acao_us");
  assert.equal(readHomeClass(storage), "acao_us");
  assert.equal(HOME_CLASS_STORAGE_KEY, "b3lab.heatmap.class");
  assert.doesNotThrow(() => saveHomeClass(throwing, "fii"));
  assert.doesNotThrow(() => saveHomeClass(null, "fii"));
});
