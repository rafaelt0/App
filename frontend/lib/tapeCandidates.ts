import type { Stock } from "../components/AppProvider";
import { assetBadge, normalizeSearch, rankStocks, synthesizeCustomCandidate } from "./tickerSearch";

export type TapeCandidate = { id: string; label: string; detail: string };
type CatalogEntry = { id: string; label: string; symbol: string; note: string | null };

const listedCandidate = (stock: Stock): TapeCandidate => ({ id: stock.ticker, label: stock.ticker, detail: `${stock.company} · ${assetBadge(stock)}` });

/**
 * Search results for the tape editor. A ticker typed exactly (listed, or synthesized for
 * one-to-three letter symbols like F, NET or ON) is always kept within the limit. A catalog
 * entry named exactly (ibov, usd, Dólar) leads, and the typed ticker of the same name (USD,
 * GOLD) follows it, since both are valid and distinct; other matches come after.
 */
export function tapeCandidates(query: string, catalog: readonly CatalogEntry[], stocks: readonly Stock[], limit = 8): TapeCandidate[] {
  const needle = normalizeSearch(query.trim());
  if (!needle) return [];
  const eligible = stocks.filter(stock => stock.asset_class !== "titulo");
  const listed = rankStocks(eligible, query, limit).items;
  const typed = synthesizeCustomCandidate(query);
  const exactListed = typed ? eligible.find(stock => stock.ticker === typed.ticker) : undefined;
  const exact: TapeCandidate[] = exactListed ? [listedCandidate(exactListed)]
    : typed && typed.asset_class !== "titulo" ? [{ id: typed.ticker, label: typed.ticker, detail: "Código digitado · validado ao salvar" }] : [];
  const named = (entry: CatalogEntry) => normalizeSearch(entry.id) === needle || normalizeSearch(entry.label) === needle;
  const toCandidate = (entry: CatalogEntry): TapeCandidate => ({ id: entry.id, label: entry.label, detail: entry.note ?? entry.symbol });
  const matching = catalog.filter(entry => named(entry) || normalizeSearch(entry.label).includes(needle) || normalizeSearch(entry.symbol).includes(needle));
  const curatedExact = matching.filter(named).map(toCandidate);
  const curatedRest = matching.filter(entry => !named(entry)).map(toCandidate);
  const seen = new Set<string>();
  return [...curatedExact, ...exact, ...curatedRest, ...listed.map(listedCandidate)].filter(item => !seen.has(item.id) && !!seen.add(item.id)).slice(0, limit);
}
