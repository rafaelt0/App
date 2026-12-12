import type { Stock } from "../components/AppProvider";
import { assetBadge, normalizeSearch, rankStocks, synthesizeCustomCandidate } from "./tickerSearch";

export type TapeCandidate = { id: string; label: string; detail: string };
type CatalogEntry = { id: string; label: string; symbol: string; note: string | null };

const listedCandidate = (stock: Stock): TapeCandidate => ({ id: stock.ticker, label: stock.ticker, detail: `${stock.company} · ${assetBadge(stock)}` });

/**
 * Search results for the tape editor. A ticker typed exactly (listed, or synthesized for
 * one-to-three letter symbols like F, NET or ON) always comes first, so the result limit
 * can never push it out; curated catalog entries and ranked matches follow.
 */
export function tapeCandidates(query: string, catalog: readonly CatalogEntry[], stocks: readonly Stock[], limit = 8): TapeCandidate[] {
  const needle = normalizeSearch(query.trim());
  if (!needle) return [];
  const eligible = stocks.filter(stock => stock.asset_class !== "titulo");
  const listed = rankStocks(eligible, query, limit).items;
  const typed = synthesizeCustomCandidate(query);
  const exactListed = typed ? eligible.find(stock => stock.ticker === typed.ticker) : undefined;
  // Typing a catalog name (ibov, Dólar, usd) means the catalog item, not a synthesized ticker of that name.
  const catalogExact = catalog.some(entry => entry.id === needle || normalizeSearch(entry.label) === needle);
  const exact: TapeCandidate[] = catalogExact ? [] : exactListed ? [listedCandidate(exactListed)]
    : typed && typed.asset_class !== "titulo" ? [{ id: typed.ticker, label: typed.ticker, detail: "Código digitado · validado ao salvar" }] : [];
  const curated: TapeCandidate[] = catalog
    .filter(entry => normalizeSearch(entry.label).includes(needle) || normalizeSearch(entry.symbol).includes(needle))
    .sort((a, b) => Number(b.id === needle || normalizeSearch(b.label) === needle) - Number(a.id === needle || normalizeSearch(a.label) === needle))
    .map(entry => ({ id: entry.id, label: entry.label, detail: entry.note ?? entry.symbol }));
  const seen = new Set<string>();
  return [...exact, ...curated, ...listed.map(listedCandidate)].filter(item => !seen.has(item.id) && !!seen.add(item.id)).slice(0, limit);
}
