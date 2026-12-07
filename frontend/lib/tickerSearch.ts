import type { AssetClass } from "../components/AppProvider";

type Searchable = { ticker: string; company: string; sector: string; asset_class?: AssetClass; currency?: string };

const combiningMarks = /[̀-ͯ]/g;
const wordSeparator = /[^\p{L}\p{N}]+/u;

export const ASSET_CLASS_BADGES: Record<AssetClass, string> = {
  acao_br: "Ação B3",
  fii: "FII",
  acao_us: "Ação EUA",
  reit: "REIT",
  titulo: "Título / RF",
  etf: "ETF / BDR",
  outros: "Global",
};

export type PickerFilter = "" | "favorites" | AssetClass;

export const ASSET_CLASS_FILTERS: { key: "" | AssetClass; label: string }[] = [
  { key: "", label: "Todos" },
  { key: "acao_br", label: "Ações B3" },
  { key: "fii", label: "FIIs" },
  { key: "acao_us", label: "Ações EUA" },
  { key: "reit", label: "REITs" },
  { key: "titulo", label: "Títulos e RF" },
  { key: "etf", label: "ETFs e BDRs" },
  { key: "outros", label: "Global" },
];

export function assetBadge(stock: { asset_class?: AssetClass; currency?: string }): string {
  const base = stock.asset_class ? ASSET_CLASS_BADGES[stock.asset_class] ?? "Ativo" : "Ação B3";
  return stock.currency === "USD" && !base.includes("EUA") ? `${base} · USD` : base;
}

/** Lowercase, accent-free text for matching; "Petróleo" and "petroleo" compare equal. */
export const normalizeSearch = (value: string) => value.normalize("NFD").replace(combiningMarks, "").toLocaleLowerCase("pt-BR");

type Sortable = { ticker: string; company: string; sector: string; liquidity: number | null; asset_class?: AssetClass; currency?: string };
type StockSort = "liquidity" | "ticker" | "company" | "sector";

/** One collator per comparison mode; rebuilding it inside `localeCompare` dominated list sorting. */
const ptBr = new Intl.Collator("pt-BR");
const ptBrBase = new Intl.Collator("pt-BR", { sensitivity: "base" });

const byTicker = (a: Sortable, b: Sortable) => ptBr.compare(a.ticker, b.ticker);
const byLiquidity = (a: Sortable, b: Sortable) => (a.liquidity === null ? 1 : 0) - (b.liquidity === null ? 1 : 0) || (b.liquidity ?? 0) - (a.liquidity ?? 0) || byTicker(a, b);
const emptyLast = (a: string, b: string) => (a ? 0 : 1) - (b ? 0 : 1);
const stockComparators: Record<StockSort, (a: Sortable, b: Sortable) => number> = {
  liquidity: byLiquidity,
  ticker: byTicker,
  company: (a, b) => emptyLast(a.company, b.company) || ptBrBase.compare(a.company, b.company) || byTicker(a, b),
  sector: (a, b) => emptyLast(a.sector, b.sector) || ptBr.compare(a.sector, b.sector) || byLiquidity(a, b),
};

/** Returns a new array ordered by the chosen mode; ties always fall back to ticker order. */
export function sortStocks<T extends Sortable>(stocks: T[], sort: StockSort): T[] {
  return [...stocks].sort(stockComparators[sort]);
}

/** Normalized form of a stock, kept per object so every keystroke reuses the previous pass. */
type SearchEntry = { ticker: string; company: string; words: string[]; sector: string; badge: string };
const searchEntries = new WeakMap<Searchable, SearchEntry>();

function searchEntry(stock: Searchable): SearchEntry {
  let entry = searchEntries.get(stock);
  if (!entry) {
    const company = normalizeSearch(stock.company ?? "");
    entry = { ticker: normalizeSearch(stock.ticker), company, words: company.split(wordSeparator), sector: normalizeSearch(stock.sector ?? ""), badge: normalizeSearch(stock.asset_class ? ASSET_CLASS_BADGES[stock.asset_class] ?? "" : "") };
    searchEntries.set(stock, entry);
  }
  return entry;
}

/**
 * Ranks stocks for a typed query: exact ticker, ticker prefix, company prefix, company word,
 * company substring, then sector or asset class. Without a query the input order is kept.
 */
export function rankStocks<T extends Searchable>(stocks: T[], query: string, limit: number): { items: T[]; total: number } {
  const needle = normalizeSearch(query.trim());
  if (!needle) return { items: stocks.slice(0, limit), total: stocks.length };
  const category = /^(acao|acoes) americanas?$/.test(needle) ? "acao_us"
    : needle === "fiis" ? "fii" : needle === "etfs" ? "etf" : needle === "reits" ? "reit" : undefined;
  const ranked: { stock: T; rank: number }[] = [];
  for (const stock of stocks) {
    const entry = searchEntry(stock);
    const rank = entry.ticker === needle ? 0 : entry.ticker.startsWith(needle) ? 1 : entry.company.startsWith(needle) ? 2
      : entry.words.some(word => word.startsWith(needle)) ? 3 : entry.company.includes(needle) ? 4
      : (category !== undefined && stock.asset_class === category) || entry.sector.includes(needle) || entry.badge.includes(needle) ? 5 : -1;
    if (rank >= 0) ranked.push({ stock, rank });
  }
  ranked.sort((a, b) => a.rank - b.rank);
  return { items: ranked.slice(0, limit).map(item => item.stock), total: ranked.length };
}

const validCustomPattern = /^\^?[A-Z0-9][A-Z0-9.\-=+]{0,23}$/;

export function synthesizeCustomCandidate(rawQuery: string): Omit<Sortable, "liquidity"> | null {
  const cleaned = rawQuery.trim().toUpperCase().replace(/\.SA$/, "").replace(/,/g, ".");
  if (!cleaned || cleaned.length > 24) return null;
  const compact = cleaned.replace(/\s+/g, "");
  const cdiMatch = compact.match(/^(?:(CDB|LCI|LCA|CRI|CRA|DEB|RDB|LC)-?)?(\d{2,3}(?:\.\d+)?)%?CDI$/);
  if (cdiMatch) {
    const prefix = cdiMatch[1] || "CDB";
    const pct = cdiMatch[2];
    const ticker = `${prefix}-${pct}CDI`;
    return { ticker, company: `${prefix} (${pct}% do CDI)`, sector: "Renda Fixa · Pós-fixado (CDI)", asset_class: "titulo", currency: "BRL" };
  }
  const ipcaMatch = compact.match(/^(?:(DEB|CRI|CRA|TESOURO)-?)?IPCA\+(\d{1,2}(?:\.\d+)?)%?$/);
  if (ipcaMatch) {
    const rate = ipcaMatch[2];
    const ticker = `IPCA+${rate}`;
    return { ticker, company: `Renda Fixa (IPCA + ${rate.replace(".", ",")}% a.a.)`, sector: "Renda Fixa · Inflação (IPCA+)", asset_class: "titulo", currency: "BRL" };
  }
  const preMatch = compact.match(/^(?:PRE|PREFIXADO|LTN)-?(\d{1,2}(?:\.\d+)?)%?$/);
  if (preMatch) {
    const rate = preMatch[1];
    const ticker = `PRE-${rate}`;
    return { ticker, company: `Renda Fixa Prefixada (${rate.replace(".", ",")}% a.a.)`, sector: "Renda Fixa · Prefixado", asset_class: "titulo", currency: "BRL" };
  }
  if (!validCustomPattern.test(compact)) return null;
  const isB3 = /^[A-Z]{4}(?:3|4|5|6|11|31|32|33|34|35|39)$/.test(compact);
  const isFii = isB3 && compact.endsWith("11");
  const marketOnly = compact.startsWith("^") || /(?:=F|=X|-USD)$/.test(compact);
  return {
    ticker: compact,
    company: compact,
    sector: isFii ? "FII · Fundo Imobiliário B3" : isB3 ? "Ações / BDR B3" : "Ativo Global (Yahoo Finance)",
    asset_class: isFii ? "fii" : isB3 ? "acao_br" : marketOnly ? "outros" : "acao_us",
    currency: isB3 || ["^BVSP","BRL=X","USDBRL=X"].includes(compact) ? "BRL" : "USD",
  };
}

function matchesPickerFilter(stock: { ticker: string; asset_class?: AssetClass }, filter: PickerFilter, watchlistSet: ReadonlySet<string>): boolean {
  if (!filter) return true;
  if (filter === "favorites") return watchlistSet.has(stock.ticker);
  return (stock.asset_class ?? "acao_br") === filter;
}

/**
 * Filters and ranks the full matching universe without premature truncation so callers can paginate cleanly.
 */
export function filterAndRankStocks<T extends Sortable>(
  ordered: readonly T[],
  query: string,
  filter: PickerFilter,
  watchlist: readonly string[],
  remote: readonly T[] = [],
): T[] {
  const watchlistSet = new Set(watchlist);
  const filtered = ordered.filter(stock => matchesPickerFilter(stock, filter, watchlistSet));
  const trimmed = query.trim();
  const pool = trimmed || filter === "favorites"
    ? filtered
    : [...filtered.filter(stock => watchlistSet.has(stock.ticker)), ...filtered.filter(stock => !watchlistSet.has(stock.ticker))];

  const ranked = rankStocks(pool, trimmed, pool.length).items;
  const seen = new Set(ranked.map(item => item.ticker));
  const merged = [...ranked];

  for (const item of remote) {
    if (!seen.has(item.ticker) && matchesPickerFilter(item, filter, watchlistSet)) {
      seen.add(item.ticker);
      merged.push(item);
    }
  }

  if (trimmed && !/[,;\n\r\s]/.test(trimmed) && filter !== "favorites") {
    const custom = synthesizeCustomCandidate(trimmed);
    if (custom && !seen.has(custom.ticker) && matchesPickerFilter(custom, filter, watchlistSet)) {
      merged.push({ ...custom, liquidity: null } as T);
    }
  }

  return merged;
}

export type PageSlice<T> = {
  items: T[];
  page: number;
  totalPages: number;
  total: number;
  startIndex: number;
};

export function paginateItems<T>(items: readonly T[], page: number, pageSize: number): PageSlice<T> {
  const size = Math.max(1, pageSize);
  const total = items.length;
  const totalPages = Math.max(1, Math.ceil(total / size));
  const safePage = Math.max(1, Math.min(Math.floor(page) || 1, totalPages));
  const startIndex = (safePage - 1) * size;
  return {
    items: items.slice(startIndex, startIndex + size),
    page: safePage,
    totalPages,
    total,
    startIndex,
  };
}

export function clampActiveIndex(active: number, count: number): number {
  if (count <= 0 || active < 0) return -1;
  return Math.min(active, count - 1);
}

export type BatchParseResult<T extends Sortable> = {
  allTickers: string[];
  alreadySelected: string[];
  addable: T[];
  truncatedCount: number;
};

const strictTickerToken = /^(?:[A-Z]{4}(?:3|4|5|6|11|31|32|33|34|35|39)|(?:CDB|LCI|LCA|CRI|CRA|DEB|RDB|LC)-?\d{2,3}(?:\.\d+)?%?CDI|(?:DEB|CRI|CRA|TESOURO)?-?IPCA\+\d{1,2}(?:\.\d+)?%?|(?:PRE|PREFIXADO|LTN)-?\d{1,2}(?:\.\d+)?%?|\^[A-Z0-9.\-=+]{1,20}|[A-Z0-9.\-]{1,16}(?:=F|=X|-USD))$/;

/**
 * Parses comma-, semicolon-, newline-, or space-separated multi-ticker input.
 * Space-only input requires every token to match a known universe ticker or strict ticker syntax
 * so multi-word company searches (e.g. "Banco do Brasil") are never misread as batch tickers.
 */
export function parseBatchTickers<T extends Sortable>(
  rawQuery: string,
  universe: readonly T[],
  selection: readonly string[],
  maxSelection: number,
): BatchParseResult<T> | null {
  const trimmed = rawQuery.trim();
  if (!trimmed) return null;
  const hasExplicitDelimiter = /[,;\n\r]/.test(trimmed);
  const rawTokens = trimmed.split(/[,;\n\r\s]+/).filter(Boolean);
  if (rawTokens.length < 2) return null;

  const byTicker = new Map<string, T>();
  for (const stock of universe) {
    byTicker.set(stock.ticker.toUpperCase(), stock);
  }

  const seen = new Set<string>();
  const resolved: T[] = [];

  for (const token of rawTokens) {
    const cleaned = token.trim().toUpperCase().replace(/\.SA$/, "");
    if (!cleaned) continue;
    const known = byTicker.get(cleaned);
    if (known) {
      if (!seen.has(known.ticker)) {
        seen.add(known.ticker);
        resolved.push(known);
      }
      continue;
    }
    if (!hasExplicitDelimiter && !strictTickerToken.test(cleaned)) {
      return null;
    }
    const candidate = synthesizeCustomCandidate(cleaned);
    if (!candidate) return null;
    if (!seen.has(candidate.ticker)) {
      seen.add(candidate.ticker);
      resolved.push({ ...candidate, liquidity: null } as T);
    }
  }

  if (resolved.length < 2) return null;

  const selectedSet = new Set(selection);
  const alreadySelected: string[] = [];
  const candidates: T[] = [];
  for (const stock of resolved) {
    if (selectedSet.has(stock.ticker)) alreadySelected.push(stock.ticker);
    else candidates.push(stock);
  }

  const capacity = Math.max(0, maxSelection - selection.length);
  const addable = candidates.slice(0, capacity);
  return {
    allTickers: resolved.map(s => s.ticker),
    alreadySelected,
    addable,
    truncatedCount: Math.max(0, candidates.length - addable.length),
  };
}
