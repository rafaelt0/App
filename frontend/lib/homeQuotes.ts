export type MonitorQuote = {
  price: number;
  change: number | null;
  currency?: string | null;
  digits?: number;
  as_of?: string | null;
  source?: string;
  unit?: "money" | "percent";
  change_unit?: "fraction" | "pp" | null;
  note?: string | null;
};

export type QuotePayload = {
  quotes: Record<string, MonitorQuote>;
  unquoted: string[];
  missing: string[];
};

/** Keeps only quotes with a finite price so partial provider answers never render empty cells as quotes. */
export function normalizeQuotes(data: {
  quotes?: Record<string, MonitorQuote>;
  unquoted?: string[];
  missing?: string[];
}): QuotePayload {
  const quotes: Record<string, MonitorQuote> = {};
  for (const [ticker, quote] of Object.entries<MonitorQuote>(data.quotes ?? {})) {
    if (!quote || typeof quote.price !== "number" || !Number.isFinite(quote.price)) continue;
    quotes[ticker] = {
      ...quote,
      unit: quote.unit === "percent" ? "percent" : "money",
      change: typeof quote.change === "number" && Number.isFinite(quote.change) ? quote.change : null,
      change_unit: quote.change_unit === "pp" ? "pp" : quote.change_unit === "fraction" ? "fraction" : null,
    };
  }
  return { quotes, unquoted: data.unquoted ?? [], missing: data.missing ?? [] };
}

/** False when missing tickers indicate a Yahoo/provider failure rather than an isolated delisted symbol. */
export function shouldCacheQuickQuotes(payload: QuotePayload, requestedCount: number): boolean {
  const quoteList = Object.values(payload.quotes);
  if (quoteList.length === 0 && payload.unquoted.length === 0) return false;
  if (payload.missing.length === 0) return true;
  const hasYahooQuote = quoteList.some(
    quote => (quote.unit ?? "money") === "money" && (!quote.source || quote.source === "Yahoo Finance"),
  );
  if (!hasYahooQuote) return false;
  return payload.missing.length * 2 < Math.max(1, requestedCount);
}

/** True when every market-quotable starter in the active asset class is missing from the quote book. */
export function classQuotesUnavailable(
  tickers: readonly string[],
  quotes: Record<string, MonitorQuote>,
  unquoted: ReadonlySet<string>,
  missing: ReadonlySet<string>,
): boolean {
  const quotable = tickers.filter(ticker => !unquoted.has(ticker));
  if (quotable.length === 0) return false;
  return quotable.every(ticker => quotes[ticker] === undefined) && quotable.some(ticker => missing.has(ticker));
}
