/** A sector bucket arrives already sized by the active metric (liquidity or equal weight). */
export type SectorStock = {
  ticker: string;
  company: string;
  value: number;
  change: number | null;
  liquidity: number | null;
};

export type RankedSector = {
  sector: string;
  count: number;
  totalValue: number;
  /** Fraction of the combined value of every sector, in 0..1. */
  share: number;
  /** Value-weighted average of the non-null changes, or null when the sector has no change at all. */
  weightedChange: number | null;
  /** Up to three highest-value tickers in the sector. */
  topTickers: string[];
  /** False only for the unclassified bucket, which must never be treated as a real sector. */
  known: boolean;
};

export const UNKNOWN_SECTOR = "Setor não informado";

const byValue = (a: SectorStock, b: SectorStock) => b.value - a.value || a.ticker.localeCompare(b.ticker, "pt-BR");

const sectorWeight = (stock: SectorStock) => (Number.isFinite(stock.value) && stock.value > 0 ? stock.value : 0);

/** Aggregates the treemap's sector buckets into a descending ranking by total weight. */
export function rankSectors(sectors: ReadonlyMap<string, readonly SectorStock[]>): RankedSector[] {
  const rows = [...sectors].map(([sector, stocks]) => {
    const totalValue = stocks.reduce((sum, stock) => sum + sectorWeight(stock), 0);
    let weighted = 0;
    let weight = 0;
    for (const stock of stocks) {
      if (stock.change === null || !Number.isFinite(stock.change)) continue;
      const stockWeight = sectorWeight(stock);
      if (!(stockWeight > 0)) continue;
      weighted += stock.change * stockWeight;
      weight += stockWeight;
    }
    return {
      sector,
      count: stocks.length,
      totalValue,
      weightedChange: weight > 0 ? weighted / weight : null,
      topTickers: [...stocks].sort(byValue).slice(0, 3).map(stock => stock.ticker),
      known: sector !== UNKNOWN_SECTOR,
    };
  });
  const total = rows.reduce((sum, row) => sum + row.totalValue, 0);
  return rows
    .map(row => ({ ...row, share: total > 0 ? row.totalValue / total : 0 }))
    .sort((a, b) => b.totalValue - a.totalValue || a.sector.localeCompare(b.sector, "pt-BR"));
}
