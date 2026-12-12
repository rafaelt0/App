import type { Stock } from "../components/AppProvider";
import { UNKNOWN_SECTOR } from "./sectorRanking.ts";

export type SizeBy = "liquidity" | "equal";
export type Block = Stock & { value: number; change: number | null };

export function heatmapView(stocks: Stock[], only: string, sizeBy: SizeBy, changeOf: (ticker: string) => number | null) {
  const sectors = new Map<string, Block[]>();
  // Membership is independent of layout. The treemap alone drops zero-area tiles.
  for (const stock of stocks) {
    const value = sizeBy === "equal" ? 1 : stock.liquidity ?? 0;
    const key = stock.sector || UNKNOWN_SECTOR;
    if (!sectors.has(key)) sectors.set(key, []);
    sectors.get(key)!.push({ ...stock, value, change: changeOf(stock.ticker) });
  }
  const names = [...sectors.keys()].sort((a, b) => a.localeCompare(b, "pt-BR"));
  const shown = only ? [[only, sectors.get(only) ?? []] as const] : [...sectors];
  const groups = shown.map(([key, items]) => ({ key, items }));
  const items = groups.flatMap(group => group.items);
  const missing = items.filter(item => item.change === null).length;
  const unsized = items.filter(item => !(item.value > 0)).length;
  return { sectors, names, groups, items, missing, unsized };
}

export function labelFits(block: { ticker: string; w: number; h: number }) {
  return block.w >= Math.max(43, block.ticker.length * 7 + 6) && block.h >= 30;
}
