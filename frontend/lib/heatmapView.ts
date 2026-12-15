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

export type HeatmapClickAction = "add_and_analyze" | "analyze" | "scroll" | "blocked";

/** Decides what a heatmap stock click does from the current selection and analysis state. */
export function heatmapClickAction(input: {
  ticker: string;
  selection: readonly string[];
  ready: boolean;
  busy: boolean;
  selecting: boolean;
  maxSelection: number;
}): HeatmapClickAction {
  if (input.selection.includes(input.ticker)) {
    return !input.ready && !input.busy && !input.selecting ? "analyze" : "scroll";
  }
  if (input.busy || input.selecting || input.selection.length >= input.maxSelection) return "blocked";
  return "add_and_analyze";
}

type LabelBlock = { ticker: string; w: number; h: number };

/** In a zoomed sector, tiles that already show their ticker are omitted from the list below. */
export function sectorDetailItems<T extends { ticker: string; value: number }>(
  laid: readonly { items: readonly LabelBlock[] }[],
  items: readonly T[],
  only: string,
): T[] {
  if (!only) return [];
  const labeled = new Set(laid.flatMap(group => group.items.filter(labelFits).map(block => block.ticker)));
  return items.filter(item => !labeled.has(item.ticker))
    .sort((a, b) => b.value - a.value || a.ticker.localeCompare(b.ticker, "pt-BR"));
}
