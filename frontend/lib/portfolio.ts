import type { PlotFigure } from "../components/Chart";

export type Strategy = "min_volatility" | "markowitz" | "hrp" | "manual";
export type Signal = "positive" | "negative" | "warning" | "neutral" | "info";
export const strategies: { value: Strategy; label: string; description: string }[] = [
  { value: "min_volatility", label: "Mínima volatilidade", description: "Busca a combinação com a menor oscilação estimada." },
  { value: "markowitz", label: "Markowitz (média-variância)", description: "Equilibra o retorno estimado e o risco. Você pode ajustar a diversificação." },
  { value: "hrp", label: "Paridade de risco (HRP)", description: "Agrupa ações que tendem a oscilar juntas para distribuir o risco." },
  { value: "manual", label: "Alocação manual", description: "Calcula os pesos pelo valor de mercado das quantidades informadas." },
];
export interface PortfolioInputs {
  strategy: Strategy; capital: number; lookback_days: number;
  manual_shares: Record<string, number>; gamma: number;
}
export interface Sample { count: number; start: string; end: string }
export interface StressResult {
  rows: { crisis: string; period: string; portfolio: number; benchmark: number | null; difference_pp: number | null }[];
  warnings: string[]; gaps: Record<string, Record<string, string>>; chart: PlotFigure | null; history_start: string;
}
export interface PortfolioResult {
  id: string; portfolio_id: string; revision: number; saved: boolean; save_requested?: boolean;
  strategy: Strategy; mode: string; allocation_label: string; capital: number; lookback_days: number; tickers: string[];
  weights: { ticker: string; weight: number }[];
  sample: Sample & { selected_count: number; zero_excluded: boolean };
  comparison_sample: Sample | null;
  source: { adjusted_prices: string; trade_quotes: string; selic_source: string; selic_daily: number; selic_annual: number; historical_rf: string };
  trade_suggestions: { ticker: string; price: number | null; quote_date: string | null; shares: number | null; effective_value: number | null; suggested_value: number; suggested_weight: number; effective_weight: number | null }[];
  trade_totals: { allocated: number; cash: number; efficiency: number } | null;
  metrics: Record<string, number | null>; metric_status: Record<string, string>;
  metric_signal: Record<string, Signal>; metric_help: Record<string, string>;
  inputs: { strategy: Strategy; capital: number; lookback_days: number; gamma: number; manual_shares: Record<string, number> };
  restored?: boolean;
  monthly_returns: (Record<string, number | null> & { year: number })[];
  benchmark_available: boolean;
  charts: Record<string, PlotFigure>;
  warnings: string[];
  health: { score: number | null; coverage: number; label: string; diagnostics: { text: string; status: Signal }[] } | null;
  stress: StressResult | null;
  regime: { label: string; portfolio: number; benchmark: number; difference_pp: number; volatility: number; advice: string } | null;
  concentration: { hhi: number; effective_assets: number; selected_assets: number; largest_weight: number; level: string; diagnosis: string; diagnostic_status: Signal; largest_status: string; largest_signal: Signal } | null;
  asset_drawdowns: { ticker: string; max_drawdown: number; date: string }[];
}
export function period(sample: Sample): string {
  const format = (value: string) => value.split("-").reverse().join("/");
  return `${format(sample.start)} a ${format(sample.end)}`;
}
export function handoffTickers(raw: string, universe: Set<string>): string[] {
  return [...new Set(raw.split(",").map(value => value.trim().toUpperCase().replace(/\.SA$/, "")).filter(value => universe.has(value)))].slice(0, 20);
}
