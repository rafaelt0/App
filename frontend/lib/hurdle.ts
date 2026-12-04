import type { PlotFigure } from "../components/Chart";
import type { Metric } from "../components/ui";

export type UnitMetric = { value: number | null; unit: "fraction" | "pp" | "ratio" };

export type AssetTaxRow = {
  ticker: string;
  asset_class: string;
  asset_class_label: string;
  tax_category: string;
  currency: string;
  tax_rule: string;
  tax_rule_label: string;
  applied_rate: number;
  weight: number;
  gross_return: number;
  taxable_gain: number;
  tax_amount: number;
  fx_drag_amount: number;
  total_drag: number;
};

export type HurdleKey = "CDI" | "IPCA_PLUS_6" | "SOFR" | "US_CPI";
export type TaxProfileKey = "BR_PF" | "US_TAXABLE" | "NONE";

export type HurdleParams = {
  hurdle: HurdleKey;
  tax_profile: TaxProfileKey;
  real_return: boolean;
  net_of_tax: boolean;
};

export type HurdleResponse = {
  metrics: Record<string, UnitMetric>;
  asset_breakdown: AssetTaxRow[];
  assumptions: string[];
  warnings: string[];
  chart: PlotFigure;
  regime: {
    base_currency: string;
    hurdle: string;
    hurdle_label: string;
    hurdle_kind: string;
    tax_profile: string;
    tax_profile_label: string;
    real_return: boolean;
    net_of_tax: boolean;
    holding_days: number;
    observations: number;
    inflation_source: string | null;
  };
  hurdle: {
    key: string;
    label: string;
    source: string;
    total_return_gross: number | null;
    total_return_net: number | null;
    tax_applied?: boolean;
  };
  sample: { start: string; end: string; observations: number };
  tax: { gross_return: number; tax_amount: number; fx_drag: number; total_drag: number; net_return: number };
};

export const DEFAULT_HURDLE_PARAMS: HurdleParams = {
  hurdle: "CDI",
  tax_profile: "BR_PF",
  real_return: false,
  net_of_tax: true,
};

export const HURDLE_OPTIONS: readonly { value: HurdleKey; label: string }[] = [
  { value: "CDI", label: "CDI" },
  { value: "IPCA_PLUS_6", label: "IPCA + 6%" },
  { value: "SOFR", label: "SOFR" },
  { value: "US_CPI", label: "CPI EUA" },
];

export const TAX_PROFILE_OPTIONS: readonly { value: TaxProfileKey; label: string }[] = [
  { value: "BR_PF", label: "Brasil PF" },
  { value: "US_TAXABLE", label: "EUA Tributável" },
  { value: "NONE", label: "Isento" },
];

export function hurdleParamsKey(params: HurdleParams): string {
  return JSON.stringify([params.hurdle, params.tax_profile, params.real_return, params.net_of_tax]);
}

export function hurdleOptionLabel(key: HurdleKey): string {
  return HURDLE_OPTIONS.find(option => option.value === key)?.label ?? key;
}

export function taxProfileOptionLabel(key: TaxProfileKey): string {
  return TAX_PROFILE_OPTIONS.find(option => option.value === key)?.label ?? key;
}

export function describeHurdleParams(params: HurdleParams): string {
  return [
    hurdleOptionLabel(params.hurdle),
    params.real_return ? "retorno real (IPCA)" : "retorno nominal",
    params.net_of_tax ? "líquido de IR" : "bruto de IR",
    taxProfileOptionLabel(params.tax_profile),
  ].join(" · ");
}

/** Describes the applied server regime (never derived from unsubmitted draft controls). */
export function describeAppliedRegime(regime: HurdleResponse["regime"]): string {
  return [
    regime.hurdle_label,
    regime.real_return ? "retorno real (IPCA)" : "retorno nominal",
    regime.net_of_tax ? "líquido de IR" : "bruto de IR",
    regime.tax_profile_label,
  ].join(" · ");
}

export function metricValue(items: Record<string, UnitMetric>, key: string): number | null {
  const value = items[key]?.value;
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/**
 * Builds metric tiles strictly from the applied server response so labels always
 * match the calculated nominal/real and gross/net regime.
 */
export function buildHurdleMetrics(result: HurdleResponse): Metric[] {
  const isReal = result.regime.real_return;
  const isNet = result.regime.net_of_tax;
  const isExempt = result.regime.tax_profile === "NONE";
  const baseQualifier = isReal ? "real" : "nominal";
  const portfolioTaxQualifier = !isNet ? "bruto" : isExempt ? "isento" : "líquido";
  const portfolioRegime = `${baseQualifier} ${portfolioTaxQualifier}`;

  const hurdleTaxApplied = result.hurdle.tax_applied ?? (isNet && (result.regime.hurdle === "CDI" || result.regime.hurdle === "IPCA_PLUS_6"));
  const hurdleTaxQualifier = !hurdleTaxApplied ? "bruto" : isExempt ? "isento" : "líquido";
  const hurdleRegime = `${baseQualifier} ${hurdleTaxQualifier}`;
  const hurdleLabel = result.regime.hurdle_label;

  const totalReturnHelp = isReal
    ? isNet
      ? "Retorno acumulado do portfólio deflacionado pelo IPCA e líquido de IR estimado."
      : "Retorno acumulado do portfólio deflacionado pelo IPCA, bruto de IR."
    : isNet
      ? "Retorno nominal acumulado do portfólio, líquido de IR estimado."
      : "Retorno nominal acumulado do portfólio, bruto de IR.";

  return [
    {
      label: `Retorno total (${portfolioRegime})`,
      value: metricValue(result.metrics, "total_return"),
      unit: "fraction",
      digits: 2,
      signed: true,
      help: totalReturnHelp,
    },
    {
      label: `CAGR (${portfolioRegime})`,
      value: metricValue(result.metrics, "cagr"),
      unit: "fraction",
      digits: 2,
      signed: true,
      help: "Retorno composto anualizado (base 252 dias úteis) no mesmo regime.",
    },
    {
      label: `Hurdle · ${hurdleLabel} (${hurdleRegime})`,
      value: metricValue(result.metrics, "hurdle_total_return"),
      unit: "fraction",
      digits: 2,
      signed: true,
      help: result.hurdle.source,
    },
    {
      label: "CAGR do hurdle",
      value: metricValue(result.metrics, "hurdle_cagr"),
      unit: "fraction",
      digits: 2,
      signed: true,
    },
    {
      label: "Excesso de retorno",
      value: metricValue(result.metrics, "excess_return"),
      unit: "fraction",
      digits: 2,
      signed: true,
      help: "Retorno total do portfólio menos o retorno do hurdle no período.",
    },
    {
      label: "Excesso anualizado",
      value: metricValue(result.metrics, "excess_cagr"),
      unit: "fraction",
      digits: 2,
      signed: true,
    },
    {
      label: "Sharpe do excesso",
      value: metricValue(result.metrics, "excess_sharpe"),
      unit: "ratio",
      digits: 2,
      signed: true,
      help: "Excesso anualizado dividido pela volatilidade anualizada do portfólio.",
    },
    {
      label: isNet ? "IR efetivo sobre o ganho" : "IR efetivo estimado",
      value: metricValue(result.metrics, "effective_tax_rate"),
      unit: "fraction",
      digits: 1,
      help: isNet
        ? "Parcela do ganho positivo consumida pelo IR estimado."
        : "Referência do regime tributário; não descontado no modo bruto.",
    },
    {
      label: isNet ? "Custo tributário (p.p.)" : "Custo tributário estimado (p.p.)",
      value: metricValue(result.metrics, "tax_drag_pp"),
      unit: "number",
      digits: 2,
      help: isNet
        ? "IR estimado mais custo cambial/IOF, em pontos percentuais do período."
        : "IR e câmbio/IOF de referência em p.p.; não descontados no modo bruto.",
    },
    {
      label: isReal ? "Volatilidade real anualizada" : "Volatilidade anualizada",
      value: metricValue(result.metrics, "volatility"),
      unit: "fraction",
      digits: 2,
    },
  ];
}
