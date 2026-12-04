import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  buildHurdleMetrics,
  DEFAULT_HURDLE_PARAMS,
  describeAppliedRegime,
  describeHurdleParams,
  hurdleParamsKey,
} from "./hurdle.ts";

function makeResponse(overrides = {}) {
  return {
    metrics: {
      total_return: { value: 0.18, unit: "fraction" },
      cagr: { value: 0.086, unit: "fraction" },
      volatility: { value: 0.14, unit: "fraction" },
      hurdle_total_return: { value: 0.11, unit: "fraction" },
      hurdle_cagr: { value: 0.054, unit: "fraction" },
      excess_return: { value: 0.07, unit: "fraction" },
      excess_cagr: { value: 0.032, unit: "fraction" },
      excess_sharpe: { value: 0.23, unit: "ratio" },
      effective_tax_rate: { value: 0.15, unit: "fraction" },
      tax_drag_pp: { value: 2.7, unit: "pp" },
      ...overrides.metrics,
    },
    asset_breakdown: [],
    assumptions: [],
    warnings: [],
    chart: { data: [], layout: { title: { text: "Riqueza acumulada base 100 — nominal, líquida de IR" } } },
    regime: {
      base_currency: "BRL",
      hurdle: "CDI",
      hurdle_label: "CDI",
      hurdle_kind: "nominal",
      tax_profile: "BR_PF",
      tax_profile_label: "Brasil PF",
      real_return: false,
      net_of_tax: true,
      holding_days: 730,
      observations: 504,
      inflation_source: null,
      ...overrides.regime,
    },
    hurdle: {
      key: "CDI",
      label: "CDI",
      source: "BCB SGS 12 (CDI diário)",
      total_return_gross: 0.13,
      total_return_net: 0.11,
      tax_applied: true,
      ...overrides.hurdle,
    },
    sample: { start: "2024-01-02", end: "2025-12-30", observations: 504 },
    tax: { gross_return: 0.207, tax_amount: 0.027, fx_drag: 0, total_drag: 0.027, net_return: 0.18 },
  };
}

describe("hurdle helpers", () => {
  it("matches backend/hurdle.py default parameters", () => {
    assert.deepEqual(DEFAULT_HURDLE_PARAMS, {
      hurdle: "CDI",
      tax_profile: "BR_PF",
      real_return: false,
      net_of_tax: true,
    });
  });

  it("changes params key whenever any control changes", () => {
    const base = hurdleParamsKey(DEFAULT_HURDLE_PARAMS);
    assert.notEqual(base, hurdleParamsKey({ ...DEFAULT_HURDLE_PARAMS, hurdle: "IPCA_PLUS_6" }));
    assert.notEqual(base, hurdleParamsKey({ ...DEFAULT_HURDLE_PARAMS, tax_profile: "US_TAXABLE" }));
    assert.notEqual(base, hurdleParamsKey({ ...DEFAULT_HURDLE_PARAMS, real_return: true }));
    assert.notEqual(base, hurdleParamsKey({ ...DEFAULT_HURDLE_PARAMS, net_of_tax: false }));
  });

  it("describes applied regime and draft params accurately", () => {
    const response = makeResponse({
      regime: { real_return: true, net_of_tax: false, hurdle_label: "IPCA + 6%", tax_profile_label: "Brasil PF" },
    });
    assert.equal(describeAppliedRegime(response.regime), "IPCA + 6% · retorno real (IPCA) · bruto de IR · Brasil PF");
    assert.equal(
      describeHurdleParams({ hurdle: "IPCA_PLUS_6", tax_profile: "BR_PF", real_return: true, net_of_tax: false }),
      "IPCA + 6% · retorno real (IPCA) · bruto de IR · Brasil PF",
    );
  });

  it("builds accurate labels and units for nominal net CDI", () => {
    const metrics = buildHurdleMetrics(makeResponse());
    assert.equal(metrics[0].label, "Retorno total (nominal líquido)");
    assert.equal(metrics[0].unit, "fraction");
    assert.equal(metrics[1].label, "CAGR (nominal líquido)");
    assert.equal(metrics[2].label, "Hurdle · CDI (nominal líquido)");
    assert.equal(metrics[7].label, "IR efetivo sobre o ganho");
    assert.equal(metrics[8].label, "Custo tributário (p.p.)");
    assert.equal(metrics[8].unit, "number");
    assert.equal(metrics[8].value, 2.7);
    assert.equal(metrics[9].label, "Volatilidade anualizada");
  });

  it("marks tax metrics as estimated reference when gross of tax", () => {
    const metrics = buildHurdleMetrics(
      makeResponse({
        regime: { real_return: true, net_of_tax: false },
        hurdle: { tax_applied: false },
      }),
    );
    assert.equal(metrics[0].label, "Retorno total (real bruto)");
    assert.equal(metrics[1].label, "CAGR (real bruto)");
    assert.equal(metrics[2].label, "Hurdle · CDI (real bruto)");
    assert.equal(metrics[7].label, "IR efetivo estimado");
    assert.match(metrics[7].help ?? "", /não descontado no modo bruto/);
    assert.equal(metrics[8].label, "Custo tributário estimado (p.p.)");
    assert.equal(metrics[9].label, "Volatilidade real anualizada");
  });

  it("labels untaxed external hurdles (SOFR) as bruto even when portfolio is net", () => {
    const metrics = buildHurdleMetrics(
      makeResponse({
        regime: { hurdle: "SOFR", hurdle_label: "SOFR", real_return: false, net_of_tax: true, tax_profile: "BR_PF" },
        hurdle: { key: "SOFR", label: "SOFR", source: "FRED SOFR (diário)", tax_applied: false },
      }),
    );
    assert.equal(metrics[0].label, "Retorno total (nominal líquido)");
    assert.equal(metrics[2].label, "Hurdle · SOFR (nominal bruto)");
  });

  it("labels exempt tax profile as isento and preserves null values", () => {
    const metrics = buildHurdleMetrics(
      makeResponse({
        regime: { tax_profile: "NONE", tax_profile_label: "Isento", real_return: true, net_of_tax: true },
        metrics: { total_return: { value: null, unit: "fraction" } },
      }),
    );
    assert.equal(metrics[0].label, "Retorno total (real isento)");
    assert.equal(metrics[0].value, null);
    assert.equal(metrics[2].label, "Hurdle · CDI (real isento)");
  });
});
