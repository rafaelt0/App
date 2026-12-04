"use client";

import { useEffect, useRef, useState } from "react";
import Chart from "./Chart";
import { Idle, Loading, Metrics, Notice, Table, type Column } from "./ui";
import { api } from "../lib/api";
import {
  buildHurdleMetrics,
  DEFAULT_HURDLE_PARAMS,
  describeAppliedRegime,
  describeHurdleParams,
  HURDLE_OPTIONS,
  hurdleOptionLabel,
  hurdleParamsKey,
  TAX_PROFILE_OPTIONS,
  type HurdleKey,
  type HurdleParams,
  type HurdleResponse,
  type TaxProfileKey,
} from "../lib/hurdle";

const columns: Column[] = [
  { key: "ticker", label: "Ativo" },
  { key: "asset_class_label", label: "Classe" },
  { key: "tax_rule_label", label: "Regra tributária" },
  { key: "weight", label: "Peso", unit: "fraction", digits: 1 },
  { key: "applied_rate", label: "Alíquota", unit: "fraction", digits: 1 },
  { key: "gross_return", label: "Retorno bruto no período", unit: "fraction", digits: 2, signed: true },
  { key: "tax_amount", label: "IR estimado", unit: "fraction", digits: 2 },
  { key: "total_drag", label: "Custo total", unit: "fraction", digits: 2 },
];

/** After-tax and real-return hurdle comparison for the owned portfolio. */
export default function HurdlePanel({ revision, portfolioId }: { revision: number; portfolioId: string }) {
  const [draft, setDraft] = useState<HurdleParams>(DEFAULT_HURDLE_PARAMS);
  const [applied, setApplied] = useState<{ key: string; result: HurdleResponse } | null>(null);
  const [pendingParams, setPendingParams] = useState<HurdleParams | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const requestGen = useRef(0);
  const currentPortfolio = useRef(`${revision}:${portfolioId}`);
  currentPortfolio.current = `${revision}:${portfolioId}`;

  useEffect(() => {
    requestGen.current += 1;
    setApplied(null);
    setPendingParams(null);
    setBusy(false);
    setError(null);
    return () => {
      requestGen.current += 1;
    };
  }, [portfolioId, revision]);

  function updateDraft(patch: Partial<HurdleParams>) {
    setDraft(previous => ({ ...previous, ...patch }));
    setError(null);
  }

  async function runCompare(params: HurdleParams = draft) {
    if (!portfolioId || busy) return;
    const generation = ++requestGen.current;
    const portfolioKey = `${revision}:${portfolioId}`;
    const submittedKey = hurdleParamsKey(params);
    setBusy(true);
    setPendingParams(params);
    setError(null);
    try {
      const value = await api<HurdleResponse>("/api/portfolio/hurdle", {
        revision,
        portfolio_id: portfolioId,
        real_return: params.real_return,
        net_of_tax: params.net_of_tax,
        hurdle: params.hurdle,
        tax_profile: params.tax_profile,
      });
      if (generation !== requestGen.current || portfolioKey !== currentPortfolio.current) return;
      setApplied({ key: submittedKey, result: value });
    } catch (reason: unknown) {
      if (generation !== requestGen.current || portfolioKey !== currentPortfolio.current) return;
      setApplied(null);
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      if (generation === requestGen.current && portfolioKey === currentPortfolio.current) {
        setBusy(false);
        setPendingParams(null);
      }
    }
  }

  const draftKey = hurdleParamsKey(draft);
  const activeResult = !busy && !error && applied && applied.key === draftKey ? applied.result : null;
  const staleApplied = !busy && !error && applied && applied.key !== draftKey ? applied.result : null;
  const metricItems = activeResult ? buildHurdleMetrics(activeResult) : [];

  return (
    <div className="hurdle-panel">
      <p className="pane-lead">
        Compare o retorno da carteira com um benchmark em base nominal ou real e com ou sem desconto de IR.
      </p>

      <div className="hurdle-toolbar">
        <label className="hurdle-field">
          Benchmark / hurdle
          <select
            disabled={busy}
            value={draft.hurdle}
            onChange={event => updateDraft({ hurdle: event.target.value as HurdleKey })}
          >
            {HURDLE_OPTIONS.map(option => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </label>

        <div className="hurdle-field">
          <span className="hurdle-field-label">Base de retorno</span>
          <div className="segmented" role="group" aria-label="Base de retorno">
            <button
              type="button"
              disabled={busy}
              aria-pressed={!draft.real_return}
              onClick={() => updateDraft({ real_return: false })}
            >
              Nominal
            </button>
            <button
              type="button"
              disabled={busy}
              aria-pressed={draft.real_return}
              onClick={() => updateDraft({ real_return: true })}
            >
              Real (IPCA)
            </button>
          </div>
        </div>

        <div className="hurdle-field">
          <span className="hurdle-field-label">Tratamento de IR</span>
          <div className="segmented" role="group" aria-label="Tratamento de IR">
            <button
              type="button"
              disabled={busy}
              aria-pressed={draft.net_of_tax}
              onClick={() => updateDraft({ net_of_tax: true })}
            >
              Líquido de IR
            </button>
            <button
              type="button"
              disabled={busy}
              aria-pressed={!draft.net_of_tax}
              onClick={() => updateDraft({ net_of_tax: false })}
            >
              Bruto de IR
            </button>
          </div>
        </div>

        <label className="hurdle-field">
          Regime tributário
          <select
            disabled={busy}
            value={draft.tax_profile}
            onChange={event => updateDraft({ tax_profile: event.target.value as TaxProfileKey })}
          >
            {TAX_PROFILE_OPTIONS.map(option => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </label>

        <div className="hurdle-run">
          <button
            type="button"
            className="primary"
            disabled={busy || !portfolioId}
            onClick={() => void runCompare(draft)}
          >
            {busy ? "Comparando…" : "Comparar"}
          </button>
        </div>
      </div>

      {!draft.net_of_tax && (
        <p className="param-hint">
          No modo bruto, retorno e gráfico não descontam IR; o regime tributário segue usado apenas na tabela de IR estimado.
        </p>
      )}

      {busy && (
        <Loading>
          Comparando carteira com {hurdleOptionLabel((pendingParams ?? draft).hurdle)} ({describeHurdleParams(pendingParams ?? draft)})…
        </Loading>
      )}

      {error && (
        <Notice tone="negative">
          <p>{error}</p>
          <div className="hurdle-retry">
            <button type="button" disabled={busy} onClick={() => void runCompare(draft)}>
              Tentar novamente
            </button>
          </div>
        </Notice>
      )}

      {staleApplied && (
        <Notice tone="warning">
          Parâmetros alterados desde a última comparação ({describeAppliedRegime(staleApplied.regime)}). Clique em Comparar para atualizar o resultado.
        </Notice>
      )}

      {!busy && !error && !activeResult && !staleApplied && (
        <Idle>
          Escolha o benchmark, a base nominal ou real e o tratamento de IR e clique em Comparar.
        </Idle>
      )}

      {activeResult && (
        <>
          <p className="param-hint hurdle-applied" data-testid="hurdle-applied-summary">
            Resultado aplicado: {describeAppliedRegime(activeResult.regime)} · {activeResult.sample.start} a{" "}
            {activeResult.sample.end} ({activeResult.sample.observations} dias úteis)
          </p>
          <Metrics items={metricItems} />
          <Chart figure={activeResult.chart} height={320} />
          <Table
            columns={columns}
            rows={activeResult.asset_breakdown}
            rowKey="ticker"
            caption={
              activeResult.regime.net_of_tax
                ? "Tributação estimada por ativo (descontada no retorno líquido)"
                : "Tributação estimada por ativo (referência; não descontada no retorno bruto)"
            }
            sortable
          />
          {activeResult.warnings.length > 0 && (
            <Notice tone="warning">{activeResult.warnings.join(" ")}</Notice>
          )}
          <details className="disclosure">
            <summary>Premissas do cálculo tributário</summary>
            <ul>
              {activeResult.assumptions.map((line, index) => (
                <li key={`${index}-${line}`}>{line}</li>
              ))}
            </ul>
            {activeResult.regime.inflation_source && (
              <p className="param-hint">Inflação: {activeResult.regime.inflation_source}.</p>
            )}
          </details>
        </>
      )}
    </div>
  );
}
