"use client";

import { Icon } from "../../components/Icon";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { MAX_SELECTION, SELECTION_FULL_MESSAGE, useApp, type SelectionUpdate } from "../../components/AppProvider";
import StockPicker from "../../components/StockPicker";
import Chart from "../../components/Chart";
import { CapitalInput } from "../../components/CapitalInput";
import { Diagnostics, ExportButton, formatValue, Idle, Loading, Metrics, Notice, Pane, StaleBar, Table, useMedia } from "../../components/ui";
import { PortfolioPreview } from "../../components/Examples";
import { tickerColor } from "../../components/Shell";
import { ElapsedLoading, MonthlyReturns, runFacts, WeightList } from "../../components/PortfolioParts";
import HurdlePanel from "../../components/HurdlePanel";
import { api, ApiError } from "../../lib/api";
import { getRevisionCache, invalidateCache, setRevisionCache } from "../../lib/clientCache";
import { handoffTickers, period, strategies } from "../../lib/portfolio";
import type { PortfolioInputs, PortfolioResult, StressResult, Strategy } from "../../lib/portfolio";

/** Snapshot kept in the client cache, keyed by session revision, so returning to the page re-renders instantly. */
type PortfolioSnapshot = {
  inputs: PortfolioInputs;
  windowChoice: string;
  customDays: number;
  loadedSelection: string;
  result: PortfolioResult;
  resultKey: string;
  stressResult: StressResult | null;
  longHistory: boolean;
};

const PORTFOLIO_CACHE_KEY = "portfolio:current";
const defaultInputs: PortfolioInputs = { strategy: "min_volatility", capital: 10000, lookback_days: 730, manual_shares: {}, gamma: 1 };
/** Upstream outages are retryable; the API already words them in Portuguese. */
const retryableOutage = (cause: unknown) => cause instanceof ApiError && [502, 503, 504].includes(cause.status);
type RetryAction = "analysis" | "stress" | "quotes";

/** Thins the portfolio value series already plotted below into a sparkline for the headline tile. */
function valueTrend(result: PortfolioResult): number[] | undefined {
  const values = (result.charts.value.data[0] as { y?: unknown[] } | undefined)?.y;
  if (!Array.isArray(values)) return undefined;
  const numbers = values.filter((value): value is number => typeof value === "number");
  const step = Math.max(1, Math.ceil(numbers.length / 120));
  return numbers.filter((_, index) => index % step === 0 || index === numbers.length - 1);
}

/** Mirrors the API limits in backend/portfolio.py so invalid edits never reach the server. */
function withinLimits(inputs: PortfolioInputs, selection: readonly string[], shareStep: (ticker: string) => number): boolean {
  return inputs.capital >= 100 && inputs.capital <= 1000000 && inputs.lookback_days >= 60 && inputs.lookback_days <= 5000 && inputs.gamma >= 0 && inputs.gamma <= 3 && selection.every(ticker => {
    const quantity = inputs.manual_shares[ticker] ?? 0;
    return Number.isFinite(quantity) && quantity >= 0 && (
      shareStep(ticker) === 1 ? Number.isInteger(quantity) : Number(quantity.toFixed(2)) === quantity
    );
  });
}

function hasManualShares(inputs: PortfolioInputs, selection: readonly string[], supportsShares: (ticker: string) => boolean): boolean {
  return inputs.strategy !== "manual" || selection.some(ticker => supportsShares(ticker) && (inputs.manual_shares[ticker] ?? 0) > 0);
}

/** Pause after the last edit before recalculating, so typing a value does not send one request per keystroke. */
const AUTO_RECALC_DELAY_MS = 500;
const presetWindows = ["730", "365", "1095", "1825", "180"];
const windowLabels: Record<string, string> = { "730": "2 anos", "365": "1 ano", "1095": "3 anos", "1825": "5 anos", "180": "6 meses" };
const strategyShort: Record<Strategy, string> = { min_volatility: "Mín. volatilidade", markowitz: "Markowitz", hrp: "HRP", manual: "Alocação manual" };

export default function PortfolioPage() {
  const { session, stocks, loading, selectionPending, error: appError, setSelection, refreshSession } = useApp();
  // The provider keeps `session` across routes, so a return visit rehydrates the last snapshot synchronously
  // only when the server still reports the exact same portfolio_id as ready.
  const [cachedSnapshot] = useState(() => {
    if (!session?.portfolio_ready || !session.portfolio_id) return undefined;
    const hit = getRevisionCache<PortfolioSnapshot>(PORTFOLIO_CACHE_KEY, session.revision);
    return hit && hit.result.id === session.portfolio_id ? hit : undefined;
  });
  const [inputs, setInputs] = useState<PortfolioInputs>(cachedSnapshot?.inputs ?? defaultInputs);
  const [windowChoice, setWindowChoice] = useState(cachedSnapshot?.windowChoice ?? "730");
  const [customDays, setCustomDays] = useState(cachedSnapshot?.customDays ?? 500);
  const [loadedSelection, setLoadedSelection] = useState<string | null>(cachedSnapshot?.loadedSelection ?? null);
  const [result, setResult] = useState<PortfolioResult | null>(cachedSnapshot?.result ?? null);
  const [resultKey, setResultKey] = useState(cachedSnapshot?.resultKey ?? "");
  const [busy, setBusy] = useState(false);
  const [capitalEditing, setCapitalEditing] = useState(false);
  const [selectionBusy, setSelectionBusy] = useState(false);
  const [selectionError, setSelectionError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retryAction, setRetryAction] = useState<RetryAction | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveOutcome, setSaveOutcome] = useState<{ key: string; text: string } | null>(null);
  const [savedTickers, setSavedTickers] = useState<string[] | null>(cachedSnapshot?.result.saved ? [...cachedSnapshot.result.tickers] : null);
  const [confirmClear, setConfirmClear] = useState(false);
  const [longHistory, setLongHistory] = useState(cachedSnapshot?.longHistory ?? false);
  const [stressResult, setStressResult] = useState<StressResult | null>(cachedSnapshot?.stressResult ?? null);
  const [stressBusy, setStressBusy] = useState(false);
  const [foldParams, setFoldParams] = useState(false);
  const narrow = useMedia("(max-width: 900px)");
  const requestGeneration = useRef(0);
  const savedTickersGeneration = useRef(0);
  const savedTickersRequested = useRef(false);
  const analysisPending = useRef(false);
  const stressGeneration = useRef(0);
  const lastSubmitted = useRef(cachedSnapshot?.resultKey ?? "");
  const handoffConsumed = useRef(false);
  const selectionKey = session ? JSON.stringify([session.revision, session.selection]) : "";
  const currentSelection = useRef(selectionKey);
  currentSelection.current = selectionKey;
  const fingerprint = JSON.stringify([selectionKey, inputs]);
  const currentFingerprint = useRef(fingerprint);
  currentFingerprint.current = fingerprint;
  const stockByTicker = new Map(stocks.map(stock => [stock.ticker, stock]));
  const supportsShares = (ticker: string) => stockByTicker.get(ticker)?.supports_shares !== false;
  const shareStep = (ticker: string) => stockByTicker.get(ticker)?.share_step ?? 1;
  const hasTreasury = session?.selection.some(ticker => shareStep(ticker) < 1);
  const displayedHasTreasury = result ? result.trade_suggestions.some(row => shareStep(row.ticker) < 1) : Boolean(hasTreasury);
  const validInputs = withinLimits(inputs, session?.selection ?? [], shareStep);
  const manualValid = hasManualShares(inputs, session?.selection ?? [], supportsShares);

  useEffect(() => () => {
    requestGeneration.current += 1;
    stressGeneration.current += 1;
  }, []);

  // The stored tickers feed the save summary; a failed read falls back to naming the current selection.
  useEffect(() => {
    if (!session || savedTickersRequested.current) return;
    savedTickersRequested.current = true;
    const generation = savedTickersGeneration.current;
    api<{ saved?: { tickers?: string[] } }>("/api/portfolio").then(value => {
      if (generation !== savedTickersGeneration.current) return;
      setSavedTickers(Array.isArray(value.saved?.tickers) ? [...value.saved.tickers] : []);
    }).catch(() => {});
  }, [session]);

  useEffect(() => { setConfirmClear(false); }, [selectionKey]);

  useEffect(() => {
    if (!session || !stocks.length || handoffConsumed.current) return;
    handoffConsumed.current = true;
    const url = new URL(window.location.href);
    const raw = url.searchParams.get("portfolio_tickers");
    if (raw !== null) {
      url.searchParams.delete("portfolio_tickers");
      window.history.replaceState(null, "", url);
      const tickers = handoffTickers(raw, new Set(stocks.map(stock => stock.ticker)));
      if (tickers.length) {
        setSelectionBusy(true);
        setSelection(tickers).then(() => setNotice("Seleção carregada da análise de ativos. Confira os papéis e clique em Calcular carteira.")).catch(exc => setError(String(exc.message ?? exc))).finally(() => setSelectionBusy(false));
      }
    } else if (session.restored && !cachedSnapshot) {
      setNotice("Carteira salva neste navegador restaurada. Clique em Calcular carteira para atualizar a análise.");
    }
  }, [session, stocks, setSelection, cachedSnapshot]);

  useEffect(() => {
    if (loadedSelection !== null && loadedSelection !== selectionKey) {
      requestGeneration.current += 1;
      stressGeneration.current += 1;
      setLoadedSelection(null);
      setError(null);
      setRetryAction(null);
      if (!analysisPending.current) setBusy(false);
      setStressBusy(false);
      // The previous result stays on screen, dimmed under the stale bar, until it is recalculated.
      setNotice(null);
    }
  }, [selectionKey, loadedSelection, session]);

  async function runAnalysis(requestSave = false) {
    if (!session || selectionBusy || selectionPending || analysisPending.current) return;
    const generation = ++requestGeneration.current;
    const submittedSelection = selectionKey;
    const submittedKey = fingerprint;
    const submittedTickers = [...session.selection];
    const submittedInputs = inputs;
    const submittedWindow = windowChoice;
    const submittedDays = customDays;
    lastSubmitted.current = submittedKey;
    analysisPending.current = true;
    setLoadedSelection(submittedSelection);
    setBusy(true);
    if (requestSave) setSaving(true);
    setError(null);
    setRetryAction(null);
    setNotice(null);
    setSaveOutcome(null);
    setLongHistory(false);
    stressGeneration.current += 1;
    setStressBusy(false);
    try {
      const manualShares = Object.fromEntries(session.selection.map(ticker => [ticker, supportsShares(ticker) ? (inputs.manual_shares[ticker] ?? 0) : 0]));
      const value = await api<PortfolioResult>("/api/portfolio/analyze", { ...inputs, manual_shares: manualShares, tickers: session.selection, revision: session.revision, save: requestSave });
      // The server already saved; keep the stored-tickers summary truthful even if this response is stale.
      if (requestSave && value.saved) { savedTickersGeneration.current += 1; setSavedTickers(submittedTickers); }
      if (generation !== requestGeneration.current || submittedSelection !== currentSelection.current || submittedKey !== currentFingerprint.current) return;
      if (requestSave) {
        if (value.saved) {
          setSaveOutcome({ key: submittedKey, text: `Carteira salva neste navegador: ${submittedTickers.join(", ")}.` });
        } else {
          const reason = value.warnings.find(warning => /salvar/i.test(warning));
          setSaveOutcome({ key: submittedKey, text: reason ? `Não salva: ${reason}` : "Não salva: a análise foi concluída, mas a carteira não foi gravada neste navegador." });
        }
      }
      setResult(value);
      setFoldParams(true);
      setResultKey(submittedKey);
      setStressResult(value.stress);
      setRevisionCache(PORTFOLIO_CACHE_KEY, value.revision, {
        inputs: submittedInputs, windowChoice: submittedWindow, customDays: submittedDays,
        loadedSelection: submittedSelection, result: value, resultKey: submittedKey,
        stressResult: value.stress, longHistory: false,
      });
      await refreshSession().catch(() => {});
    } catch (exc) {
      if (generation === requestGeneration.current && submittedKey === currentFingerprint.current) {
        const message = exc instanceof Error ? exc.message : String(exc);
        // A failed explicit save must not offer the analysis retry: it would re-run without saving.
        setError(requestSave ? `${message} Para tentar salvar novamente, clique em “Atualizar carteira salva”.` : message);
        if (requestSave) setSaveOutcome({ key: submittedKey, text: `Não salva: ${message} Para tentar salvar novamente, clique em “Atualizar carteira salva”.` });
        setRetryAction(!requestSave && retryableOutage(exc) ? "analysis" : null);
        await refreshSession().catch(() => {});
      }
    } finally {
      analysisPending.current = false;
      setBusy(false);
      if (requestSave) setSaving(false);
    }
  }

  const runAnalysisRef = useRef(runAnalysis);
  runAnalysisRef.current = runAnalysis;
  useEffect(() => {
    if (!session?.portfolio_ready || session.restored || result || busy || selectionBusy) return;
    const requested = fingerprint;
    const generationAtStart = requestGeneration.current;
    let cancelled = false;
    api<PortfolioResult | null>("/api/portfolio/current").then(value => {
      // Only the owner's analysis for this selection is shown; edits made while loading win over the stored parameters.
      // A save (or other analysis) started while this GET was in flight bumps the generation: discarding
      // this response keeps its inputs from overwriting the in-flight submission and discarding its result.
      if (cancelled || !value || value.restored || requested !== currentFingerprint.current || generationAtStart !== requestGeneration.current) return;
      const restored: PortfolioInputs = { strategy: value.inputs.strategy, capital: value.inputs.capital, lookback_days: value.inputs.lookback_days, manual_shares: value.inputs.manual_shares, gamma: value.inputs.gamma };
      const key = JSON.stringify([selectionKey, restored]);
      const preset = presetWindows.includes(String(restored.lookback_days));
      lastSubmitted.current = key;
      setInputs(restored);
      setWindowChoice(preset ? String(restored.lookback_days) : "custom");
      setCustomDays(restored.lookback_days);
      setLoadedSelection(selectionKey);
      setResult(value);
      setFoldParams(true);
      setResultKey(key);
      setStressResult(value.stress);
      setFoldParams(true);
      setRevisionCache(PORTFOLIO_CACHE_KEY, value.revision, {
        inputs: restored, windowChoice: preset ? String(restored.lookback_days) : "custom", customDays: restored.lookback_days,
        loadedSelection: selectionKey, result: value, resultKey: key, stressResult: value.stress, longHistory: false,
      });
      setNotice("Resultado desta sessão restaurado. Os parâmetros foram preenchidos com os da última análise.");
    }).catch(() => {});
    return () => { cancelled = true; };
    // Runs once per session revision: the restored analysis is the one the server already holds.
  }, [session?.revision, session?.portfolio_ready, session?.restored]);
  useEffect(() => {
    if (busy || selectionPending || !session || loadedSelection !== selectionKey || lastSubmitted.current === fingerprint || !validInputs || !manualValid) return;
    // A capital field still focused keeps its focus: disabling the input mid-edit would blur it.
    if (capitalEditing) return;
    const timer = window.setTimeout(() => void runAnalysisRef.current(), AUTO_RECALC_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [fingerprint, loadedSelection, selectionKey, session, busy, selectionPending, validInputs, manualValid, capitalEditing]);

  async function changeSelection(tickers: SelectionUpdate) {
    if (selectionBusy || busy) return;
    setSelectionBusy(true);
    setSelectionError(null);
    try { await setSelection(tickers); }
    catch (cause) { setSelectionError(cause instanceof Error ? cause.message : String(cause)); }
    finally { setSelectionBusy(false); }
  }

  async function refreshQuotes() {
    requestGeneration.current += 1;
    stressGeneration.current += 1;
    setLoadedSelection(null);
    setResult(null);
    setStressResult(null);
    invalidateCache(PORTFOLIO_CACHE_KEY);
    if (!analysisPending.current) setBusy(false);
    setStressBusy(false);
    setSelectionBusy(true);
    setError(null);
    setRetryAction(null);
    try { const response = await api<{ message: string }>("/api/portfolio/refresh", {}); await refreshSession(); setNotice(response.message); }
    catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
      setRetryAction(retryableOutage(exc) ? "quotes" : null);
    }
    finally { setSelectionBusy(false); }
  }

  async function clearSavedPortfolio() {
    if (selectionBusy || busy) return;
    requestGeneration.current += 1;
    stressGeneration.current += 1;
    setSelectionBusy(true);
    setError(null);
    setNotice(null);
    try {
      await api("/api/portfolio", undefined, "DELETE");
      savedTickersGeneration.current += 1;
      setSavedTickers([]);
      setConfirmClear(false);
      setSaveOutcome(null);
      invalidateCache(PORTFOLIO_CACHE_KEY);
      setLoadedSelection(null);
      setResult(null);
      setResultKey("");
      setStressResult(null);
      setLongHistory(false);
      await refreshSession();
      setNotice("Carteira salva removida deste navegador.");
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setSelectionBusy(false);
    }
  }

  async function loadStress(long: boolean) {
    if (!result) return;
    const generation = ++stressGeneration.current;
    const key = fingerprint;
    setLongHistory(long);
    setStressBusy(true);
    setError(null);
    setRetryAction(null);
    try {
      const value = await api<StressResult>(`/api/portfolio/${result.id}/stress`, { long_history: long });
      if (generation === stressGeneration.current && key === currentFingerprint.current) setStressResult(value);
    } catch (exc) {
      if (generation === stressGeneration.current) {
        setError(exc instanceof Error ? exc.message : String(exc));
        setRetryAction(retryableOutage(exc) ? "stress" : null);
      }
    }
    finally { if (generation === stressGeneration.current) setStressBusy(false); }
  }

  if (loading || !session) return <div className="desk">{appError ? <Notice tone="negative">{appError}</Notice> : <Loading>Carregando lista de ações e seleção…</Loading>}</div>;
  // The previous analysis stays on screen while edits are pending; it is only hidden when the edits are out of bounds.
  const resultCurrent = !!result && resultKey === fingerprint;
  const paramsValid = validInputs && manualValid && session.selection.length >= 2;
  const staleResult = !!result && !resultCurrent && paramsValid;
  const invalidResult = !!result && !resultCurrent && !paramsValid;
  const activeResult = resultCurrent || staleResult ? result : null;
  const count = session.selection.length;
  const visibleSaveOutcome = saveOutcome?.key === fingerprint ? saveOutcome.text : null;
  const saveSummary = (() => {
    if (!count) return "Selecione pelo menos dois ativos para salvar uma carteira.";
    const tickersText = session.selection.join(", ");
    if (savedTickers === null) return `Ao salvar, serão gravados estes ativos: ${tickersText}.`;
    if (!savedTickers.length) return `Nenhuma carteira salva no momento. Ao salvar, serão gravados: ${tickersText}.`;
    const added = session.selection.filter(ticker => !savedTickers.includes(ticker));
    const removed = savedTickers.filter(ticker => !session.selection.includes(ticker));
    if (!added.length && !removed.length) return `Os mesmos ativos já salvos serão regravados, com os pesos recalculados dos parâmetros atuais: ${tickersText}.`;
    const changes = [added.length ? `entram ${added.join(", ")}` : "", removed.length ? `saem ${removed.join(", ")}` : ""].filter(Boolean).join("; ");
    return `Em relação à carteira salva (${savedTickers.join(", ")}), ${changes}. Ao salvar, serão gravados: ${tickersText}.`;
  })();
  const companies = new Map(stocks.map(stock => [stock.ticker, stock.company]));
  const core = [["total_return", "Retorno Total", "percent"], ["volatility", "Volatilidade Anual", "percent"], ["sharpe", "Índice Sharpe", "ratio"], ["sortino", "Índice Sortino", "ratio"], ["max_drawdown", "Queda máxima (Max Drawdown)", "percent"]] as const;
  const extra = [["annual_return", "Retorno Anualizado", "percent"], ["beta", "Beta vs IBOV", "ratio"], ["annual_alpha", "Alpha Anual", "percent"], ["daily_var", "VaR Diário 95% (paramétrico normal)", "percent"], ["historical_var_95", "VaR Histórico 95% (diário)", "percent"], ["cvar_95", "CVaR 95% (diário)", "percent"], ["information_ratio", "Information Ratio (anualizado)", "ratio"]] as const;
  const sections: [string, string][] = activeResult ? [["pf-resumo", "Resumo"], ["pf-pesos", "Pesos"], ["pf-valor", "Valor"], ["pf-compra", "Compra"], ...(activeResult.charts.frontier ? [["pf-fronteira", "Fronteira"]] as [string, string][] : []), ...(activeResult.charts.drawdown ? [["pf-drawdown", "Drawdown"]] as [string, string][] : []), ["pf-mensal", "Mensal"], ...(activeResult.stress ? [["pf-stress", "Stress"]] as [string, string][] : []), ["pf-risco", "Risco"], ...(activeResult.charts.rolling_beta || activeResult.charts.rolling_sharpe ? [["pf-moveis", "Móveis"]] as [string, string][] : []), ["pf-hurdle", "Hurdle IR"]] : [];
  // The compact setup header stays above results so it is easy to find and reopen.
  const folded = foldParams && (!!activeResult || busy || staleResult);
  const recap = [windowLabels[windowChoice] ?? `${inputs.lookback_days} dias`, strategyShort[inputs.strategy], formatValue(inputs.capital, "money", 2)].join(" · ");

  return <div className="desk desk-split">
    <Pane icon="settings" title="Montar carteira" className="pane-params" meta={folded && narrow ? recap : `${count}/${MAX_SELECTION} ativos`} narrowCollapsed={folded}>
      <div className="param-group">
        <StockPicker
          selection={session.selection}
          action="Adicionar"
          disabled={selectionBusy || busy}
          onChoose={ticker => void changeSelection(current => {
            if (current.includes(ticker)) return [...current];
            if (current.length >= MAX_SELECTION) throw new Error(SELECTION_FULL_MESSAGE);
            return [...current, ticker];
          })}
          onRemove={ticker => void changeSelection(current => current.filter(item => item !== ticker))}
          onChooseMany={tickers => void changeSelection(current => {
            const next = [...current];
            for (const ticker of tickers) {
              if (!next.includes(ticker) && next.length < MAX_SELECTION) next.push(ticker);
            }
            return next;
          })}
        />
        {count ? <ol className="asset-list">{session.selection.map((ticker, index) => <li key={ticker} data-market={shareStep(ticker) < 1 ? "TD" : undefined}>
          <i className="swatch" style={{ background: tickerColor(index) }} aria-hidden="true" /><b>{ticker}</b><span>{companies.get(ticker) ?? "Nome indisponível"}</span>
          <button type="button" className="icon-btn" disabled={selectionBusy || busy} aria-label={`Remover ${ticker}`} onClick={() => void changeSelection(current => current.filter(item => item !== ticker))}><Icon name="close" size={14} /></button>
        </li>)}</ol> : null}
        {count < 2 && <p className="pane-lead">{count ? "Adicione mais um ativo para calcular a carteira." : "Adicione pelo menos dois ativos para calcular a carteira."}</p>}
        {count >= MAX_SELECTION && <p className="param-hint">Remova um ativo para adicionar outro.</p>}
        {selectionBusy && <p role="status" className="param-hint">Atualizando a carteira…</p>}
        {selectionError && <Notice tone="negative">{selectionError}</Notice>}
      </div>
      <div className="param-group param-fields">
        <h3 className="pane-sub">Janela e capital</h3>
        <label>Período de análise<select disabled={busy} value={windowChoice} onChange={event => { const value = event.target.value; setWindowChoice(value); setInputs(previous => ({ ...previous, lookback_days: value === "custom" ? customDays : Number(value) })); }}>
          <option value="730">2 Anos (Padrão)</option><option value="365">1 Ano</option><option value="1095">3 Anos</option><option value="1825">5 Anos</option><option value="180">6 Meses</option><option value="custom">Personalizado (Dias)</option>
        </select></label>
        {windowChoice === "custom" && <label>Dias de histórico<input type="number" disabled={busy} min={60} max={5000} step={10} value={customDays} onChange={event => { const days = Number(event.target.value); setCustomDays(days); setInputs(previous => ({ ...previous, lookback_days: days })); }} /></label>}
        <CapitalInput label="Capital disponível" value={inputs.capital} disabled={busy} max={1000000} help="Entre R$ 100 e R$ 1.000.000." error={Number.isFinite(inputs.capital) && inputs.capital >= 100 && inputs.capital <= 1000000 ? undefined : "Informe um capital entre R$ 100 e R$ 1.000.000."} onChange={value => setInputs(previous => ({ ...previous, capital: value }))} onEditingChange={setCapitalEditing} />
        <p className="param-hint">Dados a partir de {new Date(Date.now() - inputs.lookback_days * 86400000).toLocaleDateString("pt-BR")} · dias corridos.</p>
        <h3 className="pane-sub">Estratégia</h3>
        <label>Estratégia de alocação<select disabled={busy} value={inputs.strategy} aria-describedby="strategy-help" onChange={event => setInputs(previous => ({ ...previous, strategy: event.target.value as Strategy }))}>{strategies.map(strategy => <option key={strategy.value} value={strategy.value}>{strategy.label}</option>)}</select></label>
        <p id="strategy-help" className="param-hint">{strategies.find(strategy => strategy.value === inputs.strategy)?.description}</p>
        {inputs.strategy === "manual" && <>
          <p className="param-hint">O capital informado serve para calcular o histórico de valor.</p>
          {hasTreasury && <p className="param-hint">Informe cotas de bolsa em números inteiros e títulos do Tesouro Direto em múltiplos de 0,01.</p>}
          {session.selection.some(ticker => !supportsShares(ticker)) && <p className="param-hint">Renda fixa modelada e cripto/commodities/câmbio não usam alocação por cotas (ficam com 0).</p>}
          <div className="param-pairs">{session.selection.map(ticker => {
            const eligible = supportsShares(ticker);
            return <label key={ticker}>Cotas de {ticker}{eligible ? "" : " (sem cotas)"}<input type="number" disabled={busy || !eligible} min={0} step={shareStep(ticker)} value={eligible ? (inputs.manual_shares[ticker] ?? 0) : 0} onChange={event => setInputs(previous => ({ ...previous, manual_shares: { ...previous.manual_shares, [ticker]: Number(event.target.value) } }))} /></label>;
          })}</div>
        </>}
        {inputs.strategy === "markowitz" && <>
          <div className="segmented" role="group" aria-label="Diversificação">{[{ label: "Concentrada", gamma: 0 }, { label: "Equilibrada", gamma: 1 }, { label: "Diversificada", gamma: 2 }].map(preset => <button type="button" key={preset.label} disabled={busy} aria-pressed={inputs.gamma === preset.gamma} onClick={() => setInputs(previous => ({ ...previous, gamma: preset.gamma }))}>{preset.label}</button>)}</div>
          <label>Diversificação (regularização L2, 0 a 3)<input type="number" disabled={busy} min={0} max={3} step={.1} value={inputs.gamma} onChange={event => setInputs(previous => ({ ...previous, gamma: Number(event.target.value) }))} /></label>
        </>}
      </div>
      {!manualValid && <Notice tone="warning">A alocação manual precisa ter ao menos uma cota positiva.</Notice>}
      {!validInputs && <Notice tone="warning">Confira os limites de capital, histórico, cotas e diversificação.</Notice>}
      <div className="param-group">
        <button type="button" disabled={busy || count < 2 || !manualValid || !validInputs || selectionBusy} onClick={() => { void runAnalysis(true); }}>{saving ? "Salvando…" : "Atualizar carteira salva"}</button>
        <p className="param-hint">{saveSummary}</p>
        <p className="param-hint" role="status" aria-live="polite">{visibleSaveOutcome ?? ""}</p>
        <p className="param-hint">Explorar ativos e parâmetros e calcular não altera a carteira salva. A carteira salva expira após 30 dias sem uso; não é uma conta.</p>
      </div>
      <div className="param-run">
        <button type="button" className="primary" disabled={busy || count < 2 || !manualValid || !validInputs || selectionBusy} onClick={() => { void runAnalysis(); }}>{busy ? "Calculando…" : "Calcular carteira"}</button>
      </div>
      <details className="disclosure"><summary>Dados de cotação</summary><div><button type="button" disabled={selectionBusy || busy} onClick={() => void refreshQuotes()}>Buscar preços novamente</button></div></details>
      {session.has_saved_portfolio && <details className="disclosure"><summary>Carteira salva</summary><div><p className="param-hint">Ativos e pesos salvos para este navegador (identidade anônima, sem conta entre dispositivos).</p>{confirmClear ? <>
        <p className="param-hint">Excluir a carteira salva? A seleção atual também será limpa.</p>
        <button type="button" disabled={selectionBusy || busy} onClick={() => void clearSavedPortfolio()}>Confirmar exclusão</button>
        <button type="button" disabled={selectionBusy || busy} autoFocus onClick={() => setConfirmClear(false)}>Cancelar</button>
      </> : <button type="button" disabled={selectionBusy || busy} onClick={() => setConfirmClear(true)}>Limpar carteira salva</button>}</div></details>}
      {loadedSelection === selectionKey && <p className="param-hint">Alterações de período, capital ou estratégia recalculam o resultado. Ao trocar os ativos, calcule a carteira de novo.</p>}
      {sections.length > 0 && <nav className="jump" aria-label="Seções do resultado"><h3 className="pane-sub">Ir para</h3><ul>{sections.map(([id, label]) => <li key={id}><a href={`#${id}`}>{label}</a></li>)}</ul></nav>}
    </Pane>
    <div className={`board${activeResult ? "" : " is-preview"}`}>
      {(appError || notice || error || invalidResult || (session.restored && (session.restoration?.invalid_count || session.restoration?.truncated_count))) && <div className="span-12 board-notes">
        {appError && <Notice tone="negative">{appError}</Notice>}
        {session.restored && !!session.restoration?.invalid_count && <Notice tone="warning">{session.restoration.invalid_count} ativo(s) da carteira salva não estão mais disponíveis e foram removidos.</Notice>}
        {session.restored && !!session.restoration?.truncated_count && <Notice>Das {session.restoration.original_count} posições salvas, foram carregadas as 20 primeiras válidas.</Notice>}
        {notice && <Notice>{notice}</Notice>}
        {error && <Notice tone="negative">{error}{retryAction && <button type="button" disabled={busy || selectionBusy || stressBusy} onClick={() => {
          if (retryAction === "analysis") void runAnalysis();
          else if (retryAction === "stress") void loadStress(longHistory);
          else void refreshQuotes();
        }}>{busy || selectionBusy || stressBusy ? "Tentando…" : "Tentar novamente"}</button>}</Notice>}
        {invalidResult && <Notice tone="warning">Parâmetros fora dos limites. O resultado anterior fica oculto até que sejam corrigidos.</Notice>}
      </div>}
      {!activeResult && <Pane icon="results" title="Resultado da carteira" className="span-12">
        {busy ? <ElapsedLoading>Baixando cotações e calculando alocação, risco e retorno…</ElapsedLoading> : <>
          <Idle>Veja aqui a composição, o retorno e o risco depois de calcular a carteira.</Idle>
          <details className="disclosure" open><summary>Prévia dos resultados</summary><div className="board is-preview"><PortfolioPreview /></div></details>
        </>}
      </Pane>}
      {activeResult && <div className="span-12">
        {staleResult && <StaleBar busy={busy || selectionBusy} message="Parâmetros alterados · resultado anterior abaixo." actionLabel="Recalcular" onAction={() => { void runAnalysis(); }} />}
        <div className={`board${staleResult ? " is-stale" : ""}`}>
          {!staleResult && (session.simulation_ready || session.portfolio_ready) && <div className="span-12 flow-links">
            {session.simulation_ready && <Link className="button-link primary" href="/simulacao">Simular esta carteira <span aria-hidden="true">→</span></Link>}
            {session.portfolio_ready && <Link className="button-link" href="/noticias">Ver notícias da carteira <span aria-hidden="true">→</span></Link>}
          </div>}
          {narrow && <nav className="span-12" aria-label="Seções do resultado"><ul className="jump-strip">{sections.map(([id, label]) => <li key={id}><a href={`#${id}`}>{label}</a></li>)}</ul></nav>}
          {activeResult.warnings.length > 0 && <div className="span-12 board-notes">{activeResult.warnings.map((warning, index) => <Notice tone="warning" key={index}>{warning}</Notice>)}</div>}
          <Pane id="pf-resumo" icon="results" title="Resumo de desempenho" className="span-12" meta={runFacts(activeResult).join(" · ")}>
            <Metrics size="lg" items={core.map(([key, label, unit]) => ({ label, value: activeResult.metrics[key], unit, signed: key === "total_return", ...(key === "total_return" ? {} : { status: activeResult.metric_signal[key], classification: activeResult.metric_status[key] }), help: activeResult.metric_help[key], trend: key === "total_return" ? valueTrend(activeResult) : undefined }))} />
            {activeResult.benchmark_available ? <Metrics items={extra.map(([key, label, unit]) => ({ label, value: activeResult.metrics[key], unit, signed: key === "annual_return" || key === "annual_alpha", help: activeResult.metric_help[key] }))} />
              : <Notice>Comparação com o Ibovespa indisponível. Use “Buscar preços novamente” para tentar carregar o índice.</Notice>}
            <p className="pane-foot">{activeResult.saved ? "Carteira salva neste navegador nesta análise (expira após 30 dias sem uso; não é uma conta)." : activeResult.restored ? "Carteira salva restaurada neste navegador; explorar entradas não altera a carteira salva." : activeResult.save_requested === false ? "Cálculo temporário: a carteira salva anteriormente neste navegador não foi alterada." : "Não foi possível salvar a carteira neste navegador; a análise desta sessão continua disponível."}{activeResult.sample.zero_excluded ? " Ativos com peso zero foram excluídos da amostra." : ""}</p>
          </Pane>
          <Pane id="pf-pesos" title="Pesos do portfólio" className="span-4" meta={activeResult.mode} actions={!staleResult ? <ExportButton path={`/api/portfolio/${activeResult.id}/allocation.csv`}>CSV</ExportButton> : undefined}>
            <WeightList weights={activeResult.weights} selection={activeResult.tickers} />
          </Pane>
          <Pane id="pf-valor" title="Evolução do valor" className="span-8" meta={activeResult.comparison_sample ? `vs IBOV em ${activeResult.comparison_sample.count} datas comparadas (${period(activeResult.comparison_sample)})` : undefined}>
            <Chart figure={activeResult.charts.value} height={300} />
            <p className="pane-foot">Retornos hipotéticos, pesos fixos rebalanceados diariamente; sem taxas e impostos. {activeResult.strategy !== "manual" ? "Pesos otimizados e avaliados na mesma amostra (in-sample)." : "A alocação manual descreve a amostra histórica, não uma previsão."}</p>
          </Pane>
          <Pane id="pf-compra" title="Sugestão de compra de cotas" className={activeResult.charts.frontier ? "span-8" : "span-12"} actions={!staleResult ? <ExportButton path={`/api/portfolio/${activeResult.id}/trades.csv`}>CSV</ExportButton> : undefined} flush>
            <Table caption="Sugestão de compra" swatch={row => tickerColor(Math.max(0, activeResult.tickers.indexOf((row as { ticker: string }).ticker)))} columns={[{ key: "ticker", label: "Ativo" }, { key: "price", label: "Preço unit.", unit: "money" }, { key: "quote_date", label: "Data cotação" }, { key: "shares", label: "Cotas", unit: displayedHasTreasury ? "number" : "integer" }, { key: "effective_value", label: "Valor efetivo", unit: "money" }, { key: "suggested_value", label: "Valor sugerido", unit: "money" }, { key: "suggested_weight", label: "Peso sugerido", unit: "fraction" }, { key: "effective_weight", label: "Peso efetivo", unit: "fraction" }]} rows={activeResult.trade_suggestions} />
            {activeResult.trade_totals && <Metrics items={[{ label: "Total alocado efetivo", value: activeResult.trade_totals.allocated, unit: "money" }, { label: "Saldo restante (caixa)", value: activeResult.trade_totals.cash, unit: "money" }, { label: "Eficiência da alocação", value: activeResult.trade_totals.efficiency, unit: "fraction" }]} />}
            <p className="pane-foot">Fechamento bruto para ativos de bolsa{displayedHasTreasury ? " e preço oficial de compra para títulos do Tesouro Direto" : ""}. Confirme o preço de execução. As quantidades são arredondadas para baixo.</p>
          </Pane>
          {activeResult.charts.frontier && <Pane id="pf-fronteira" title="Fronteira eficiente" className="span-4"><Chart figure={activeResult.charts.frontier} height={300} /></Pane>}
          {activeResult.charts.drawdown && <Pane id="pf-drawdown" title="Drawdown" className="span-8"><Chart figure={activeResult.charts.drawdown} height={260} /></Pane>}
          {activeResult.charts.drawdown && <Pane title="Máx. drawdown por ativo" className="span-4" flush>
            <Table caption="Máximo drawdown por ativo" swatch={row => tickerColor(Math.max(0, activeResult.tickers.indexOf((row as { ticker: string }).ticker)))} columns={[{ key: "ticker", label: "Ativo" }, { key: "max_drawdown", label: "Máx. DD", unit: "percent" }, { key: "date", label: "Data" }]} rows={activeResult.asset_drawdowns} />
          </Pane>}
          <Pane id="pf-mensal" title="Retornos mensais" className="span-12" meta="% ao mês · + ganho · − perda · intensidade acompanha o movimento" flush>
            <MonthlyReturns rows={activeResult.monthly_returns} />
          </Pane>
          {activeResult.stress && <Pane id="pf-stress" title="Stress test · crises históricas" className="span-12" actions={<label className="inline-check"><input type="checkbox" checked={longHistory} disabled={stressBusy || staleResult} onChange={event => void loadStress(event.target.checked)} />Histórico longo (desde 2008)</label>}>
            {stressBusy ? <Loading>Carregando histórico de crises…</Loading> : stressResult && <div className={stressResult.chart ? "split" : "solo"}>
              <div>
                {stressResult.warnings.map((warning, index) => <Notice tone="warning" key={index}>{warning}</Notice>)}
                {stressResult.rows.length === 0 && <Notice>Não há pelo menos 5 pregões completos nas crises para todos os ativos. Ative o histórico longo para incluir crises mais antigas.</Notice>}
                {stressResult.rows.length > 0 && <Table caption="Stress test" rowKey="crisis" columns={[{ key: "crisis", label: "Crise", unit: "text" }, { key: "period", label: "Período", unit: "text" }, { key: "portfolio", label: "Portfólio", unit: "fraction" }, { key: "benchmark", label: "IBOV", unit: "fraction" }, { key: "difference_pp", label: "vs IBOV p.p.", unit: "number", signed: true }]} rows={stressResult.rows} />}
                <p className="pane-foot">Pesos atuais rebalanceados diariamente, sem taxas ou impostos. Usa o lookback selecionado; histórico longo é opcional.</p>
              </div>
              {stressResult.chart && <Chart figure={stressResult.chart} height={260} />}
            </div>}
          </Pane>}
          {activeResult.regime && <Pane id="pf-risco" title="Regime · 21 pregões" className="span-4">
            <Metrics items={[{ label: "Regime", value: activeResult.regime.label }, { label: "Portfólio 21d", value: activeResult.regime.portfolio, unit: "percent", signed: true }, { label: "vs IBOV 21d (p.p.)", value: activeResult.regime.difference_pp, unit: "number", signed: true }, { label: "Volatilidade 21d a.a.", value: activeResult.regime.volatility, unit: "percent" }]} />
            <Notice>{activeResult.regime.advice}</Notice>
            <p className="pane-foot">Regra simples sobre os últimos 21 pregões, sem previsão e sem recomendação.</p>
          </Pane>}
          {activeResult.concentration && <Pane id={activeResult.regime ? undefined : "pf-risco"} title="Concentração" className="span-4">
            <Metrics items={[{ label: "HHI", value: activeResult.concentration.hhi, unit: "integer", classification: activeResult.concentration.level, status: activeResult.concentration.diagnostic_status }, { label: "Ativos efetivos", value: `${activeResult.concentration.effective_assets}/${activeResult.concentration.selected_assets}` }, { label: "Maior peso", value: activeResult.concentration.largest_weight, unit: "percent", status: activeResult.concentration.largest_signal, classification: activeResult.concentration.largest_status }]} />
            <Diagnostics items={[{ text: activeResult.concentration.diagnosis, status: activeResult.concentration.diagnostic_status }]} />
          </Pane>}
          {activeResult.health && <Pane title="Diagnóstico heurístico" className="span-4">
            <Metrics items={[{ label: "Indicador heurístico", value: activeResult.health.score == null ? null : `${activeResult.health.score}/100` }, { label: "Diagnóstico", value: activeResult.health.label }, { label: "Cobertura", value: activeResult.health.coverage, unit: "percent" }]} />
            <Diagnostics items={activeResult.health.diagnostics} />
          </Pane>}
          {activeResult.charts.rolling_beta && <Pane id="pf-moveis" title="Beta móvel 60d vs IBOV" className="span-6"><Chart figure={activeResult.charts.rolling_beta} height={240} /></Pane>}
          {activeResult.charts.rolling_sharpe && <Pane id={activeResult.charts.rolling_beta ? undefined : "pf-moveis"} title="Sharpe móvel 60d anualizado" className="span-6"><Chart figure={activeResult.charts.rolling_sharpe} height={240} /></Pane>}
          <Pane id="pf-hurdle" title="Hurdle após impostos e retorno real" className="span-12" meta="CDI · IPCA + 6% · SOFR · CPI EUA">
            <HurdlePanel key={activeResult.id} revision={session.revision} portfolioId={activeResult.id} />
          </Pane>
          <div className="span-12 board-foot">
            <p>Fontes: {activeResult.source.adjusted_prices}; {activeResult.source.trade_quotes}; Selic: {activeResult.source.selic_source} ({(activeResult.source.selic_annual * 100).toLocaleString("pt-BR", { maximumFractionDigits: 2 })}% a.a.); taxa livre de risco histórica: {activeResult.source.historical_rf}.</p>
          </div>
        </div>
      </div>}
    </div>
  </div>;
}
