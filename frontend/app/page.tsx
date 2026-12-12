"use client";

import Link from "next/link";
import dynamic from "next/dynamic";
import { PreviewContext } from "../components/HomePreview";
import { useContext, useEffect, useLayoutEffect, useRef, useState } from "react";
import "./home.css";
import { MAX_SELECTION, SELECTION_FULL_MESSAGE, useApp } from "../components/AppProvider";
import type { AssetClass, SelectionUpdate } from "../components/AppProvider";
import HomeResults from "../components/HomeResults";
import StockPicker from "../components/StockPicker";
import { Headlines, Macro, Monitor, SectorMap } from "./HomeBoard";
import { Idle, Loading, Notice, Pane, StaleBar } from "../components/ui";
import { analyzeHome, currentAnalysis, enrichHome, refreshFundamentus, suggestions } from "../lib/home";
import type { HomeResult } from "../lib/home";
import { getRevisionCache, invalidateCache, setRevisionCache } from "../lib/clientCache";

const designs = {
  atlas: dynamic(() => import("./previews/Atlas")),
  caderno: dynamic(() => import("./previews/Caderno")),
};

type AnalysisAction = "analyze" | "source";
type QuickAnalysis = "stay" | "scroll";

/** Revision-scoped snapshot of the analysis on screen, so returning to Home renders it before any request. */
const RESULT_CACHE_KEY = "home:result";

export default function HomePage() {
  const preview = useContext(PreviewContext);
  const { session, stocks, loading, error: appError, setSelection, toggleFavorite, refreshSession } = useApp();
  const [result, setResult] = useState<HomeResult | null>(null);
  const [busy, setBusy] = useState(false);
  // Enrichment runs beside the core result, so its state never disables the core controls.
  const [enriching, setEnriching] = useState(false);
  const [enrichmentError, setEnrichmentError] = useState<string | null>(null);
  const [selecting, setSelecting] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [selectionError, setSelectionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [mapNote, setMapNote] = useState<{ text: string; failed?: boolean } | null>(null);
  const [retryAction, setRetryAction] = useState<AnalysisAction>("analyze");
  const [sectorUndo, setSectorUndo] = useState<{ tickers: string[]; revision: number } | null>(null);
  const [quickAnalysis, setQuickAnalysis] = useState<{ revision: number; mode: QuickAnalysis } | null>(null);
  const generation = useRef(0);
  const enrichmentGeneration = useRef(0);
  const selectionPending = useRef(false);
  const results = useRef<HTMLDivElement>(null);
  const revision = useRef(session?.revision);
  revision.current = session?.revision;
  const resultRef = useRef<HomeResult | null>(null);
  resultRef.current = result;

  // Returning to Home paints the last analysis of this revision before any request runs.
  useLayoutEffect(() => {
    if (!session) return;
    const saved = getRevisionCache<HomeResult>(RESULT_CACHE_KEY, session.revision);
    if (!saved) return;
    setResult(current => current && current.revision === session.revision ? current : saved);
  }, [session?.revision]);

  useEffect(() => {
    generation.current++;
    enrichmentGeneration.current++;
    setBusy(false);
    setEnriching(false);
    setEnrichmentError(null);
    setAnalysisError(null);
    return () => { generation.current++; };
  }, [session?.revision]);

  useEffect(() => {
    if (!session || !quickAnalysis || session.revision < quickAnalysis.revision) return;
    setQuickAnalysis(null);
    if (session.revision === quickAnalysis.revision) void run("analyze", quickAnalysis.mode === "scroll");
  }, [session, quickAnalysis]);

  useEffect(() => {
    if (!session) return;
    let active = true;
    const request = generation.current;
    queueMicrotask(() => {
      if (!active) return;
      const url = new URL(window.location.href);
      const handoff = url.searchParams.get("analisar");
      const unavailable = url.searchParams.get("unavailable");
      if (handoff !== null || unavailable !== null) {
        url.searchParams.delete("analisar");
        url.searchParams.delete("unavailable");
        window.history.replaceState(null, "", url);
      }
      if (unavailable) setNotice(`${unavailable} está fora da lista local B3. Escolha outra ação para analisar.`);
      if (handoff && handoff === session.selection.join(",")) {
        void run("analyze", true);
        return;
      }
      if (quickAnalysis?.revision === session.revision) return;
      // Always confirm with the server so an evicted server analysis never masquerades as current.
      currentAnalysis().then(saved => {
        if (!active || request !== generation.current) return;
        if (saved && saved.revision === revision.current) {
          setRevisionCache(RESULT_CACHE_KEY, saved.revision, saved);
          resultRef.current = saved;
          setResult(saved);
          // A core artifact restored on remount resumes its pending enrichment under the same guards.
          if (saved.enrichment?.state === "pending" && saved.requested_tickers.join(",") === session.selection.join(",")) void enrich(saved);
        } else if (!saved) {
          invalidateCache(RESULT_CACHE_KEY);
          // After an edit the server has no result for the new revision. In previews the
          // previous comparison stays visible, marked stale and unavailable for export.
          setResult(last => preview && session.selection.length && last && last.revision !== session.revision ? last : null);
        }
      }).catch(() => {});
    });
    return () => { active = false; };
  }, [session?.revision]);

  async function editSelection(update: SelectionUpdate, analyze?: QuickAnalysis) {
    if (selectionPending.current) return;
    selectionPending.current = true;
    setSelecting(true);
    setSelectionError(null);
    try {
      const updated = await setSelection(update);
      setSectorUndo(null);
      setMapNote(null);
      if (analyze) setQuickAnalysis({ revision: updated.revision, mode: analyze });
    } catch (cause) {
      setSelectionError((cause as Error).message);
    } finally {
      selectionPending.current = false;
      setSelecting(false);
    }
  }

  function addStock(ticker: string, analyze?: QuickAnalysis) {
    void editSelection(current => {
      if (current.includes(ticker)) return [...current];
      if (current.length >= MAX_SELECTION) throw new Error(SELECTION_FULL_MESSAGE);
      return [...current, ticker];
    }, analyze);
  }

  async function selectSector(sector: string, assetClass: AssetClass = "acao_br") {
    if (selectionPending.current) return;
    selectionPending.current = true;
    setSelecting(true);
    setMapNote(null);
    setSelectionError(null);
    try {
      const options = await suggestions([sector], assetClass);
      if (!options.autopick.length) { setMapNote({ text: assetClass === "acao_br" ? "Nenhuma ação disponível neste setor." : "Nenhum ativo disponível neste setor." }); return; }
      let before: string[] = [];
      const updated = await setSelection(current => {
        before = [...current];
        return options.autopick;
      });
      setSectorUndo(before.join(",") === updated.selection.join(",") ? null : { tickers: before, revision: updated.revision });
      setMapNote({ text: assetClass === "acao_br" ? `${updated.selection.length} ações mais líquidas de ${sector}, entre ${options.count} disponíveis.` : `${updated.selection.length} ativos mais negociados de ${sector}, entre ${options.count} disponíveis.` });
    } catch (cause) {
      setMapNote({ text: (cause as Error).message, failed: true });
    } finally {
      selectionPending.current = false;
      setSelecting(false);
    }
  }

  async function run(action: AnalysisAction = "analyze", showResult = false) {
    if (!session || selectionPending.current) return;
    const request = ++generation.current;
    const rev = session.revision;
    const tickers = session.selection;
    const isCurrent = () => request === generation.current && rev === revision.current;
    setRetryAction(action);
    setBusy(true);
    setAnalysisError(null);
    setEnriching(false);
    setEnrichmentError(null);
    if (showResult) results.current?.scrollIntoView({ block: "nearest" });
    let refreshingSource = action === "source";
    if (refreshingSource) setMapNote(null);
    try {
      if (action === "source") {
        await refreshFundamentus();
        if (!isCurrent()) return;
        refreshingSource = false;
        // A refresh with no displayed result for this revision only clears the cache.
        if (result?.revision !== rev || !tickers.length) {
          setMapNote({ text: "Cache da Fundamentus limpo" });
          return;
        }
        setMapNote({ text: "Dados da Fundamentus atualizados." });
      }
      if (tickers.length) {
        const value = await analyzeHome(tickers, rev, "core");
        // A late response from another revision must never replace the analysis or the cache on screen.
        if (isCurrent() && value.revision === rev) {
          setRevisionCache(RESULT_CACHE_KEY, value.revision, value);
          resultRef.current = value;
          setResult(value);
          if (value.enrichment?.state === "pending") void enrich(value);
        }
      }
    } catch (cause) {
      if (isCurrent()) {
        const text = (cause as Error).message;
        if (refreshingSource) setMapNote({ text, failed: true });
        else setAnalysisError(text);
      }
    } finally {
      if (isCurrent()) setBusy(false);
    }
  }

  /**
   * Second phase of the progressive Home request. The response may land after the user changed
   * selection, revision or started a newer analysis, so it is applied only while this exact
   * request, revision and artifact id are still the ones on screen.
   */
  async function enrich(base: HomeResult) {
    const request = generation.current;
    const rev = base.revision;
    const targetId = base.id;
    const tickers = base.requested_tickers;
    const ticket = ++enrichmentGeneration.current;
    const isCurrent = () => ticket === enrichmentGeneration.current && request === generation.current && rev === revision.current && resultRef.current?.id === targetId;
    setEnriching(true);
    setEnrichmentError(null);
    try {
      const value = await enrichHome(targetId, rev);
      // Artifact id, revision and selection must all match before the response may replace state or cache.
      const sameSelection = Array.isArray(value.requested_tickers) && value.requested_tickers.join(",") === tickers.join(",");
      if (!isCurrent() || value.revision !== rev || value.id !== targetId || !sameSelection) return;
      setRevisionCache(RESULT_CACHE_KEY, value.revision, value);
      resultRef.current = value;
      setResult(value);
    } catch (cause) {
      if (!isCurrent()) return;
      setEnrichmentError((cause as Error).message);
    } finally {
      // The newest request owns the spinner: a superseded one must never clear it, the newest always does.
      if (ticket === enrichmentGeneration.current) setEnriching(false);
    }
  }

  function retryEnrichment() {
    const current = resultRef.current;
    if (!current || enriching || current.revision !== revision.current || current.enrichment?.state !== "pending") return;
    void enrich(current);
  }

  async function favorite(ticker: string) {
    try { await toggleFavorite(ticker); }
    catch (cause) { setSelectionError((cause as Error).message); }
  }

  if (loading || !session) return <div className="desk">{appError ? <Notice tone="negative">{appError}<button onClick={() => void refreshSession()}>Tentar novamente</button></Notice> : <Loading>Carregando sessão e lista de ações da B3…</Loading>}</div>;
  const selection = session.selection;
  const ready = result?.revision === session.revision && result.requested_tickers.join(",") === selection.join(",") ? result : null;
  // A selection edit bumps the revision without discarding the analysis already on screen: it stays visible, dimmed, under the stale bar.
  const previous = !ready && result && selection.length > 0 ? result : null;
  const disabled = busy || selecting;
  const analyzeLabel = busy ? "Analisando…" : ready ? "Atualizar análise" : selection.length === 1 ? `Analisar ${selection[0]}` : `Comparar ${selection.length} ativos`;
  const undo = sectorUndo?.revision === session.revision ? sectorUndo : null;

  const monitor = <Monitor selection={selection} stocks={stocks} watchlist={session.watchlist} ready={ready} busy={disabled}
      picker={<>
        <StockPicker
          selection={selection}
          action={selection.length ? "Adicionar" : "Analisar"}
          disabled={disabled}
          onChoose={ticker => addStock(ticker, selection.length === 0 ? "stay" : undefined)}
          onRemove={ticker => void editSelection(current => current.filter(item => item !== ticker))}
          onChooseMany={tickers => void editSelection(current => {
            const next = [...current];
            for (const ticker of tickers) {
              if (!next.includes(ticker) && next.length < MAX_SELECTION) next.push(ticker);
            }
            return next;
          }, selection.length === 0 ? "stay" : undefined)}
        />
        {!!selection.length && <button type="button" className={ready ? undefined : "primary"} disabled={disabled} aria-busy={busy} onClick={() => void run("analyze", true)}>{analyzeLabel}</button>}
      </>}
      onQuick={ticker => addStock(ticker, "scroll")} onFavorite={ticker => void favorite(ticker)}
      onAdd={ticker => addStock(ticker, selection.length === 0 ? "scroll" : undefined)}
      onRemove={ticker => void editSelection(current => current.filter(item => item !== ticker))}
      notices={<>
        {notice && <Notice>{notice}</Notice>}
        {selectionError && <Notice tone="negative">{selectionError}</Notice>}
        {selecting && <p className="picker-status" role="status">Atualizando a seleção…</p>}
        {session.restored && !!session.restoration?.invalid_count && <Notice tone="warning">{session.restoration.invalid_count} ações da carteira salva estão fora da lista B3 e foram removidas.</Notice>}
        {session.restored && !!session.restoration?.truncated_count && <Notice>Das {session.restoration.original_count} ações salvas, foram carregadas as 20 primeiras válidas.</Notice>}
      </>}
    />;
  const analysis = (selection.length > 0 || busy || analysisError) && <div className="home-result" id="resultado-analise" ref={results}>
      {analysisError && <Notice tone="negative">{analysisError}<button disabled={disabled} onClick={() => void run(retryAction)}>Tentar novamente</button></Notice>}
      {ready ? <>
        {ready.missing_tickers.length > 0 && <Notice tone="warning">Fundamentus indisponível para {ready.missing_tickers.join(", ")}.</Notice>}
        <HomeResults ready={ready} selection={selection} enriching={enriching} enrichmentError={enrichmentError} onRetryEnrichment={retryEnrichment} />
        <div className="flow-links">
          <Link className="button-link" href="/portfolio">{selection.length === 1 ? "Montar carteira com esta ação" : "Montar carteira com estas ações"} <span aria-hidden="true">→</span></Link>
          <Link className="button-link" href="/screener">Encontrar mais ações <span aria-hidden="true">→</span></Link>
        </div>
      </> : previous ? <>
        <StaleBar
          message="Seleção alterada · resultado anterior abaixo."
          actionLabel="Analisar seleção"
          onAction={() => void run("analyze")}
          busy={busy}
        />
        <div className="is-stale" inert={!!preview} aria-busy={busy || undefined}><HomeResults ready={{ ...previous, enrichment: undefined }} selection={previous.requested_tickers} /></div>
      </> : <Pane icon="results" title="Resultado da análise" className="pane-idle">
        {busy ? <Loading>Buscando indicadores, comparação setorial e preços-alvo para {selection.join(", ")}…</Loading>
          : !analysisError && <Idle>Consulte os indicadores e os preços-alvo da seleção acima.</Idle>}
      </Pane>}
    </div>;
  const sectors = <SectorMap atlas={preview === "atlas"} stocks={stocks} selection={selection} busy={disabled} onSector={(sector, assetClass) => void selectSector(sector, assetClass)}
      onAdd={ticker => addStock(ticker, selection.length === 0 ? "scroll" : undefined)} onRefresh={() => void run("source")}
      note={mapNote && <Notice tone={mapNote.failed ? "negative" : "info"}>{mapNote.text} {undo && <button type="button" disabled={disabled} onClick={() => void editSelection(undo.tickers)}>Desfazer</button>}</Notice>} />;
  if (preview) {
    const Design = designs[preview];
    return <Design monitor={monitor} result={analysis} sectors={sectors} macro={<Macro />}
      headlines={<Headlines />} hasSelection={selection.length > 0} />;
  }

  return <div className="desk desk-home">
    <div className="home-main" data-overview={!selection.length && !busy && !analysisError}>
      {monitor}
      {analysis}
      {sectors}
    </div>
    <div className="home-rail">
      <Macro />
      <Headlines />
    </div>
  </div>;
}
