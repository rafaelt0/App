"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import "./home.css";
import { MAX_SELECTION, SELECTION_FULL_MESSAGE, useApp } from "../components/AppProvider";
import type { SelectionUpdate } from "../components/AppProvider";
import HomeResults from "../components/HomeResults";
import StockPicker from "../components/StockPicker";
import { Headlines, Macro, Monitor, SectorMap } from "./HomeBoard";
import { Idle, Loading, Notice, Pane } from "../components/ui";
import { analyzeHome, currentAnalysis, refreshFundamentus, suggestions } from "../lib/home";
import type { HomeResult } from "../lib/home";

type AnalysisAction = "analyze" | "source";

export default function HomePage() {
  const { session, stocks, loading, error: appError, setSelection, toggleFavorite, refreshSession } = useApp();
  const [result, setResult] = useState<HomeResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [selecting, setSelecting] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [selectionError, setSelectionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [mapNote, setMapNote] = useState<{ text: string; failed?: boolean } | null>(null);
  const [retryAction, setRetryAction] = useState<AnalysisAction>("analyze");
  const [sectorUndo, setSectorUndo] = useState<{ tickers: string[]; revision: number } | null>(null);
  const generation = useRef(0);
  const selectionPending = useRef(false);
  const analysisPending = useRef(false);
  const results = useRef<HTMLDivElement>(null);
  const revision = useRef(session?.revision);
  revision.current = session?.revision;

  useEffect(() => {
    generation.current++;
    analysisPending.current = false;
    setBusy(false);
    setAnalysisError(null);
    return () => {
      generation.current++;
      analysisPending.current = false;
    };
  }, [session?.revision]);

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
      if (handoff && session.selection.length > 0 && handoff === session.selection.join(",")) {
        void run("analyze", true);
        return;
      }
      if (!session.selection.length) return;
      currentAnalysis().then(saved => {
        if (active && saved && request === generation.current && saved.revision === revision.current && saved.requested_tickers.join(",") === session.selection.join(",")) setResult(saved);
      }).catch(() => {});
    });
    return () => { active = false; };
  }, [session?.revision]);

  async function editSelection(update: SelectionUpdate) {
    if (selectionPending.current) return;
    selectionPending.current = true;
    setSelecting(true);
    setSelectionError(null);
    try {
      await setSelection(update);
      setSectorUndo(null);
      setMapNote(null);
    } catch (cause) {
      setSelectionError((cause as Error).message);
    } finally {
      selectionPending.current = false;
      setSelecting(false);
    }
  }

  function addStock(ticker: string) {
    void editSelection(current => {
      if (current.includes(ticker)) return [...current];
      if (current.length >= MAX_SELECTION) throw new Error(SELECTION_FULL_MESSAGE);
      return [...current, ticker];
    });
  }

  async function selectSector(sector: string) {
    if (selectionPending.current) return;
    selectionPending.current = true;
    setSelecting(true);
    setMapNote(null);
    setSelectionError(null);
    try {
      const options = await suggestions([sector]);
      if (!options.autopick.length) { setMapNote({ text: "Nenhuma ação disponível neste setor." }); return; }
      let before: string[] = [];
      const updated = await setSelection(current => {
        before = [...current];
        return options.autopick;
      });
      setSectorUndo(before.join(",") === updated.selection.join(",") ? null : { tickers: before, revision: updated.revision });
      setMapNote({ text: `${updated.selection.length} ações mais líquidas de ${sector}, entre ${options.count} disponíveis.` });
    } catch (cause) {
      setMapNote({ text: (cause as Error).message, failed: true });
    } finally {
      selectionPending.current = false;
      setSelecting(false);
    }
  }

  async function run(action: AnalysisAction = "analyze", showResult = false) {
    if (!session || selectionPending.current || analysisPending.current) return;
    const rev = session.revision;
    const tickers = session.selection;
    if (action === "analyze" && !tickers.length) return;
    analysisPending.current = true;
    const request = ++generation.current;
    const isCurrent = () => request === generation.current && rev === revision.current;
    setRetryAction(action);
    setBusy(true);
    setAnalysisError(null);
    if (showResult) results.current?.scrollIntoView({ block: "nearest" });
    let refreshingSource = action === "source";
    if (refreshingSource) setMapNote(null);
    try {
      if (action === "source") {
        await refreshFundamentus();
        if (!isCurrent()) return;
        setMapNote({ text: "Dados da Fundamentus atualizados." });
        refreshingSource = false;
        if (result?.revision !== rev) return;
      }
      if (tickers.length) {
        const value = await analyzeHome(tickers, rev);
        if (isCurrent()) setResult(value);
      }
    } catch (cause) {
      if (isCurrent()) {
        const text = (cause as Error).message;
        if (refreshingSource) setMapNote({ text, failed: true });
        else setAnalysisError(text);
      }
    } finally {
      if (isCurrent()) {
        analysisPending.current = false;
        setBusy(false);
      }
    }
  }

  async function favorite(ticker: string) {
    try { await toggleFavorite(ticker); }
    catch (cause) { setSelectionError((cause as Error).message); }
  }

  if (loading || !session) return <div className="desk">{appError ? <Notice tone="negative">{appError}<button onClick={() => void refreshSession()}>Tentar novamente</button></Notice> : <Loading>Carregando sessão e lista de ações da B3…</Loading>}</div>;
  const selection = session.selection;
  const ready = result?.revision === session.revision && result.requested_tickers.join(",") === selection.join(",") ? result : null;
  const disabled = busy || selecting;
  const primaryCta = selection.length === 1 ? `Analisar ${selection[0]}` : `Comparar ${selection.length} ativos`;
  const analyzeLabel = busy ? "Analisando…" : ready ? "Atualizar análise" : primaryCta;
  const undo = sectorUndo?.revision === session.revision ? sectorUndo : null;
  const cue = busy
    ? { tone: "busy" as const, glyph: "◐", label: "Analisando", text: `Buscando indicadores, comparação setorial e preços-alvo para ${selection.join(", ")}…` }
    : analysisError
      ? { tone: "error" as const, glyph: "✕", label: "Falha na análise", text: `Não foi possível concluir a análise. Revise o aviso abaixo e clique em “Tentar novamente” ou em “${primaryCta}”.` }
      : selection.length === 0
        ? { tone: "empty" as const, glyph: "○", label: "Seleção vazia", text: "Selecione um ou mais ativos pela busca, lista rápida, favoritos ou mapa; depois clique em Analisar." }
        : ready
          ? { tone: "ready" as const, glyph: "✓", label: "Análise atualizada", text: `Exibindo indicadores atuais para ${selection.length === 1 ? selection[0] : `${selection.length} ativos`}. Use “Atualizar análise” quando quiser buscar novamente.` }
          : result
            ? { tone: "stale" as const, glyph: "!", label: "Seleção alterada", text: `O resultado anterior foi ocultado. Clique em “${primaryCta}” para carregar os indicadores atuais.` }
            : { tone: "pending" as const, glyph: "▸", label: selection.length === 1 ? "Pronto para analisar" : "Pronto para comparar", text: `Seleção com ${selection.length === 1 ? selection[0] : `${selection.length} ativos`}. Clique em “${primaryCta}” para buscar indicadores e preços-alvo.` };

  return <div className="desk desk-home">
    <div className="home-main">
    <Monitor selection={selection} stocks={stocks} watchlist={session.watchlist} ready={ready} busy={disabled}
      picker={<>
        <StockPicker selection={selection} action={selection.length ? "Adicionar" : "Selecionar"} disabled={disabled || selection.length >= MAX_SELECTION} onChoose={ticker => addStock(ticker)} />
        {!!selection.length && <button type="button" className={ready ? "monitor-cta" : "monitor-cta primary"} disabled={disabled} aria-busy={busy} onClick={() => void run("analyze", true)}>{analyzeLabel}</button>}
      </>}
      cue={<div className={`monitor-cue is-${cue.tone}`} role="status" aria-live="polite">
        <span className="monitor-cue-state"><span aria-hidden="true">{cue.glyph}</span>{cue.label}</span>
        <span className="monitor-cue-text">{cue.text}</span>
      </div>}
      onFavorite={ticker => void favorite(ticker)}
      onAdd={ticker => addStock(ticker)}
      onRemove={ticker => void editSelection(current => current.filter(item => item !== ticker))}
      notices={<>
        {notice && <Notice>{notice}</Notice>}
        {selectionError && <Notice tone="negative">{selectionError}</Notice>}
        {selecting && <p className="picker-status" role="status">Atualizando a seleção…</p>}
        {session.restored && !!session.restoration?.invalid_count && <Notice tone="warning">{session.restoration.invalid_count} ações da carteira salva estão fora da lista B3 e foram removidas.</Notice>}
        {session.restored && !!session.restoration?.truncated_count && <Notice>Das {session.restoration.original_count} ações salvas, foram carregadas as 20 primeiras válidas.</Notice>}
      </>}
    />
    {(selection.length > 0 || busy || analysisError) && <div className="home-result" id="resultado-analise" ref={results}>
      {analysisError && <Notice tone="negative">{analysisError}<button disabled={disabled} onClick={() => void run(retryAction)}>Tentar novamente</button></Notice>}
      {ready ? <>
        {ready.missing_tickers.length > 0 && <Notice tone="warning">Fundamentus indisponível para {ready.missing_tickers.join(", ")}.</Notice>}
        <HomeResults ready={ready} selection={selection} />
        <div className="flow-links">
          <Link className="button-link" href="/portfolio">{selection.length === 1 ? "Montar carteira com esta ação" : "Montar carteira com estas ações"} <span aria-hidden="true">→</span></Link>
          <Link className="button-link" href="/screener">Encontrar mais ações <span aria-hidden="true">→</span></Link>
        </div>
      </> : <Pane title="Resultado da análise" className="pane-idle">
        {busy ? <Loading>Buscando indicadores, comparação setorial e preços-alvo para {selection.join(", ")}…</Loading>
          : !analysisError && <Idle>{result
            ? `A seleção mudou e o resultado anterior foi ocultado. Clique em “${primaryCta}” para carregar os indicadores atuais.`
            : `Seleção pronta (${selection.length === 1 ? selection[0] : `${selection.length} ativos`}). Clique em “${primaryCta}” para buscar indicadores, comparação setorial e preços-alvo.`}</Idle>}
      </Pane>}
    </div>}
    <SectorMap stocks={stocks} selection={selection} busy={disabled} onSector={sector => void selectSector(sector)}
      onAdd={ticker => addStock(ticker)} onRefresh={() => void run("source")}
      note={mapNote && <Notice tone={mapNote.failed ? "negative" : "info"}>{mapNote.text} {undo && <button type="button" disabled={disabled} onClick={() => void editSelection(undo.tickers)}>Desfazer</button>}</Notice>} />
    </div>
    <div className="home-rail">
      <Macro />
      <Headlines />
    </div>
  </div>;
}
