"use client";
import { Icon } from "../../components/Icon";
import { useEffect, useRef, useState, useTransition } from "react";
import type { ReactNode } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import "./screener.css";
import { MAX_SELECTION, SELECTION_FULL_MESSAGE, useApp } from "../../components/AppProvider";
import { ExportButton, formatCompactValue, formatValue, Idle, Loading, Notice, Pane, ScrollX } from "../../components/ui";
import { invalidateCache } from "../../lib/clientCache";
import { refreshFundamentus } from "../../lib/home";
import { activeCriteria, applyPreset, cacheScreenerConfig, canonicalCriteria, criterionDefs, defaults, editControl, peekScreenerCache, peekScreenerConfig, queryScreener, screenerConfig, sortKey } from "../../lib/screener";
import type { Config, Controls, CriterionDef, CriterionKey, Result, ScreenerAssetClass, Sort } from "../../lib/screener";
import ScreenerTable from "./ScreenerTable";

const liquidityShortcuts = [1_000_000, 2_000_000, 5_000_000, 20_000_000];
const liquidityMax = 100_000_000;
const unfiltered = {...defaults,preset:"Personalizado",liq2m_enabled:false};
/** Results grow a page at a time so a large universe still paints a short table. */
const resultPageSize = 25;
/** Only continuous inputs wait for the reader to stop; a click applies at once. */
const inputDelayMs = 200;
/** First mount query, and the cache key that lets a warm visit paint results on frame one. */
const initialAssetClass: ScreenerAssetClass = "b3";
const initialSort: Sort = {field:"liq2m",direction:"desc"};

export default function ScreenerClient({ catalog }: { catalog: Config | null }) {
  const {session,stocks,loading,error:appError,setSelection,toggleFavorite,refreshSession} = useApp();
  const router=useRouter();
  /** One synchronous cache read feeds every hydrated state, so config, rows and columns stay consistent. */
  const [initial]=useState(()=>{
    const preview=peekScreenerCache(canonicalCriteria(defaults),initialSort,initialAssetClass);
    return {config:catalog ?? peekScreenerConfig() ?? null,result:preview ?? null,visible:preview?.default_columns ?? null};
  });
  const [config,setConfig]=useState<Config|null>(initial.config);
  const [assetClass,setAssetClass]=useState<ScreenerAssetClass>(initialAssetClass);
  const [controls,setControls]=useState<Controls>(defaults);
  const [sort,setSort]=useState<Sort>(initialSort);
  const [result,setResult]=useState<Result|null>(initial.result);
  const [visible,setVisible]=useState<string[]|null>(initial.visible);
  const [selected,setSelected]=useState<string|null>(null);
  const [busy,setBusy]=useState(false);
  const [actionBusy,setActionBusy]=useState(false);
  const [navigating,startNavigation]=useTransition();
  const [error,setError]=useState<string|null>(null);
  const [actionError,setActionError]=useState<string|null>(null);
  const [notice,setNotice]=useState<string|null>(null);
  const [undoSelection,setUndoSelection]=useState<{before:string[];ticker:string;mode:"add"|"only";revision:number}|null>(null);
  const [reload,setReload]=useState(0);
  const [visibleCount,setVisibleCount]=useState(resultPageSize);
  const barRef=useRef<HTMLDivElement>(null);
  const generation=useRef(0);
  /** Delay before the next query: 0 on the first mount and after a discrete click, the input debounce while typing or dragging. */
  const queryDelay=useRef(0);
  const orderedTickers=useRef("");
  const configReady = config !== null;
  useEffect(()=>{if(catalog)cacheScreenerConfig(catalog);},[catalog]);
  const revision=useRef(session?.revision);
  revision.current=session?.revision;
  useEffect(()=>{setVisibleCount(resultPageSize);},[result?.id,sort.field,sort.direction,assetClass]);
  useEffect(()=>{
    if(configReady || !session)return;
    setError(null);
    let active=true;
    screenerConfig().then(value=>{if(active)setConfig(value);}).catch(exc=>{if(active)setError(exc.message);});
    return ()=>{active=false;};
  },[configReady,session?.revision,reload]);
  useEffect(()=>{
    if(!session || !configReady)return;
    if(controls.liq2m_enabled && (!Number.isFinite(controls.liq2m_min) || controls.liq2m_min<0 || controls.liq2m_min>liquidityMax)) {setResult(null);setError("A liquidez mínima deve estar entre 0 e 100 milhões na moeda do ativo.");setBusy(false);return;}
    if(controls.pl_enabled && controls.pl_min>controls.pl_max) {setResult(null);setError("O P/L mínimo não pode ser maior que o P/L máximo.");setBusy(false);return;}
    const criteria=canonicalCriteria(controls);
    if(Object.values(criteria).some(value=>typeof value==="number" && !Number.isFinite(value))) {
      setResult(null);setError("Preencha todos os limites dos critérios ativos com números válidos.");setBusy(false);return;
    }
    const rev=session.revision;
    const gen=++generation.current;
    const delay=queryDelay.current;
    queryDelay.current=inputDelayMs;
    setBusy(true);setError(null);
    const preview = peekScreenerCache(criteria, sort, assetClass);
    if (preview) {
      setResult(preview);
      setVisible(current => current === null ? preview.default_columns : current.filter(key => preview.available_columns.some(column => column.key === key)));
    }
    const timer=setTimeout(()=>{
      queryScreener(criteria,sort,assetClass).then(value=>{
        if(gen!==generation.current || revision.current!==rev)return;
        const identity=value.rows.map(row=>String(row.ticker)).join("|");
        if(identity!==orderedTickers.current)setSelected(null);
        orderedTickers.current=identity;
        setResult(value);
        setVisible(current=>current===null ? value.default_columns:current.filter(key=>value.available_columns.some(column=>column.key===key)));
      }).catch(exc=>{if(gen===generation.current && revision.current===rev){setResult(null);setError(exc.message);}}).finally(()=>{if(gen===generation.current)setBusy(false);});
    },delay);
    return ()=>{clearTimeout(timer);generation.current++;};
  },[configReady,controls,sort,assetClass,reload,session?.revision]);
  async function sourceRefresh() {
    generation.current++;invalidateCache("screener:query:");setResult(null);setSelected(null);setActionBusy(true);setError(null);
    try {const response=await refreshFundamentus();setNotice(`Cache Fundamentus atualizado (${response.removed} entradas removidas). ${response.scope}.`);queryDelay.current=0;setReload(value=>value+1);}
    catch(exc){setError((exc as Error).message);}
    finally{setActionBusy(false);}
  }
  async function handoff(mode: "add" | "only" | "analyze", ticker = selected) {
    if (!ticker || !session || actionBusy || navigating) return;
    setActionBusy(true);
    setActionError(null);
    setUndoSelection(null);
    try {
      let before: string[] = [];
      const updated = await setSelection(current => {
        before = [...current];
        if (mode === "only") return [ticker];
        if (current.includes(ticker)) return before;
        if (current.length >= MAX_SELECTION) throw new Error(SELECTION_FULL_MESSAGE);
        return [...current, ticker];
      });
      if (mode === "analyze") {
        const query = new URLSearchParams({ analisar: updated.selection.join(",") });
        startNavigation(() => router.push(`/?${query}`));
      } else {
        setNotice(null);
        setUndoSelection({ before, ticker, mode, revision: updated.revision });
      }
    } catch (cause) {
      setActionError((cause as Error).message);
    } finally {
      setActionBusy(false);
    }
  }
  async function undoOnly() {
    if (!undoSelection || undoSelection.revision !== session?.revision) return;
    setActionBusy(true); setActionError(null);
    try { await setSelection(undoSelection.before); setUndoSelection(null); }
    catch (cause) { setActionError((cause as Error).message); }
    finally { setActionBusy(false); }
  }
  function sortBy(field:string) {
    queryDelay.current=0;
    setSort(current => current.field===field ? {field,direction:current.direction==="asc" ? "desc":"asc"} : {field,direction:"desc"});
  }
  function columnLabel(field:string) {
    return config?.columns.find(column=>column.key===field)?.label ?? field;
  }
  function sortLabel(option:Sort) {
    return option.label ?? `${columnLabel(option.field)} (${option.direction==="asc" ? "menor primeiro":"maior primeiro"})`;
  }
  async function favorite() {
    if(!selected)return;
    setActionBusy(true);setActionError(null);
    try{await toggleFavorite(selected);}catch(exc){setActionError((exc as Error).message);}finally{setActionBusy(false);}
  }
  function removeCriterion(key:CriterionDef["enabled"]) {queryDelay.current=0;edit(key,false);barRef.current?.focus();}
  function edit<K extends keyof Controls>(key:K,value:Controls[K]) {setControls(current=>editControl(current,key,value));}
  if(loading || !session)return <div className="desk">{appError ? <Notice tone="negative">{appError}<button onClick={()=>void refreshSession()}>Tentar novamente</button></Notice>:<Loading/>}</div>;
  const selectedCurrent=selected && result?.rows.some(row=>row.ticker===selected) ? selected:null;
  const selectedRow=selectedCurrent ? result?.rows.find(row=>row.ticker===selectedCurrent) : undefined;
  const selectedQuote=typeof selectedRow?.quote_date==="string" ? selectedRow.quote_date.split("-").reverse().join("/") : "";
  const isB3=assetClass === "b3";
  const fields=config?.asset_classes.find(item=>item.key===assetClass)?.fields ?? [];
  const clearFilters=()=>{queryDelay.current=0;setControls(isB3 ? {...defaults} : {...unfiltered});};
  const preset=config?.presets.find(item=>item.name===controls.preset);
  const plInvalid=controls.pl_enabled && controls.pl_min>controls.pl_max;
  const liquidityInvalid=controls.liq2m_enabled && (!Number.isFinite(controls.liq2m_min) || controls.liq2m_min<0 || controls.liq2m_min>liquidityMax);
  const invalidCriteria=liquidityInvalid || (controls.pl_enabled && controls.pl_min>controls.pl_max) || Object.values(canonicalCriteria(controls)).some(value=>typeof value==="number" && !Number.isFinite(value));
  const liquidityUnit=isB3 ? "money" : "number";
  const liquidity=formatValue(controls.liq2m_min,liquidityUnit,2);
  const compactLiquidity=isB3 ? formatCompactValue(controls.liq2m_min,"money",1) : liquidity;
  const inputs:Record<CriterionKey,ReactNode>={
    pl:<>
      <div className="scr-pair">
        <label>P/L mínimo (×)<input type="number" inputMode="decimal" min={-50} max={200} step={.5} value={Number.isNaN(controls.pl_min) ? "":controls.pl_min} aria-invalid={plInvalid} aria-describedby={plInvalid ? "scr-pl-error":undefined} onChange={event=>edit("pl_min",event.target.valueAsNumber)}/></label>
        <label>P/L máximo (×)<input type="number" inputMode="decimal" min={-50} max={200} step={.5} value={Number.isNaN(controls.pl_max) ? "":controls.pl_max} aria-invalid={plInvalid} aria-describedby={plInvalid ? "scr-pl-error":undefined} onChange={event=>edit("pl_max",event.target.valueAsNumber)}/></label>
      </div>
      {plInvalid && <p className="scr-field-error" id="scr-pl-error">⚠ O mínimo não pode ser maior que o máximo.</p>}
      {controls.pl_min_exclusive && <p className="caption">Mínimo exclusivo: P/L &gt; {controls.pl_min}. Editar o mínimo torna a comparação inclusiva.</p>}
    </>,
    roe:<label>ROE mínimo (%)<input type="number" inputMode="decimal" min={0} max={80} step={1} value={Number.isNaN(controls.roe_min) ? "":controls.roe_min} onChange={event=>edit("roe_min",event.target.valueAsNumber)}/></label>,
    c5y:<label>Crescimento mínimo (%)<input type="number" inputMode="decimal" min={0} max={100} step={1} value={Number.isNaN(controls.c5y_min) ? "":controls.c5y_min} onChange={event=>edit("c5y_min",event.target.valueAsNumber)}/></label>,
    dy:<label>{isB3 ? "Dividend yield mínimo (%)" : "Proventos / preço mínimos (12m, %)"}<input type="number" inputMode="decimal" min={0} max={30} step={.5} value={Number.isNaN(controls.dy_min) ? "":controls.dy_min} onChange={event=>edit("dy_min",event.target.valueAsNumber)}/></label>,
    liq2m:<>
      <label htmlFor="scr-liquidity-range">Liquidez média em 2 meses<input id="scr-liquidity-range" type="range" min={0} max={liquidityMax} step="any" value={Number.isFinite(controls.liq2m_min) ? controls.liq2m_min:0} disabled={liquidityInvalid} aria-describedby={liquidityInvalid ? "scr-liquidity-error":undefined} aria-valuetext={liquidity} onChange={event=>edit("liq2m_min",event.currentTarget.valueAsNumber)}/></label>
      <label htmlFor="scr-liquidity-amount">Valor mínimo ({isB3 ? "R$" : "na moeda do ativo"})<input id="scr-liquidity-amount" type="number" inputMode="decimal" min={0} max={liquidityMax} step="any" value={Number.isNaN(controls.liq2m_min) ? "":controls.liq2m_min} aria-invalid={liquidityInvalid} aria-describedby={liquidityInvalid ? "scr-liquidity-error":undefined} onChange={event=>edit("liq2m_min",event.currentTarget.valueAsNumber)}/></label>
      <output className="scr-liquidity-readout" title={liquidity}>{compactLiquidity}</output>
      {liquidityInvalid && <p className="scr-field-error" id="scr-liquidity-error">O valor deve estar entre 0 e 100 milhões na moeda do ativo.</p>}
      <div className="scr-quick-amounts" role="group" aria-label="Valores rápidos de liquidez">{liquidityShortcuts.map(amount=><button type="button" key={amount} aria-pressed={controls.liq2m_min===amount} onClick={()=>{queryDelay.current=0;edit("liq2m_min",amount);}}>{isB3 ? "R$ " : ""}{amount/1_000_000} mi</button>)}</div>
    </>,
  };
  const chips=activeCriteria(controls,!isB3);
  const presetSortKeys=new Set((config?.sorts ?? []).map(sortKey));
  const sortOptions:Sort[]=config ? [...config.sorts.filter(option=>fields.includes(option.field)),...(presetSortKeys.has(sortKey(sort)) ? []:[sort])]:[];
  const columnCount=visible?.length ?? 0;
  const revealedCount=result ? Math.min(visibleCount,result.rows.length) : 0;
  const remainingRows=result ? result.rows.length-revealedCount : 0;
  const selectionSet=new Set(session.selection);
  return <div className="desk desk-split desk-screener">
    <Pane icon="settings" title="Filtrar ativos" className="pane-params" narrowCollapsed meta={chips.length ? `${chips.length} ${chips.length===1 ? "critério ativo":"critérios ativos"}` : "nenhum critério"}>
      <label>Classe de ativo<select value={assetClass} disabled={!config} onChange={event=>{
        const nextClass=event.target.value as ScreenerAssetClass;
        queryDelay.current=0;
        setAssetClass(nextClass);
        setControls(nextClass === "b3" ? {...defaults} : {...unfiltered});
        setSort({field:"liq2m",direction:"desc"});
        setResult(null);setVisible(null);setSelected(null);
      }}>{(config?.asset_classes ?? [{key:"b3",label:"Ações B3 (Fundamentus)"}]).map(item=><option key={item.key} value={item.key}>{item.label}</option>)}</select></label>
      {isB3 && <><label>Conjunto de filtros<select value={config ? controls.preset:""} disabled={!config} onChange={event=>{queryDelay.current=0;const next=config?.presets.find(item=>item.name===event.target.value);if(next)setControls(current=>applyPreset(current,next.name,next.criteria));}}>{config ? config.presets.map(item=><option key={item.name}>{item.name}</option>):<option value="">{error ? "Indisponível" : "Carregando…"}</option>}</select></label>
      {preset?.description && <p className="param-hint">{preset.description}</p>}</>}
      <label>Ordenar resultados<select value={config ? sortKey(sort):""} disabled={!config} onChange={event=>{queryDelay.current=0;const [field,direction]=event.target.value.split(":");setSort({field,direction:direction as Sort["direction"]});}}>{config ? sortOptions.map(option=><option key={sortKey(option)} value={sortKey(option)}>{sortLabel(option)}</option>):<option value="">{error ? "Indisponível" : "Carregando…"}</option>}</select></label>
      <h3 className="pane-sub">Critérios individuais</h3>
      <p className="param-hint">Marque um critério para ajustar seu limite. A lista se atualiza conforme você altera os filtros.</p>
      <ul className="criteria">{criterionDefs.filter(def=>fields.includes(def.key)).map(def=>{
        const enabled=controls[def.enabled];
        return <li key={def.key} data-active={enabled}>
          <label><input type="checkbox" checked={enabled} onChange={event=>{queryDelay.current=0;edit(def.enabled,event.target.checked);}}/><span>{def.group}</span>{enabled && <small>{def.chip(controls)}</small>}<span className="visually-hidden">{def.toggle}</span></label>
          {enabled && <div className="criteria-fields">{inputs[def.key]}</div>}
        </li>;
      })}</ul>
      <div className="param-run">
        <button disabled={actionBusy} onClick={clearFilters}>Restaurar filtros iniciais</button>
        {(isB3 || assetClass === "fii" || assetClass === "all") && <button disabled={actionBusy} title="Limpa o cache Fundamentus e busca os dados de novo" onClick={()=>void sourceRefresh()}>{actionBusy ? "Atualizando…":"Atualizar dados Fundamentus"}</button>}
      </div>
      {result && <>
        <details className="disclosure"><summary>Colunas ({columnCount} de {result.available_columns.length})</summary><fieldset className="column-picker"><legend className="visually-hidden">Indicadores na tabela</legend>{result.available_columns.map(column=><label key={column.key}><input type="checkbox" checked={visible?.includes(column.key) ?? false} onChange={event=>setVisible(current=>{const next=new Set(current ?? []);if(event.target.checked)next.add(column.key);else next.delete(column.key);return result.available_columns.map(item=>item.key).filter(key=>next.has(key));})}/>{column.label}</label>)}</fieldset></details>
        <details className="disclosure"><summary>Entenda os indicadores</summary><dl className="glossary">{result.available_columns.filter(column=>visible?.includes(column.key) && column.help).map(column=><div key={column.key}><dt>{column.label}</dt><dd>{column.help}</dd></div>)}</dl></details>
      </>}
      <p className="param-hint">{isB3 || assetClass === "fii"
        ? "Dados da Fundamentus, com atraso."
        : assetClass === "acao_us"
          ? "Cotação do Yahoo Finance, com atraso. Se o Yahoo não entrega P/L, P/VP, ROE ou EV/EBITDA, esses indicadores vêm do último exercício anual na Nasdaq; proventos são os pagos nos últimos 12 meses. Valores em USD, sem conversão."
          : `${assetClass === "all" ? "Cotações por linha: B3 e FIIs na Fundamentus, ações EUA no Yahoo Finance e demais ativos com cotação do Yahoo quando disponível. " : "Cotação do Yahoo Finance quando disponível. "}Os demais indicadores vêm do catálogo de referência. Valores monetários e limites usam a moeda de cada ativo, sem conversão.`}</p>
    </Pane>
    <Pane icon="results" title="Resultados" className="pane-screener" flush
      meta={<span role="status" aria-live="polite" style={busy ? {display:"inline-flex",alignItems:"center",gap:6}:undefined}>
        {error || invalidCriteria ? "Resultado indisponível" : result && !busy
          ? <><b className="scr-count">{result.matched_count}</b> de {result.total_count}{result.metrics.median_dy !== null ? ` · Mediana de proventos / preço ${formatValue(result.metrics.median_dy,"percent",2)}` : ""}{result.metrics.median_roe !== null ? ` · ROE mediano ${formatValue(result.metrics.median_roe,"percent",2)}` : ""}{result.fetched_at ? ` · coleta há ${result.age_minutes} min`:""}</>
          : <><span className="loading-ring" aria-hidden="true" />Atualizando…</>}
      </span>}
      actions={result && !busy ? <ExportButton path={`/api/screener/${result.id}/results.csv`}>CSV {result.matched_count}</ExportButton> : undefined}>
      <div className="scr-active" tabIndex={-1} ref={barRef} aria-label="Critérios ativos">
        {chips.length ? <ul className="scr-chips">{chips.map(chip=><li key={chip.key} className="chip"><span title={chip.title}>{chip.label}</span><button type="button" aria-label={`Remover critério ${chip.label}`} onClick={()=>removeCriterion(chip.enabled)}><Icon name="close" size={14} /></button></li>)}</ul>:<span className="muted">Nenhum critério ativo; todos os ativos são exibidos.</span>}
      </div>
      {notice && <Notice tone="positive">{notice}</Notice>}
      {undoSelection && undoSelection.revision === session.revision && <Notice tone="positive"><span className="scr-undo">{undoSelection.mode==="only" ? `Seleção substituída por ${undoSelection.ticker} (eram ${undoSelection.before.length} ativos).` : `${undoSelection.ticker} adicionada à seleção (${undoSelection.before.length+1}/${MAX_SELECTION}).`}</span><button disabled={actionBusy} onClick={()=>void undoOnly()}>Desfazer</button><Link className="button-link" href={`/?${new URLSearchParams({ analisar: session.selection.join(",") })}`}>Analisar seleção →</Link></Notice>}
      {actionError && <Notice tone="negative">{actionError}</Notice>}
      {navigating && <Loading>Abrindo a análise de ativos…</Loading>}
      {((busy || !config || actionBusy) && !result) && !error && <Loading>Carregando dados do screener…</Loading>}
      {error && <Notice tone="negative"><strong>{config ? "Não foi possível exibir os resultados." : "Não foi possível carregar os filtros."}</strong> {error}{!invalidCriteria && <button disabled={actionBusy} onClick={()=>{queryDelay.current=0;setReload(value=>value+1);}}>Tentar novamente</button>}</Notice>}
      {!busy && !!result?.unavailable_indicators?.length && <Notice tone="warning">Indicadores indisponíveis nesta coleta do Yahoo Finance ({result.unavailable_indicators.join(", ")}). Sem esses dados, os filtros correspondentes retornam zero ativos.</Notice>}
      {!busy && !!result?.degraded_sources?.length && <Notice tone="warning">Fontes indisponíveis nesta coleta: {result.degraded_sources.join(", ")}. Ativos dessas fontes podem faltar na lista.</Notice>}
      {result && !invalidCriteria && (!result.matched_count ? <Idle action={<button className="primary" onClick={clearFilters}>Restaurar filtros iniciais</button>}>Nenhum ativo atende a todos os critérios. Ajuste os limites ou remova filtros para ampliar a busca.</Idle> : <>
        <div className="scr-actionbar" data-selected={selectedCurrent ? "true":"false"} role="region" aria-label="Ação selecionada" aria-live="polite">
          {selectedCurrent ? <>
            <b>{selectedCurrent}</b><span className="muted ell">{stocks.find(stock=>stock.ticker===selectedCurrent)?.company ?? ""}</span>
            {typeof selectedRow?.source==="string" && <span className="muted ell" title={`Fonte: ${selectedRow.source}${selectedQuote ? ` · cotação de ${selectedQuote}` : ""}`}>Fonte: {selectedRow.source}{selectedQuote ? ` · cotação de ${selectedQuote}` : ""}</span>}
            <button disabled={actionBusy || navigating || selectionSet.has(selectedCurrent)} onClick={()=>void handoff("add")}>{selectionSet.has(selectedCurrent) ? "Já na seleção":"Adicionar à seleção"}</button>
            <button disabled={actionBusy} onClick={()=>void handoff("only")}>Manter só {selectedCurrent} na seleção</button>
            <button disabled={actionBusy} aria-pressed={session.watchlist.includes(selectedCurrent)} onClick={()=>void favorite()}><Icon name="star" filled={session.watchlist.includes(selectedCurrent)} />{session.watchlist.includes(selectedCurrent) ? "Favorito" : "Favoritar"}</button>
          </> : <span className="muted">Escolha um ativo para adicioná-lo à seleção do B3Lab. Use “Analisar” ou “Comparar” para ver os dados aplicáveis.</span>}
        </div>
        <ScrollX label="Ativos que atendem aos critérios" className={`scr-scroll${busy ? " is-stale":""}`}>
          <ScreenerTable working={actionBusy || busy || navigating} onAnalyze={ticker=>void handoff("analyze",ticker)} columns={result.available_columns.filter(column=>visible?.includes(column.key))} rows={result.rows} visibleCount={visibleCount} sort={sort} onSort={sortBy} selectedKey={selectedCurrent ?? undefined} onSelect={setSelected} inSelection={selectionSet}/>
        </ScrollX>
        {remainingRows > 0 && <button type="button" className="more-rows" onClick={()=>setVisibleCount(count=>count+resultPageSize)}>Ver mais {Math.min(resultPageSize,remainingRows)} ativos ({remainingRows} restantes)</button>}
        <p className="pane-foot">{result.rows.length} ativos · {result.source}{result.fetched_at ? ` · coleta em ${new Date(result.fetched_at).toLocaleString("pt-BR")}` : ""}</p>
      </>)}
    </Pane>
  </div>;
}
