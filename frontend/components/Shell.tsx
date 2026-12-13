"use client";

import { Icon, PageIcon, type PagePath } from "./Icon";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { createContext, useCallback, useContext, useDeferredValue, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, useTransition, type ReactNode } from "react";
import { api, subscribeActivity } from "../lib/api";
import { createStripLoader, type MarketState } from "../lib/marketStrip";
import { comparisonColors } from "../lib/home";
import ThemeSwitcher from "./ThemeSwitcher";
import { ASSET_CLASS_FILTERS, assetBadge, clampActiveIndex, type PickerFilter } from "../lib/tickerSearch";
import { useAssetPicker } from "../lib/useAssetPicker";
import { MAX_SELECTION, SELECTION_FULL_MESSAGE, useApp, type Session, type Stock } from "./AppProvider";
import { preloadPlotly } from "./Chart";
import TapeEditor, { type TapeConfig } from "./TapeEditor";
import { formatBrasilia, formatCompactValue, formatValue, type Unit } from "./ui";

export type StripItem = { key: string; group: "macro" | "market" | "stock"; label: string; symbol: string | null; value: number; unit: Unit; currency: string | null; digits: number; change: number | null; change_unit: ChangeUnit | null; change_note: string | null; note: string | null; as_of: string; source: string };
/** Quote changes are daily fractions; macro changes are percentage-point differences. */
export type ChangeUnit = "fraction" | "pp";
export type Strip = { items: StripItem[]; missing: string[]; updated_at: string | null; stale?: boolean };
type Market = MarketState & { refresh: () => void };

const MarketContext = createContext<Market>({ strip: null, error: null, refreshing: false, refresh: () => {} });
/** Delayed quotes and BCB macro series fetched once by the shell for the tape, the macro pane and the monitor. */
export const useMarket = () => useContext(MarketContext);
export function stripQuote(strip: Strip | null, ticker: string): StripItem | undefined {
  return strip?.items.find(item => item.symbol === `${ticker}.SA`);
}

/** One color per position in the selection, shared by chips, monitor rows and comparison bars. */
export const tickerColor = (index: number) => comparisonColors[index % comparisonColors.length];

type View = { key: string; href: PagePath; label: string; title?: string; description: string; ready?: (session: Session) => boolean; requirement?: string };
export const views: View[] = [
  { key: "F1", href: "/", label: "Início", title: "Análise de ativos", description: "Cotações, fundamentos e comparação setorial" },
  { key: "F2", href: "/portfolio", label: "Carteira", description: "Otimização, alocação em cotas e desempenho histórico em reais.", ready: session => session.portfolio_ready, requirement: "Aguardando cálculo" },
  { key: "F3", href: "/simulacao", label: "Simulação", description: "Trajetórias de Monte Carlo e reamostragem histórica dos ativos selecionados." },
  { key: "F4", href: "/noticias", label: "Notícias", description: "Mercado e notícias dos ativos selecionados nos últimos 7 dias." },
  { key: "F5", href: "/screener", label: "Screener", title: "Screener de ativos", description: "Filtre ações B3, EUA, FIIs, REITs, títulos e ETFs por critérios objetivos." },
];

const refreshMs = 5 * 60 * 1000;
/** HH:MM only: seconds add noise and re-render the shell every second. */
const brasiliaClock = new Intl.DateTimeFormat("pt-BR", { hour: "2-digit", minute: "2-digit", timeZone: "America/Sao_Paulo" });
const brasiliaParts = new Intl.DateTimeFormat("en-US", { weekday: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23", timeZone: "America/Sao_Paulo" });
/** Regular B3 equity session by the clock only; holidays are not known here, so the label says "estimado". */
function sessionOpen(now: Date): boolean {
  const parts = Object.fromEntries(brasiliaParts.formatToParts(now).map(part => [part.type, part.value]));
  const minutes = Number(parts.hour) * 60 + Number(parts.minute);
  return !["Sat", "Sun"].includes(parts.weekday) && minutes >= 600 && minutes < 1020;
}

function Change({ value, unit = "fraction", tone: toned = true }: { value: number | null; unit?: ChangeUnit | null; tone?: boolean }) {
  if (value === null) return null;
  const tone = !toned ? "neutral" : value > 0 ? "positive" : value < 0 ? "negative" : "neutral";
  const text = unit === "pp" ? `${formatValue(value, "number", 2, "BRL", true)} p.p.` : formatValue(value, "fraction", 2, "BRL", true);
  return <span className={`chg is-${tone}`}><span aria-hidden="true">{value > 0 ? "▲" : value < 0 ? "▼" : "■"}</span>{text}</span>;
}
export { Change };

export type TapeItem = { key: string; label: string; symbol: string; value: number | null; available: boolean; unit: Unit; currency: string | null; digits: number; change: number | null; change_unit: ChangeUnit | null; change_note: string | null; note: string | null; as_of: string | null; source: string; fetched_at: string | null; stale: boolean; open: boolean };
export type TapePayload = { items: TapeItem[]; missing: string[]; live: boolean; refresh_seconds: number; updated_at: string | null; stale: boolean };
const TAPE_RETRY_MS = 60_000;
const TAPE_FLASH_MS = 1500;

function Tape() {
  const { loading, session } = useApp();
  // Both must hold: a tape request before the session cookie exists would mint a second owner.
  const ready = !loading && session !== null;
  const [configError, setConfigError] = useState<string | null>(null);
  const [tape, setTape] = useState<TapePayload | null>(null);
  const [failed, setFailed] = useState(false);
  const [paused, setPaused] = useState(false);
  const [config, setConfig] = useState<TapeConfig | null>(null);
  const [editing, setEditing] = useState(false);
  const [version, setVersion] = useState(0);
  const [flashes, setFlashes] = useState<Record<string, "up" | "down">>({});
  const previous = useRef(new Map<string, number>());
  useEffect(() => {
    // The first tape request would race session creation and could replace its cookie.
    if (!ready) return;
    let active = true;
    let timer = 0;
    let running = false;
    const controller = new AbortController();
    const load = async () => {
      window.clearTimeout(timer);
      // One load at a time, none while hidden (the visibility handler resumes polling).
      if (!active || running || document.visibilityState === "hidden") return;
      running = true;
      let wait = TAPE_RETRY_MS;
      try {
        // Plain fetch: background refreshes should not drive the shell's activity indicator.
        const response = await fetch("/api/market/tape", { credentials: "same-origin", cache: "no-store", signal: controller.signal });
        if (!response.ok) throw new Error(String(response.status));
        const next: TapePayload = await response.json();
        if (!active) return;
        const changed: Record<string, "up" | "down"> = {};
        for (const item of next.items) {
          const before = previous.current.get(item.key);
          if (item.value !== null && before !== undefined && item.value !== before) changed[item.key] = item.value > before ? "up" : "down";
          if (item.value !== null) previous.current.set(item.key, item.value);
        }
        setTape(next);
        setFailed(false);
        // Reduced motion skips the transient flash and its tick; the daily arrow stays as the static cue.
        if (Object.keys(changed).length && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) setFlashes(changed);
        wait = Math.max(5, next.refresh_seconds) * 1000;
      } catch {
        if (active) setFailed(true);
      } finally {
        running = false;
      }
      if (active && document.visibilityState === "visible") timer = window.setTimeout(load, wait);
    };
    const onVisible = () => { if (document.visibilityState === "visible") void load(); };
    previous.current.clear();
    void load();
    document.addEventListener("visibilitychange", onVisible);
    return () => { active = false; controller.abort(); window.clearTimeout(timer); document.removeEventListener("visibilitychange", onVisible); };
  }, [version, ready]);
  useEffect(() => {
    if (!Object.keys(flashes).length) return;
    const timer = window.setTimeout(() => setFlashes({}), TAPE_FLASH_MS);
    return () => window.clearTimeout(timer);
  }, [flashes]);
  const openEditor = async () => {
    setConfigError(null);
    try { setConfig(await api<TapeConfig>("/api/market/tape/config")); setEditing(true); }
    catch { setConfigError("Não foi possível abrir a personalização. Tente novamente."); }
  };
  const editor = editing && config ? <TapeEditor config={config} unavailable={new Set((tape?.items ?? []).filter(item => !item.available).map(item => item.key))}
    onClose={() => { setEditing(false); }} onSaved={() => setVersion(current => current + 1)} /> : null;
  const personalize = <>{configError && <span className="tape-error" role="alert" title={configError}>! {configError}</span>}<button type="button" className="tape-edit" disabled={!ready} aria-label="Personalizar faixa de cotações" onClick={() => void openEditor()}><Icon name="settings" size={13} /><span>Personalizar</span></button></>;
  if (!tape) return <><div className="tape is-empty" role="status"><span className="tape-message">{failed ? "Cotações indisponíveis no momento." : "Carregando cotações…"}</span>{personalize}</div>{editor}</>;
  if (!tape.items.length) return <><div className="tape is-empty" role="status"><span className="tape-message">Faixa vazia. Escolha os ativos que quer acompanhar.</span>{personalize}</div>{editor}</>;
  const list = (hidden?: boolean) => <ul className="tape-list" aria-hidden={hidden || undefined}>{tape.items.map(item => <li key={item.key} className={flashes[item.key] ? `is-flash-${flashes[item.key]}` : undefined}
    title={item.available ? `${item.label}: ${item.source}, referência ${(item.as_of ?? "").split("-").reverse().join("/")}` : `${item.label}: sem cotação no Yahoo Finance`}>
    <b>{item.label}</b>
    <span className="tape-tick">{flashes[item.key] && <><span aria-hidden="true">{flashes[item.key] === "up" ? "▲" : "▼"}</span><span className="visually-hidden">{flashes[item.key] === "up" ? "cotação subiu" : "cotação caiu"}</span></>}</span>
    {item.available && item.value !== null ? <><span>{formatValue(item.value, item.unit, item.digits, item.currency ?? "BRL")}</span><Change value={item.change} unit={item.change_unit} /></> : <span className="tape-na">— indisponível</span>}
  </li>)}</ul>;
  const stale = tape.stale || failed;
  const updatedLabel = tape.updated_at ? formatBrasilia(tape.updated_at, false).replace(" (horário de Brasília)", "") : "sem horário";
  return <><section className="tape" aria-label="Cotações com atraso" data-paused={paused}>
    <div className="tape-viewport"><div className="tape-track" style={{ animationDuration: `${tape.items.length * 5}s` }}>{list()}{list(true)}</div></div>
    {stale && <span className="tape-stale-flag is-stale-data">! Desatualizado</span>}
    <span className="tape-source">Yahoo · atraso · {updatedLabel}</span>
    <button type="button" className="tape-toggle" aria-pressed={paused} aria-label={paused ? "Retomar rolagem das cotações" : "Pausar rolagem das cotações"} onClick={() => setPaused(!paused)}><Icon name={paused ? "play" : "pause"} size={13} filled /></button>
    {personalize}
  </section>{editor}</>;
}

function Clock() {
  const [now, setNow] = useState<Date | null>(null);
  useEffect(() => {
    setNow(new Date());
    // Half-minute refresh keeps HH:MM accurate without a per-second shell re-render.
    const timer = window.setInterval(() => setNow(new Date()), 30000);
    return () => window.clearInterval(timer);
  }, []);
  if (!now) return <span className="cmd-clock" />;
  const open = sessionOpen(now);
  return <span className="cmd-clock" title="Horário de Brasília. Pregão regular estimado pelo relógio (10h às 17h, dias úteis); feriados não são considerados.">
    <span className={`cmd-market is-${open ? "open" : "closed"}`}><span aria-hidden="true">{open ? "●" : "○"}</span>B3 {open ? "aberta" : "fechada"}</span>
    <time>{brasiliaClock.format(now)}</time><small>BRT</small>
  </span>;
}

/**
 * Platform-aware ⌘K / Ctrl K hint. Starts with the portable label so the server render
 * and the first client paint agree, then upgrades on macOS after mount.
 */
function useShortcutHint() {
  const [hint, setHint] = useState("Ctrl K");
  useEffect(() => {
    if (/Mac|iPhone|iPad|iPod/i.test(navigator.userAgent)) setHint("⌘K");
  }, []);
  return hint;
}

/**
 * The Bloco mark: three portfolio weights laid out as a treemap that spells "B". Shades follow
 * the active theme's brand ramp by block size; the wordmark beside it carries the name.
 * The boot screen animates the blocks by class. Keep in step with public/logo.svg and the favicons.
 */
export function BrandMark({ className = "cmd-mark" }: { className?: string }) {
  return <svg className={className} viewBox="0 0 24 24" width="24" height="24" aria-hidden="true" focusable="false">
    <rect className="mark-block mark-stem" x="3" y="2" width="7" height="20" rx="1.2" fill="var(--brand-400)" />
    <path className="mark-block mark-low" d="M13.2 13H16.5A4.5 4.5 0 0 1 16.5 22H13.2A1.2 1.2 0 0 1 12 20.8V14.2A1.2 1.2 0 0 1 13.2 13Z" fill="var(--brand-600)" />
    <path className="mark-block mark-high" d="M13.2 2H14.5A4.5 4.5 0 0 1 14.5 11H13.2A1.2 1.2 0 0 1 12 9.8V3.2A1.2 1.2 0 0 1 13.2 2Z" fill="var(--brand-700)" />
  </svg>;
}

type Flash = { text: string; tone: "positive" | "negative" | "info"; undo?: { tickers: string[]; revision: number } };
type Option =
  | { kind: "batch"; stocks: Stock[]; truncatedCount: number }
  | { kind: "view"; view: View }
  | { kind: "stock"; stock: Stock };

function CommandSearch({ onFlash, compact }: { onFlash: (flash: Flash) => void; compact: boolean }) {
  const { session, setSelection, toggleFavorite, upsertStocks } = useApp();
  const router = useRouter();
  const id = useId();
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const busy = useRef(false);
  const shortcut = useShortcutHint();
  const selection = session?.selection ?? [];

  const picker = useAssetPicker({ selection, pageSize: 10, enabled: open });
  // `useAssetPicker` defers the query before ranking so typing stays synchronous in the input.
  const deferredQuery = useDeferredValue(picker.query);
  const settling = picker.settling || deferredQuery !== picker.query;

  const options = useMemo<Option[]>(() => {
    const head: Option[] = [];
    if (picker.page === 1 && picker.batch && picker.batch.addable.length > 0) {
      head.push({ kind: "batch", stocks: picker.batch.addable, truncatedCount: picker.batch.truncatedCount });
    }
    const needle = deferredQuery.trim().toLocaleLowerCase("pt-BR");
    if (picker.page === 1 && needle && !picker.filter) {
      for (const view of views) {
        if (view.key.toLowerCase() === needle || view.label.toLocaleLowerCase("pt-BR").startsWith(needle)) {
          head.push({ kind: "view", view });
        }
      }
    }
    return [...head, ...picker.items.map(stock => ({ kind: "stock" as const, stock }))];
  }, [picker.page, picker.batch, deferredQuery, picker.items, picker.filter]);

  useEffect(() => {
    const focus = () => { input.current?.focus(); input.current?.select(); setOpen(true); };
    window.addEventListener("b3lab:focus-search", focus);
    return () => window.removeEventListener("b3lab:focus-search", focus);
  }, []);

  const current = options.length ? Math.max(0, clampActiveIndex(active, options.length)) : -1;

  function move(next: number) {
    if (!options.length) return;
    const position = Math.max(0, Math.min(next, options.length - 1));
    setOpen(true);
    setActive(position);
    list.current?.children[position]?.scrollIntoView({ block: "nearest" });
  }

  async function choose(option: Option | undefined, viaKeyboard = false) {
    if (!option || busy.current) return;
    if (option.kind === "view") {
      picker.clearQuery();
      setOpen(false);
      router.push(option.view.href);
      return;
    }
    if (option.kind === "batch") {
      const before = [...selection];
      busy.current = true;
      upsertStocks(option.stocks);
      try {
        const addedTickers = option.stocks.map(item => item.ticker);
        const updated = await setSelection(cur => {
          const next = [...cur];
          for (const ticker of addedTickers) {
            if (!next.includes(ticker) && next.length < MAX_SELECTION) next.push(ticker);
          }
          return next;
        });
        picker.clearQuery();
        setActive(0);
        onFlash({
          text: `${addedTickers.length} ${addedTickers.length === 1 ? "ativo adicionado" : "ativos adicionados"} à seleção (${updated.selection.length}/${MAX_SELECTION}).`,
          tone: "positive",
          undo: { tickers: before, revision: updated.revision },
        });
      } catch (reason) {
        onFlash({ text: reason instanceof Error ? reason.message : String(reason), tone: "negative" });
      } finally {
        busy.current = false;
      }
      return;
    }

    const ticker = option.stock.ticker;
    const before = [...selection];
    const removing = before.includes(ticker);
    if (!removing && before.length >= MAX_SELECTION) {
      onFlash({ text: SELECTION_FULL_MESSAGE, tone: "negative" });
      return;
    }
    busy.current = true;
    if (!removing) upsertStocks([option.stock]);
    try {
      const updated = await setSelection(cur => removing ? cur.filter(item => item !== ticker) : cur.includes(ticker) ? [...cur] : [...cur, ticker]);
      onFlash({
        text: removing ? `${ticker} removida da seleção.` : `${ticker} adicionada à seleção (${updated.selection.length}/${MAX_SELECTION}).`,
        tone: "positive",
        undo: { tickers: before, revision: updated.revision },
      });
      if (viaKeyboard && picker.query) {
        window.requestAnimationFrame(() => input.current?.select());
      }
    } catch (reason) {
      onFlash({ text: reason instanceof Error ? reason.message : String(reason), tone: "negative" });
    } finally {
      busy.current = false;
    }
  }

  const expanded = open && options.length > 0;
  const filterPills: { key: PickerFilter; label: string }[] = [
    ASSET_CLASS_FILTERS[0],
    ...(picker.watchlist.length ? [{ key: "favorites" as const, label: `Favoritos (${picker.watchlist.length})` }] : []),
    ...ASSET_CLASS_FILTERS.slice(1),
  ];

  return <div className="cmd-search" onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOpen(false); }}>
    <svg className="cmd-prompt-icon" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false"><circle cx="7.2" cy="7.2" r="4.8" /><path d="m11 11 3.2 3.2" /></svg>
    <input ref={input} type="search" role="combobox" aria-autocomplete="list" aria-expanded={expanded} autoComplete="off" spellCheck={false} value={picker.query}
      aria-label="Buscar ativos por código, empresa ou setor" aria-keyshortcuts="Control+K Meta+K" aria-controls={expanded ? `${id}-list` : undefined} aria-activedescendant={expanded && current >= 0 ? `${id}-${current}` : undefined}
      placeholder={compact ? "Busca rápida" : "Busca rápida de ativos"}
      onFocus={() => setOpen(true)} onClick={() => setOpen(true)}
      onChange={event => { picker.setQuery(event.target.value); setActive(0); setOpen(true); }}
      onKeyDown={event => {
        if (event.key === "ArrowDown" && options.length) { event.preventDefault(); move(open ? current + 1 : 0); }
        else if (event.key === "ArrowUp" && options.length) { event.preventDefault(); move(Math.max(current - 1, 0)); }
        else if (event.key === "PageDown" && open && picker.page < picker.totalPages) { event.preventDefault(); picker.nextPage(); }
        else if (event.key === "PageUp" && open && picker.page > 1) { event.preventDefault(); picker.prevPage(); }
        else if (event.key === "Enter" && expanded && current >= 0) { event.preventDefault(); if (!settling) void choose(options[current], true); }
        else if (event.key === "Escape") { event.preventDefault(); if (open) setOpen(false); else if (picker.query) picker.clearQuery(); else input.current?.blur(); }
      }} />
    {picker.query && <button type="button" className="cmd-clear" aria-label="Limpar busca" onMouseDown={event => event.preventDefault()} onClick={() => { picker.clearQuery(); setActive(0); input.current?.focus(); }}><Icon name="close" size={14} /></button>}
    {!compact && <kbd className="cmd-kbd" aria-hidden="true">{shortcut}</kbd>}
    {open && <div className="cmd-dropdown">
      <div className="picker-cats" role="group" aria-label="Filtrar por classe de ativo">
        {filterPills.map(item => <button type="button" key={item.key || "all"} aria-pressed={picker.filter === item.key}
          onMouseDown={event => event.preventDefault()} onClick={() => { picker.setFilter(item.key); setActive(0); input.current?.focus(); }}>{item.label}</button>)}
      </div>
      {picker.isFull && <p className="picker-full-note" role="status">Seleção cheia ({MAX_SELECTION}/{MAX_SELECTION}) — desmarque um ativo (✓) para abrir espaço.</p>}
      {expanded ? <ul ref={list} className="cmd-results" id={`${id}-list`} role="listbox" aria-label="Resultados da busca" aria-busy={settling || undefined}>
        {options.map((option, index) => {
          const selected = option.kind === "stock" && selection.includes(option.stock.ticker);
          const favorite = option.kind === "stock" && picker.watchlist.includes(option.stock.ticker);
          const disabledOption = option.kind === "stock" && !selected && picker.isFull;
          const key = option.kind === "batch" ? "__batch__" : option.kind === "view" ? option.view.key : option.stock.ticker;
          return <li key={key} id={`${id}-${index}`} role="option" aria-selected={index === current} aria-disabled={disabledOption || undefined}
            data-market={option.kind === "stock" && option.stock.share_step ? "TD" : undefined}
            className={`cmd-option${selected ? " is-selected" : ""}${option.kind === "batch" ? " is-batch" : ""}`}
            onMouseMove={() => { if (index !== current) setActive(index); }} onMouseDown={event => event.preventDefault()} onClick={() => void choose(option, false)}>
            {option.kind === "batch" ? <>
              <span className="cmd-option-mark" aria-hidden="true"><Icon name="plus" size={14} /></span>
              <b>+{option.stocks.length}</b>
              <span className="cmd-option-name">
                Adicionar {option.stocks.map(s => s.ticker).join(", ")}
                {option.truncatedCount > 0 && <small>+{option.truncatedCount} acima do limite de {MAX_SELECTION}</small>}
              </span>
              <span className="cmd-option-liq" />
              <span className="cmd-option-hint">adicionar</span>
              <span />
            </> : option.kind === "view" ? <>
              <span className="cmd-option-mark" aria-hidden="true"><PageIcon href={option.view.href} /></span><b>{option.view.key}</b><span className="cmd-option-name">Ir para {option.view.label}</span><span className="cmd-option-liq" /><span className="cmd-option-hint">abrir</span><span />
            </> : <>
              <span className="cmd-option-mark" aria-hidden="true"><Icon name={selected ? "check" : "plus"} size={14} /></span>
              <b>{option.stock.ticker}</b>
              <span className="cmd-option-name">{option.stock.company || "Ativo"}<small>{assetBadge(option.stock)} · {option.stock.sector || "Mercado"}</small></span>
              <span className="cmd-option-liq" title="Volume financeiro médio diário em 2 meses">{option.stock.liquidity === null ? option.stock.currency ?? "—" : formatCompactValue(option.stock.liquidity, "money", 1)}</span>
              <span className="cmd-option-hint">{selected ? "remover" : picker.isFull ? "cheia" : "adicionar"}</span>
              <button type="button" className="cmd-star" tabIndex={-1} aria-pressed={favorite} aria-label={favorite ? `Remover ${option.stock.ticker} dos favoritos` : `Adicionar ${option.stock.ticker} aos favoritos`}
                onMouseDown={event => event.preventDefault()}
                onClick={event => { event.stopPropagation(); void toggleFavorite(option.stock.ticker).catch(reason => onFlash({ text: String(reason instanceof Error ? reason.message : reason), tone: "negative" })); }}><Icon name="star" filled={favorite} /></button>
            </>}
          </li>;
        })}
      </ul> : <p className="cmd-empty" role="status">{picker.searching ? "Buscando ativos…" : "Nenhum resultado. Tente outro código ou nome de empresa."}</p>}
      <div className="picker-pager cmd-pager">
        <span className="picker-pager-info">
          {picker.searching ? "Buscando…" : `${picker.total} ${picker.total === 1 ? "ativo" : "ativos"}`}
          {picker.totalPages > 1 ? ` · Pág. ${picker.page}/${picker.totalPages}` : ""}
          {" · ↑↓ · Enter · PgUp/PgDn · Esc"}
        </span>
        {picker.totalPages > 1 && <span className="picker-pager-nav">
          <button type="button" disabled={picker.page <= 1} onMouseDown={event => event.preventDefault()} onClick={() => { picker.prevPage(); input.current?.focus(); }}>← Anterior</button>
          <button type="button" disabled={picker.page >= picker.totalPages} onMouseDown={event => event.preventDefault()} onClick={() => { picker.nextPage(); input.current?.focus(); }}>Próxima →</button>
        </span>}
      </div>
    </div>}
  </div>;
}

/** ⌘K / Ctrl K always targets the global command search, whatever the page. */
export function focusCommandSearch() {
  window.dispatchEvent(new Event("b3lab:focus-search"));
}

/** `/` targets the in-page picker when visible (or inside an expandable pane), falling back to the global search. */
export function focusStockSearch() {
  const local = document.querySelector<HTMLInputElement>(".stock-picker input:not([readonly])");
  if (local) {
    const collapsedPane = local.closest<HTMLElement>('.pane[data-open="false"]');
    if (collapsedPane) {
      const toggle = collapsedPane.querySelector<HTMLButtonElement>(".pane-bar h2 button");
      if (toggle) {
        toggle.click();
        window.requestAnimationFrame(() => window.dispatchEvent(new Event("b3lab:focus-picker")));
        return;
      }
    }
    if (local.offsetParent !== null) {
      window.dispatchEvent(new Event("b3lab:focus-picker"));
      return;
    }
  }
  window.dispatchEvent(new Event("b3lab:focus-search"));
}

function TrayQuickAdd({ selection, onToggle, onAddMany }: { selection: readonly string[]; onToggle: (stock: Stock) => Promise<void>; onAddMany: (stocks: Stock[]) => Promise<void> }) {
  const id = useId();
  const input = useRef<HTMLInputElement>(null);
  const [active, setActive] = useState(0);
  const [focused, setFocused] = useState(false);
  const picker = useAssetPicker({ selection, pageSize: 6, enabled: true });
  const hasBatch = Boolean(picker.batch && picker.batch.addable.length > 0);
  const showResults = focused || picker.query.trim().length > 0;
  const optionCount = (hasBatch ? 1 : 0) + picker.items.length;
  const current = optionCount ? Math.max(0, clampActiveIndex(active, optionCount)) : -1;

  function trigger(position: number, viaKeyboard = false) {
    if (hasBatch && position === 0 && picker.batch) {
      void onAddMany(picker.batch.addable).then(() => {
        picker.clearQuery();
        setActive(0);
        if (viaKeyboard) input.current?.focus();
      });
      return;
    }
    const stock = picker.items[hasBatch ? position - 1 : position];
    if (!stock) return;
    void onToggle(stock).then(() => {
      if (viaKeyboard && picker.query) window.requestAnimationFrame(() => input.current?.select());
    });
  }

  return <div className="tray-search" onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setFocused(false); }}>
    <div className="picker-input-wrap">
      <input
        ref={input}
        id={id}
        type="search"
        role="combobox"
        autoComplete="off"
        spellCheck={false}
        aria-label="Adicionar ativo direto na seleção"
        aria-autocomplete="list"
        aria-expanded={showResults && optionCount > 0}
        aria-controls={showResults && optionCount > 0 ? `${id}-list` : undefined}
        placeholder="Adicionar ticker ou lista (ex. PETR4, VALE3)"
        value={picker.query}
        onFocus={() => setFocused(true)}
        onChange={event => { picker.setQuery(event.target.value); setActive(0); setFocused(true); }}
        onKeyDown={event => {
          if (event.key === "ArrowDown" && optionCount) { event.preventDefault(); setFocused(true); setActive(Math.min(current + 1, optionCount - 1)); }
          else if (event.key === "ArrowUp" && optionCount) { event.preventDefault(); setActive(Math.max(current - 1, 0)); }
          else if (event.key === "PageDown" && picker.page < picker.totalPages) { event.preventDefault(); picker.nextPage(); }
          else if (event.key === "PageUp" && picker.page > 1) { event.preventDefault(); picker.prevPage(); }
          else if (event.key === "Enter" && showResults && current >= 0) { event.preventDefault(); trigger(current, true); }
          else if (event.key === "Escape" && picker.query) { event.preventDefault(); event.stopPropagation(); picker.clearQuery(); setActive(0); }
        }}
      />
      {picker.query && <button type="button" className="picker-clear" aria-label="Limpar busca" onMouseDown={event => event.preventDefault()} onClick={() => { picker.clearQuery(); setActive(0); input.current?.focus(); }}><Icon name="close" size={14} /></button>}
    </div>
    {showResults && <div className="tray-results-box">
      {optionCount > 0 ? <ul className="tray-results" id={`${id}-list`} role="listbox" aria-label="Sugestões para adicionar">
        {hasBatch && picker.batch && <li key="__batch__" role="option" aria-selected={current === 0} className="is-batch"
          onMouseMove={() => { if (current !== 0) setActive(0); }} onMouseDown={event => event.preventDefault()} onClick={() => trigger(0, false)}>
          <span className="tray-mark" aria-hidden="true"><Icon name="plus" size={14} /></span>
          <b>+{picker.batch.addable.length}</b>
          <span>{picker.batch.addable.map(s => s.ticker).join(", ")}</span>
        </li>}
        {picker.items.map((stock, idx) => {
          const position = (hasBatch ? 1 : 0) + idx;
          const selected = selection.includes(stock.ticker);
          const rowDisabled = !selected && picker.isFull;
          return <li key={stock.ticker} role="option" aria-selected={current === position} aria-disabled={rowDisabled || undefined}
            className={selected ? "is-selected" : undefined}
            onMouseMove={() => { if (current !== position) setActive(position); }} onMouseDown={event => event.preventDefault()} onClick={() => { if (!rowDisabled) trigger(position, false); }}>
            <span className="tray-mark" aria-hidden="true"><Icon name={selected ? "check" : "plus"} size={14} /></span>
            <b>{stock.ticker}</b>
            <span>{stock.company || stock.sector || "Ativo"}</span>
          </li>;
        })}
      </ul> : <p className="tray-search-empty" role="status">{picker.searching ? "Buscando…" : "Nenhum ativo encontrado."}</p>}
      {picker.totalPages > 1 && <div className="picker-pager tray-pager">
        <span className="picker-pager-info">Pág. {picker.page}/{picker.totalPages} ({picker.total})</span>
        <span className="picker-pager-nav">
          <button type="button" disabled={picker.page <= 1} onMouseDown={event => event.preventDefault()} onClick={() => { picker.prevPage(); input.current?.focus(); }}>←</button>
          <button type="button" disabled={picker.page >= picker.totalPages} onMouseDown={event => event.preventDefault()} onClick={() => { picker.nextPage(); input.current?.focus(); }}>→</button>
        </span>
      </div>}
    </div>}
  </div>;
}

function SelectionChips({ onFlash }: { onFlash: (flash: Flash) => void }) {
  const { session, stocks, setSelection, upsertStocks } = useApp();
  const [open, setOpen] = useState(false);
  const [hidden, setHidden] = useState(0);
  const shortcut = useShortcutHint();
  const root = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const selection = session?.selection ?? [];
  const watchlist = session?.watchlist ?? [];
  const selectionKey = selection.join();
  useLayoutEffect(() => {
    const element = list.current;
    if (!element) return;
    // Chips wrap onto clipped lines when the bar is full; count them so the "+N" stays honest.
    const measure = () => {
      const chips = Array.from(element.children) as HTMLElement[];
      if (!chips.length) { setHidden(0); return; }
      setHidden(chips.filter(chip => chip.offsetTop > chips[0].offsetTop).length);
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [selectionKey]);
  const known = new Map(stocks.map(stock => [stock.ticker, stock.company]));
  useEffect(() => {
    if (!open) return;
    const onPointer = (event: PointerEvent) => { if (!root.current?.contains(event.target as Node)) setOpen(false); };
    const onKey = (event: KeyboardEvent) => { if (event.key === "Escape") setOpen(false); };
    document.addEventListener("pointerdown", onPointer);
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("pointerdown", onPointer); document.removeEventListener("keydown", onKey); };
  }, [open]);
  async function update(next: string[], text: string) {
    const before = [...selection];
    try { const updated = await setSelection(next); onFlash({ text, tone: "positive", undo: { tickers: before, revision: updated.revision } }); }
    catch (reason) { onFlash({ text: reason instanceof Error ? reason.message : String(reason), tone: "negative" }); }
  }
  const remove = (ticker: string) => void update(selection.filter(item => item !== ticker), `${ticker} removida da seleção.`);
  const toggleStock = async (stock: Stock) => {
    const removing = selection.includes(stock.ticker);
    if (!removing && selection.length >= MAX_SELECTION) {
      onFlash({ text: SELECTION_FULL_MESSAGE, tone: "negative" });
      return;
    }
    if (!removing) upsertStocks([stock]);
    const next = removing ? selection.filter(item => item !== stock.ticker) : [...selection, stock.ticker];
    await update(next, removing ? `${stock.ticker} removida da seleção.` : `${stock.ticker} adicionada à seleção (${next.length}/${MAX_SELECTION}).`);
  };
  const addMany = async (items: Stock[]) => {
    if (!items.length) return;
    upsertStocks(items);
    const next = [...selection];
    let added = 0;
    for (const item of items) {
      if (!next.includes(item.ticker) && next.length < MAX_SELECTION) {
        next.push(item.ticker);
        added++;
      }
    }
    if (!added) { onFlash({ text: SELECTION_FULL_MESSAGE, tone: "negative" }); return; }
    await update(next, `${added} ${added === 1 ? "ativo adicionado" : "ativos adicionados"} à seleção (${next.length}/${MAX_SELECTION}).`);
  };
  const unaddedFavorites = watchlist.filter(ticker => !selection.includes(ticker));
  const addFavorites = () => {
    const capacity = Math.max(0, MAX_SELECTION - selection.length);
    const toAdd = unaddedFavorites.slice(0, capacity);
    if (!toAdd.length) { onFlash({ text: SELECTION_FULL_MESSAGE, tone: "negative" }); return; }
    const next = [...selection, ...toAdd];
    void update(next, `${toAdd.length} ${toAdd.length === 1 ? "favorito adicionado" : "favoritos adicionados"} à seleção (${next.length}/${MAX_SELECTION}).`);
  };

  return <div className="cmd-selection" ref={root}>
    <button type="button" className="cmd-count" aria-expanded={open} aria-haspopup="true" onClick={() => setOpen(value => !value)} title="Editar a seleção de ativos">
      <span>Seleção</span><b>{selection.length}/{MAX_SELECTION}</b><span className="visually-hidden">{selection.length === 1 ? "ativo selecionado" : "ativos selecionados"}</span>
    </button>
    <ul className="cmd-chips" ref={list} aria-label="Ativos selecionados">
      {selection.map((ticker, index) => <li key={ticker} className="chip" title={known.get(ticker) ?? ticker}>
        <i style={{ background: tickerColor(index) }} aria-hidden="true" />{ticker}
        <button type="button" aria-label={`Remover ${ticker}`} onClick={() => remove(ticker)}><Icon name="close" size={14} /></button>
      </li>)}
    </ul>
    {hidden > 0 && <button type="button" className="cmd-more" aria-expanded={open} onClick={() => setOpen(value => !value)} aria-label={`Mais ${hidden} ${hidden === 1 ? "ativo" : "ativos"} na seleção`}>+{hidden}</button>}
    {open && <div className="tray" role="group" aria-label="Editar seleção">
      <p className="tray-head">Seleção · {selection.length}/{MAX_SELECTION}</p>
      <TrayQuickAdd selection={selection} onToggle={toggleStock} onAddMany={addMany} />
      {selection.length ? <ol>{selection.map((ticker, index) => <li key={ticker}>
        <i style={{ background: tickerColor(index) }} aria-hidden="true" /><b>{ticker}</b><span>{known.get(ticker) ?? "Fora da lista B3"}</span>
        <button type="button" aria-label={`Remover ${ticker}`} onClick={() => remove(ticker)}><Icon name="close" size={14} /></button>
      </li>)}</ol> : <p className="tray-empty">Nenhum ativo selecionado. Busque acima ou use {shortcut}.</p>}
      <div className="tray-foot">
        {unaddedFavorites.length > 0 && selection.length < MAX_SELECTION && (
          <button type="button" onClick={addFavorites}><Icon name="star" filled /> Favoritos (+{Math.min(unaddedFavorites.length, MAX_SELECTION - selection.length)})</button>
        )}
        {selection.length > 0 && <button type="button" onClick={() => void update([], "Seleção limpa.")}>Limpar</button>}
      </div>
    </div>}
  </div>;
}

export default function Shell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const { session, setSelection, loading, openTutorial } = useApp();
  const [marketState, setMarketState] = useState<MarketState>({ strip: null, error: null, refreshing: false });
  const refreshMarket = useRef<() => void>(() => {});
  const market = useMemo<Market>(() => ({ ...marketState, refresh: () => refreshMarket.current() }), [marketState]);
  const [busy, setBusy] = useState(false);
  // The 2px top-bar line only shows after 180ms of continuous work and stays 320ms once shown,
  // so quick requests never flash and the bar never strobes. Timed in JS, not CSS delay.
  const [lineVisible, setLineVisible] = useState(false);
  const [menu, setMenu] = useState(false);
  const menuButton = useRef<HTMLButtonElement>(null);
  const [compact, setCompact] = useState(false);
  const [flash, setFlash] = useState<Flash | null>(null);
  // The destination tab highlights on pointer-down, before the route chunk and data resolve.
  const [pendingHref, setPendingHref] = useState<string | null>(null);
  const [isNavigating, startTransition] = useTransition();
  const warmedRoutes = useRef(false);
  const view = views.find(item => item.href === pathname);
  const selectionCount = session?.selection.length ?? 0;
  const go = useCallback((href: string) => {
    if (href === pathname) { setPendingHref(null); return; }
    setPendingHref(href);
    startTransition(() => router.push(href));
  }, [pathname, router]);
  /** Hover/focus intent: fetch the route chunk and warm read-only data, never server state. */
  const warmIntent = useCallback((href: string) => {
    router.prefetch(href);
    if (href === "/portfolio" || href === "/simulacao") preloadPlotly();
  }, [router]);
  useEffect(() => { if (!isNavigating) setPendingHref(null); }, [isNavigating, pathname]);
  // After the session settles, spend idle time on the five route chunks and the Plotly bundle.
  useEffect(() => {
    if (loading || !session || warmedRoutes.current) return;
    let idle = 0;
    let timer = 0;
    const warm = () => {
      if (warmedRoutes.current) return;
      warmedRoutes.current = true;
      for (const item of views) router.prefetch(item.href);
      preloadPlotly();
    };
    if (typeof window.requestIdleCallback === "function") idle = window.requestIdleCallback(warm, { timeout: 2000 });
    else timer = window.setTimeout(warm, 600);
    return () => {
      if (idle && typeof window.cancelIdleCallback === "function") window.cancelIdleCallback(idle);
      if (timer) window.clearTimeout(timer);
    };
  }, [loading, session, router]);
  useEffect(() => subscribeActivity(setBusy), []);
  useEffect(() => {
    if (busy) {
      const timer = window.setTimeout(() => setLineVisible(true), 180);
      return () => window.clearTimeout(timer);
    }
    const timer = window.setTimeout(() => setLineVisible(false), 320);
    return () => window.clearTimeout(timer);
  }, [busy]);
  useEffect(() => {
    const query = window.matchMedia("(max-width: 900px)");
    const sync = () => setCompact(query.matches);
    sync();
    query.addEventListener("change", sync);
    return () => query.removeEventListener("change", sync);
  }, []);
  useEffect(() => {
    let active = true;
    const loader = createStripLoader(async manual => {
      // A manual refresh bypasses the server cache through the protected API client.
      if (manual) return api<Strip>("/api/market/strip/refresh", undefined, "POST");
      // Plain fetch: background refreshes should not drive the shell's activity indicator.
      const response = await fetch("/api/market/strip", { credentials: "same-origin", cache: "no-store" });
      if (!response.ok) throw new Error("A atualização automática falhou.");
      return response.json() as Promise<Strip>;
    }, state => { if (active) setMarketState(state); });
    const load = () => { if (document.visibilityState !== "hidden") void loader.load(); };
    const onVisible = () => { if (document.visibilityState === "visible") load(); };
    refreshMarket.current = () => void loader.refresh();
    load();
    const timer = setInterval(load, refreshMs);
    document.addEventListener("visibilitychange", onVisible);
    return () => { active = false; refreshMarket.current = () => {}; clearInterval(timer); document.removeEventListener("visibilitychange", onVisible); };
  }, []);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.target instanceof Element && event.target.closest("dialog[open]")) return;
      const typing = event.target instanceof Element && !!event.target.closest("input, textarea, select, [contenteditable='true']");
      const viewIndex = /^F[1-5]$/.test(event.key) ? Number(event.key.slice(1)) - 1 : event.altKey && !event.ctrlKey && !event.metaKey && /^Digit[1-5]$/.test(event.code) ? Number(event.code.slice(5)) - 1 : -1;
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") { event.preventDefault(); focusCommandSearch(); }
      else if (event.key === "/" && !typing && !event.metaKey && !event.ctrlKey && !event.altKey) { event.preventDefault(); focusStockSearch(); }
      else if (viewIndex >= 0 && !event.shiftKey) { event.preventDefault(); go(views[viewIndex].href); }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [go]);
  useEffect(() => { setMenu(false); }, [pathname]);
  useEffect(() => {
    const closeMenu = () => setMenu(false);
    window.addEventListener("b3lab:focus-search", closeMenu);
    window.addEventListener("b3lab:focus-picker", closeMenu);
    return () => {
      window.removeEventListener("b3lab:focus-search", closeMenu);
      window.removeEventListener("b3lab:focus-picker", closeMenu);
    };
  }, []);
  useEffect(() => {
    if (!flash) return;
    const timer = window.setTimeout(() => setFlash(null), flash.undo ? 9000 : 5000);
    return () => window.clearTimeout(timer);
  }, [flash]);
  const showFlash = useCallback((next: Flash) => setFlash(next), []);
  async function undo(before: string[]) {
    setFlash(null);
    try { await setSelection(before); setFlash({ text: "Seleção anterior restaurada.", tone: "info" }); }
    catch (reason) { setFlash({ text: reason instanceof Error ? reason.message : String(reason), tone: "negative" }); }
  }
  return <MarketContext value={market}>
    <div className="mesa" data-menu={menu ? "open" : undefined} data-busy={lineVisible ? "true" : undefined}>
      <a className="skip-link" href="#conteudo">Pular para o conteúdo</a>
      <header className="cmd" onKeyDown={event => {
        if (!menu || event.key !== "Escape" || event.defaultPrevented) return;
        const target = event.target;
        if (!(target instanceof Element) || !target.closest(".cmd-menu, .cmd-drawer")) return;
        event.preventDefault();
        setMenu(false);
        menuButton.current?.focus();
      }}>
        <Link href="/" className="cmd-brand" aria-label="B3Lab, Início" onClick={() => setPendingHref(null)}><BrandMark /><span className="cmd-word"><b>B3</b>Lab</span></Link>
        <CommandSearch onFlash={showFlash} compact={compact} />
        {/* One nav for every width: a tab strip in the command bar on desktop, a fixed bottom tab bar at <= 900px. */}
        <nav className="cmd-views" aria-label="Páginas do B3Lab">{views.map(view => {
          const ready = !session || !view.ready || view.ready(session);
          const pending = pendingHref === view.href && pathname !== view.href;
          return <Link key={view.href} href={view.href}
            data-pending={pending ? "true" : undefined}
            onClick={event => {
              setMenu(false);
              // Modified clicks stay native: new tab, download, and context menus keep working.
              if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
              event.preventDefault();
              go(view.href);
            }}
            onPointerEnter={() => warmIntent(view.href)} onFocus={() => warmIntent(view.href)}
            aria-current={pathname === view.href ? "page" : undefined} aria-keyshortcuts={`${view.key} Alt+${view.key.slice(1)}`} title={`${view.label} (${view.key} ou Alt+${view.key.slice(1)})${ready ? "" : ` · ${view.requirement}`}`}>
            <PageIcon href={view.href} />{view.label}<kbd aria-hidden="true">{view.key}</kbd>{view.ready && <span className={`cmd-ready${ready ? " is-ready" : ""}`} aria-hidden="true" />}
            {!ready && <small className="cmd-req">{view.requirement}</small>}
          </Link>;
        })}</nav>
        <button ref={menuButton} type="button" className="cmd-menu" aria-expanded={menu} aria-controls="cmd-drawer" onClick={() => setMenu(value => !value)}>
          <Icon name={menu ? "close" : "menu"} /><span className="cmd-menu-label">{menu ? "Fechar" : "Mais"}</span>
          {!menu && selectionCount > 0 && <b className="cmd-menu-count">{selectionCount}<span className="visually-hidden">{selectionCount === 1 ? " ativo selecionado" : " ativos selecionados"}</span></b>}
        </button>
        <div className="cmd-drawer" id="cmd-drawer">
          <SelectionChips onFlash={showFlash} />
          <button type="button" className="cmd-tutorial" onClick={() => { setMenu(false); openTutorial(); }}><Icon name="tutorial" />Ver tutorial</button>
          <Clock />
        </div>
      </header>
      <Tape />
      <div className="shell-feedback" role="status">
        {flash && <div className={`shell-message is-${flash.tone}`}><span>{flash.text}</span>{flash.undo && flash.undo.revision === session?.revision && <button type="button" onClick={() => void undo(flash.undo!.tickers)}>Desfazer</button>}</div>}
      </div>
      <main id="conteudo" className="mesa-main" tabIndex={-1}>
        {!loading && view && <header className="workspace-intro">
          <div><h1><PageIcon href={view.href} />{view.title ?? view.label}</h1><p>{view.description}</p></div>
          {pathname === "/" && session && <button type="button" className="intro-link" onClick={openTutorial}><Icon name="tutorial" />Ver tutorial</button>}
        </header>}
        {children}
      </main>
      <footer className="status">
        <span className={`status-activity${busy ? " is-busy" : ""}`}><span aria-hidden="true">{busy ? "◐" : "●"}</span>{busy ? "Processando" : "Pronto"}</span>
        <span><Link href="/guia" aria-current={pathname === "/guia" ? "page" : undefined}>Boas-vindas</Link></span>
        {!loading && <span><button type="button" className="status-link" onClick={openTutorial}>Tutorial</button></span>}
        <ThemeSwitcher />
        <span className="status-spacer" />
        <span className="status-note">Sessão anônima · resultados temporários</span>
        <span className="status-note">Dados para pesquisa, não recomendação de investimento</span>
      </footer>
    </div>
  </MarketContext>;
}
