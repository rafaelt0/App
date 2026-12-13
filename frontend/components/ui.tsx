"use client";

import { Icon, type IconName } from "./Icon";
import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { download } from "../lib/api";
import { formatCompactValue, formatPercent, formatValue, missingValue } from "../lib/formatting";
import type { Unit } from "../lib/formatting";

export { formatCompactValue, formatPercent, formatValue, missingValue };
export type { Unit };

export type Signal = "positive" | "negative" | "warning" | "neutral" | "info";
/**
 * `signed` marks a change or return: only then do ▲▼ and red/green appear, from the sign of the value.
 * `status` and `classification` are the qualitative reading Python supplies; they render as a text tag, never as direction.
 */
export type Metric = { label: string; value: number | string | null; unit?: Unit; currency?: string; digits?: number; compact?: boolean; signed?: boolean; status?: Signal; classification?: string | null; help?: string; trend?: number[]; meter?: number };
/** `signed` colours a change or return by its sign; `plus` only writes the + of a signed score that is not a price move. */
export type Column = { key: string; label: string; unit?: Unit; unitKey?: string; currency?: string; digits?: number; signed?: boolean; plus?: boolean; compact?: boolean; sortable?: boolean };

const minus = "−";

const brasiliaZone = "America/Sao_Paulo";
const brasiliaDate = new Intl.DateTimeFormat("pt-BR", { day: "2-digit", month: "2-digit", year: "numeric", hour: "2-digit", minute: "2-digit", timeZone: brasiliaZone });
const brasiliaTime = new Intl.DateTimeFormat("pt-BR", { hour: "2-digit", minute: "2-digit", timeZone: brasiliaZone });
/** Brasília wall-clock time with the zone spelled out, so no timestamp depends on the viewer's clock. */
export function formatBrasilia(value: string, withDate = true): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return missingValue;
  return `${(withDate ? brasiliaDate : brasiliaTime).format(date)} (horário de Brasília)`;
}
/** Age of a timestamp in short pt-BR text; the caller decides whether the age matters. */
export function relativeAge(value: string, now = Date.now()): string {
  const minutes = Math.round((now - Date.parse(value)) / 60000);
  if (!Number.isFinite(minutes)) return missingValue;
  if (minutes < 1) return "agora";
  if (minutes < 60) return `há ${minutes} min`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `há ${hours} h`;
  const days = Math.round(hours / 24);
  return `há ${days} ${days === 1 ? "dia" : "dias"}`;
}

/** Same text as formatValue, with the currency or unit symbol set apart so large figures read first. `signed` writes the + of a return or change. */
export function ValueText({ value, unit = "number", digits = 2, currency = "BRL", compact = false, signed = false }: { value: unknown; unit?: Unit; digits?: number; currency?: string; compact?: boolean; signed?: boolean }) {
  const text = compact ? formatCompactValue(value, unit, 1, currency, signed) : formatValue(value, unit, digits, currency, signed);
  const exact = compact ? formatValue(value, unit, unit === "money" ? Math.max(2, digits) : digits, currency, signed) : text;
  if (compact && exact !== text) return <span title={exact} aria-label={exact}>{text}</span>;
  if (typeof value !== "number" || !Number.isFinite(value) || unit === "text") return <>{text}</>;
  if (unit === "money") {
    const parts = new Intl.NumberFormat("pt-BR", { style: "currency", currency, signDisplay: signed ? "exceptZero" : "negative", minimumFractionDigits: digits, maximumFractionDigits: digits }).formatToParts(value);
    const sign = parts.filter(part => part.type === "minusSign" || part.type === "plusSign").map(part => part.type === "plusSign" ? "+" : minus).join("");
    const symbol = parts.filter(part => part.type === "currency").map(part => part.value).join("");
    const body = parts.filter(part => !["minusSign", "plusSign", "currency", "literal"].includes(part.type)).map(part => part.value).join("");
    return <>{sign}<span className="value-unit">{symbol}</span>{body}</>;
  }
  const suffix = unit === "fraction" ? "%" : unit === "percent" ? "%" : unit === "multiple" ? "×" : "";
  if (!suffix || !text.endsWith(suffix)) return <>{text}</>;
  return <>{text.slice(0, -suffix.length).trim()}<span className="value-unit is-suffix">{suffix}</span></>;
}

/** Decorative trend line for a value already shown as text; the series comes from the API unchanged. */
export function Sparkline({ values, tone = "info" }: { values: number[]; tone?: Signal }) {
  const points = values.filter(Number.isFinite);
  if (points.length < 2) return null;
  const min = Math.min(...points), max = Math.max(...points), span = max - min || 1;
  const coords = points.map((point, index) => [index / (points.length - 1) * 100, 34 - (point - min) / span * 30]);
  const line = coords.map(([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`).join(" ");
  const [lastX, lastY] = coords[coords.length - 1];
  return <svg className={`spark is-${tone}`} viewBox="0 0 100 36" preserveAspectRatio="none" aria-hidden="true" focusable="false">
    <polygon className="spark-area" points={`0,36 ${line} 100,36`} />
    <polyline className="spark-line" points={line} vectorEffect="non-scaling-stroke" />
    <line className="spark-end" x1={lastX} x2={lastX} y1={lastY} y2={lastY} vectorEffect="non-scaling-stroke" />
  </svg>;
}

/** Matches a media query after mount; server render and first paint assume false. */
export function useMedia(query: string): boolean {
  const [matches, setMatches] = useState(false);
  useEffect(() => {
    const list = window.matchMedia(query);
    const sync = () => setMatches(list.matches);
    sync();
    list.addEventListener("change", sync);
    return () => list.removeEventListener("change", sync);
  }, [query]);
  return matches;
}

/** A titled tile of the desk grid. On narrow screens the title bar collapses and expands the body. The collapsed state is driven in CSS through `data-narrow-collapsed` / `data-open`, so the first mobile paint is already collapsed, and the body stays mounted so observers inside it still attach. */
export function Pane({ title, icon, meta, actions, children, className, area, id, flush = false, narrowCollapsed = false }: { title: ReactNode; icon?: IconName; meta?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; area?: string; id?: string; flush?: boolean; narrowCollapsed?: boolean }) {
  const titleId = useId();
  const heading = <>{icon && <Icon name={icon} />}{title}</>;
  const narrow = useMedia("(max-width: 900px)");
  const [open, setOpen] = useState(!narrowCollapsed);
  useEffect(() => setOpen(!narrowCollapsed), [narrowCollapsed]);
  return <section id={id} className={`pane${className ? ` ${className}` : ""}`} style={area ? { gridArea: area } : undefined} aria-labelledby={titleId} data-narrow-collapsed={narrowCollapsed ? "true" : undefined} data-open={open ? "true" : "false"}>
    <header className="pane-bar">
      <h2 id={titleId} className={icon ? "has-icon" : undefined}>{narrow ? <button type="button" aria-expanded={open} onClick={() => setOpen(value => !value)}><span className="pane-caret"><Icon name="chevron" size={13} /></span>{heading}</button> : heading}</h2>
      {meta && <span className="pane-meta">{meta}</span>}
      {actions && <div className="pane-actions">{actions}</div>}
    </header>
    <div className={`pane-body${flush ? " is-flush" : ""}`}>{children}</div>
  </section>;
}

/** Words for a qualitative status when Python gives no label of its own. */
const statusWords: Partial<Record<Signal, string>> = { positive: "Favorável", warning: "Atenção", negative: "Alerta" };
/** Qualitative tags stay off the direction palette: neutral when fine, tinted attention and alert otherwise. The glyph is decorative and lives in the DOM, so the text alone carries the meaning. */
const verdictTone = (status?: Signal) => status === "negative" ? "alert" : status === "warning" ? "attention" : status === "positive" ? "plain-pos" : "plain";
const verdictGlyph = (status?: Signal) => status === "negative" ? "✕" : status === "warning" ? "!" : status === "positive" ? "✓" : "•";
export function Verdict({ status, children }: { status?: Signal; children?: ReactNode }) {
  const text = children ?? (status ? statusWords[status] : undefined);
  if (!text) return null;
  return <span className={`verdict is-${verdictTone(status)}`}><span className="verdict-glyph" aria-hidden="true">{verdictGlyph(status)}</span>{" "}{text}</span>;
}
/** Python's heuristic diagnostics as tagged lines: the tag names the severity in words, the text explains it. */
export function Diagnostics({ items }: { items: { text: string; status: Signal }[] }) {
  if (!items.length) return null;
  return <ul className="diagnostics">{items.map((item, index) => <li key={`${index}-${item.text}`}><Verdict status={item.status}>{statusWords[item.status] ?? "Info"}</Verdict><span>{item.text}</span></li>)}</ul>;
}
/** Sentence boundaries are ". " followed by a capital, comparator or digit, so abbreviations like "p.p." never split a sentence. */
const thresholdCue = /(acima|abaixo|menor|maior|at[ée]|≤|≥|<|>|desconto|negativ|não garante|não representa|não é|alerta)/i;
/** An explicit numeric comparison: a digit together with a comparator word or symbol (e.g. "acima de 1", "< 1", "≥ 15%", "abaixo de −20%"). Introductory sentences that merely name a direction ("acima da taxa livre de risco", "volatilidade negativa", "Maior queda…") do not qualify. */
const numericComparisonCue = /(acima|abaixo|menor|maior|inferior|superior|at[ée]|≤|≥|<|>)/i;
const hasNumericComparison = (sentence: string) => /\d/.test(sentence) && numericComparisonCue.test(sentence);
/** Metric help without hover: the threshold/key sentence leads in plain sight and the remaining sentences sit behind a "Mais" toggle. Copy is unchanged — sentences are only reordered, never rewritten. A single-sentence help renders in full with no toggle. */
function MetricHelp({ help, label }: { help: string; label: string }) {
  const [open, setOpen] = useState(false);
  const restId = useId();
  const sentences: string[] = [];
  let start = 0;
  for (let index = 0; index < help.length - 1; index++) {
    if (help[index] === "." && help[index + 1] === " " && /[A-ZÀ-Þ<≤≥0-9]/.test(help[index + 2] ?? "")) { sentences.push(help.slice(start, index + 1)); start = index + 2; }
  }
  sentences.push(help.slice(start));
  // Explicit numeric comparisons lead; generic threshold wording is only a fallback, then the first sentence.
  let leadIndex = sentences.findIndex(hasNumericComparison);
  if (leadIndex < 0) leadIndex = sentences.findIndex(sentence => thresholdCue.test(sentence));
  if (leadIndex < 0) leadIndex = 0;
  const lead = sentences[leadIndex] ?? help;
  const rest = sentences.filter((_, index) => index !== leadIndex).join(" ");
  if (!rest) return <dd className="kv-help"><span className="kv-help-lead">{help}</span></dd>;
  return <dd className="kv-help" data-open={open ? "true" : "false"}>
    <span className="kv-help-lead">{lead}</span>{" "}
    <button type="button" className="kv-help-toggle" aria-expanded={open} aria-controls={restId} aria-label={`${open ? "Menos" : "Mais"} sobre ${label}`} onClick={() => setOpen(value => !value)}>{open ? "Menos" : "Mais"}</button>
    <span className="kv-help-rest" id={restId} hidden={!open}>{rest}</span>
  </dd>;
}
export function Metrics({ items, size = "md" }: { items: Metric[]; size?: "lg" | "md" }) {
  return <dl className={`kv-grid is-${size}`}>{items.map((item, index) => {
    const direction = item.signed && typeof item.value === "number" && Number.isFinite(item.value) && item.value !== 0 ? item.value > 0 ? "positive" : "negative" : null;
    const verdict = item.classification || (item.status ? statusWords[item.status] : undefined);
    return <div className="kv" key={`${item.label}-${index}`}>
      <dt>{item.label}</dt>
      <dd className={`kv-value${direction ? ` is-${direction}` : ""}`}>
        {direction && <span className="kv-glyph" aria-hidden="true">{direction === "positive" ? "▲" : "▼"}</span>}
        <ValueText value={item.value} unit={item.unit} digits={item.digits} currency={item.currency} compact={item.compact} signed={item.signed} />
        {verdict && <Verdict status={item.status}>{verdict}</Verdict>}
      </dd>
      {item.trend && <dd className="kv-spark"><Sparkline values={item.trend} tone={direction ?? "info"} /></dd>}
      {typeof item.meter === "number" && Number.isFinite(item.meter) && <dd className="kv-meter" aria-hidden="true"><span style={{ width: `${Math.min(1, Math.max(0, item.meter)) * 100}%` }} /></dd>}
      {item.help && <MetricHelp help={item.help} label={item.label} />}
    </div>;
  })}</dl>;
}
/** Horizontal scroller that flags when more columns sit past the right edge, so the edge can fade as a cue. */
export function ScrollX({ label, className, children }: { label: string; className?: string; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [more, setMore] = useState(false);
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const sync = () => setMore(element.scrollLeft + element.clientWidth < element.scrollWidth - 2);
    sync();
    element.addEventListener("scroll", sync, { passive: true });
    const observer = new ResizeObserver(sync);
    observer.observe(element);
    if (element.firstElementChild) observer.observe(element.firstElementChild);
    return () => { element.removeEventListener("scroll", sync); observer.disconnect(); };
  }, []);
  return <div ref={ref} className={`grid-scroll${className ? ` ${className}` : ""}`} data-more={more || undefined} tabIndex={0} role="region" aria-label={label}>{children}</div>;
}
const isNumericColumn = (column: Column) => !!column.signed || !!column.plus || !!column.unitKey || (!!column.unit && column.unit !== "text");
const finiteNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
/** A column may resolve its unit from the row: `"points"` renders a bare number, `"money"` renders the row currency. */
function rowUnit(column: Column, values: Record<string, unknown>): Unit | undefined {
  if (!column.unitKey) return column.unit;
  const unit = values[column.unitKey];
  if (unit === "points") return "number";
  if (unit === "money") return "money";
  return column.unit;
}
/** Missing values sort last in both directions; numbers compare numerically, text in pt-BR order. */
function compareRows(a: object, b: object, key: string, direction: 1 | -1): number {
  const x = (a as Record<string, unknown>)[key], y = (b as Record<string, unknown>)[key];
  const missingX = x === null || x === undefined || (typeof x === "number" && !Number.isFinite(x));
  const missingY = y === null || y === undefined || (typeof y === "number" && !Number.isFinite(y));
  if (missingX || missingY) return Number(missingX) - Number(missingY);
  if (typeof x === "number" && typeof y === "number") return (x - y) * direction;
  return String(x).localeCompare(String(y), "pt-BR") * direction;
}
/** Dense sortable table. `extremes` marks the largest and smallest value of each numeric column without judging direction. Numeric columns sort descending first, text columns ascending first, and a third click restores the server order; `sortable: false` on a column opts it out. */
export function Table<T extends object>({ columns, rows, rowKey = "ticker", caption, sortable = false, extremes = false, swatch }: { columns: Column[]; rows: T[]; rowKey?: string; caption?: string; sortable?: boolean; extremes?: boolean; swatch?: (row: T) => string | undefined }) {
  const [sort, setSort] = useState<{ key: string; direction: 1 | -1 } | null>(null);
  const ordered = useMemo(() => sort ? [...rows].sort((a, b) => compareRows(a, b, sort.key, sort.direction)) : rows, [rows, sort]);
  const bounds = useMemo(() => {
    const result = new Map<string, { max: number; min: number }>();
    if (!extremes || rows.length < 3) return result;
    for (const column of columns.filter(isNumericColumn)) {
      const values = rows.map(row => (row as Record<string, unknown>)[column.key]).filter(finiteNumber);
      if (values.length >= 3) result.set(column.key, { max: Math.max(...values), min: Math.min(...values) });
    }
    return result;
  }, [columns, extremes, rows]);
  const toggle = (column: Column) => setSort(current => {
    const first = (isNumericColumn(column) ? -1 : 1) as 1 | -1;
    if (!current || current.key !== column.key) return { key: column.key, direction: first };
    if (current.direction === first) return { key: column.key, direction: (first === 1 ? -1 : 1) as 1 | -1 };
    return null;
  });
  const sortableColumns = useMemo(() => sortable ? columns.filter(column => column.sortable !== false) : [], [columns, sortable]);
  // Tables under four columns keep their rows on phones (see globals.css), so their headers stay the sort control.
  return <>{sortableColumns.length > 0 && columns.length >= 4 && <div className="table-mobile-sort">
    <label>Ordenar
      <select aria-label={`Ordenar ${caption ?? "tabela"}`} value={sort?.key ?? ""} onChange={event => {
        const key = event.target.value;
        if (!key) { setSort(null); return; }
        const column = sortableColumns.find(item => item.key === key);
        const first = (column && isNumericColumn(column) ? -1 : 1) as 1 | -1;
        setSort({ key, direction: first });
      }}>
        <option value="">Ordem padrão</option>
        {sortableColumns.map(column => <option key={column.key} value={column.key}>{column.label}</option>)}
      </select>
    </label>
    {sort && <button type="button" aria-label={sort.direction === 1 ? "Inverter para decrescente" : "Inverter para crescente"} onClick={() => setSort(current => current ? { ...current, direction: current.direction === 1 ? -1 : 1 } : null)}>
      {sort.direction === 1 ? "▲ Cresc." : "▼ Decresc."}
    </button>}
  </div>}<ScrollX label={caption ?? "Tabela de dados"}><table className="grid"><thead><tr>{columns.map(column => {
    const numeric = isNumericColumn(column);
    const canSort = sortable && column.sortable !== false;
    const direction = sort?.key === column.key ? sort.direction : undefined;
    const icon = direction === undefined ? "" : direction === 1 ? "▲" : "▼";
    return <th key={column.key} scope="col" className={numeric ? "num" : undefined} aria-sort={direction === undefined ? undefined : direction === 1 ? "ascending" : "descending"}>
      {canSort ? <button type="button" className="th-sort" data-active={direction === undefined ? undefined : "true"} style={numeric ? { justifyContent: "flex-end" } : undefined} onClick={() => toggle(column)}>
        {numeric && direction !== undefined && <span aria-hidden="true">{icon}</span>}
        {column.label}
        {!numeric && direction !== undefined && <span aria-hidden="true">{icon}</span>}
      </button> : column.label}
    </th>;
  })}</tr></thead><tbody>{ordered.map((row, index) => {
    const values = row as Record<string, unknown>;
    const key = String(values[rowKey] ?? index);
    const color = swatch?.(row);
    return <tr key={key}>{columns.map((column, columnIndex) => {
      const value = values[column.key];
      const unit = rowUnit(column, values);
      const currency = column.currency ?? (typeof values.currency === "string" ? values.currency : "BRL");
      const exactDigits = column.compact && unit === "money" ? Math.max(2, column.digits ?? 2) : column.digits;
      const exact = formatValue(value, unit, exactDigits, currency, column.signed || column.plus);
      const shown = column.compact ? formatCompactValue(value, unit, 1, currency, column.signed || column.plus) : exact;
      const bound = bounds.get(column.key);
      const extreme = bound && finiteNumber(value) && bound.max !== bound.min ? value === bound.max ? "max" : value === bound.min ? "min" : null : null;
      const direction = column.signed && finiteNumber(value) && value !== 0 ? value > 0 ? "positive" : "negative" : null;
      const Cell = columnIndex === 0 ? "th" : "td";
      return <Cell key={column.key} scope={columnIndex === 0 ? "row" : undefined} data-label={columnIndex === 0 ? undefined : column.label} className={`${isNumericColumn(column) ? "num" : ""}${extreme ? ` is-${extreme}` : ""}${direction ? ` is-${direction === "positive" ? "pos" : "neg"}` : ""}`.trim() || undefined}>
        {columnIndex === 0 && color && <i className="swatch" style={{ background: color }} aria-hidden="true" />}
        {direction && <span className="kv-glyph" aria-hidden="true">{direction === "positive" ? "▲" : "▼"}</span>}
        {shown === exact ? shown : <span title={exact} aria-label={exact}>{shown}</span>}
        {extreme && <span className="extreme" title={extreme === "max" ? "Maior valor da coluna" : "Menor valor da coluna"}><span aria-hidden="true">{extreme === "max" ? "▴" : "▾"}</span><span className="visually-hidden">{extreme === "max" ? " (maior da coluna)" : " (menor da coluna)"}</span></span>}
      </Cell>;
    })}</tr>;
  })}</tbody></table></ScrollX></>;
}
const noticeGlyphs: Record<Signal, IconName> = { positive: "check", negative: "error", warning: "warning", neutral: "info", info: "info" };
export function Notice({ children, tone = "info" }: { children: ReactNode; tone?: Signal }) {
  return <div className={`note is-${tone}`} role={tone === "negative" ? "alert" : undefined}><b className="note-glyph" aria-hidden="true"><Icon name={noticeGlyphs[tone]} size={15} /></b><div className="note-body">{children}</div></div>;
}
export function Loading({ children }: { children?: ReactNode }) {
  return <div className="load" role="status" aria-live="polite"><span className="loading-ring" aria-hidden="true" /><p>{children ?? "Carregando dados para a análise."}</p></div>;
}
/** A previous result kept on screen while the next analysis runs: the bar names the stale reason and offers the one action that refreshes it. */
export function StaleBar({ message, actionLabel, onAction, busy }: { message: string; actionLabel?: string; onAction?: () => void; busy?: boolean }) {
  return <div className="stale-bar">
    {busy ? <span className="loading-ring" aria-hidden="true" /> : <span className="stale-bar-glyph" aria-hidden="true"><Icon name="refresh" /></span>}
    <p role="status" aria-live="polite">{message}</p>
    {actionLabel && onAction && <button type="button" className="stale-action" onClick={onAction} disabled={busy}>{actionLabel}</button>}
  </div>;
}
/** Empty slot of the desk: what will appear here and the one action that fills it. */
export function Idle({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return <div className="idle"><p>{children}</p>{action}</div>;
}
export function ExportButton({ path, children }: { path: string; children: ReactNode }) {
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  async function exportFile() {
    setBusy(true); setError(null);
    try { await download(path); } catch (reason) { setError(reason instanceof Error ? reason.message : String(reason)); }
    finally { setBusy(false); }
  }
  return <><button type="button" disabled={busy} onClick={exportFile}><Icon name="download" size={14} />{children}</button>{error && <Notice tone="negative">{error}</Notice>}</>;
}
