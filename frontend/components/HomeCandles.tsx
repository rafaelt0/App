"use client";
import { useEffect, useMemo, useState } from "react";
import Chart from "./Chart";
import type { PlotFigure } from "./Chart";
import { formatValue } from "../lib/formatting";
import { ApiError } from "../lib/api";
import { CANDLE_MONTHS, homeCandles } from "../lib/home";
import type { Candle, CandleMonths, CandleSeries } from "../lib/home";

const RANGE_LABELS: Record<CandleMonths, string> = { 1: "1M", 3: "3M", 6: "6M", 12: "1A" };
const RANGE_NAMES: Record<CandleMonths, string> = { 1: "1 mês", 3: "3 meses", 6: "6 meses", 12: "12 meses" };
/** Clássico gain and loss hues; themeColors() maps them to the active theme's financial tokens. */
const UP = "#22C55E";
const DOWN = "#F05252";

/**
 * Successful series per artifact, ticker and range, so switching back skips the network; failures are not kept.
 * Entries expire with the server cache, so a page left open during a session picks up the latest candle.
 */
const loaded = new Map<string, { series: CandleSeries; at: number }>();
const LOADED_LIMIT = 80;
const LOADED_TTL_MS = 15 * 60 * 1000;
function recall(key: string): CandleSeries | null {
  const entry = loaded.get(key);
  if (entry && Date.now() - entry.at < LOADED_TTL_MS) return entry.series;
  loaded.delete(key);
  return null;
}
function remember(key: string, series: CandleSeries) {
  loaded.set(key, { series, at: Date.now() });
  // Oldest first: Map keeps insertion order, so earlier analyses leave before the current one.
  while (loaded.size > LOADED_LIMIT) loaded.delete(loaded.keys().next().value as string);
}
const keyOf = (id: string, ticker: string, months: CandleMonths) => `${id}|${ticker}|${months}`;
/** `final` failures (the analysis left this session) offer no retry: only a new analysis can answer them. */
type Load = { key: string; series: CandleSeries | null; failure: string | null; final?: boolean };

const brDate = (iso: string) => iso.split("-").reverse().join("/");
/** Direction in words and glyph, so it never depends on the candle color alone. */
const direction = (bar: Candle) => bar.close > bar.open ? "▲ Alta" : bar.close < bar.open ? "▼ Queda" : "■ Estável";

/** Weekdays without a session (holidays) between the first and last bar, hidden like weekends. */
function missingWeekdays(bars: Candle[]): string[] {
  if (bars.length < 2) return [];
  const present = new Set(bars.map(bar => bar.date));
  const missing: string[] = [];
  const day = new Date(`${bars[0].date}T12:00:00Z`);
  const last = new Date(`${bars[bars.length - 1].date}T12:00:00Z`);
  while (day < last) {
    const iso = day.toISOString().slice(0, 10);
    const weekday = day.getUTCDay();
    if (weekday !== 0 && weekday !== 6 && !present.has(iso)) missing.push(iso);
    day.setUTCDate(day.getUTCDate() + 1);
  }
  return missing;
}

function candleFigure(series: CandleSeries, currency: string): PlotFigure {
  const money = (value: number) => formatValue(value, "money", 2, currency);
  const bars = series.bars;
  return {
    data: [{
      type: "candlestick", name: series.ticker, showlegend: false,
      x: bars.map(bar => bar.date), open: bars.map(bar => bar.open), high: bars.map(bar => bar.high),
      low: bars.map(bar => bar.low), close: bars.map(bar => bar.close),
      increasing: { line: { color: UP, width: 1 }, fillcolor: UP },
      decreasing: { line: { color: DOWN, width: 1 }, fillcolor: DOWN },
      hoverinfo: "text",
      hovertext: bars.map(bar => `${brDate(bar.date)} · ${direction(bar)}<br>Abertura ${money(bar.open)}<br>Máxima ${money(bar.high)}<br>Mínima ${money(bar.low)}<br>Fechamento ${money(bar.close)}`),
    } as PlotFigure["data"][number]],
    layout: {
      height: 320, showlegend: false, hovermode: "x",
      xaxis: { type: "date", tickformat: "%d/%m", rangeslider: { visible: false },
        rangebreaks: [{ bounds: ["sat", "mon"] }, { values: missingWeekdays(bars) }] },
      yaxis: { tickformat: ",.2f" },
      margin: { t: 8, l: 8, r: 8, b: 32 },
    },
  };
}

/** Readout of one session, reachable by keyboard and touch through the slider; the chart hover shows the same values. */
function SessionReadout({ bars, currency, ticker }: { bars: Candle[]; currency: string; ticker: string }) {
  const [index, setIndex] = useState(bars.length - 1);
  // A new series starts on its latest session.
  useEffect(() => setIndex(bars.length - 1), [bars]);
  const bar = bars[Math.min(Math.max(index, 0), bars.length - 1)];
  if (!bar) return null;
  const money = (value: number) => formatValue(value, "money", 2, currency);
  return <div className="candle-readout">
    <label className="candle-slider">
      <span>Pregão de {ticker}</span>
      <input type="range" min={0} max={bars.length - 1} step={1} value={index}
        aria-valuetext={`${brDate(bar.date)}, ${direction(bar).slice(2)}, fechamento ${money(bar.close)}`}
        onChange={event => setIndex(Number(event.target.value))} />
    </label>
    <dl>
      <div><dt>Data</dt><dd>{brDate(bar.date)}</dd></div>
      <div><dt>Abertura</dt><dd>{money(bar.open)}</dd></div>
      <div><dt>Máxima</dt><dd>{money(bar.high)}</dd></div>
      <div><dt>Mínima</dt><dd>{money(bar.low)}</dd></div>
      <div><dt>Fechamento</dt><dd>{money(bar.close)}</dd></div>
      <div><dt>Sentido</dt><dd className={bar.close > bar.open ? "is-positive" : bar.close < bar.open ? "is-negative" : undefined}>{direction(bar)}</dd></div>
    </dl>
  </div>;
}

/**
 * Daily candlesticks for the Histórico tab. It fetches only while mounted (the tab is visible) and applies a
 * response only if it still answers the artifact, ticker and range on screen.
 */
export default function HomeCandles({ id, tickers, currencies, color }: { id: string; tickers: string[]; currencies: Record<string, string | null>; color: (ticker: string) => string | undefined }) {
  const [ticker, setTicker] = useState(tickers[0]);
  const [months, setMonths] = useState<CandleMonths>(3);
  const [attempt, setAttempt] = useState(0);
  const active = tickers.includes(ticker) ? ticker : tickers[0];
  const key = keyOf(id, active, months);
  const [load, setLoad] = useState<Load>(() => ({ key, series: recall(key), failure: null }));

  useEffect(() => {
    const cached = recall(key);
    if (cached) { setLoad({ key, series: cached, failure: null }); return; }
    let current = true;
    setLoad({ key, series: null, failure: null });
    homeCandles(id, active, months).then(series => {
      if (!current) return;
      if (series.status !== "error") remember(key, series);
      setLoad({ key, series, failure: null });
    }).catch((cause: unknown) => {
      // Server errors arrive in Portuguese; a dropped connection only has the browser's English text.
      const message = cause instanceof ApiError ? cause.message : "Sem conexão com o servidor para buscar as cotações.";
      if (current) setLoad({ key, series: null, failure: message, final: cause instanceof ApiError && cause.status === 404 });
    });
    return () => { current = false; };
  }, [id, active, months, key, attempt]);

  const view = load.key === key ? load : { key, series: null, failure: null };
  const series = view.series;
  const currency = series?.currency ?? currencies[active] ?? "BRL";
  const figure = useMemo(() => series?.status === "ok" ? candleFigure(series, currency) : null, [series, currency]);
  const failure = view.failure ?? (series?.status === "error" ? series.note ?? "Não foi possível carregar as cotações." : null);

  return <section className="candles" aria-label={`Cotações diárias de ${active}`}>
    <div className="candle-tools">
      {tickers.length > 1 && <div className="candle-tickers" role="group" aria-label="Ativo do gráfico">
        {tickers.map(item => <button type="button" key={item} aria-pressed={item === active} onClick={() => setTicker(item)}>
          <i className="swatch" style={{ background: color(item) ?? "var(--text-muted)" }} aria-hidden="true" />{item}
        </button>)}
      </div>}
      <div className="presets candle-ranges" role="group" aria-label="Período do gráfico">
        {CANDLE_MONTHS.map(value => <button type="button" key={value} aria-pressed={value === months} onClick={() => setMonths(value)}>{RANGE_LABELS[value]}<span className="visually-hidden"> ({RANGE_NAMES[value]})</span></button>)}
      </div>
    </div>
    {failure
      ? <div className="enrich-failure" role="alert">
          <span className="enrich-failure-glyph" aria-hidden="true">!</span>
          <p>{failure}</p>
          {!view.final && <button type="button" onClick={() => { loaded.delete(key); setAttempt(value => value + 1); }}>Tentar novamente</button>}
        </div>
      : !series
        ? <div className="enrich-status" role="status" aria-live="polite"><span className="enrich-spinner" aria-hidden="true" /><p>Carregando cotações diárias de {active}…</p></div>
        : series.status === "empty" || !figure
          ? <p className="enrich-empty"><b>Sem cotações diárias para {active}</b><span>{series.note ?? "A fonte não retornou pregões neste período."}</span></p>
          : <>
            <Chart figure={figure} title={`${active} · candles diários em ${RANGE_NAMES[months]} (${currency})`} />
            <SessionReadout bars={series.bars} currency={currency} ticker={active} />
          </>}
    <p className="tab-foot">Cotações diárias do {series?.source ?? "Yahoo Finance"} sem ajuste por proventos, na moeda de negociação; cada candle é um pregão (abertura, máxima, mínima e fechamento). Verde com ▲ fechou acima da abertura; vermelho com ▼, abaixo. Dias sem pregão não aparecem.</p>
  </section>;
}
