"use client";

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type * as Plotly from "plotly.js";
import { formatPercent, formatValue, Notice } from "./ui";

export type PlotFigure = { data: Plotly.Data[]; layout?: Partial<Plotly.Layout> };
let library: Promise<typeof Plotly> | null = null;
function loadPlotly() {
  if (!library) library = import("plotly.js-dist-min").then(module => module.default);
  return library;
}

/* Presentation-only theme shared by every server figure; keep in sync with the tokens in globals.css. */
const ink = { text: "#F3F5F9", secondary: "#C5CAD6", muted: "#9AA2B4", canvas: "#0F1116", raised: "#23262F" };
const axisStyle: Partial<Plotly.LayoutAxis> = {
  gridcolor: "rgba(255, 255, 255, 0.06)", griddash: "solid", gridwidth: 1, zerolinecolor: "rgba(197, 202, 214, 0.3)", zerolinewidth: 1,
  linecolor: "rgba(255, 255, 255, 0.12)", ticks: "", automargin: true, tickfont: { size: 11, color: ink.muted },
};
const spikes: Partial<Plotly.LayoutAxis> = {
  showspikes: true, spikemode: "across", spikesnap: "cursor", spikethickness: 1, spikedash: "solid", spikecolor: "rgba(139, 147, 255, 0.45)",
};
const FALLBACK_MONO = "IBM Plex Mono, ui-monospace, monospace";
/** Plotly writes SVG text, so a CSS variable string never resolves; read the token once from the document instead. */
let resolvedMono: string | undefined;
function monoFamily(): string {
  if (resolvedMono !== undefined) return resolvedMono;
  if (typeof window === "undefined") return FALLBACK_MONO;
  const value = getComputedStyle(document.documentElement).getPropertyValue("--mono").trim();
  resolvedMono = value || FALLBACK_MONO;
  return resolvedMono;
}
const useIsomorphicLayoutEffect = typeof window === "undefined" ? useEffect : useLayoutEffect;
const dateLike = /^\d{4}-\d{2}-\d{2}/;
type Trace = Plotly.Data & { x?: unknown[]; y?: unknown[]; mode?: string; fill?: string; name?: string; showlegend?: boolean; visible?: unknown; line?: { color?: string }; marker?: { color?: unknown }; hovertemplate?: string; yaxis?: string };

function titleText(title: Partial<Plotly.Layout>["title"]): string | undefined {
  if (!title) return undefined;
  return typeof title === "string" ? title : title.text;
}

function isTimeSeries(data: Trace[]): boolean {
  return data.some(trace => Array.isArray(trace.x) && typeof trace.x[0] === "string" && dateLike.test(trace.x[0] as string));
}

function tagText(value: number, percent: boolean): string {
  if (percent) return formatPercent(value, 1);
  return formatValue(value, "number", Math.abs(value) >= 1000 ? 0 : 2);
}

/** Horizontal category bars shrink on narrow screens so each row stays readable. */
function responsiveHeight(figure: PlotFigure, width: number): number | undefined {
  const base = figure.layout?.height;
  const data = figure.data as Trace[];
  const horizontal = data.some(trace => trace.type === "bar" && trace.orientation === "h");
  if (!base || !horizontal || width >= 600) return base;
  const rows = Math.max(0, ...data.map(trace => (trace.y ?? []).length));
  return Math.min(base, Math.max(240, 120 + rows * 28));
}

/** Last-value tags on the right axis for a few line series, as in trading terminals. */
function lastValueTags(data: Trace[], layout: Partial<Plotly.Layout>, mono: string): Partial<Plotly.Annotations>[] {
  const lines = data.filter(trace => (trace.mode ?? "lines").includes("lines") && trace.visible !== false && trace.visible !== "legendonly" && trace.showlegend !== false && (!trace.fill || trace.fill === "none" || trace.fill === "tozeroy") && (!trace.yaxis || trace.yaxis === "y"));
  if (!lines.length || lines.length > 3) return [];
  const yaxis = (layout.yaxis ?? {}) as Partial<Plotly.LayoutAxis>;
  return lines.flatMap(trace => {
    const values = (trace.y ?? []) as unknown[];
    let last: number | undefined;
    for (let index = values.length - 1; index >= 0; index -= 1) {
      const value = values[index];
      if (typeof value === "number" && Number.isFinite(value)) { last = value; break; }
    }
    if (last === undefined) return [];
    const percent = String(yaxis.tickformat ?? "").includes("%") || /:[^}]*%}/.test(trace.hovertemplate ?? "");
    const color = trace.line?.color ?? (typeof trace.marker?.color === "string" ? trace.marker.color : "#8B93FF");
    return [{ xref: "paper", x: 1, xanchor: "left", xshift: 6, yref: "y", y: last, text: tagText(last, percent), showarrow: false,
      bgcolor: color, borderpad: 3, font: { family: mono, size: 11, color: "#0E1015" } } as Partial<Plotly.Annotations>];
  });
}

function themed(figure: PlotFigure, family: string, hasCaption: boolean, coarse: boolean, height: number | undefined): Partial<Plotly.Layout> {
  const layout = figure.layout ?? {};
  const data = figure.data as Trace[];
  const series = isTimeSeries(data);
  const source = layout as Record<string, unknown>;
  const axes: Record<string, Partial<Plotly.LayoutAxis>> = Object.fromEntries(Object.keys(source).filter(key => /^[xy]axis\d*$/.test(key)).map(key => {
    const axis = (source[key] ?? {}) as Partial<Plotly.LayoutAxis> & { title?: unknown };
    const axisTitle = typeof axis.title === "string" ? { text: axis.title } : (axis.title as object | undefined);
    const horizontal = key.startsWith("x");
    return [key, {
      ...axis, ...axisStyle, ...(horizontal ? { ...spikes, showgrid: false, showline: true } : { showline: false }),
      ...(!horizontal && series && key === "yaxis" ? { side: "right" as const } : {}),
      tickfont: { ...axis.tickfont, ...axisStyle.tickfont },
      // A right-hand series axis carries last-value tags where its title would sit; the pane title names the series instead.
      title: axisTitle && !(!horizontal && series && key === "yaxis") ? { ...axisTitle, font: { size: 11, color: ink.muted }, standoff: 8 } : undefined,
    }];
  }));
  if (!("xaxis" in axes)) axes.xaxis = { ...axisStyle, ...spikes, showgrid: false, showline: true };
  if (!("yaxis" in axes)) axes.yaxis = { ...axisStyle, showline: false, ...(series ? { side: "right" as const } : {}) };
  const legendShown = layout.showlegend !== false && data.filter(trace => trace.showlegend !== false).length > 1;
  const tags = series ? lastValueTags(data, layout, monoFamily()) : [];
  const top = Math.max(legendShown ? 30 : 10, (layout.margin?.t ?? 0) - 56);
  return {
    ...layout,
    ...axes,
    template: undefined,
    autosize: true,
    height,
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    separators: ",.",
    font: { ...layout.font, family, size: 11, color: ink.secondary },
    // Touch screens get no drag-zoom and nearest-point hover; values stay readable from the tap target.
    dragmode: coarse ? false : layout.dragmode,
    hovermode: coarse ? "closest" : layout.hovermode ?? (series ? "x unified" : "closest"),
    hoverlabel: { bgcolor: ink.raised, bordercolor: "rgba(255, 255, 255, 0.14)", align: "left", namelength: -1, font: { family, size: 11.5, color: ink.text } },
    // The default light modebar is a gray artifact on the dark canvas.
    modebar: { ...layout.modebar, bgcolor: "rgba(0,0,0,0)", color: ink.muted, activecolor: "#8B93FF", orientation: "h" },
    legend: { ...layout.legend, orientation: "h", x: 0, xanchor: "left", y: 1, yanchor: "bottom", bgcolor: "rgba(0,0,0,0)", borderwidth: 0, font: { size: 11, color: ink.secondary }, itemsizing: "constant" },
    bargap: layout.bargap ?? .3,
    annotations: [...(layout.annotations ?? []), ...tags],
    margin: { l: 8, r: tags.length ? 68 : 8, b: 36, pad: 2, t: top },
    ...(hasCaption ? { title: { text: "" } } : { title: { ...(typeof layout.title === "object" ? layout.title : {}), text: titleText(layout.title), font: { size: 14, color: ink.text }, x: 0, xanchor: "left" } }),
  };
}

/** Flat structural placeholder: the same horizontal rules and baseline the plot draws, no shimmer or loop. */
function ChartPlaceholder() {
  return <div className="chart-placeholder" aria-hidden="true">
    <svg focusable="false">
      {[20, 40, 60, 80].map(percent => <line key={percent} x1="0%" x2="100%" y1={`${percent}%`} y2={`${percent}%`} stroke="rgba(255,255,255,.06)" strokeWidth="1" />)}
      <line x1="0%" x2="100%" y1="94%" y2="94%" stroke="rgba(255,255,255,.12)" strokeWidth="1" />
    </svg>
    <span>Carregando gráfico…</span>
  </div>;
}

/** `height` overrides the server layout height so a chart fits its pane; data and axes are untouched. */
export default function Chart({ figure, title, height: fixedHeight }: { figure: PlotFigure; title?: string; height?: number }) {
  const node = useRef<HTMLDivElement>(null);
  const [error, setError] = useState(false);
  const [ready, setReady] = useState(false);
  const [fade, setFade] = useState(false);
  const [reserve, setReserve] = useState(() => fixedHeight ?? figure.layout?.height ?? 320);
  const caption = title ?? titleText(figure.layout?.title);
  const series = (figure.data as Trace[]).map(trace => trace.name).filter(Boolean).join(", ");
  const label = [caption ?? "Gráfico da análise financeira", series && `Séries: ${series}`].filter(Boolean).join(". ");
  // Fade the first Plotly frame in only when motion is welcome.
  useEffect(() => { setFade(!window.matchMedia("(prefers-reduced-motion: reduce)").matches); }, []);
  // Reserve the exact height before paint, so the first Plotly frame never moves the page.
  useIsomorphicLayoutEffect(() => {
    const element = node.current;
    if (!element) return;
    const next = fixedHeight ?? responsiveHeight(figure, element.clientWidth) ?? 320;
    if (next !== reserve) setReserve(next);
  }, [figure, fixedHeight, reserve]);
  useEffect(() => {
    let disposed = false;
    let observer: ResizeObserver | undefined;
    let loaded: typeof Plotly | undefined;
    const element = node.current;
    if (!element) return;
    loadPlotly().then(async plotly => {
      loaded = plotly;
      await document.fonts.ready;
      if (disposed) return;
      const coarse = window.matchMedia("(pointer: coarse)").matches;
      let height = fixedHeight ?? responsiveHeight(figure, element.clientWidth) ?? 320;
      const layout = themed(figure, getComputedStyle(element).fontFamily, !!caption, coarse, height);
      await plotly.react(element, figure.data.map(trace => ({ ...trace })), layout, {
        responsive: true, displaylogo: false, scrollZoom: false,
        modeBarButtons: [
          ["toImage"],
          ["zoom2d", "pan2d"],
          ["zoomIn2d", "zoomOut2d", "autoScale2d", "resetScale2d"],
        ],
      });
      if (disposed) { plotly.purge(element); return; }
      setError(false);
      setReady(true);
      observer = new ResizeObserver(() => {
        if (!element.isConnected) return;
        const next = fixedHeight ?? responsiveHeight(figure, element.clientWidth) ?? 320;
        if (next !== height) { height = next; setReserve(next); void plotly.relayout(element, { height: next }); }
        void plotly.Plots.resize(element);
      });
      observer.observe(element);
    }).catch(reason => {
      // The raw error stays in the console; the page shows a plain message only.
      console.error(reason);
      if (!disposed) setError(true);
    });
    return () => { disposed = true; observer?.disconnect(); if (loaded) loaded.purge(element); };
  }, [figure, caption, fixedHeight]);
  return <figure className="chart">{caption && <figcaption>{caption}</figcaption>}{error ? <Notice tone="negative">Não foi possível renderizar o gráfico.</Notice> : <div className="chart-frame" style={{ position: "relative", minHeight: reserve, height: reserve }}>
    {!ready && <ChartPlaceholder />}
    <div ref={node} className="plotly-chart" data-ready={ready || undefined} style={{ minHeight: reserve, height: reserve, opacity: ready ? 1 : 0, transition: fade ? "opacity 150ms linear" : undefined }} role="img" aria-label={label} />
  </div>}</figure>;
}
