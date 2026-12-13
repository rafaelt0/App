"use client";

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type * as Plotly from "plotly.js";
import { chartBand, computeChartMetrics, type ChartMetrics } from "../lib/chartLayout";
import { formatPercent, formatValue, Notice } from "./ui";
import { themeColors, useTheme } from "../lib/theme";

export type PlotFigure = { data: Plotly.Data[]; layout?: Partial<Plotly.Layout> };
let library: Promise<typeof Plotly> | null = null;
function loadPlotly() {
  if (!library) library = import("plotly.js-dist-min").then(module => module.default);
  return library;
}

/** Warm the Plotly chunk from idle/hover time so the first chart never waits on the network. */
export function preloadPlotly(): void {
  if (typeof window === "undefined") return;
  void loadPlotly().catch(() => {});
}

/* Presentation-only theme shared by every server figure, written in the default (Clássico) token values;
   themeColors() in lib/theme.ts swaps them for the active palette before Plotly draws. */
const ink = { text: "#FAFAFA", secondary: "#D4D4D8", muted: "#A1A1AA", canvas: "#111114", raised: "#2A2A31" };
const axisStyle: Partial<Plotly.LayoutAxis> = {
  gridcolor: "rgba(255, 255, 255, 0.07)", griddash: "solid", gridwidth: 1, zerolinecolor: "rgba(255, 255, 255, 0.3)", zerolinewidth: 1,
  linecolor: "rgba(255, 255, 255, 0.14)", ticks: "", automargin: true, tickfont: { size: 11, color: ink.muted },
};
const spikes: Partial<Plotly.LayoutAxis> = {
  showspikes: true, spikemode: "across", spikesnap: "cursor", spikethickness: 1, spikedash: "solid", spikecolor: "rgba(106, 160, 255, 0.5)",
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

/** Series that get a last-value tag on the right axis: plain lines without their own axis. */
function tagLines(data: Trace[]): Trace[] {
  return data.filter(trace => (trace.mode ?? "lines").includes("lines") && trace.visible !== false && trace.visible !== "legendonly" && trace.showlegend !== false && (!trace.fill || trace.fill === "none" || trace.fill === "tozeroy") && (!trace.yaxis || trace.yaxis === "y"));
}

/** Layout facts the pure metrics helper needs, read once from the figure. */
function chartMetrics(figure: PlotFigure, width: number, baseHeightOverride?: number): ChartMetrics {
  const layout = figure.layout ?? {};
  const data = figure.data as Trace[];
  const lines = isTimeSeries(data) ? tagLines(data) : [];
  return computeChartMetrics({
    width,
    baseHeight: baseHeightOverride ?? layout.height,
    isHorizontalBar: data.some(trace => trace.type === "bar" && trace.orientation === "h"),
    horizontalRows: Math.max(0, ...data.map(trace => (trace.y ?? []).length)),
    hasLastValueTags: lines.length > 0 && lines.length <= 3,
    hasLegend: layout.showlegend !== false && data.filter(trace => trace.showlegend !== false).length > 1,
    baseTopMargin: layout.margin?.t ?? 0,
  });
}

/** Last-value tags on the right axis for a few line series, as in trading terminals. */
function lastValueTags(data: Trace[], layout: Partial<Plotly.Layout>, mono: string): Partial<Plotly.Annotations>[] {
  const lines = tagLines(data);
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
    const color = trace.line?.color ?? (typeof trace.marker?.color === "string" ? trace.marker.color : "#6AA0FF");
    return [{ xref: "paper", x: 1, xanchor: "left", xshift: 6, yref: "y", y: last, text: tagText(last, percent), showarrow: false,
      bgcolor: color, borderpad: 3, font: { family: mono, size: 11, color: "#09090B" } } as Partial<Plotly.Annotations>];
  });
}

function themed(figure: PlotFigure, family: string, hasCaption: boolean, coarse: boolean, height: number | undefined, metrics: ChartMetrics, width?: number): Partial<Plotly.Layout> {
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
  // Narrow phone plots drop the tag column entirely; the width budget comes from the pure helper.
  const tags = series && metrics.showLastValueTags ? lastValueTags(data, layout, monoFamily()) : [];
  return {
    ...layout,
    ...axes,
    template: undefined,
    autosize: false,
    ...(width && width > 0 ? { width } : {}),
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
    modebar: { ...layout.modebar, bgcolor: "rgba(0,0,0,0)", color: ink.muted, activecolor: "#6AA0FF", orientation: "h" },
    legend: { ...layout.legend, orientation: "h", x: 0, xanchor: "left", y: metrics.legendY, yanchor: "bottom", bgcolor: "rgba(0,0,0,0)", borderwidth: 0, font: { size: 11, color: ink.secondary }, itemsizing: "constant" },
    bargap: layout.bargap ?? .3,
    annotations: [...(layout.annotations ?? []), ...tags],
    margin: { ...metrics.margin, r: tags.length ? metrics.margin.r : 8 },
    ...(hasCaption ? { title: { text: "" } } : { title: { ...(typeof layout.title === "object" ? layout.title : {}), text: titleText(layout.title), font: { size: 14, color: ink.text }, x: 0, xanchor: "left" } }),
  };
}

/** Flat structural placeholder: the same horizontal rules and baseline the plot draws, no shimmer or loop. */
function ChartPlaceholder() {
  return <div className="chart-placeholder" aria-hidden="true">
    <svg focusable="false">
      {[20, 40, 60, 80].map(percent => <line key={percent} x1="0%" x2="100%" y1={`${percent}%`} y2={`${percent}%`} stroke="var(--border-subtle)" strokeWidth="1" />)}
      <line x1="0%" x2="100%" y1="94%" y2="94%" stroke="var(--border-default)" strokeWidth="1" />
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
  const theme = useTheme();
  const caption = title ?? titleText(figure.layout?.title);
  const series = (figure.data as Trace[]).map(trace => trace.name).filter(Boolean).join(", ");
  const label = [caption ?? "Gráfico da análise financeira", series && `Séries: ${series}`].filter(Boolean).join(". ");
  // Fade the first Plotly frame in only when motion is welcome.
  useEffect(() => { setFade(!window.matchMedia("(prefers-reduced-motion: reduce)").matches); }, []);
  // Reserve the exact height before paint, so the first Plotly frame never moves the page.
  useIsomorphicLayoutEffect(() => {
    const element = node.current;
    if (!element) return;
    const next = chartMetrics(figure, element.clientWidth, fixedHeight).height ?? fixedHeight ?? 320;
    if (next !== reserve) setReserve(next);
  }, [figure, fixedHeight, reserve]);
  useEffect(() => {
    let disposed = false;
    let observer: ResizeObserver | undefined;
    let frame = 0;
    let loaded: typeof Plotly | undefined;
    let mounted = false;
    let rendering = false;
    const element = node.current;
    if (!element) return;
    let height = fixedHeight ?? figure.layout?.height ?? 320;
    let lastWidth = 0;
    let lastHeight = 0;
    loadPlotly().then(async plotly => {
      loaded = plotly;
      await document.fonts.ready;
      if (disposed) return;
      const coarse = window.matchMedia("(pointer: coarse)").matches;
      const family = getComputedStyle(element).fontFamily;
      const plotConfig: Partial<Plotly.Config> = {
        responsive: false, displaylogo: false, scrollZoom: false,
        // Touch drags scroll the page (dragmode is off), and a tap-revealed toolbar would sit on the legend.
        ...(coarse ? { displayModeBar: false } : {}),
        locale: "pt-BR",
        locales: {
          "pt-BR": {
            dictionary: {
              "Download plot as a PNG": "Baixar gráfico em PNG",
              Pan: "Mover",
              "Zoom in": "Ampliar",
              "Zoom out": "Reduzir",
              Autoscale: "Ajustar escala",
              "Reset axes": "Restaurar eixos",
            },
            format: {
              months: ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"],
              shortMonths: ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"],
              days: ["domingo", "segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado"],
              shortDays: ["dom", "seg", "ter", "qua", "qui", "sex", "sáb"],
              date: "%d/%m/%Y",
            },
          },
        },
        modeBarButtons: [
          ["toImage"],
          ["zoom2d", "pan2d"],
          ["zoomIn2d", "zoomOut2d", "autoScale2d", "resetScale2d"],
        ],
      };
      async function mountAt(width: number) {
        if (disposed || rendering || width <= 0) return;
        rendering = true;
        try {
          const metrics = chartMetrics(figure, width, fixedHeight);
          height = metrics.height ?? fixedHeight ?? 320;
          setReserve(height);
          const layout = themed(figure, family, !!caption, coarse, height, metrics, width);
          await plotly.react(element!, themeColors(figure.data), themeColors(layout), plotConfig);
          if (disposed) { plotly.purge(element!); return; }
          mounted = true;
          lastWidth = width;
          lastHeight = height;
          setError(false);
          setReady(true);
        } finally {
          rendering = false;
        }
      }
      if (element.clientWidth > 0) {
        await mountAt(element.clientWidth);
        if (disposed) return;
      }
      observer = new ResizeObserver(() => {
        // One layout pass per animation frame, however many boxes changed.
        if (frame) return;
        frame = window.requestAnimationFrame(() => {
          frame = 0;
          // A collapsed pane reports 0px; defer mount or keep the plot untouched until it has real space.
          const width = element.clientWidth;
          if (disposed || !element.isConnected || width <= 0) return;
          if (!mounted) {
            void mountAt(width);
            return;
          }
          const metrics = chartMetrics(figure, width, fixedHeight);
          const next = metrics.height ?? fixedHeight ?? 320;
          const bandChanged = chartBand(width) !== chartBand(lastWidth);
          // Sub-pixel jitter from scrollbars and flex rounding must not repaint the whole plot.
          if (!bandChanged && Math.abs(width - lastWidth) < 2 && Math.abs(next - lastHeight) < 2) return;
          lastWidth = width;
          lastHeight = next;
          if (next !== height) {
            height = next;
            setReserve(next);
          }
          const relaid = themed(figure, family, !!caption, coarse, next, metrics, width);
          // One explicit width+height relayout prevents Plotly from pinning the SVG at its previous width.
          void plotly.relayout(element, {
            width,
            height: next,
            margin: relaid.margin,
            annotations: themeColors(relaid.annotations),
            legend: themeColors(relaid.legend),
          });
        });
      });
      observer.observe(element);
    }).catch(reason => {
      // The raw error stays in the console; the page shows a plain message only.
      console.error(reason);
      if (!disposed) setError(true);
    });
    return () => {
      disposed = true;
      if (frame) { window.cancelAnimationFrame(frame); frame = 0; }
      observer?.disconnect();
      if (loaded && mounted) loaded.purge(element);
    };
  }, [figure, caption, fixedHeight, theme]);
  return <figure className="chart">{caption && <figcaption>{caption}</figcaption>}{error ? <Notice tone="negative">Não foi possível renderizar o gráfico.</Notice> : <div className="chart-frame" style={{ position: "relative", minHeight: reserve, height: reserve }}>
    {!ready && <ChartPlaceholder />}
    <div ref={node} className="plotly-chart" data-ready={ready || undefined} style={{ minHeight: reserve, height: reserve, opacity: ready ? 1 : 0, transition: fade ? "opacity 150ms linear" : undefined }} role="img" aria-label={label} />
  </div>}</figure>;
}
