/**
 * Presentation-only chart metrics, extracted so the adaptive Plotly layout can be unit tested
 * without a DOM. Callers pass the measured container width; every value returned here is what
 * `Chart.tsx` writes into `layout.height`, `layout.margin`, `layout.legend.y` and the right-axis
 * last-value tags.
 */

export type ChartMetricsOptions = {
  /** Measured container width in CSS pixels; `0` means "not measured yet". */
  width: number;
  /** Server layout height, if the figure asked for one. */
  baseHeight?: number;
  /** True when any trace is a horizontal bar, whose height follows its row count. */
  isHorizontalBar: boolean;
  /** Longest `y` array across traces, used for the horizontal bar height. */
  horizontalRows: number;
  /** Whether the figure produced last-value tags on a desktop-width plot. */
  hasLastValueTags: boolean;
  /** Whether Plotly draws a legend, which needs a top margin above the plot. */
  hasLegend: boolean;
  /** Server layout `margin.t`; the theme keeps it only when it is larger than the legend band. */
  baseTopMargin?: number;
};

export type ChartMargin = { l: number; r: number; b: number; t: number; pad: number };

export type ChartMetrics = {
  height: number | undefined;
  showLastValueTags: boolean;
  margin: ChartMargin;
  legendY: number;
};

/** Below this container width a chart is narrow: tighter margins and a shorter canvas. */
export const NARROW_CHART_WIDTH = 520;
/** Below this one the 68px right margin for last-value tags would crush a phone plot. */
export const COMPACT_CHART_WIDTH = 420;

const MIN_NARROW_HEIGHT = 240;
const NARROW_HEIGHT_RATIO = 0.72;
const HORIZONTAL_ROW_HEIGHT = 28;
const HORIZONTAL_BASE_HEIGHT = 120;
const DESKTOP_LEFT = 8;
const NARROW_LEFT = 4;
const DESKTOP_BOTTOM = 36;
const NARROW_BOTTOM = 28;
const TAG_RIGHT_MARGIN = 68;
const PLAIN_RIGHT_MARGIN = 8;
const PADDING = 2;
const DESKTOP_LEGEND_TOP = 30;
const NARROW_LEGEND_TOP = 28;
const DESKTOP_TOP_FLOOR = 10;
const NARROW_TOP_FLOOR = 8;
const SERVER_TOP_OFFSET = 56;
const LEGEND_Y = 1;

export type ChartBand = 0 | 1 | 2;

/**
 * 2 = desktop, 1 = narrow (`< 520px`), 0 = very narrow (`< 420px`).
 * An unmeasured width (0 or negative) reports desktop so the first pass never loses information.
 */
export function chartBand(width: number): ChartBand {
  if (!Number.isFinite(width) || width <= 0) return 2;
  if (width < COMPACT_CHART_WIDTH) return 0;
  if (width < NARROW_CHART_WIDTH) return 1;
  return 2;
}

export function computeChartMetrics(options: ChartMetricsOptions): ChartMetrics {
  const { width, baseHeight, isHorizontalBar, horizontalRows, hasLastValueTags, hasLegend } = options;
  const baseTop = options.baseTopMargin ?? 0;
  const band = chartBand(width);

  // Desktop keeps the layout every existing figure was designed against.
  if (band === 2) {
    return {
      height: baseHeight,
      showLastValueTags: hasLastValueTags,
      margin: {
        l: DESKTOP_LEFT,
        r: hasLastValueTags ? TAG_RIGHT_MARGIN : PLAIN_RIGHT_MARGIN,
        b: DESKTOP_BOTTOM,
        t: Math.max(hasLegend ? DESKTOP_LEGEND_TOP : DESKTOP_TOP_FLOOR, baseTop - SERVER_TOP_OFFSET),
        pad: PADDING,
      },
      legendY: LEGEND_Y,
    };
  }

  const rows = Math.max(0, Math.round(horizontalRows));
  const height = baseHeight === undefined
    ? undefined
    : isHorizontalBar
      // Horizontal bars only need room for their rows, never more than the server asked for.
      ? Math.min(baseHeight, Math.max(MIN_NARROW_HEIGHT, HORIZONTAL_BASE_HEIGHT + rows * HORIZONTAL_ROW_HEIGHT))
      // A tall 4:3 plot wastes vertical scroll on a phone, so cap it against the container width.
      : Math.min(baseHeight, Math.max(MIN_NARROW_HEIGHT, Math.round(width * NARROW_HEIGHT_RATIO)));
  // On a 375px phone the tag column would eat a fifth of the plot; the pane title names the series.
  const showLastValueTags = band === 0 ? false : hasLastValueTags;

  return {
    height,
    showLastValueTags,
    margin: {
      l: NARROW_LEFT,
      r: showLastValueTags ? TAG_RIGHT_MARGIN : PLAIN_RIGHT_MARGIN,
      b: NARROW_BOTTOM,
      t: Math.max(hasLegend ? NARROW_LEGEND_TOP : NARROW_TOP_FLOOR, baseTop - SERVER_TOP_OFFSET),
      pad: PADDING,
    },
    legendY: LEGEND_Y,
  };
}
