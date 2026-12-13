const pages = {
  "/": "home",
  "/portfolio": "portfolio",
  "/simulacao": "simulation",
  "/noticias": "news",
  "/screener": "screener",
};

export type PagePath = keyof typeof pages;

export function PageIcon({ href }: { href: PagePath }) {
  return <span className="page-icon" aria-hidden="true" style={{ maskImage: `url(/icons/${pages[href]}.svg)` }} />;
}

/** Rounded block on the 24 grid, the Bloco mark's building unit. */
const block = (x: number, y: number, w: number, h: number, r = 1) =>
  `M${x + r} ${y}h${w - 2 * r}a${r} ${r} 0 0 1 ${r} ${r}v${h - 2 * r}a${r} ${r} 0 0 1 ${-r} ${r}h${-(w - 2 * r)}a${r} ${r} 0 0 1 ${-r} ${-r}v${-(h - 2 * r)}a${r} ${r} 0 0 1 ${r} ${-r}z`;

/**
 * Solid icons drawn like the Bloco mark: filled blocks on the 24 grid,
 * separated by 2-unit gutters. Pane headings use these.
 */
const blocks = {
  monitor: [block(3.3, 9, 2.4, 12, .6), block(2, 12, 5, 6), block(10.8, 3, 2.4, 11, .6), block(9.5, 5, 5, 7), block(18.3, 6, 2.4, 13, .6), block(17, 8, 5, 8)].join(""),
  heatmap: [block(3, 3, 10, 11), block(3, 16, 10, 5), block(15, 3, 6, 6), block(15, 11, 6, 10)].join(""),
  bank: ["M12 2.5 21 8H3z", block(4, 10, 2.5, 7, .6), block(8.5, 10, 2.5, 7, .6), block(13, 10, 2.5, 7, .6), block(17.5, 10, 2.5, 7, .6), block(3, 19, 18, 2.5, .8)].join(""),
  headlines: [block(3, 3, 18, 5), block(3, 10, 8, 11), block(13, 10, 8, 2, .6), block(13, 14.5, 8, 2, .6), block(13, 19, 5, 2, .6)].join(""),
  settings: [block(2, 5.75, 3, 2.5, .6), block(6.5, 3, 5, 8), block(13, 5.75, 9, 2.5, .6), block(2, 15.75, 9, 2.5, .6), block(12.5, 13, 5, 8), block(19, 15.75, 3, 2.5, .6)].join(""),
  results: [block(3, 14, 4.5, 7), block(9.75, 9, 4.5, 12), block(16.5, 4, 4.5, 17)].join(""),
  play: "M7 4.5v15l12.5-7.5z",
  pause: [block(6, 5, 4, 14), block(14, 5, 4, 14)].join(""),
};

/** Line glyphs for controls and notices: 1.75 strokes, square ends, mitered corners. */
const lines = {
  download: "M12 4v10.5m-4.5-4.5 4.5 4.5 4.5-4.5M4.5 16.5v3.5h15v-3.5",
  refresh: "M18.93 8A8 8 0 0 0 5.07 8M5 3.5V8h4.5M5.07 16a8 8 0 0 0 13.86 0M19 20.5V16h-4.5",
  star: "M12 3l2.7 5.6 6.1.8-4.5 4.3 1.1 6.1L12 16.9l-5.4 2.9 1.1-6.1-4.5-4.3 6.1-.8z",
  close: "M6.5 6.5l11 11m-11 0 11-11",
  menu: "M4 6.5h16M4 12h16M4 17.5h10",
  arrow: "M4.5 12h14m-5.5-5.5 5.5 5.5-5.5 5.5",
  chevron: "M9.5 6.5 15 12l-5.5 5.5",
  tutorial: "M3 5h18v14H3zm7.5 4v6l5-3z",
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v5.5m0-9v.01",
  warning: "M12 3.5 2.5 20h19zM12 10v4.5m0 2.5v.01",
  error: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M9 9l6 6m0-6-6 6",
  check: "M5 12.5l4.5 4.5L19 7.5",
  plus: "M12 5v14M5 12h14",
};

export type IconName = keyof typeof blocks | keyof typeof lines;

/** Decorative only. The accompanying text or control supplies the accessible name. `filled` fills a line glyph (the favorite star). */
export function Icon({ name, size = 16, filled = false }: { name: IconName; size?: number; filled?: boolean }) {
  const solid = name in blocks;
  return <svg className="ui-icon" width={size} height={size} viewBox="0 0 24 24" aria-hidden="true" focusable="false"
    {...solid ? { fill: "currentColor" } : { fill: filled ? "currentColor" : "none", stroke: "currentColor", strokeWidth: 1.75, strokeLinecap: "square" as const, strokeLinejoin: "miter" as const }}>
    <path d={solid ? blocks[name as keyof typeof blocks] : lines[name as keyof typeof lines]} />
  </svg>;
}
