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

const paths = {
  monitor: "M5 4v3m0 9v4M3 7h4v9H3zM12 2v3m0 6v4m-2-10h4v6h-4zM19 7v4m0 7v4m-2-11h4v7h-4z",
  heatmap: "M3 3h8v11H3zM3 17h8v4H3zM14 3h7v6h-7zM14 12h7v9h-7z",
  bank: "M2 8l10-5 10 5H2zm3 3v6m5-6v6m4-6v6m5-6v6M3 21h18",
  headlines: "M17 19a2 2 0 0 0 4 0V8h-4M17 19V4H3v13a4 4 0 0 0 4 4h12M7 9h6m-6 4h6m-6 4h3",
  settings: "M3 7h3m6 0h9M3 17h9m6 0h3M6 7a3 3 0 1 0 6 0 3 3 0 1 0-6 0m6 10a3 3 0 1 0 6 0 3 3 0 1 0-6 0",
  results: "M3 3v18h18M8 16v-5m5 5V5m5 11V8",
  download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  refresh: "M20 9a8.5 8.5 0 0 0-15-2L3 10m0-6v6h6m-5 5a8.5 8.5 0 0 0 15 2l2-3m0 6v-6h-6",
  star: "M12 2.5l3 6.1 6.8 1-4.9 4.8 1.2 6.7-6.1-3.2-6.1 3.2 1.2-6.7-4.9-4.8 6.8-1z",
  close: "M6 6l12 12M6 18 18 6",
  menu: "M3 6h18M3 12h18M3 18h18",
  arrow: "M4 12h16m-7-7 7 7-7 7",
  chevron: "M9 5l7 7-7 7",
  play: "M7 4l13 8-13 8z",
  pause: "M6 5h3v14H6zm9 0h3v14h-3z",
  tutorial: "M2 5h20v14H2zM10 9l5 3-5 3z",
  info: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 16v-5m0-4v.3",
  warning: "M12 3 1.5 21h21zM12 10v4m0 3v.2",
  error: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9l6 6m0-6-6 6",
  check: "M4 12l5 5L20 6",
  plus: "M4 12h16M12 4v16",
};

export type IconName = keyof typeof paths;

/** Decorative only. The accompanying text or control supplies the accessible name. */
export function Icon({ name, size = 16, filled = false }: { name: IconName; size?: number; filled?: boolean }) {
  return <svg className="ui-icon" width={size} height={size} viewBox="0 0 24 24" fill={filled ? "currentColor" : "none"}
    stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
    <path d={paths[name]} />
  </svg>;
}
