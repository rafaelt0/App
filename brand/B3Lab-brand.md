# B3Lab brand guide

## Identity

**Name:** B3Lab  
**Tagline:** Análise quantitativa · B3  
**Concept:** A research laboratory for the Brazilian equity market (B3). The flask icon with candlestick bars captures "scientific analysis of financial data."

`../DESIGN.md` defines the application’s surface tokens, typography, components,
and responsive behavior; this guide preserves the B3Lab identity and assets.

## Logo Files

| File | Use |
|------|-----|
| `frontend/public/logo.svg` | Sidebar header; blue flask, green/red candles, light wordmark |
| `frontend/public/favicon.svg` | Browser tab and Home identity mark |
| `frontend/public/icons/*.svg` | Page icons, 24px, currentColor |

## Color System

The dark-first interface uses neutral near-black surfaces and light text. A
single blue accent marks brand, primary actions, and active state; green,
red and amber distinguish signed changes, market symbols and warnings. These
are the Clássico default; visitors can switch to the Ipê or Cédulas palettes
(see [Themes](../DESIGN.md#themes)).

| Token | Hex | Use |
|-------|-----|-----|
| `--brand-primary` | `#6AA0FF` | Primary action, active state, focus, first series |
| `--brand-positive` | `#22C55E` | Gains, favorable and healthy states |
| `--brand-secondary` | `#38BDF8` | Supporting data, benchmarks, info |
| `--brand-accent` | `#F59E0B` | Market symbols, warnings and returns |
| `--brand-danger` | `#F05252` | Negative signal, errors, risk |
| `--brand-info` | `#A78BFA` | Categorical and exploratory emphasis |
| `--surface-app` | `#09090B` | Shell behind the inset frame |
| `--surface-canvas` | `#111114` | Inset content frame |
| `--sidebar-bg` | `#09090B` | Sidebar, mobile header and menu |
| `--surface-panel` | `#18181C` | Tiles, ticker cards, table headers |
| `--surface-muted` | `#202026` | Buttons, chips, badges |
| `--surface-raised` | `#2A2A31` | Menus, palette, tooltips, hover |
| `--border-default` | `rgb(255 255 255 / .11)` | Borders and dividers |
| `--border-strong` | `#6B6B76` | Input and control outlines |
| `--text-primary` | `#FAFAFA` | Primary text |
| `--text-secondary` | `#D4D4D8` | Supporting copy and labels |
| `--text-muted` | `#A1A1AA` | Captions and metadata |
| `--chart-grid` | `#6B6B76` | Visible chart grid and axes |
| `--text-on-primary` | `#09090B` | Text on brand-filled actions |

Color communicates hierarchy and state, never decoration alone. The shell is an
inset frame on the darkest surface; headline tiles and ticker cards sit on
layered surfaces with hairline borders, while prose, tables, and charts stay on
the canvas. Avoid gradients, glow, drop shadows, and color-only status
indicators. `DESIGN.md` lists the full surface ladder.

All pages share the brand accent; wayfinding comes from icon, title, and the active navigation link.

The brand ramp uses `--brand-50` through `--brand-950`, with `#6AA0FF` at `--brand-400`. Primary actions use `--brand-primary`,
`--brand-primary-hover`, and `--brand-primary-active`. Selected backgrounds
use `--brand-primary-surface`; decorative icon borders use
`--brand-primary-border`. The [brand ramp reference](../DESIGN.md#brand-ramp)
lists every shade and its contrast constraints.

## Typography

| Role | Font | Weight | Size |
|------|------|--------|------|
| Page headings | IBM Plex Sans | 500 | clamp(26–32px) |
| Section headings | IBM Plex Sans | 500 | 18–20px |
| Body | IBM Plex Sans | 400 | 14–16px |
| Financial values | IBM Plex Mono and tabular Sans | 400–600 | 11–24px |
| Tickers / kbd / code | IBM Plex Mono | 400–600 | 11–13px |
| Labels | IBM Plex Sans | 500–600 | 13px, sentence case |

IBM Plex Sans and IBM Plex Mono are bundled in `frontend/app/fonts/` and served
locally through `next/font/local`. Charts inherit the interface font. Plex Mono sets
market symbols, table figures, headline metrics and keyboard hints.

## Icons (page set)

| Page | File | Icon concept |
|------|------|-------------|
| Portfólio | `frontend/public/icons/portfolio.svg` | Briefcase and bar chart |
| Simulação | `frontend/public/icons/simulation.svg` | Normal distribution bell curve |
| Notícias | `frontend/public/icons/news.svg` | Newspaper |
| Valuation | `frontend/public/icons/valuation.svg` | Price tag and dollar |
| Screener | `frontend/public/icons/screener.svg` | Funnel and search circle |

Icons are decorative unless they carry meaning not already present in adjacent
text. Decorative inline SVGs use `aria-hidden="true"` and
`focusable="false"`; interactive controls still need an accessible label.

## Shared React components

| Component | Purpose |
|---|---|
| `Icon` | Decorative SVG assets and shared glyphs |
| `PageHeader` | Page title, description, visible identity icon |
| `Section` | Semantic section heading |
| `EmptyState` | Actionable empty and error state |
| `Loading` | Actual operation label and accessible status |
| `Metrics`, `Table` | Neutral values, explicit units, semantic assessments |

## Next.js integration

`frontend/app/layout.tsx` owns metadata, language, and the shared application
shell. `frontend/components/ui.tsx` owns the presentation components.
Page icons retain their existing SVG geometry and inherit the brand color.
Financial classifications come from the Python API.

```tsx
<PageHeader
  title="Otimização de portfólio"
  description="Monte uma carteira e compare risco e retorno."
  icon="portfolio"
/>
```

## Dos and Don'ts

- **Do** use the brand color for primary actions and active state, never gains.
- **Do** use green for gains, amber for warnings, and coral for losses and risk.
- **Do** preserve visible focus, responsive touch targets, and reduced-motion support
- **Do** use sentence case for new labels while preserving existing PT-BR copy
- **Don't** use gradients, glow, all-caps eyebrows, or decorative card noise
- **Don't** rely on color alone to communicate a state
- **Don't** force the sidebar open on narrow screens
