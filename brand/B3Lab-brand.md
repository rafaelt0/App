# B3Lab brand guide

## Identity

**Name:** B3Lab
**Mark:** Bloco. Three portfolio weights laid out as a treemap and cut so the
blocks spell a "B": one tall stem and two bowls rounded only on the outside. It
ties the name to what the product does, which is allocating weights. It replaces
the flask-and-candlestick mark (retired 2026-12-12).
**Lockup:** the mark plus the wordmark "B3Lab", with "B3" in the brand color.
There is no tagline.

`../DESIGN.md` defines the application’s surface tokens, typography, components,
and responsive behavior; this guide preserves the B3Lab identity and assets.

## Mark construction

The mark is drawn on a 24-unit grid with 2-unit gutters between blocks:

| Block | Geometry (24 grid) | Fill |
|---|---|---|
| Stem | `x 3–10, y 2–22`, corner radius 1.2 | `--brand-400` |
| Lower bowl | `x 12–21, y 13–22`, outer radius 4.5 | `--brand-600` |
| Upper bowl | `x 12–19, y 2–11`, outer radius 4.5 | `--brand-700` |

- Shades follow block size: the largest weight is the brightest. Each theme's
  brand ramp supplies them, so the mark is blue in Clássico, ipê-pink in Ipê
  and R$ 20 orange in Cédulas.
- The mark never uses market green or red, outlines, gradients, or effects.
- Clear space: at least one gutter (2 units) on every side. In the lockup,
  the gap to the wordmark is about 0.4 em of the wordmark size.
- Sizes: 24px in the command bar at every width, 72px on the boot screen.
  Multiples of 24 keep its edges on whole pixels. The favicons redraw the same
  proportions with every edge on a multiple of 4 inside a 64 box (stem
  `x 12–28, y 8–52`; upper bowl `x 32–48, y 8–28`; lower bowl `x 32–52,
  y 32–52`; gutters 4), so both gutters are whole pixels at 16, 32 and 64px.
- On the boot screen the blocks fill in once, by weight: the stem rises from
  the baseline, then each bowl grows out of the stem. Under reduced motion it
  appears complete.

## Logo Files

| File | Use |
|------|-----|
| `frontend/components/Shell.tsx` (`BrandMark`) | Command bar and boot screen; follows the active theme |
| `frontend/public/logo.svg` | Horizontal lockup in Clássico colors, wordmark outlined from IBM Plex Sans 600 (no font needed) |
| `frontend/public/favicon.svg` | Browser tab, Clássico: the mark on a `#09090B` tile |
| `frontend/public/favicon-ipe.svg`, `favicon-cedulas.svg` | Tab icon for the Ipê and Cédulas palettes; `ThemeSwitcher` swaps it |
| `frontend/public/icons/*.svg` | Page icons, 24px, currentColor |

When the geometry changes, update `BrandMark`, `logo.svg` and all three
favicons together.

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

## Icons

Icons are drawn in the Bloco language on the mark's 24-unit grid. There are two
families, and an icon never mixes them.

**Block icons** identify pages and panes. They are solid `currentColor` fills
built from blocks separated by gutters of 1.5–2 units, with small outer radii
(1 unit on blocks, 0.6 on bars 2.5 units wide or less). No strokes, outlines
or shading tiers: one color, so a mask or `currentColor` can tint them.

| Page | File | Concept |
|------|------|---------|
| Início | `frontend/public/icons/home.svg` | Three candles: the asset under analysis |
| Carteira | `frontend/public/icons/portfolio.svg` | Allocation cut into weights by gutters, one slice pulled out |
| Simulação | `frontend/public/icons/simulation.svg` | Skewed distribution of simulated outcomes |
| Notícias | `frontend/public/icons/news.svg` | A front page laid out in blocks |
| Screener | `frontend/public/icons/screener.svg` | The market narrowed by successive criteria |

Pane icons live in `blocks` in `frontend/components/Icon.tsx`: `monitor`
(candles), `heatmap` (treemap), `bank` (Macro e índices), `headlines`,
`settings` (two sliders), `results` (rising columns), plus the solid `play`
and `pause` of the market strip.

**Line glyphs** act on controls and notices (`lines` in `Icon.tsx`): close,
plus, check, arrow, chevron, menu, refresh, download, star, tutorial, info,
warning, error. They use a 1.75 stroke with square ends and mitered corners,
and stay inside x and y 3–21. `filled` fills a glyph only to show an on state,
such as a favorite star.

Sizes: block icons at 14px (command options), 16px (pane titles), 17px
(navigation) and 22px (welcome); line glyphs at 13–16px. Check new icons at
14px, where a gutter is just over one pixel.

`valuation.svg` is not used by any page.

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
Page icons keep their SVG geometry and inherit the brand color when active.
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
