# B3Lab fintech desk

## Atmosphere and identity

B3Lab is a dark research terminal for Brazilian equities. Near-black panes meet
at one-pixel rules. IBM Plex Sans carries labels and prose. IBM Plex Mono
aligns figures and identifies market symbols, function keys and timestamps.
Blue marks active controls, selections and the focal chart series. Amber
identifies instruments and warnings. Signed price changes use green and red
with a direction glyph. Heatmap fills use darker shades for readable white text.

Keep the B3Lab name, the Bloco mark (three weight blocks that spell "B"; see
`brand/B3Lab-brand.md`), Brazilian Portuguese copy, and current financial behavior. Bundle fonts locally. Do not add gradients, glow,
blur, drop shadows, decorative texture, remote font services, fake live data
(invented quotes), or color-only status.

The market strip under the command bar is the one scrolling element. Visitors
choose its items with the "Personalizar" dialog (up to 30 Yahoo-quoted assets,
saved per anonymous owner, default: the B3-focused set below). It shows only
provider values from `/api/market/tape`, refreshed about every 30 seconds while
any market behind an item is open and every 5 minutes otherwise. A changed
value gets a brief subtle tint beside its existing ▲ or ▼ glyph (none under
reduced motion), and an item Yahoo cannot quote stays in place as
"indisponível". The default set is focused on B3 and the Brazilian
market: delayed Yahoo Finance closes for B3 indices, the dollar, and liquid B3
stocks with a signed daily change and a ▲ or ▼ glyph, then BCB SGS macro rates
in percent. Each item's title names its source and reference date. A failed source is listed
as unavailable, never filled in. The strip pauses on hover, focus, and its
pause button, and becomes a static, horizontally scrollable row under reduced
motion.

The Next.js interface defaults to dark. Tokens in `frontend/app/globals.css`,
the chart theme in `frontend/components/Chart.tsx`, and the `CHART_*` constants
in `utils/charts.py` use the same palette. Verify rendered colors on the live
surface.

## Colors

| Role | Token | Value | Use |
|---|---|---|---|
| App background | `--surface-app` | `#09090B` | Command bar and page behind the desk mosaic |
| Canvas | `--surface-canvas` | `#111114` | Panes, tables, charts |
| Input well | `--surface-input` | `#0B0B0D` | Text inputs and selects |
| Mobile navigation | `--sidebar-bg` | `#09090B` | Mobile menu drawer and command header |
| Command bar | `--shell-bg` | `--surface-app` | Command bar; a theme may tint it |
| Tile | `--surface-panel` | `#18181C` | Metric tiles, ticker cards, criteria, table headers |
| Grouped surface | `--surface-muted` | `#202026` | Buttons, chips, badges |
| Raised surface | `--surface-raised` | `#2A2A31` | Menus, palette, tooltips, button hover, meter tracks |
| Primary text | `--text-primary` | `#FAFAFA` | Headings, body copy, and values |
| Supporting text | `--text-secondary` | `#D4D4D8` | Labels and supporting copy |
| Muted text | `--text-muted` | `#A1A1AA` | Captions, metadata, tile labels |
| Subtle rule | `--border-subtle` | `rgb(255 255 255 / .07)` | Table rows and in-tile dividers |
| Default border | `--border-default` | `rgb(255 255 255 / .11)` | Tile, table, and frame borders |
| Hover border | `--border-hover` | `rgb(255 255 255 / .18)` | Hovered tiles, secondary buttons |
| Strong border | `--border-strong` | `#6B6B76` | Input and control outlines (3:1) |
| Hairline highlight | `--highlight` | `none` | Flat surfaces, including overlays |
| Brand | `--brand-primary` | `#6AA0FF` | Primary actions, active state, focus, first series |
| Brand tint | `--brand-tint` | brand at 15% | Selected rows, active criteria, chips |
| Supporting data | `--brand-secondary` | `#38BDF8` | Benchmarks, info alerts, neutral sentiment |
| Warning / return | `--brand-accent` | `#F59E0B` | Market symbols, warnings, returns and favorites |
| Negative / risk | `--brand-danger` | `#F05252` | Loss, risk, and errors |
| Guidance | `--brand-info` | `#A78BFA` | Categorical and exploratory emphasis |
| Positive | `--brand-positive` | `#22C55E` | Gains, favorable and healthy states |
| Semantic tints | `--positive-tint`, `--danger-tint`, `--accent-tint`, `--secondary-tint` | hue at 13% | Status pills and delta chips |
| Heatmap fills | `--heat-neg`, `--heat-pos`, `--heat-flat` | `#B42828`, `#15803D`, `#27272A` | Sector heatmap tiles under white text |
| Text on primary | `--text-on-primary` | `#09090B` | Text on brand-filled actions |

Separators are translucent on individual surfaces. The desk uses opaque rules
between panes. Keep control outlines distinct and pair status colors with text
or a glyph.

### Brand ramp

The brand ramp (`--brand-50` to `--brand-950`) in `frontend/app/globals.css`
runs at one hue with even OKLCH lightness steps, so neighboring shades never
collapse into each other. The brand color is `--brand-400`, and the
`--brand-primary-*` tokens point at ramp shades instead of repeating hex
values. Use semantic tokens in components so primary states and selected
surfaces share the same shades. `CHART_PRIMARY_LIGHT` and `CHART_SEQUENTIAL` in
`utils/charts.py` repeat the 300, 600, 950 and 100 shades for Plotly.

| Token | Value | OKLCH L | Current role |
|---|---|---:|---|
| `--brand-50` | `#F0F5FF` | .97 | Lightest shade |
| `--brand-100` | `#DEEAFF` | .94 | Sequential scale high end |
| `--brand-200` | `#C0D7FF` | .88 | Link hover |
| `--brand-300` | `#9FC2FE` | .81 | `--brand-primary-hover`, median series |
| `--brand-400` | `#6AA0FF` | .72 | `--brand-primary` |
| `--brand-500` | `#6296F4` | .68 | `--brand-primary-active`, pressed primary actions |
| `--brand-600` | `#4C7ED6` | .60 | Sequential scale midpoint |
| `--brand-700` | `#3766B9` | .52 | `--brand-primary-border`, decorative icon borders |
| `--brand-800` | `#234E9C` | .44 | Dark shade |
| `--brand-900` | `#1D3B71` | .36 | Dark shade |
| `--brand-950` | `#14284B` | .28 | `--brand-primary-surface`, selected control backgrounds |

### Themes

Clássico, the palette above, is the default. Visitors can switch palettes from
"Tema" in the status bar (`frontend/components/ThemeSwitcher.tsx`). The choice is saved
in this browser's `localStorage` and applied before first paint by a script in
`frontend/app/layout.tsx`. Every theme stays dark and keeps green for gains and red for
losses, always with ▲ or ▼.

| Theme | `data-theme` | Ground | Brand | Accent | Command bar |
|---|---|---|---|---|---|
| Clássico | none (`:root`) | `#111114` neutral black | `#6AA0FF` blue | `#F59E0B` amber | Same as the page |
| Ipê | `ipe` | `#121813` leaf shade | `#F08BC6` ipê-roxo pink | `#F4C542` ipê-amarelo | `#241321` plum |
| Cédulas | `cedulas` | `#0D1320` R$ 100 blue-black | `#FF9F55` R$ 20 orange | `#E6C579` sepia gold | `#0E2140` navy |

A theme block in `globals.css` overrides base values only: surfaces, text,
borders, the brand ramp, semantic hues, `--scrim`, the heatmap fills and
`--shell-bg`. Tints, edges, `--selection` and `--note-bg` derive from the base
hues with `color-mix()`, so they follow automatically. Every theme meets the
same contrast floors: text and status hues at least 4.5:1 on canvas and panel,
`--border-strong` at least 3:1, and white heatmap text at least 4.5:1.

Plotly cannot read CSS variables. Server figures carry the Clássico hex values
from `utils/charts.py`; `themeColors()` in `frontend/lib/theme.ts` maps each one to the
token it copies and redraws charts when the theme changes. React code that
hands colors to Plotly can pass `var(--token)` strings, which the same helper
resolves. The root error page renders outside the layout and stays Clássico.

Semantic edges (`--positive-edge`, `--danger-edge`, `--accent-edge`,
`--secondary-edge`) outline pills and notices in the same hue as their tint.
`--selection` themes text selection and `--scrim` dims behind dialogs.
Components reference tokens.

Primary actions use `--text-on-primary`. Pair active states with a visible
edge, label or glyph and the appropriate ARIA attribute.

## Typography

| Role | Font | Size | Weight | Line height |
|---|---|---|---:|---:|
| Page title | IBM Plex Sans | `clamp(26px–32px)`, −0.024em | 600 | 1.15 |
| Page title (compact header) | IBM Plex Sans | 18px desktop / 17px mobile, −0.012em | 600 | 1.2 |
| Section heading | IBM Plex Sans | 17–19px, −0.012em | 550 | 1.3 |
| Body | IBM Plex Sans | 14–16px | 400 | 1.5 |
| Labels | IBM Plex Sans | 12.5–13px | 500 | 1.4 |
| Headline values | IBM Plex Mono, `--numeric` | 24px, −0.022em | 500 | 1.1 |
| Table values | IBM Plex Mono, `--numeric` | 11–12px | 400 | 1.4 |
| Tickers, kbd, formulas | IBM Plex Mono | 11–13px, +0.02em | 500–600 | 1 |

IBM Plex Sans (variable, 400–700) and IBM Plex Mono (400, 500, 600) live in
`frontend/app/fonts/` and load through `next/font/local`. Financial values use tabular figures. Tables, the tape and large metrics use
Plex Mono. Supporting copy and smaller metrics use Plex Sans.

Preserve existing Portuguese strings. New labels use sentence case; no
all-caps eyebrows.

## Spacing and layout

Use a 4px base unit: 4, 8, 12, 16, 24, 32, and 40px. The desk is full-bleed
at every width, so dense panes use the whole viewport; the 1360px cap applies
only to prose and task forms (`.workspace-start` 960, `.welcome` 720), which
stay readable on wide monitors. The document owns vertical scrolling.
On narrow screens (`<= 900px`) the five pages move to a fixed bottom tab bar,
and the selection, tutorial, and market clock sit behind an explicit "Mais"
control in the command bar. At
375px, cards and columns reflow without horizontal page scrolling. Wide tables
may scroll inside their own container; on phones, dense key-value tables become
stacked cards instead.

Keep the page sequence clear: page identity, task controls, key metrics, then
evidence and next steps. Use spacing and dividers to group analytical tasks.
Avoid enclosing forms, metrics, charts, or article lists in cards.

### Breakpoints, containers, and adaptive tables

One breakpoint scale drives every layout: `640px` (phone), `900px` (tablet and
compact), `1200px` (medium and split-screen), and `1800px` (ultrawide). `.pane`
and `.board` are inline-size containers named `pane` and `board`, so inner
panels respond to their own width, not only the viewport: `.kv-grid` settles on
two columns inside a 420px pane and spreads to 180px tiles above 720px;
`.hurdle-toolbar` drops to two columns below 760px and one below 460px;
`.split` stacks below a 620px pane and `.param-pairs` below 260px. Viewport
rules stay as fallbacks for browsers without container queries.

On mobile (`<= 900px`) the 44px command bar is the only sticky chrome at the
top: the market strip, the result section links, and the parameter run bar
scroll in normal document flow, and anchored sections reserve just
`calc(var(--cmd-h) + 8px)` of scroll margin. The bottom tab bar
(`--tabbar-h`, 56px; 44px with icon and label side by side when the viewport
is 500px tall or less) is the one fixed element at the bottom. It reuses the
desktop nav's links, icons, and order, marks the current page with a 2px brand
top edge and `aria-current`, and pads itself with `env(safe-area-inset-*)`
(the root layout sets `viewport-fit=cover`). The page reserves the bar's height
as bottom padding and `scroll-padding-bottom`; toasts and the theme picker sit
above it. On touch screens the bar hides while a text field has focus, so the
on-screen keyboard gets the room. The command search opens as a sheet filling
the screen below the command bar. The "Mais" drawer and command sheet contain
their own overscroll and respect `env(safe-area-inset-bottom)`; the "Mais"
button shows the selection count and drops its label below 361px. Between `901px` and `1200px` the selection count
stays visible as a compact pill even while the ticker chips collapse, and the
split desk keeps a 270px parameter rail.

Below `640px`, dense key-value tables — the shared `Table` and the Screener
results — become one card per row: the first cell is the card header and the
remaining cells sit in a two-column grid (three for Screener results) with their `data-label` printed in
11px muted text above the tabular value. Rows keep hairline borders, panel
surfaces, tabular numerals, and 44px actions. True matrices such as the
Portfólio monthly returns heatmap keep their horizontal scroll inside
`.grid-scroll` and are never stacked. The Home sector pane swaps its 2D
treemap for a ranked sector list: sector name, stock count, signed aggregate
change with glyph, a proportional share bar, and 44px tap actions.

At `1800px` and above the desk scales instead of stretching: the Home rail
grows to `minmax(340px, 440px)`, the split parameter pane to
`clamp(300px, 21vw, 400px)`, and standard board panes settle into a three-up
rhythm while explicit `.span-3`, `.span-4`, `.span-8`, `.span-9`, and
`.span-12` keep their weight.

The command bar is 48px tall on desktop and 44px on mobile. The tape uses
30px and the page heading uses 42px on desktop or 40px on mobile.

- Home shows the instrument monitor and heatmap side by side above 900px.
  Above 1200px the macro and news rail sits to their right. Between 901px and
  1200px it moves below the pair. On phones the map becomes a sector list.
  A selection gives the analysis the full main column, with the map below.
- Before a portfolio is calculated, Simulação shows labeled illustrations and
  Notícias shows market headlines beside the portfolio setup.

- Portfólio puts asset selection beside parameters on wide screens, then groups
  headline metrics with the allocation before the historical evidence.
- Simulação puts parameters before the allocation in reading order and beside
  it on wide screens. Results begin with the submitted run and statistics.
- Notícias groups the loaded portfolio and update action above the sample
  summary, filters, articles, and source evidence.
- Screener puts filters beside results on wide screens. Both stay in the
  document's vertical scroll; table containers own horizontal scrolling only.

## Radii

| Token | Value | Use |
|---|---:|---|
| `--radius-sm` | 2px | Chips, badges, status pills, code |
| `--radius-md` | 3px | Buttons, inputs, nav items, notices |
| `--radius-lg` | 4px | Tiles, tables, chart panels, criteria |
| `--radius-xl` | 4px | Ticker cards, palette, next step, free-standing containers |
| `--radius-pill` | 999px | Meters, removable filter chips, selection pill |

Mosaic panes stay square. The desk draws its hairlines with a 1px `--line` gap
over the line color, so panes never carry a radius or a `box-shadow`; rounding
them would notch the frame. Radii belong to controls, chips, menus, and
free-standing containers inside a pane.

## Components

### Page header

The page title and description share one row. Hide the description on mobile.
Desktop navigation displays F1–F5 at 1280px and above and marks the active
page with a brand bottom edge and `aria-current`.

### Command search and shortcuts

`Ctrl K` / `⌘K` always focuses the global command search in the top command bar
(with a raised dropdown sheet on mobile, no backdrop blur); `/` focuses the
in-page `StockPicker` when visible (expanding its pane if collapsed), falling
back to the global search. Ativos rank by exact ticker, ticker prefix, company
prefix, word start, then substring; choosing one adds it to the selection (never
beyond 20). Páginas (`F1`–`F5`) navigate. The input is a combobox with
`aria-activedescendant`; arrows move, Enter runs, Escape closes.

### Section headings

Sans, 18–20px, weight 500, primary text, with the icon in the brand color. No
underline or uppercase.

### Metrics and cards

`Metrics` renders tiles: panel surface, 1px default border, 4px radius and
12px padding. The label row is 12.5px
muted text; when an assessment is short (24 characters or fewer, no period) it
becomes a status pill with a glyph (✓, ✕, !, i, •) on the semantic tint;
longer help stays as a caption below. Values use `ValueText`. Optional
`trend` draws a decorative sparkline from a series the API already returned
(the Portfólio value series feeds Retorno total), and optional `meter` draws a
0–1 bar (Simulação probability of gain). Passive tiles never animate on hover.

Fundamentos ticker cards are 12px-radius tiles: ticker badge, favorite star
(amber when saved, filled vs outline shape), company and sector, a 30px quote,
P/L, ROE, and Dividend Yield, the sector synthesis as a segmented meter with
its count in text, and the 52-week range bar labeled with source and date.
The Preço-alvo tab leads with a target ladder: per ticker, the analyst
low-to-high band, the mean target (diamond), the source's own reference quote
(white tick), an upside delta chip with arrow and sign, and opinion count.
The Fundamentus quote and the Yahoo reference quote are never placed on the
same scale. The full consensus table follows.

Run summaries (Portfólio and Simulação) are single panels split by subtle
vertical rules. The Portfólio allocation shows a 100% strip of brand-ramp
segments above the ranked weight list; each row repeats its swatch so the
strip is never the only encoding.

### Controls

Buttons: 44px minimum height, 3px radius, grouped surface with a fine
border; hover raises the surface and strengthens
the border. Primary buttons are brand-filled with `--text-on-primary`, weight
600. Inputs use the darker input well with a
strong border; hover lightens the border and focus turns it brand. Tabs use a brand 2px highlight. Keep
visible labels, keyboard operation, and clear default, hover, focus, disabled,
and error states.

Tabs follow the ARIA tabs pattern: `role="tablist"`, `tab`, and `tabpanel`,
`aria-selected`, and a roving tabindex. Left and Right move between tabs and
wrap; Home and End jump to the ends. The selected tab uses brand text, weight
600, and the 2px bottom rule. Tabs wrap onto a second row on narrow screens
instead of scrolling sideways. One typed list decides which tabs are available.

Icon-only toggles, such as the favorite star, keep a 44px target, an
`aria-label`, and `aria-pressed`. Their state changes shape, outline or filled,
not only color.

Quick-selection shortcuts use compact ticker rows with a bottom rule. Their hover and
focus states keep the brand border or outline. Primary task actions have 24px
horizontal padding. Active screener criteria use a subdued brand top rule;
their checkbox and textual state identify which filters are enabled. Inactive
criteria show only their checkbox; inputs appear when enabled. Active criteria
also appear above the results as removable chips with the live match count.

Disabled inputs and selects drop to 50% opacity with a not-allowed cursor, the
same as disabled buttons. A page's primary task form sits in one `.task-panel`
with no enclosing border, background, or padding. The order inside it is the
selection first, then parameters in a `.controls-grid`, then one `.actions`
row that leads with the primary button. Multi-choice options with up to about
15 entries, such as table columns, use a `.checkbox-group` of 44px checkbox
chips, not a native multi-select. The checked chip takes the brand border.

Long result lists render 25 items at a time. A `Ver mais N … (M restantes)`
button reveals the next 25. Row actions render above the list, never below it.
Exports always cover the full result.

Screener column options sit in a collapsed disclosure above the table. Its
summary shows the selected count; opening it reveals the checkbox chips.

Shared native buttons and form controls live in `frontend/components/ui.tsx`
and inherit the global state rules. Use the same scope for base, hover, focus,
and disabled states; do not depend on framework-generated wrapper markup.

### Alerts and empty states

Alerts use a 3px semantic left rule, a 6% semantic tint, a 22% semantic
border, an icon, and 8px radius. Empty states are dashed 12px-radius regions
with a 44px icon tile, a message, and a recovery action. Loading feedback uses
an inline spinner and operation label, with `role="status"` and
`aria-live="polite"`.

### Diagnostics, next step, and loading

Financial diagnostics pair their semantic color with a textual assessment.
Next steps are a panel with a 3px brand edge marker above the action. Loading uses a brand spinner
with an actual operation label and an accessible status region.

React consumes calculated financial states from the Python API. Keep fixed
colors in stylesheet tokens. Page icons reuse the solid block SVGs in
`frontend/public/icons`, and pane icons and line glyphs live in
`frontend/components/Icon.tsx` (see Icons in `brand/B3Lab-brand.md`); the Bloco mark keeps its 24-unit geometry, shared by
`BrandMark` in `frontend/components/Shell.tsx`, `frontend/public/logo.svg` and the favicons.

### Charts and tables

`Chart.tsx` applies one presentation theme to every server figure, following
terminal conventions: transparent background inside a bordered chart panel,
caption above the plot (the figure title moves into the `figcaption`),
legend on top-left, no vertical grid, solid 6%-white horizontal grid, axis
labels in 11px muted text, pt-BR separators, a raised hover label, and
crosshair spikes on the x axis. Time-series figures put the y axis on the
right, use `x unified` hover, and tag up to three line series with their last
value in a colored mono label on the axis. Python keeps series colors:
brand for the focal series, cyan for IBOVESPA, brand bands for Monte Carlo
percentiles (10% and 22% alpha), monochrome brand trajectories, and the
brand sequential scale (`CHART_SEQUENTIAL`) instead of Viridis.

Tables live in a scroll container that owns horizontal
scrolling, with panel-colored headers in 12.5px muted text, monospaced
values, subtle row rules, a white-tint hover, and selected rows in the brand
tint with a 2px brand edge. The Portfólio monthly returns table is a heatmap:
cell tint scales with the move (green or red, up to 38%) while the text
stays primary and signed. Screener tickers use the mono face.

Chart toolbar actions stay local. Do not expose cloud sharing of session
analyses. CSV exports come from the owned Python result, not visible table cells.

## Motion and interaction

Shared transitions live in `frontend/app/globals.css`. The 2px brand activity
line along the bottom edge of the command bar slides only while a request is in
flight, appears after 180ms (staying at least 320ms once shown) so fast requests
do not flash, and renders as a static full-width bar under reduced motion. Keep
financial values at their actual values throughout; never count them up or
animate chart series. Keep card hover stationary and animate only its border or
surface tint. Controls use 150ms color feedback. The boot screen's mark fills in once, by
weight: the stem rises, then each bowl grows out of the stem. Do not animate layout or add
blinking decorative movement; outside in-flight progress indicators, the market
strip's slow linear scroll is the only ambient loop. Focus shows a 2px brand
outline. Under `prefers-reduced-motion: reduce`, show everything in its final
state and disable transitions, animations, and smooth scrolling.

## Surface treatment

Use differences in surface lightness and thin rules for separation. Pane
headers use a near-black strip and a short brand marker. Keep controls flat
and panes square. Avoid gradients, glow, blur, shadows and texture.

## Accessibility and responsive checks

- Normal text contrast is at least 4.5:1. Large text and chart graphics meet
  3:1 where the contrast criterion applies.
- Every interactive control has visible keyboard focus.
- Status never relies on color alone.
- Primary controls use a minimum 44px target.
- Check 375, 768, 1024, 1440, 1920, and 2560px widths. Phones must show no
  horizontal document overflow; matrices scroll only inside their container.
- Honor `prefers-reduced-motion`.
- Run `scripts/check_ui_layout.js` in the browser console on each loaded page.
  It checks document overflow, canvas-only containers, blurred shadows,
  primary targets, and titles.
- Keep chart grid lines distinct from the canvas.

## Accepted debt

None. Do not add new design debt during this visual migration.
