---
name: B3Lab fintech desk
colors:
  surface-app: "#060709"
  surface-canvas: "#0C0E12"
  surface-input: "#07090C"
  surface-panel: "#16191F"
  surface-muted: "#1D2129"
  surface-raised: "#272C36"
  sidebar-bg: "#060709"
  text-primary: "#F3F5FA"
  text-secondary: "#C8CED9"
  text-muted: "#9BA6B8"
  border-subtle: "rgb(210 220 240 / .07)"
  border-default: "rgb(210 220 240 / .11)"
  border-hover: "rgb(210 220 240 / .18)"
  border-strong: "#626D80"
  brand-primary: "#949BFF"
  brand-primary-hover: "#B6BBFF"
  brand-primary-active: "#777FF3"
  brand-primary-border: "#4954B5"
  brand-primary-surface: "#222849"
  brand-tint: "rgb(148 155 255 / .15)"
  brand-line: "rgb(148 155 255 / .52)"
  text-on-primary: "#060709"
  brand-positive: "#35DBA0"
  brand-danger: "#FF747F"
  brand-accent: "#FFBB57"
  brand-secondary: "#62CAFF"
  brand-info: "#E879C6"
  positive-tint: "rgb(53 219 160 / .13)"
  danger-tint: "rgb(255 116 127 / .13)"
  accent-tint: "rgb(255 187 87 / .13)"
  secondary-tint: "rgb(98 202 255 / .13)"
---
# B3Lab fintech desk

<!-- impeccable:design-map -->
Components (5): Page header, Section headings, Metrics and cards, Controls, Charts and tables
Map: frontend/app/globals.css
Map: frontend/components/Chart.tsx
Map: utils/charts.py
Map: frontend/app/fonts/
Map: frontend/components/ui.tsx
Map: frontend/public/icons
Map: scripts/check_ui_layout.js
Full: .impeccable/design-full.md (read a section when you need its detail)

## Colors

Use graphite surfaces, indigo for active controls and amber for instruments
and warnings. Pair gains and losses with a sign or glyph as well as green or
coral. Use the matching CSS custom properties from the token list above.

## Typography

Use locally bundled IBM Plex Sans for prose and labels and IBM Plex Mono
for figures, symbols and timestamps. Keep figures aligned across tables.

## Layout

The default desk uses flat panes with one-pixel rules. Navigation collapses
on small screens. Preserve keyboard focus, reduced motion and data sources.
See the [full design guide](.impeccable/design-full.md) for component rules,
breakpoints, type scales, chart colors and verification steps.

## Components

Use the shared page header, named sections and labeled controls. Tabular
metrics display units explicitly and missing values as a dash. Give charts
readable legends and give wide tables their own horizontal scrolling area.
