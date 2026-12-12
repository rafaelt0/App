# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Brazilian individual (retail) investors who research stocks and build their own
portfolios, mostly at home. They compare B3 stocks, FIIs, and other asset
classes, size a portfolio, and check risk before buying through their broker.

## Product Purpose

B3Lab analyzes assets and portfolios across asset classes: per-asset
fundamentals, portfolio optimization (minimum volatility, L2-regularized
Markowitz, HRP, manual), Monte Carlo simulation, news sentiment, and a
fundamentals screener. Success means an investor leaves with a portfolio they
understand: weights, purchase estimates in cotas, and honest risk figures.

## Positioning

A free, Portuguese-language research desk that runs real portfolio math
(PyPortfolioOpt, two simulation models, historical crises) on Brazilian data
sources, and says plainly when a source fails or a figure is modeled rather
than quoted.

## Operating Context

Five pages: Início (asset analysis), Portfólio, Simulação, Notícias, Screener.
Data comes from Fundamentus, Yahoo Finance, Nasdaq, Tesouro Transparente, the
Banco Central, Google News, and the Jev classifier API. Visitors are anonymous;
portfolios and watchlists persist per opaque browser cookie. Exports are CSV.

## Capabilities and Constraints

- Copy is Brazilian Portuguese.
- Python owns all financial calculations; the UI presents them.
- Never fabricate market data or neutral sentiment when a source fails.
- Signed changes always pair color with a direction glyph or text.

## Brand Commitments

- Name: B3Lab.
- The interface stays dark (confirmed 2026-12-12).
- Gains and losses keep the market convention of green and red, always paired
  with ▲/▼ (confirmed 2026-12-12).
- No gradients, glow, blur, drop shadows, or decorative texture.

## Evidence on Hand

Real provider data only. No testimonials, user counts, or press exist; do not
invent them.

## Product Principles

1. Honest numbers: label units, sources, fallbacks, and modeled exposures.
2. The investor decides: present evidence, never recommendations.
3. Dense but legible: a research desk, not a marketing page.

## Accessibility & Inclusion

Text meets WCAG AA contrast; control outlines reach 3:1; status never relies on
color alone; motion respects reduced-motion preferences.
