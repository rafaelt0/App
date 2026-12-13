"use client";
import { useState } from "react";
import type { KeyboardEvent, ReactNode } from "react";
import { Diagnostics, ExportButton, formatBrasilia, formatValue, Metrics, Notice, Pane, ScrollX, Table, ValueText } from "./ui";
import { formatSynthesisPercentile } from "../lib/formatting";
import { tickerColor } from "./Shell";
import HomeCandles from "./HomeCandles";
import type { Column, Metric } from "./ui";
import { fundColumns, globalColumns, marketColumns, SYNTHESIS_CLASSES, treasuryColumns } from "../lib/home";
import type { Company, HomeFreshness, HomeResult, InstitutionalTarget, SynthesisCategory } from "../lib/home";

type Props = { ready: HomeResult; selection: string[]; enriching?: boolean; enrichmentError?: string | null; onRetryEnrichment?: () => void };
type TabContext = { ready: HomeResult; companies: Company[]; single: boolean; comparison: string; setComparison: (key: string) => void; setSelectedTab: (id: string) => void; color: (ticker: string) => string | undefined; enriching: boolean; enrichmentError: string | null; onRetryEnrichment?: () => void };
type Availability = { ready: HomeResult; single: boolean; enrichmentError: string | null };
type ResultTab = { id: string; label: string; available: (context: Availability) => boolean; render: (context: TabContext) => ReactNode };

const always = () => true;
const isEquity = (company: Company) => company.asset_class === "acao_br" || company.asset_class === "acao_us";
/** Equities and REITs get the daily candle chart; the backend applies the same eligibility. */
const isCharted = (company: Company) => isEquity(company) || company.asset_class === "reit";
const historyTickers = (ready: HomeResult) => ready.enrichment?.history_tickers ?? [];
const consensusTickers = (ready: HomeResult) => ready.enrichment?.consensus_tickers ?? [];
const isAwaiting = (ready: HomeResult) => ready.enrichment?.state === "pending";
/** Provider note for an unavailable history block; it separates a source outage from a genuinely empty search. */
const historyNote = (company: Company) => company.history && !company.history.available ? company.history.note : null;
/** Spinner only while the second-phase request is live; an interrupted or failed pending result becomes retryable. */
function enrichmentPhase(ready: HomeResult, enriching: boolean): "loading" | "retry" | null {
  if (!isAwaiting(ready)) return null;
  return enriching ? "loading" : "retry";
}
const TARGET_KEYS = ["target_low", "target_mean", "target_median", "target_high"] as const;
/** Real consensus coverage: a placeholder row (all targets null) is not a target even though it carries a quote. */
const hasTargetCoverage = (ready: HomeResult) => Boolean(ready.consensus.has_targets)
  || ready.consensus.rows.some(row => TARGET_KEYS.some(key => {
    const value = row[key];
    return typeof value === "number" && Number.isFinite(value);
  }));
/** Keep a section visible while its tickers are still being looked up, even before any data arrives. */
const historyApplicable = ({ ready }: Availability) =>
  ready.companies.some(company => isCharted(company) || company.history?.available || historyNote(company))
  || (ready.enrichment !== undefined && historyTickers(ready).length > 0);
const consensusApplicable = ({ ready }: Availability) =>
  ready.consensus.rows.length > 0
  || (ready.consensus.institutions?.length ?? 0) > 0
  || (ready.consensus.excluded_institutions?.length ?? 0) > 0
  || (ready.consensus.failed_tickers?.length ?? 0) > 0
  || (ready.consensus.institutional_failed_tickers?.length ?? 0) > 0
  || (ready.enrichment !== undefined && consensusTickers(ready).length > 0);

/** Inline loading status for the second Home phase, announced without stealing focus. */
function EnrichmentStatus() {
  return <div className="enrich-status" role="status" aria-live="polite">
    <span className="enrich-spinner" aria-hidden="true" />
    <p>Carregando histórico e preços-alvo…</p>
  </div>;
}

/** Optional enrichment failed: fundamentals stay on screen and only the retry action is offered here. */
function EnrichmentFailure({ message, onRetry, retrying }: { message: string; onRetry?: () => void; retrying: boolean }) {
  return <div className="enrich-failure" role="alert">
    <span className="enrich-failure-glyph" aria-hidden="true">!</span>
    <p>{message}</p>
    {onRetry && <button type="button" onClick={onRetry} disabled={retrying}>Tentar novamente</button>}
  </div>;
}

const INTERRUPTED_ENRICHMENT = "O carregamento de histórico e preços-alvo foi interrompido.";
/** Inline second-phase state: a live spinner, or an actionable retry once the request stopped. */
function EnrichmentNotice({ phase, message, onRetry, retrying }: { phase: "loading" | "retry" | null; message: string | null; onRetry?: () => void; retrying: boolean }) {
  if (phase === "loading") return <EnrichmentStatus />;
  if (phase === "retry") return <EnrichmentFailure message={message ?? INTERRUPTED_ENRICHMENT} onRetry={onRetry} retrying={retrying} />;
  return null;
}

/** Completed lookup with no coverage; the detail separates a provider failure from an empty search. */
function EmptyCoverage({ title, detail }: { title: string; detail?: string }) {
  return <p className="enrich-empty"><b>{title}</b>{detail && <span>{detail}</span>}</p>;
}

/** Source keys each Home section may use in `freshness.sources`; matching stays tolerant of backend labels. */
const sectionSources: Record<string, string[]> = {
  fundamentos: ["fundamentals", "fundamentus", "fundamentus_detail"],
  pares: ["peers", "sector_peers", "us_sector_peers", "fii_sector_peers", "reit_sector_peers"],
  historico: ["history", "historico", "equity_history", "dividends"],
  "preco-alvo": ["consensus", "targets", "target", "institutional", "institutional_targets", "yahoo_targets", "yahoo_info", "preco-alvo"],
  mercado: ["market", "quotes", "quote", "prices", "price", "yahoo", "fundamentus"],
};
const staleAt = (entry: { stale?: boolean; fetched_at?: string | null } | undefined) => entry?.stale && entry.fetched_at ? entry.fetched_at : null;
/** Backend source keys are often namespaced (`history:WEGE3`), so match the label before the colon too. */
const sourceBase = (key: string) => key.split(":")[0];
/** Stale timestamp for one section, from its own source entries; the result-wide note is only a fallback. */
function sectionFreshness(freshness: HomeFreshness | undefined, section: string): string | null {
  if (!freshness) return null;
  const sources = freshness.sources ?? {};
  for (const key of sectionSources[section] ?? [section]) {
    for (const [source, entry] of Object.entries(sources)) {
      if (source !== key && sourceBase(source) !== key) continue;
      const value = staleAt(entry);
      if (value) return value;
    }
  }
  // Only a payload without per-source detail falls back to the result-wide timestamp, and only when stale.
  return Object.keys(sources).length === 0 && freshness.stale && freshness.fetched_at ? freshness.fetched_at : null;
}
/** Muted cache-age line; the quote date itself stays in its own column. */
function FreshnessNote({ freshness, section }: { freshness: HomeFreshness | undefined; section: string }) {
  const fetchedAt = sectionFreshness(freshness, section);
  if (!fetchedAt || Number.isNaN(Date.parse(fetchedAt))) return null;
  return <p className="freshness-note">Dados em cache de {formatBrasilia(fetchedAt)}</p>;
}
const median = (values: number[]) => { const sorted = [...values].sort((a, b) => a - b); const middle = Math.floor(sorted.length / 2); return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2; };
type Row = Record<string, unknown>;
/** Columns whose whole selection is empty stay out, so unavailable source fields do not print a wall of dashes. */
const visibleColumns = (columns: Column[], rows: Row[]) => columns.filter(column => column.key === "ticker" || rows.some(row => row[column.key] != null));
const unitLabel = (company: Company) => company.market.price_unit === "points" ? "pontos" : company.market.currency;
const swatch = (color: (ticker: string) => string | undefined) => (row: Row) => color(String(row.ticker));
const brDate = (value: string | null | undefined) => value ? value.split("-").reverse().join("/") : "—";

/** "Fundamentus · 10/12/2026" from the backend provenance fields; null when the source did not report either. */
const sourceDateLabel = (source: string | null | undefined, asOf: string | null | undefined) => {
  const date = asOf ? asOf.slice(0, 10).split("-").reverse().join("/") : null;
  const parts = [source, date && date !== "//" ? date : null].filter(Boolean);
  return parts.length ? parts.join(" · ") : null;
};
/** "sobre R$ 41,42 (Fundamentus)" naming the quote the backend measured the upside against. */
const potentialBaseLabel = (basePrice: unknown, baseSource: unknown, baseCurrency: unknown) => {
  if (typeof basePrice !== "number" || !Number.isFinite(basePrice)) return null;
  const currency = typeof baseCurrency === "string" && baseCurrency ? baseCurrency : "BRL";
  const source = typeof baseSource === "string" && baseSource ? baseSource : null;
  return `sobre ${formatValue(basePrice, "money", 2, currency)}${source ? ` (${source})` : ""}`;
};
/**
 * Foreign-currency targets live outside the consensus list: the backend already
 * partitions them into `excluded_institutions`; the flag/currency checks only
 * cover results cached before that field existed.
 */
function consensusBuckets(ready: HomeResult) {
  const rowCurrency = new Map(ready.consensus.rows.map(row => [String(row.ticker), typeof row.currency === "string" ? row.currency.toUpperCase() : null]));
  const isExcluded = (item: InstitutionalTarget) => Boolean(item.excluded_from_consensus)
    || Boolean(item.currency && rowCurrency.get(item.ticker) && item.currency.toUpperCase() !== rowCurrency.get(item.ticker));
  const listed = ready.consensus.institutions ?? [];
  return {
    institutions: listed.filter(item => !isExcluded(item)),
    excluded: [...(ready.consensus.excluded_institutions ?? []), ...listed.filter(isExcluded)],
  };
}
const currencySymbol = (currency: string) => currency === "USD" ? "US$" : currency === "BRL" ? "R$" : currency;

function UpsideCell({ value, base }: { value: number | null; base?: string | null }) {
  if (typeof value !== "number" || !Number.isFinite(value)) return <span className="muted">—</span>;
  const tone = value >= 0 ? "positive" : "negative";
  return <><span className={`chg is-${tone}`}><span aria-hidden="true">{value >= 0 ? "▲" : "▼"}</span>{value > 0 ? "+" : ""}{formatValue(value, "percent", 1)}</span>{base && <small className="potential-base">{base}</small>}</>;
}

function InstitutionalTargetsTable({ items, single, color }: { items: InstitutionalTarget[]; single: boolean; color: (ticker: string) => string | undefined }) {
  if (!items.length) return null;
  const hasPrior = items.some(item => item.prior_target !== null);
  const hasUpside = items.some(item => item.upside !== null);
  const hasRec = items.some(item => Boolean(item.recommendation));
  const hasAction = items.some(item => Boolean(item.action));
  return <ScrollX label="Preços-alvo por instituição"><table className="grid inst-targets">
    <caption className="visually-hidden">Preços-alvo por instituição</caption>
    <thead><tr>
      {!single && <th scope="col">Ativo</th>}
      <th scope="col">Instituição</th>
      <th scope="col" className="num">Preço-alvo</th>
      {hasPrior && <th scope="col" className="num">Alvo anterior</th>}
      {hasUpside && <th scope="col" className="num">Potencial</th>}
      {hasRec && <th scope="col">Recomendação</th>}
      {hasAction && <th scope="col">Revisão</th>}
      <th scope="col" className="num">Data</th>
      <th scope="col">Fonte</th>
    </tr></thead>
    <tbody>{items.map((item, idx) => <tr key={`${item.ticker}-${item.institution}-${item.published_at}-${idx}`}>
      {!single && <th scope="row"><span className="tk"><i className="swatch" style={{ background: color(item.ticker) ?? "var(--text-muted)" }} aria-hidden="true" />{item.ticker}</span></th>}
      <th scope={single ? "row" : undefined} title={item.headline ?? undefined}>{item.institution}</th>
      <td className="num" data-label="Preço-alvo">{item.target_price !== null ? <ValueText value={item.target_price} unit="money" currency={item.currency} /> : <span className="muted">—</span>}</td>
      {hasPrior && <td className="num" data-label="Alvo anterior">{item.prior_target !== null ? <ValueText value={item.prior_target} unit="money" currency={item.currency} /> : <span className="muted">—</span>}</td>}
      {hasUpside && <td className="num" data-label="Potencial"><UpsideCell value={item.upside} base={item.upside !== null ? potentialBaseLabel(item.potential_base_price, item.potential_base_source, item.potential_base_currency) : null} /></td>}
      {hasRec && <td data-label="Recomendação">{item.recommendation ?? <span className="muted">—</span>}</td>}
      {hasAction && <td data-label="Revisão">{item.action ?? <span className="muted">—</span>}</td>}
      <td className="num" data-label="Data">{brDate(item.published_at)}</td>
      <td className="ell" data-label="Fonte">{item.source_url ? <a href={item.source_url} target="_blank" rel="noopener noreferrer" title={item.headline ?? item.source}>{item.source}</a> : item.source}</td>
    </tr>)}</tbody>
  </table></ScrollX>;
}

/** Targets in another currency (e.g. an ADR target in US$ for a B3 stock): shown apart, never in the consensus range. */
function ExcludedTargets({ items, single, color }: { items: InstitutionalTarget[]; single: boolean; color: (ticker: string) => string | undefined }) {
  if (!items.length) return null;
  const symbols = [...new Set(items.map(item => currencySymbol(item.currency.toUpperCase())))];
  return <>
    <h4 className="tab-sub">Fora do consenso (moeda {symbols.join(", ")})</h4>
    <p className="tab-foot">Alvos em outra moeda que a da cotação; não entram na faixa, na média nem na mediana do consenso em {symbols.length === 1 && symbols[0] === "US$" ? "R$" : "moeda local"}.</p>
    <InstitutionalTargetsTable items={items} single={single} color={color} />
  </>;
}

/** Analyst consensus (mean target, range, rating) from Yahoo Finance, or Nasdaq when Yahoo has no target block. */
function ConsensusSummary({ ready, single, color }: { ready: HomeResult; single: boolean; color: (ticker: string) => string | undefined }) {
  const rows = ready.consensus.rows;
  if (!rows.length || !hasTargetCoverage(ready)) return null;
  const sources = [...new Set(rows.map(row => typeof row.source === "string" ? row.source : "Yahoo Finance"))];
  const foot = <p className="tab-foot">Consenso de analistas: {sources.join(" · ")}.</p>;
  if (single) {
    const row = rows[0];
    const currency = typeof row.currency === "string" ? row.currency : "BRL";
    const low = typeof row.target_low === "number" ? row.target_low : null;
    const high = typeof row.target_high === "number" ? row.target_high : null;
    const mean = typeof row.target_mean === "number" ? row.target_mean : null;
    const upside = typeof row.upside === "number" ? row.upside : null;
    const count = typeof row.analyst_count === "number" ? row.analyst_count : null;
    const rec = typeof row.recommendation === "string" && row.recommendation !== "—" ? row.recommendation : null;
    const potentialBase = upside !== null ? potentialBaseLabel(row.potential_base_price, row.potential_base_source, row.potential_base_currency ?? currency) : null;
    const metrics: Metric[] = [
      { label: "Alvo médio (consenso)", value: mean, unit: "money", currency },
      { label: "Potencial (alvo médio)", value: upside, unit: "percent", digits: 1, signed: true, help: potentialBase ?? undefined },
      { label: "Faixa (mín. – máx.)", value: low !== null && high !== null ? `${formatValue(low, "money", 2, currency)} – ${formatValue(high, "money", 2, currency)}` : null },
      { label: "Consenso", value: rec ? (count ? `${rec} (${count})` : rec) : count ? `${count} opiniões` : null },
    ];
    return <><Metrics items={metrics} />{foot}</>;
  }
  const institutions = consensusBuckets(ready).institutions;
  const byTicker = new Map<string, InstitutionalTarget[]>();
  for (const item of institutions) {
    const list = byTicker.get(item.ticker) ?? [];
    list.push(item);
    byTicker.set(item.ticker, list);
  }
  return <><ScrollX label="Resumo de preço-alvo por ativo"><table className="grid inst-targets">
    <caption className="visually-hidden">Resumo de preço-alvo por ativo</caption>
    <thead><tr>
      <th scope="col">Ativo</th>
      <th scope="col" className="num">Cotação</th>
      <th scope="col" className="num">Alvo médio</th>
      <th scope="col" className="num">Potencial</th>
      <th scope="col">Consenso</th>
      <th scope="col">Instituições em destaque</th>
    </tr></thead>
    <tbody>{rows.map(row => {
      const ticker = String(row.ticker);
      const currency = typeof row.currency === "string" ? row.currency : "BRL";
      const price = typeof row.price === "number" ? row.price : null;
      const mean = typeof row.target_mean === "number" ? row.target_mean : null;
      const upside = typeof row.upside === "number" ? row.upside : null;
      const count = typeof row.analyst_count === "number" ? row.analyst_count : null;
      const rec = typeof row.recommendation === "string" && row.recommendation !== "—" ? row.recommendation : null;
      const top = (byTicker.get(ticker) ?? []).slice(0, 3);
      const quoteSource = sourceDateLabel(typeof row.price_source === "string" ? row.price_source : typeof row.source === "string" ? row.source : null, typeof row.price_as_of === "string" ? row.price_as_of : null);
      return <tr key={ticker}>
        <th scope="row"><span className="tk"><i className="swatch" style={{ background: color(ticker) ?? "var(--text-muted)" }} aria-hidden="true" />{ticker}</span></th>
        <td className="num" data-label="Cotação">{price !== null ? <><ValueText value={price} unit="money" currency={currency} />{quoteSource && <small className="price-source">{quoteSource}</small>}</> : <span className="muted">—</span>}</td>
        <td className="num" data-label="Alvo médio">{mean !== null ? <ValueText value={mean} unit="money" currency={currency} /> : <span className="muted">—</span>}</td>
        <td className="num" data-label="Potencial"><UpsideCell value={upside} base={upside !== null ? potentialBaseLabel(row.potential_base_price, row.potential_base_source, row.potential_base_currency ?? currency) : null} /></td>
        <td data-label="Consenso">{rec ? (count ? `${rec} (${count})` : rec) : <span className="muted">—</span>}</td>
        <td className="ell" data-label="Instituições em destaque">{top.length ? top.map(item => item.target_price !== null ? `${item.institution} ${formatValue(item.target_price, "money", 2, item.currency)}` : `${item.institution}${item.recommendation ? ` (${item.recommendation})` : item.action ? ` (${item.action})` : ""}`).join(" · ") : <span className="muted">—</span>}</td>
      </tr>;
    })}</tbody>
  </table></ScrollX>{foot}</>;
}

function OverviewTargets({ ready, single, color, onOpenTab, enriching, enrichmentError, onRetryEnrichment }: { ready: HomeResult; single: boolean; color: (ticker: string) => string | undefined; onOpenTab: () => void; enriching: boolean; enrichmentError: string | null; onRetryEnrichment?: () => void }) {
  const { institutions, excluded } = consensusBuckets(ready);
  const tickers = consensusTickers(ready);
  const phase = tickers.length > 0 ? enrichmentPhase(ready, enriching) : null;
  const hasTargets = hasTargetCoverage(ready);
  if (!hasTargets && !institutions.length && !excluded.length && !phase) return null;
  return <>
    <div className="tab-sub-bar">
      <h4 className="tab-sub">Preço-alvo · Consenso e instituições</h4>
      <button type="button" className="link-btn" onClick={onOpenTab}>Ver detalhes na aba Preço-alvo →</button>
    </div>
    <FreshnessNote freshness={ready.freshness} section="preco-alvo" />
    <EnrichmentNotice phase={phase} message={enrichmentError} onRetry={onRetryEnrichment} retrying={enriching} />
    <ConsensusSummary ready={ready} single={single} color={color} />
    {(single || !hasTargets) && institutions.length > 0 && <InstitutionalTargetsTable items={institutions.slice(0, 6)} single={single} color={color} />}
    {(single || !hasTargets) && excluded.length > 0 && <ExcludedTargets items={excluded.slice(0, 6)} single={single} color={color} />}
  </>;
}

function FundTable({ companies, color }: { companies: Company[]; color: (ticker: string) => string | undefined }) {
  const rows: Row[] = companies.filter(company => company.fund).map(company => {
    const fund = company.fund!;
    return {
      ...fund, ticker: company.ticker, currency: company.market.currency,
      net_debt_to_ebitda: fund.leverage?.net_debt_to_ebitda ?? null,
      debt_to_market_cap: fund.leverage?.debt_to_market_cap ?? null,
    };
  });
  if (!rows.length) return null;
  return <><h4 className="tab-sub">Fundos</h4>
    <Table caption="Fundos, FIIs e REITs" swatch={swatch(color)} columns={visibleColumns(fundColumns, rows)} rows={rows} />
    <p className="tab-foot">FIIs: Fundamentus (página de detalhes do fundo). ETFs, REITs e BDRs: Yahoo Finance. FFO/AFFO, ocupação de REITs, gestor e subjacente de BDR aparecem apenas quando a fonte publica o campo.</p></>;
}

function FixedIncomeTable({ companies }: { companies: Company[] }) {
  const rows: Row[] = companies.flatMap(company => {
    const terms = company.fixed_income;
    if (!terms) return [];
    const source = terms.index_rate_source
      ? `${terms.index_rate_source}${terms.index_rate_date ? ` · ${terms.index_rate_date.split("-").reverse().join("/")}` : ""}`
      : null;
    return [{
      ticker: company.ticker, label: terms.label,
      rate: terms.rate === null ? null : `${formatValue(terms.rate, "number", 2)} ${terms.unit ?? ""}`.trim(),
      indexer: terms.indexer, index_rate: terms.index_rate, index_rate_source: source,
    }];
  });
  if (!rows.length) return null;
  const fallback = companies.some(company => company.fixed_income?.index_rate_fallback);
  return <><h4 className="tab-sub">Premissas de renda fixa</h4>
    <Table caption="Premissas de renda fixa" columns={[{key:"ticker",label:"Ativo"},{key:"label",label:"Remuneração"},{key:"rate",label:"Taxa do modelo"},{key:"indexer",label:"Indexador"},{key:"index_rate",label:"Taxa do indexador",unit:"percent"},{key:"index_rate_source",label:"Fonte da taxa"}]} rows={rows} />
    <Notice>O modelo não fornece cotação, taxa de mercado nem recomendação de compra. A rentabilidade é simulada a partir do indexador informado.</Notice>
    {fallback && <Notice tone="warning">CDI ou IPCA indisponível na fonte: a taxa do indexador exibida é a premissa de fallback do modelo.</Notice>}</>;
}

function TreasuryTable({ companies, color }: { companies: Company[]; color: (ticker: string) => string | undefined }) {
  const rows: Row[] = companies.filter(company => company.treasury).map(company => ({ ticker: company.ticker, ...company.treasury! }));
  if (!rows.length) return null;
  return <><h4 className="tab-sub">Tesouro Direto</h4>
    <Table caption="Tesouro Direto: PU e taxas oficiais" swatch={swatch(color)} columns={visibleColumns(treasuryColumns, rows)} rows={rows} />
    <p className="tab-foot">PU e taxas de compra e venda da manhã, publicados pelo Tesouro Transparente. A cotação do título usa o PU de compra.</p></>;
}

/** Source-and-date column placed right after the price it describes. */
function withPriceSource(columns: Column[]) {
  const priceIndex = columns.findIndex(column => column.key === "price");
  if (priceIndex < 0) return [...columns, { key: "source", label: "Fonte" } as Column];
  return [...columns.slice(0, priceIndex + 1), { key: "price_source_label", label: "Fonte da cotação" } as Column, ...columns.slice(priceIndex + 1)];
}

function MarketTable({ companies, color, freshness }: { companies: Company[]; color: (ticker: string) => string | undefined; freshness?: HomeFreshness }) {
  const rows: Row[] = companies.filter(company => !company.fixed_income && company.asset_class !== "outros").map(company => ({
    ticker: company.ticker, ...company.market, unit_label: unitLabel(company), source: company.source,
    price_source_label: sourceDateLabel(company.market.price_source ?? company.source, company.market.price_as_of ?? company.market.last_quote_date),
  }));
  if (!rows.length) return null;
  return <><h4 className="tab-sub">Mercado</h4>
    <FreshnessNote freshness={freshness} section="mercado" />
    <Table caption="Informações de mercado" swatch={swatch(color)} columns={withPriceSource(visibleColumns(marketColumns, rows))} rows={rows} /></>;
}

function GlobalTable({ companies, color }: { companies: Company[]; color: (ticker: string) => string | undefined }) {
  const rows: Row[] = companies.filter(company => company.asset_class === "outros").map(company => ({
    ticker: company.ticker, ...company.market, unit_label: unitLabel(company),
    volume: company.market.volume_24h ?? company.market.session_volume ?? null,
    volume_window: company.market.volume_window,
    contract_label: company.market.contract?.symbol ?? null,
    expiry: company.market.contract?.expiry ?? null,
    source: company.source,
    price_source_label: sourceDateLabel(company.market.price_source ?? company.source, company.market.price_as_of ?? company.market.last_quote_date),
  }));
  if (!rows.length) return null;
  return <><h4 className="tab-sub">Cotações globais</h4>
    <Table caption="Cotações globais" swatch={swatch(color)} columns={withPriceSource(visibleColumns(globalColumns, rows))} rows={rows} />
    <p className="tab-foot">Índices em pontos, nunca em moeda; câmbio na convenção base/cotação. Volume, janela e vencimento do contrato só aparecem quando o Yahoo Finance informa.</p></>;
}

function HistoryPanel({ companies }: { companies: Company[] }) {
  const withHistory = companies.filter(company => company.history?.available);
  if (!withHistory.length) return null;
  return <>{withHistory.map(company => {
    const history = company.history!;
    const currency = company.market.currency;
    const dividends = history.dividends;
    const annual = dividends?.annual ?? [];
    const periods = history.statements.map(period => ({
      ...period, currency, period_label: period.period_end.split("-").reverse().join("/"),
    }));
    const summary = [
      {label:"Proventos 12m", value: dividends?.total_12m ?? null, unit:"money" as const, currency},
      {label:"Último pagamento", value: dividends?.last_payment ? dividends.last_payment.split("-").reverse().join("/") : "—"},
      {label:"Pagamentos 12m", value: dividends?.payments_12m ?? null, unit:"integer" as const},
      {label:"Crescimento receita", value: history.revenue_growth, unit:"percent" as const},
      {label:"Crescimento lucro", value: history.earnings_growth, unit:"percent" as const},
      {label:"Fim do exercício", value: history.fiscal_year_end ? history.fiscal_year_end.split("-").reverse().join("/") : "—"},
    ];
    const statementColumns: Column[] = [
      {key:"period_label",label:"Período"},
      {key:"revenue",label:"Receita",unit:"money",currency,digits:0,compact:true},
      {key:"net_income",label:"Lucro líquido",unit:"money",currency,digits:0,compact:true},
      {key:"operating_income",label:"Resultado operacional",unit:"money",currency,digits:0,compact:true},
      {key:"operating_cash_flow",label:"Caixa operacional",unit:"money",currency,digits:0,compact:true},
      {key:"free_cash_flow",label:"Caixa livre",unit:"money",currency,digits:0,compact:true},
      {key:"total_assets",label:"Ativos totais",unit:"money",currency,digits:0,compact:true},
      {key:"total_equity",label:"Patrimônio líquido",unit:"money",currency,digits:0,compact:true},
    ];
    return <section key={company.ticker} className="history-block">
      <h4 className="tab-sub">{company.ticker} <small>{company.identity.company}</small></h4>
      <Metrics items={summary} />
      {annual.length > 0 && <Table caption={`Proventos anuais de ${company.ticker}`} rowKey="year"
        columns={[{key:"year",label:"Ano",unit:"text"},{key:"total",label:"Total por ação",unit:"money",currency}]} rows={annual} />}
      {periods.length > 0 && <Table caption={`Demonstrações anuais de ${company.ticker}`} rowKey="period_end"
        columns={visibleColumns(statementColumns, periods)} rows={periods} />}
      <p className="tab-foot">{history.source === "Nasdaq"
        ? "Demonstrações anuais da Nasdaq em US$ (Yahoo Finance indisponível para este ativo); a Nasdaq não publica histórico de proventos nem taxas de crescimento."
        : "Proventos e demonstrações anuais do Yahoo Finance, na moeda de cotação."} Períodos e campos ausentes na fonte não são preenchidos.</p>
    </section>;
  })}</>;
}

type Bar = { ticker: string; value: number | null };
/**
 * Sorted horizontal bars with a dashed median. When the largest value is far above the rest, the scale follows the
 * second largest and that bar is drawn broken with its value spelled out, so it does not flatten the others.
 */
function ComparisonBars({ companies, indicator, color }: { companies: Company[]; indicator: { key: string; label: string; unit: "multiple" | "percent" }; color: (ticker: string) => string | undefined }) {
  const bars: Bar[] = companies.filter(company => indicator.key in company.indicators).map(company => {
    const raw = company.indicator_available[indicator.key] ? company.indicators[indicator.key] : null;
    return { ticker: company.ticker, value: typeof raw === "number" && Number.isFinite(raw) ? raw : null };
  });
  const known = bars.filter((bar): bar is { ticker: string; value: number } => bar.value !== null).sort((a, b) => b.value - a.value);
  const missing = bars.filter(bar => bar.value === null);
  const values = known.map(bar => bar.value);
  const text = (value: number) => formatValue(value, indicator.unit, 2);
  const outlier = known.length >= 3 && known[1].value > 0 && known[0].value > 2.5 * known[1].value;
  const high = Math.max(0, outlier ? known[1].value * 1.2 : Math.max(...values, 0));
  const low = Math.min(0, ...values);
  const span = high - low || 1;
  const at = (value: number) => (Math.min(Math.max(value, low), high) - low) / span * 100;
  const mid = values.length >= 2 ? median(values) : null;
  return <div className="cmp">
    <ul className="cmp-rows" aria-label={`${indicator.label} por ativo, do maior para o menor`}>
      {known.map((bar, index) => {
        const clipped = outlier && index === 0;
        const left = at(Math.min(0, bar.value)), right = at(Math.max(0, bar.value));
        return <li key={bar.ticker} className={clipped ? "is-clipped" : undefined}>
          <span className="cmp-tk"><i className="swatch" style={{ background: color(bar.ticker) ?? "var(--text-muted)" }} aria-hidden="true" />{bar.ticker}</span>
          <span className="cmp-track" aria-hidden="true">
            {low < 0 && <span className="cmp-zero" style={{ left: `${at(0)}%` }} />}
            <span className="cmp-bar" style={{ left: `${left}%`, width: `${Math.max(right - left, .4)}%`, background: color(bar.ticker) ?? "var(--text-muted)" }} />
            {clipped && <span className="cmp-break" />}
            {mid !== null && <span className="cmp-mid" style={{ left: `${at(mid)}%` }} />}
          </span>
          <span className="cmp-val">{text(bar.value)}{clipped && <small>fora da escala</small>}</span>
        </li>;
      })}
      {missing.map(bar => <li key={bar.ticker} className="is-missing"><span className="cmp-tk"><i className="swatch" style={{ background: color(bar.ticker) ?? "var(--text-muted)" }} aria-hidden="true" />{bar.ticker}</span><span className="cmp-track" aria-hidden="true" /><span className="cmp-val muted">sem dado</span></li>)}
    </ul>
    <p className="cmp-scale" aria-hidden="true"><span>{low === 0 ? "0" : text(low)}</span><span>{text(high)}</span></p>
    {mid !== null && <p className="tab-foot cmp-median">Mediana da seleção · {text(mid)}</p>}
    {outlier && <p className="tab-foot">Escala até {text(high)}, pelo segundo maior valor; a barra de {known[0].ticker} ({text(known[0].value)}) aparece cortada.</p>}
  </div>;
}

const resultTabs: ResultTab[] = [
  { id: "visao-geral", label: "Visão geral", available: always, render: ({ ready, companies, single, setSelectedTab, color, enriching, enrichmentError, onRetryEnrichment }) => <>
    {single ? companies.filter(company => Object.keys(company.indicators).length).map(company => company.indicators_available ? <div key={company.ticker} className="groups">{Object.entries(company.metric_groups).map(([group, metrics]) => <section className="group" key={group}><h4>{group}</h4><Metrics items={metrics} /></section>)}</div> : <Notice key={company.ticker}>Indicadores indisponíveis para {company.ticker}.</Notice>)
      : ready.comparison_indicators.length > 0 && <><h4 className="tab-sub">Indicadores aplicáveis</h4>
        <Table caption="Indicadores financeiros" sortable extremes swatch={row => color((row as { ticker: string }).ticker)} columns={[{ key: "ticker", label: "Ticker" }, ...ready.comparison_indicators.map(item => ({ key: item.key, label: item.label, unit: item.unit, digits: 2 } as Column))]} rows={companies.filter(company => Object.keys(company.indicators).length).map(company => ({ ticker: company.ticker, ...company.indicators }))} /></>}
    <FreshnessNote freshness={ready.freshness} section="fundamentos" />
    <FreshnessNote freshness={ready.freshness} section="pares" />
    <OverviewTargets ready={ready} single={single} color={color} onOpenTab={() => setSelectedTab("preco-alvo")} enriching={enriching} enrichmentError={enrichmentError} onRetryEnrichment={onRetryEnrichment} />
    <FundTable companies={companies} color={color} />
    <FixedIncomeTable companies={companies} />
    <TreasuryTable companies={companies} color={color} />
    <MarketTable companies={companies} color={color} freshness={ready.freshness} />
    <GlobalTable companies={companies} color={color} />
    {companies.filter(company => !company.available).map(company => <Notice key={company.ticker}>Dados indisponíveis para {company.ticker}.</Notice>)}
  </> },
  { id: "saude", label: "Saúde financeira", available: ({ ready }) => ready.companies.some(isEquity), render: ({ ready, companies }) => <>
    <p className="tab-lead">{ready.health_summary}</p>
    <div className="health">{companies.filter(isEquity).map(company => <section key={company.ticker} className="health-row"><h4>{company.ticker}<small>{company.identity.company}</small></h4>
      {company.health.metrics.length ? <><Metrics items={company.health.metrics} /><Diagnostics items={company.health.diagnostics} /></> : <Notice>Dados de saúde financeira indisponíveis para este ativo.</Notice>}
    </section>)}</div>
  </> },
  { id: "historico", label: "Histórico", available: historyApplicable, render: ({ ready, companies, color, enriching, enrichmentError, onRetryEnrichment }) => {
    const charted = companies.filter(isCharted);
    const tickers = historyTickers(ready);
    const phase = tickers.length > 0 ? enrichmentPhase(ready, enriching) : null;
    const awaiting = isAwaiting(ready);
    const hasHistory = companies.some(company => company.history?.available);
    const notes = companies.flatMap(company => { const note = historyNote(company); return note ? [`${company.ticker}: ${note}`] : []; });
    return <>
      {charted.length > 0 && <HomeCandles key={ready.id} id={ready.id} tickers={charted.map(company => company.ticker)}
        currencies={Object.fromEntries(charted.map(company => [company.ticker, company.market.currency]))} color={color} />}
      {charted.length > 0 && (phase !== null || hasHistory || (!awaiting && !enrichmentError && (tickers.length > 0 || notes.length > 0))) && <h4 className="tab-sub">Proventos e demonstrações</h4>}
      <FreshnessNote freshness={ready.freshness} section="historico" />
      <EnrichmentNotice phase={phase} message={enrichmentError ?? null} onRetry={onRetryEnrichment} retrying={enriching} />
      <HistoryPanel companies={companies} />
      {!awaiting && !enrichmentError && notes.length > 0 && <Notice tone="warning">{notes.join(" ")}</Notice>}
      {!awaiting && !enrichmentError && !hasHistory && tickers.length > 0 && notes.length === 0 && <EmptyCoverage title="Sem histórico disponível" detail="A fonte não retornou proventos nem demonstrações para os ativos selecionados." />}
    </>;
  } },
  { id: "comparacao", label: "Comparação", available: ({ ready }) => ready.comparison_indicators.some(item => ready.companies.filter(company => item.key in company.indicators).length > 1), render: ({ ready, companies, comparison, setComparison, color }) => {
    const options = ready.comparison_indicators.filter(item => companies.filter(company => item.key in company.indicators).length > 1);
    const choice = options.find(item => item.key === comparison) ?? options[0];
    return <>
      <div className="tab-tools"><label>Indicador<select value={choice.key} onChange={event => setComparison(event.target.value)}>{options.map(item => <option value={item.key} key={item.key}>{item.label}</option>)}</select></label>
        <span className="muted">Do maior para o menor · tracejado âmbar: mediana da seleção</span></div>
      <ComparisonBars companies={companies} indicator={choice} color={color} />
    </>;
  } },
  { id: "preco-alvo", label: "Preço-alvo", available: consensusApplicable, render: ({ ready, single, color, enriching, enrichmentError, onRetryEnrichment }) => {
    const { institutions, excluded } = consensusBuckets(ready);
    const tickers = consensusTickers(ready);
    const phase = tickers.length > 0 ? enrichmentPhase(ready, enriching) : null;
    const awaiting = isAwaiting(ready);
    const hasTargets = hasTargetCoverage(ready);
    const failed = ready.consensus.failed_tickers ?? [];
    const institutionalFailed = ready.consensus.institutional_failed_tickers ?? [];
    const providerFailedTickers = [...new Set([...failed, ...institutionalFailed])];
    const providerFailed = (failed.length > 0 && !hasTargets) || institutionalFailed.length > 0;
    return <>
      <FreshnessNote freshness={ready.freshness} section="preco-alvo" />
      <EnrichmentNotice phase={phase} message={enrichmentError ?? null} onRetry={onRetryEnrichment} retrying={enriching} />
      {hasTargets && <><h4 className="tab-sub">Consenso de analistas</h4><ConsensusSummary ready={ready} single={single} color={color} /></>}
      <h4 className="tab-sub">Preços-alvo por instituição</h4>
      {institutions.length > 0
        ? <InstitutionalTargetsTable items={institutions} single={single} color={color} />
        : !awaiting && !enrichmentError
          ? excluded.length > 0
            ? <Notice>Nenhum preço-alvo na moeda da cotação.</Notice>
            : providerFailed
              ? <EmptyCoverage title="Não foi possível carregar os preços-alvo no momento" detail={`Falha ao consultar ${providerFailedTickers.join(", ")} nas fontes.`} />
              : !hasTargets && tickers.length > 0
                ? <EmptyCoverage title="Nenhum preço-alvo disponível" detail="A busca nas fontes públicas terminou sem relatórios." />
                : <Notice>Nenhuma instituição com preço-alvo recente encontrado nas fontes públicas para os ativos selecionados.</Notice>
          : null}
      <ExcludedTargets items={excluded} single={single} color={color} />
      <p className="tab-foot">Alvos individuais: Yahoo Finance (upgrades/downgrades) para ações globais e REITs; relatórios de instituições repercutidos em veículos financeiros brasileiros para ações da B3. Valores em outra moeda (ex.: ADR em US$) ficam fora do consenso e não calculam potencial sobre a cotação em R$. Não constitui recomendação de investimento.</p>
    </>;
  } },
  { id: "sintese", label: "Síntese", available: ({ ready }) => ready.companies.some(company => SYNTHESIS_CLASSES.has(company.asset_class)), render: ({ companies }) => {
    const eligible = companies.filter(company => SYNTHESIS_CLASSES.has(company.asset_class));
    const coreOrder = ["Valuation", "Rentabilidade", "Crescimento", "Saúde Financeira", "Rendimentos", "Qualidade"];
    const presentSet = new Set(eligible.flatMap(company => Object.keys(company.synthesis.categorias)));
    const categories = [
      ...coreOrder.filter(cat => presentSet.has(cat)),
      ...Array.from(presentSet).filter(cat => !coreOrder.includes(cat)),
    ];
    const hasInfoDividends = eligible.some(company => Boolean(company.synthesis.informational?.Dividendos));
    const name = (category: string) => category === "Yield" ? "Dividendos" : category;
    const classLabel = (assetClass: Company["asset_class"]) =>
      assetClass === "acao_br" ? "Ação B3" : assetClass === "acao_us" ? "Ação EUA" : assetClass === "fii" ? "FII" : assetClass === "reit" ? "REIT" : assetClass;
    const renderMeter = (label: string, entry: SynthesisCategory | undefined, informational = false) => {
      if (!entry) return <span className="muted">—</span>;
      const exact = entry.percentil_exato ?? entry.percentil;
      const formatted = formatSynthesisPercentile(exact);
      const tone = entry.veredicto === "Favorável" ? "fav" : entry.veredicto === "Desfavorável" ? "unfav" : "neutral";
      const extras: string[] = [];
      if (entry.capped) extras.push(entry.cap_reason ?? "teto prejuízo (limitado a Neutro)");
      if (entry.low_confidence) extras.push(`amostra reduzida (${entry.min_peers ?? "< 5"} outros emissores)`);
      if (informational) extras.push("informativo — não compõe Áreas fav.");
      const extraText = extras.length ? ` · ${extras.join(" · ")}` : "";
      const aria = `Mediana dos percentis de ${label}: ${formatted} (${entry.veredicto})${extraText}`;
      const title = `Mediana dos percentis de ${entry.indicadores_validos} ${entry.indicadores_validos === 1 ? "indicador" : "indicadores"} em ${label}: ${formatted} (${entry.veredicto})${extraText}`;
      return <span className={`pctl is-${tone}`} role="meter" aria-label={aria} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Number(exact.toFixed(2))} title={title}>
        <span className="pctl-track"><span style={{ width: `${Math.max(0, Math.min(100, exact))}%` }} /></span>
        <span className="pctl-text">{formatted}</span>
        <span className="pctl-verdict">{tone === "fav" ? "fav." : tone === "unfav" ? "desf." : "neutro"}</span>
        {entry.capped && <span className="pctl-tag is-warn">teto prejuízo</span>}
        {entry.low_confidence && <span className="pctl-tag">amostra red.</span>}
      </span>;
    };
    const alerts = eligible.flatMap(company => (company.synthesis.alerts ?? []).map((alert, idx) => ({ ticker: company.ticker, key: `${company.ticker}-${alert.code}-${idx}`, alert })));
    const sources = Array.from(new Set(eligible.map(company => company.synthesis.source).filter((src): src is string => Boolean(src))));
    const sourceText = sources.length ? sources.join(" · ") : "Fundamentus";
    // The class badge only helps tell assets apart when the selection mixes classes.
    const showClass = new Set(eligible.map(company => company.asset_class)).size > 1;
    return <>
      <ScrollX label="Síntese setorial por ativo"><table className="grid synth-table">
        <thead><tr>
          <th scope="col">Ativo</th>
          {showClass && <th scope="col">Classe</th>}
          <th scope="col">Setor</th>
          <th scope="col" className="num">Áreas fav.</th>
          {categories.map(category => <th scope="col" key={category} title={`Mediana dos percentis dos indicadores de ${name(category)}`}>{name(category)}</th>)}
          {hasInfoDividends && <th scope="col" title="Dividend Yield frente ao setor — leitura complementar informativa; não entra em Áreas fav. de ações">Dividendos (info.)</th>}
        </tr></thead>
        <tbody>{eligible.map(company => <tr key={company.ticker}>
          <th scope="row">{company.ticker}</th>
          {showClass && <td data-label="Classe"><span className="asset-badge">{classLabel(company.asset_class)}</span></td>}
          <td className="ell" data-label="Setor">{company.synthesis.sector ?? "Setor indisponível"}</td>
          <td className="num" data-label="Áreas fav.">
            {company.synthesis.favorable_categories}/{company.synthesis.categorias_validas}
            {company.synthesis.low_confidence && <span className="pctl-tag synth-row-tag" title="Um ou mais pilares com menos de 5 outros emissores">amostra red.</span>}
          </td>
          {categories.map(category => <td key={category} data-label={name(category)}>{renderMeter(name(category), company.synthesis.categorias[category])}</td>)}
          {hasInfoDividends && <td data-label="Dividendos (info.)">{renderMeter("Dividendos (info.)", company.synthesis.informational?.Dividendos, true)}</td>}
        </tr>)}</tbody>
      </table></ScrollX>
      <p className="legend">Mediana dos percentis de cada área no setor (0 a 100) · fav. ≥ 70 · neutro 40 a &lt; 70 · desf. &lt; 40 · amostra red.: menos de 5 outros emissores.</p>
      {alerts.length > 0 && <ul className="synth-alerts" aria-label="Alertas da síntese setorial">{alerts.map(({ ticker, key, alert }) => {
        const tone = alert.severity === "danger" ? "danger" : alert.severity === "warning" ? "warning" : "info";
        const glyph = tone === "danger" ? "✕" : tone === "warning" ? "!" : "i";
        return <li key={key} className={`synth-alert is-${tone}`}>
          <span className="synth-alert-glyph" aria-hidden="true">{glyph}</span>
          <span className="synth-alert-tk">{ticker}</span>
          <span>{alert.text}</span>
        </li>;
      })}</ul>}
      {eligible.filter(company => company.synthesis.categorias_validas < 2).map(company => <Notice key={company.ticker}>{company.ticker}: dados insuficientes para uma leitura setorial (são necessárias ao menos duas áreas principais com indicadores válidos e pelo menos 2 outros emissores do setor — 3 observações incluindo o ativo).</Notice>)}
      {eligible.map(company => company.synthesis.details.length ? <details className="disclosure" key={company.ticker}><summary>{company.ticker} · {company.synthesis.details.length} indicadores frente ao setor</summary>
        <Table caption={`Indicadores de ${company.ticker} frente ao setor`} rowKey="label" columns={[
          { key: "label", label: "Indicador" },
          { key: "area", label: "Área" },
          { key: "verdict", label: "Leitura" },
          { key: "value", label: "Valor", unit: "number" },
          { key: "unit", label: "Unid." },
          { key: "median", label: "Mediana setor", unit: "number" },
          { key: "mean", label: "Média aparada", unit: "number" },
          { key: "percentile", label: "Percentil", unit: "number" },
          { key: "peers", label: "Outros emissores", unit: "integer" },
          { key: "observations", label: "Obs. (com ativo)", unit: "integer" },
          { key: "notes", label: "Notas" },
        ]} rows={company.synthesis.details.map(detail => {
          const notes: string[] = [];
          if (detail.extreme) notes.push("Múltiplo extremo (≥ 500×)");
          if (detail.low_confidence) notes.push("Amostra reduzida (< 5 pares)");
          if (detail.informational) notes.push("Informativo");
          return {
            ...detail,
            area: detail.informational ? `${detail.category} (info.)` : detail.category,
            unit: detail.unit === "percent" ? "%" : "×",
            peers: detail.peers ?? Math.max(0, detail.observations - 1),
            percentile: formatSynthesisPercentile(detail.percentile_raw ?? detail.percentile),
            notes: notes.length ? notes.join(" · ") : "—",
          };
        })} />
      </details> : null)}
      <details className="disclosure"><summary>Como ler a síntese · metodologia e fontes</summary>
        <p className="tab-foot">Cada área exibe a mediana dos percentis dos seus indicadores (0 a 100; não é um percentil próprio da área no setor). Leitura pelos valores sem arredondamento: fav. favorável (≥ 70) · neutro (40 a &lt; 70) · desf. desfavorável (&lt; 40, em âmbar). Para ações, <strong>Dividendos (info.)</strong> é complementar e não penaliza empresas de crescimento ou recompra em Áreas fav.; para FIIs e REITs, <strong>Rendimentos</strong> é pilar principal. <strong>amostra red.</strong> sinaliza indicadores ou pilares com menos de 5 outros emissores no setor.</p>
        <p className="tab-foot">Percentil é a proporção de outros emissores do mesmo mercado e setor superados no indicador (empates exatos contam pela metade); &ldquo;Outros emissores&rdquo; é o denominador do percentil, enquanto &ldquo;Obs. (com ativo)&rdquo; inclui o próprio ativo na mediana e na média aparada (10% em cada ponta). Cada emissor entra uma vez por setor e indicador, pela classe mais líquida (desempate determinístico por ticker). Valores exibidos são arredondados para leitura e não implicam empate exato; a classificação usa os percentis sem arredondamento.</p>
      </details>
      <p className="tab-foot">Fontes: {sourceText}. Síntese meramente descritiva — não constitui recomendação de investimento.</p>
    </>;
  } },
];

const tabKeys = ["ArrowLeft", "ArrowRight", "Home", "End"];

export default function HomeResults({ ready, selection, enriching = false, enrichmentError = null, onRetryEnrichment }: Props) {
  const [comparison, setComparison] = useState("pl");
  const [selectedTab, setSelectedTab] = useState(selection.length > 1 ? "comparacao" : "visao-geral");
  const single = selection.length === 1;
  const companies = ready.companies;
  const tabs = resultTabs.filter(tab => tab.available({ ready, single, enrichmentError }));
  const activeTab = tabs.find(tab => tab.id === selectedTab) ?? tabs[0];
  const color = (ticker: string) => { const index = selection.indexOf(ticker); return index < 0 ? undefined : tickerColor(index); };
  const globalStale = ready.freshness?.stale && ready.freshness.fetched_at && !Number.isNaN(Date.parse(ready.freshness.fetched_at)) ? ready.freshness.fetched_at : null;
  function moveFocus(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    if (!tabKeys.includes(event.key)) return;
    event.preventDefault();
    const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : (index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    setSelectedTab(tabs[next].id);
    document.getElementById(`home-tab-${tabs[next].id}`)?.focus();
  }
  return <Pane icon="results" title="Resultado da análise" className="pane-result" meta={`${companies.length} ${companies.length === 1 ? "ativo" : "ativos"}`} actions={<ExportButton path={`/api/home/${ready.id}/fundamentals.csv`}>CSV</ExportButton>} flush>
    <div className="tabs" role="tablist" aria-label="Seções da análise">{tabs.map((tab, index) => {
      const selected = tab.id === activeTab.id;
      return <button type="button" role="tab" key={tab.id} id={`home-tab-${tab.id}`} aria-controls={`home-panel-${tab.id}`} aria-selected={selected} tabIndex={selected ? 0 : -1} onClick={() => setSelectedTab(tab.id)} onKeyDown={event => moveFocus(event, index)}>{tab.label}</button>;
    })}</div>
    {globalStale && <p className="freshness-note pane-freshness">Dados em cache de {formatBrasilia(globalStale)}</p>}
    {tabs.map(tab => <div className="tab-panel" role="tabpanel" key={tab.id} id={`home-panel-${tab.id}`} aria-labelledby={`home-tab-${tab.id}`} tabIndex={0} hidden={tab.id !== activeTab.id}>
      {tab.id === activeTab.id && tab.render({ ready, companies, single, comparison, setComparison, setSelectedTab, color, enriching, enrichmentError, onRetryEnrichment })}
    </div>)}
  </Pane>;
}
