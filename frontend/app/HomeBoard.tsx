"use client";
import { Icon } from "../components/Icon";
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { MAX_SELECTION, type AssetClass, type Stock } from "../components/AppProvider";
import { Change, stripQuote, tickerColor, useMarket } from "../components/Shell";
import StockLogo from "../components/StockLogo";
import { formatBrasilia, formatCompactValue, formatValue, Loading, Notice, Pane, relativeAge, ScrollX, useMedia, ValueText } from "../components/ui";
import { quickTickers, quickTickersByClass, SYNTHESIS_CLASSES, universeChanges, type Company, type HomeResult, type UniverseChanges } from "../lib/home";
import { loadMarketNews, type MarketHeadline, type MarketNews, type MarketScope } from "../lib/marketNews";
import { assetBadge } from "../lib/tickerSearch";
import { nestedSquarify } from "../lib/treemap";
import { heatmapView, labelFits, type Block, type SizeBy } from "../lib/heatmapView";
import { rankSectors, UNKNOWN_SECTOR, type RankedSector } from "../lib/sectorRanking";
import { logoLayout } from "../lib/heatmapLayout";
import { getTtlCache, setTtlCache } from "../lib/clientCache";
import { browserStorage, HOME_CLASSES, readHomeClass, saveHomeClass } from "../lib/homeAssetClass";

/** Public market data stays valid for a short window, so coming back to Home repaints instantly. */
const QUOTES_TTL_MS = 60_000;
const CHANGES_TTL_MS = 60_000;
const NEWS_TTL_MS = 120_000;
const QUOTES_CACHE_KEY = (tickers: string) => `home:quotes:${tickers}`;
const CHANGES_CACHE_KEY = "home:universe-changes";
const NEWS_CACHE_KEY = "b3lab:home:news:v2";
/** Background refresh marker that lives in `.pane-meta`, never above the content. */
function Revalidating() {
  return <span className="is-revalidating" aria-live="polite"><span className="loading-ring" aria-hidden="true" />Atualizando…</span>;
}

const brasiliaTime = new Intl.DateTimeFormat("pt-BR", { hour: "2-digit", minute: "2-digit", timeZone: "America/Sao_Paulo" });
const shortDate = (value: string) => value.split("-").reverse().slice(0, 2).join("/");
const fullDate = (value: string | null | undefined) => value ? value.slice(0, 10).split("-").reverse().join("/") : null;

/** Where the quote sits in the 52-week range, drawn in a 64px cell. */
function Range52({ low, high, price, currency = "BRL", priceUnit = "money" }: { low: number | null; high: number | null; price: number | null; currency?: string; priceUnit?: "money" | "points" }) {
  if (low === null || high === null || price === null || !(high > low)) return <span className="muted">—</span>;
  const at = Math.min(100, Math.max(0, (price - low) / (high - low) * 100));
  const unit = priceUnit === "points" ? "number" : "money";
  const label = `Faixa de 52 semanas: mínima ${formatValue(low, unit, 2, currency)}, máxima ${formatValue(high, unit, 2, currency)}, cotação ${formatValue(price, unit, 2, currency)}`;
  return <span className="r52" role="img" aria-label={label} title={label}><span style={{ left: `${at}%` }} /></span>;
}

type MonitorProps = {
  selection: string[]; stocks: Stock[]; watchlist: string[]; ready: HomeResult | null; busy: boolean; picker: ReactNode; notices: ReactNode;
  onQuick: (ticker: string) => void; onFavorite: (ticker: string) => void; onAdd: (ticker: string) => void; onRemove: (ticker: string) => void;
  assetClass: AssetClass; onAssetClass: (next: AssetClass) => void;
};

const starterTabs: { key: AssetClass; label: string }[] = HOME_CLASSES.map(item => ({ key: item.key, label: item.tab }));
// Quick-list tabs split by market: BRL classes under Brasil, USD classes under Exterior.
const DOMESTIC_CLASSES: ReadonlySet<AssetClass> = new Set<AssetClass>(["acao_br", "fii", "titulo", "etf"]);
const domesticTabs = starterTabs.filter(tab => DOMESTIC_CLASSES.has(tab.key));
const foreignTabs = starterTabs.filter(tab => !DOMESTIC_CLASSES.has(tab.key));

type MonitorQuote = {
  price: number; change: number | null; currency?: string | null; digits?: number; as_of?: string | null;
  source?: string; unit?: "money" | "percent"; change_unit?: "fraction" | "pp" | null; note?: string | null;
};
type QuotePayload = { quotes: Record<string, MonitorQuote>; unquoted: string[] };
type QuoteBook = { kind: "loading" | "ready" | "error"; quotes: Record<string, MonitorQuote>; unquoted: Set<string>; pending: boolean };

const emptyBook = (): QuoteBook => ({ kind: "loading", quotes: {}, unquoted: new Set(), pending: true });

/** Keeps only quotes that carry a finite price, so a partial provider answer never renders an empty cell as a quote. */
function normalizeQuotes(data: { quotes?: Record<string, MonitorQuote>; unquoted?: string[] }): QuotePayload {
  const quotes: Record<string, MonitorQuote> = {};
  for (const [ticker, quote] of Object.entries<MonitorQuote>(data.quotes ?? {})) {
    if (!quote || typeof quote.price !== "number" || !Number.isFinite(quote.price)) continue;
    quotes[ticker] = {
      ...quote,
      unit: quote.unit === "percent" ? "percent" : "money",
      change: typeof quote.change === "number" && Number.isFinite(quote.change) ? quote.change : null,
      change_unit: quote.change_unit === "pp" ? "pp" : quote.change_unit === "fraction" ? "fraction" : null,
    };
  }
  return { quotes, unquoted: data.unquoted ?? [] };
}

const bookFrom = (payload: QuotePayload, pending: boolean): QuoteBook => ({ kind: "ready", quotes: payload.quotes, unquoted: new Set(payload.unquoted), pending });

/** Delayed quotes, Tesouro PUs and modeled rates for the empty-selection quick list. */
function useQuickQuotes(enabled: boolean, tickers: string): QuoteBook {
  const [book, setBook] = useState<QuoteBook>(() => {
    if (!enabled || !tickers) return emptyBook();
    const hit = getTtlCache<QuotePayload>(QUOTES_CACHE_KEY(tickers), QUOTES_TTL_MS);
    return hit ? bookFrom(hit.value, !hit.fresh) : emptyBook();
  });
  useEffect(() => {
    if (!enabled || !tickers) return;
    const key = QUOTES_CACHE_KEY(tickers);
    const hit = getTtlCache<QuotePayload>(key, QUOTES_TTL_MS);
    if (hit) setBook(bookFrom(hit.value, !hit.fresh));
    if (hit?.fresh) return;
    let live = true;
    setBook(current => ({ ...current, pending: true, kind: current.kind === "ready" ? "ready" : "loading" }));
    fetch(`/api/market/quotes?tickers=${encodeURIComponent(tickers)}`, { credentials: "same-origin", cache: "no-store" })
      .then(response => { if (!response.ok) throw new Error(String(response.status)); return response.json(); })
      .then(data => {
        if (!live) return;
        const payload = normalizeQuotes(data);
        setTtlCache(key, payload);
        setBook(bookFrom(payload, false));
      })
      .catch(() => { if (live) setBook(current => ({ ...current, kind: Object.keys(current.quotes).length ? "ready" : "error", pending: false })); });
    return () => { live = false; };
  }, [enabled, tickers]);
  return book;
}

/** Asset class shared by the quick list and the heatmap; remembered in the heatmap's saved preference. */
export function useHomeAssetClass(): [AssetClass, (next: AssetClass) => void] {
  const [assetClass, setAssetClass] = useState<AssetClass>("acao_br");
  useEffect(() => { setAssetClass(readHomeClass(browserStorage())); }, []);
  const choose = useCallback((next: AssetClass) => { setAssetClass(next); saveHomeClass(browserStorage(), next); }, []);
  return [assetClass, choose];
}

/** Selection quote table: delayed Yahoo quote, Fundamentus/Yahoo/BCB indicators once analysed. */
export function Monitor({ selection, stocks, watchlist, ready, busy, picker, notices, onQuick, onFavorite, onAdd, onRemove, assetClass, onAssetClass }: MonitorProps) {
  const { strip } = useMarket();
  const byTicker = new Map(stocks.map(stock => [stock.ticker, stock]));
  const companies = new Map(ready?.companies.map(company => [company.ticker, company]) ?? []);
  const units = new Map(ready?.comparison_indicators.map(item => [item.key, item.unit]) ?? []);
  const monitorIndicators = ([{key:"pl",label:"P/L"},{key:"roe",label:"ROE"},{key:"dy",label:"Proventos / preço"}]).filter(item => units.has(item.key));
  const showSynthesis = ready?.companies.some(company => SYNTHESIS_CLASSES.has(company.asset_class));
  const synthesisTitle = (company: Company) => {
    const parts = [`${company.synthesis.favorable_categories} de ${company.synthesis.categorias_validas} áreas principais favoráveis no setor`];
    if (company.synthesis.low_confidence) parts.push("amostra reduzida (< 5 pares)");
    const alertCount = company.synthesis.alerts?.filter(alert => alert.code !== "low_confidence").length ?? 0;
    if (alertCount > 0) parts.push(`${alertCount} ${alertCount === 1 ? "alerta" : "alertas"}`);
    return parts.join(" · ");
  };
  const liquid = stocks.filter(stock => (!stock.asset_class || stock.asset_class === "acao_br") && stock.liquidity !== null).sort((a, b) => (b.liquidity ?? 0) - (a.liquidity ?? 0));
  const liquidKey = liquid.slice(0, 14).map(stock => stock.ticker).join(",");
  const quoteKey = useMemo(() => {
    const ordered = [...new Set(Object.values(quickTickersByClass).flat())];
    for (const ticker of liquidKey.split(",").filter(Boolean)) if (!ordered.includes(ticker)) ordered.push(ticker);
    return ordered.slice(0, 100).sort().join(",");
  }, [liquidKey]);
  const quotes = useQuickQuotes(selection.length === 0, quoteKey);
  const updatingQuotes = selection.length === 0 && quotes.kind === "ready" && quotes.pending;
  const classList = quickTickersByClass[assetClass]?.map(ticker => byTicker.get(ticker)).filter((stock): stock is Stock => !!stock) ?? [];
  const starters = assetClass === "acao_br" && liquid.length ? liquid.slice(0, 14) : classList.length ? classList : quickTickers.map(ticker => byTicker.get(ticker)).filter((stock): stock is Stock => !!stock);
  const [showAll, setShowAll] = useState(false);
  const [seenClass, setSeenClass] = useState(assetClass);
  if (seenClass !== assetClass) { setSeenClass(assetClass); setShowAll(false); }
  const domestic = DOMESTIC_CLASSES.has(assetClass);
  const wide = useMedia("(min-width: 901px)");
  const initialRows = wide ? 14 : 6;
  const shownStarters = showAll ? starters : starters.slice(0, initialRows);
  const quote = (ticker: string) => {
    const item = stripQuote(strip, ticker);
    const company = companies.get(ticker);
    if (item) return { value: item.value as number | null, change: item.change, source: `Yahoo Finance com atraso, ${shortDate(item.as_of)}` };
    const quoteDate = fullDate(company?.market.price_as_of ?? company?.market.last_quote_date);
    const provenance = company?.market.price_source ? [company.market.price_source, quoteDate].filter(Boolean).join(" · ") : null;
    return { value: company?.market.price ?? null, change: null, source: provenance ?? (quoteDate ? `Cotação de referência, ${quoteDate}` : "Sem cotação no painel") };
  };
  return <Pane icon="monitor" id="selecao-de-acoes" title={selection.length ? "Seleção de ativos" : "Monitor de ativos"} area="mon" className="pane-monitor" meta={selection.length ? `${selection.length} de ${MAX_SELECTION} ativos` : updatingQuotes ? <Revalidating /> : undefined} flush>
    <div className="monitor-start">
      {picker}
      <div className="monitor-start-hints" aria-hidden="true">
        <span><kbd>/</kbd> buscar na página</span>
        <span><kbd>Ctrl K</kbd> paleta global</span>
        <span>até {MAX_SELECTION} ativos</span>
      </div>
    </div>
    {notices}
    {selection.length >= MAX_SELECTION && <p className="picker-status">Remova um ativo para adicionar outro.</p>}
    {selection.length ? <ScrollX label="Ativos selecionados"><table className="grid monitor">
      <thead><tr><th scope="col">Ativo</th><th scope="col">Nome / Classe</th><th scope="col" className="num">Últ.</th><th scope="col" className="num">Var.</th>
        {ready ? <>{monitorIndicators.map(item => <th key={item.key} scope="col" className="num">{item.label}</th>)}<th scope="col" className="num">52 sem.</th>{showSynthesis && <th scope="col" className="num" title="Áreas favoráveis na síntese setorial">Sínt.</th>}<th scope="col">Setor</th></>
          : <th scope="col" className="num" title="Volume financeiro médio diário em 2 meses ou moeda">Liq. 2m / Moeda</th>}
        <th scope="col"><span className="visually-hidden">Ações</span></th></tr></thead>
      <tbody>{selection.map((ticker, index) => {
        const stock = byTicker.get(ticker);
        const company = companies.get(ticker);
        const { value, change, source } = quote(ticker);
        const favorite = watchlist.includes(ticker);
        const currency = company?.market.currency ?? stock?.currency ?? "BRL";
        const priceUnit = company?.market.price_unit ?? "money";
        const quoteUnit = priceUnit === "points" ? "number" : "money";
        return <tr key={ticker}>
          <th scope="row" title={stock?.company ?? ticker}><span className="tk"><i className="swatch" style={{ background: tickerColor(index) }} aria-hidden="true" /><StockLogo ticker={ticker} company={stock?.company ?? ticker} size={16} />{ticker}</span></th>
          <td className="ell" data-label="Nome / Classe">{company?.identity.company ?? stock?.company ?? ticker} {(company || stock) && <small className="asset-badge">{assetBadge({asset_class: company?.asset_class ?? stock?.asset_class, currency})}</small>}</td>
          <td className="num" data-label="Últ." title={source}>{value === null ? "—" : <><ValueText value={value} unit={quoteUnit} currency={currency} /><small className="price-source">{source}</small></>}</td>
          <td className="num" data-label="Var.">{change === null ? <span className="muted">—</span> : <Change value={change} />}</td>
          {ready ? <>
            {monitorIndicators.map(({key, label}) => <td className="num" data-label={label} key={key}>{company?.indicator_available[key] ? formatValue(company.indicators[key], units.get(key) ?? "number", 1) : "—"}</td>)}
            <td className="num" data-label="52 sem."><Range52 low={company?.market.low_52w ?? null} high={company?.market.high_52w ?? null} price={company?.market.price ?? null} currency={currency} priceUnit={priceUnit} /></td>
            {showSynthesis && <td className="num" data-label="Sínt.">{company && SYNTHESIS_CLASSES.has(company.asset_class) && company.synthesis.categorias_validas ? <span className="synth" title={synthesisTitle(company)}>{Array.from({ length: company.synthesis.categorias_validas }, (_, slot) => <i key={slot} data-on={slot < company.synthesis.favorable_categories} />)}<span className="synth-count">{company.synthesis.favorable_categories}/{company.synthesis.categorias_validas}</span></span> : <span className="muted">—</span>}</td>}
            <td className="ell" data-label="Setor">{[company?.identity.sector, company?.identity.subsector].filter(Boolean).join(" · ") || stock?.sector || "Setor não informado"}</td>
          </> : <td className="num" data-label="Liq. 2m / Moeda">{stock?.liquidity == null ? <span className="muted">{currency}</span> : formatCompactValue(stock.liquidity, "money", 1, currency)}</td>}
          <td className="row-tools" data-label="Ações">
            <button type="button" className="icon-btn" aria-pressed={favorite} aria-label={favorite ? `Remover ${ticker} dos favoritos` : `Adicionar ${ticker} aos favoritos`} onClick={() => onFavorite(ticker)}><Icon name="star" filled={favorite} /></button>
            <button type="button" className="icon-btn" aria-label={`Remover ${ticker}`} disabled={busy} onClick={() => onRemove(ticker)}><Icon name="close" size={14} /></button>
          </td>
        </tr>;
      })}</tbody>
    </table></ScrollX> : <>
      <div className="quick-bar">
        <h3 className="visually-hidden">Ativos para análise rápida</h3>
        <div className="quick-cats" role="group" aria-label="Classes de ativos em destaque">
          <div className="quick-market" role="group" aria-label="Mercado">
            <button type="button" aria-pressed={domestic} aria-label="Brasil, em reais" title="Brasil" onClick={() => { if (!domestic) onAssetClass("acao_br"); }}>R$</button>
            <button type="button" aria-pressed={!domestic} aria-label="Exterior, em dólares" title="Exterior" onClick={() => { if (domestic) onAssetClass("acao_us"); }}>US$</button>
          </div>
          <div className="quick-classes" role="group" aria-label={domestic ? "Classes do Brasil" : "Classes do exterior"}>
            {(domestic ? domesticTabs : foreignTabs).map(tab => <button type="button" key={tab.key} aria-pressed={assetClass === tab.key} onClick={() => onAssetClass(tab.key)}>{tab.label}</button>)}
          </div>
        </div>
      </div>
      <ScrollX label="Ativos para análise rápida"><table className="grid monitor is-quick"><caption className="visually-hidden">Ativos para análise rápida</caption>
        <thead><tr><th scope="col">Ativo</th><th scope="col" className="quick-detail">Nome / Setor</th>{["titulo", "etf", "outros"].includes(assetClass) && <th scope="col" className="num quick-detail" title="Classe e moeda do ativo">Classe</th>}<th scope="col" className="num">Últ.</th><th scope="col" className="num">Var.</th></tr></thead>
        <tbody>{shownStarters.map(stock => {
          const modeled = quotes.unquoted.has(stock.ticker);
          const live = modeled ? undefined : quotes.quotes[stock.ticker];
          const tape = modeled || live ? undefined : stripQuote(strip, stock.ticker);
          const price = live?.price ?? (typeof tape?.value === "number" ? tape.value : null);
          const change = live ? live.change : tape?.change ?? null;
          const currency = live?.currency || tape?.currency || stock.currency || "BRL";
          const digits = live?.digits ?? tape?.digits ?? 2;
          const asOf = live?.as_of ?? tape?.as_of;
          const pending = price === null && !modeled && (quotes.kind === "loading" || quotes.pending);
          const yahoo = !live?.source || live.source === "Yahoo Finance";
          const source = live?.source && !yahoo
            ? (live.as_of ? `${live.source}, ${shortDate(live.as_of)}` : live.source)
            : asOf ? `Yahoo Finance com atraso, ${shortDate(asOf)}` : modeled ? "Sem cotação de mercado" : pending ? "Carregando cotação" : "Cotação indisponível no momento";
          const rate = live?.unit === "percent";
          const identity = [stock.company, stock.sector, assetBadge(stock)].filter(Boolean).join(" · ");
          const showClassCol = ["titulo", "etf", "outros"].includes(assetClass);
          return <tr key={stock.ticker}>
            <th scope="row" title={identity}><button type="button" className="row-btn" disabled={busy} aria-label={`Analisar ${stock.ticker} agora`} onClick={() => onQuick(stock.ticker)}><span className="tk"><StockLogo ticker={stock.ticker} company={stock.company} size={16} />{stock.ticker}</span><span className="quick-action" aria-hidden="true">Analisar</span></button>
              <span className="quick-identity">{stock.company || stock.ticker}<span>{stock.sector && ` · ${stock.sector}`} · {assetBadge(stock)}</span></span>
            </th>
            <td className="ell quick-detail">{stock.company || "—"} <small className="muted">· {stock.sector}</small></td>
            {showClassCol && <td className="num quick-detail"><span className="asset-badge">{assetBadge(stock)}</span></td>}
            <td className="num" title={source}>{price === null ? <span className="muted">{pending ? "…" : "—"}</span> : rate ? <>{formatValue(price, "percent", digits)}{live?.note ? <span className="value-unit is-suffix"> {live.note}</span> : null}</> : <>{formatValue(price, "money", digits, currency)}{(live || tape) && <small className="price-source">{yahoo && asOf ? <><span className="price-source-name">Yahoo Finance com atraso, </span>{shortDate(asOf)}</> : source}</small>}</>}</td>
            <td className="num" title={source}>{change === null ? <span className="muted">{pending ? "…" : "—"}</span> : <Change value={change} unit={live?.change_unit === "pp" ? "pp" : "fraction"} />}</td>
          </tr>;
        })}</tbody>
      </table></ScrollX>
      {starters.length > initialRows && <button type="button" className="more-rows" aria-expanded={showAll} onClick={() => setShowAll(value => !value)}>{showAll ? "Mostrar menos ativos" : `Ver mais ${starters.length - initialRows} ativos`}</button>}
    </>}
    {watchlist.length > 0 && <>
      <h3 className="pane-sub">Favoritos</h3>
      <ul className="fav-list">{watchlist.map(ticker => {
        const known = byTicker.has(ticker);
        const inside = selection.includes(ticker);
        return <li key={ticker}><b>{ticker}</b><span className="ell">{byTicker.get(ticker)?.company ?? "Fora da lista B3"}</span>
          {known && !inside && <button type="button" disabled={busy || selection.length >= MAX_SELECTION} onClick={() => onAdd(ticker)} aria-label={selection.length ? `Adicionar ${ticker} à seleção` : `Analisar ${ticker}`}>{selection.length ? "Adicionar" : "Analisar"}</button>}
          {inside && <span className="muted">na seleção</span>}
          <button type="button" className="icon-btn" aria-label={`Remover ${ticker} dos favoritos`} onClick={() => onFavorite(ticker)}><Icon name="star" filled /></button>
        </li>;
      })}</ul>
    </>}
    {!selection.length && <p className="pane-foot">{assetClass === "titulo" ? "Tesouro Direto · PU de compra do Tesouro Transparente. CDI · taxa anual do BCB, variação em p.p. CDB e IPCA+ · taxa do contrato, sem cotação de mercado." : "Cotações com atraso · Yahoo Finance"}</p>}
  </Pane>;
}

type ColorBy = "day" | "week";
type Changes = { kind: "loading" } | { kind: "ready"; data: UniverseChanges; pending: boolean; staleError?: string | null } | { kind: "error"; message: string };
const heatClasses = HOME_CLASSES;
const LOADING_CHANGES: Changes = { kind: "loading" };
const changesCacheKey = (assetClass: AssetClass) => assetClass === "acao_br" ? CHANGES_CACHE_KEY : `${CHANGES_CACHE_KEY}:${assetClass}`;
const sizeOptions: Record<SizeBy, string> = { liquidity: "Liquidez 2m", equal: "Igual" };
const colorOptions: Record<ColorBy, { label: string; short: string; step: number }> = {
  day: { label: "Variação do dia", short: "Var. dia", step: 0.01 },
  week: { label: "Variação em 5 pregões", short: "Var. 5 pregões", step: 0.02 },
};
const headerHeight = 15;

/** Diverging bucket of a change: -4…-1 red, 0 flat, 1…4 green; each step is `step` wide and the last one is open-ended. */
function tone(change: number | null, step: number): number | null {
  if (change === null) return null;
  if (change === 0) return 0;
  return Math.sign(change) * Math.min(4, Math.floor(Math.abs(change) / step) + 1);
}

/** Stock heatmap of the local B3 list, nested by sector: area is the size metric, colour the sign and size of the change. */
export function SectorMap({ stocks, selection, busy, assetClass, onAssetClass, onSector, onAdd, onRefresh, note }: { stocks: Stock[]; assetClass: AssetClass; onAssetClass: (next: AssetClass) => void; selection: string[]; busy: boolean; onSector: (sector: string, assetClass: AssetClass) => void; onAdd: (ticker: string) => void; onRefresh: () => void; note: ReactNode }) {
  const [map, setMap] = useState<HTMLDivElement | null>(null);
  const [box, setBox] = useState({ w: 200, h: 100 });
  const [overviewSize, setOverviewSize] = useState<SizeBy>("liquidity");
  const [colorBy, setColorBy] = useState<ColorBy>("day");
  const phone = useMedia("(max-width: 640px)");
  const [detail, setDetail] = useState<{ sector: string; size: SizeBy } | null>(null);
  const only = detail?.sector ?? "";
  const sizeBy = detail?.size ?? overviewSize;
  const setSizeBy = (size: SizeBy) => detail ? setDetail({ ...detail, size }) : setOverviewSize(size);
  const openSector = (sector: string) => setDetail(sector ? { sector, size: "equal" } : null);
  const [focusKey, setFocusKey] = useState<string | null>(null);
  const [activeCell, setActiveCell] = useState<string | null>(null);
  const heatRestore = useRef<{ ticker: string; element: HTMLElement } | null>(null);
  const [store, setStore] = useState<{ cls: AssetClass; value: Changes }>(() => {
    const hit = getTtlCache<UniverseChanges>(CHANGES_CACHE_KEY, CHANGES_TTL_MS);
    return { cls: "acao_br", value: hit ? { kind: "ready", data: hit.value, pending: !hit.fresh } : LOADING_CHANGES };
  });
  // Changes of another class are never painted on this class's blocks while its own request runs.
  const changes = store.cls === assetClass ? store.value : LOADING_CHANGES;
  useEffect(() => {
    const cls = assetClass, key = changesCacheKey(cls);
    const hit = getTtlCache<UniverseChanges>(key, CHANGES_TTL_MS);
    if (hit?.fresh) { setStore({ cls, value: { kind: "ready", data: hit.value, pending: false } }); return; }
    let live = true;
    setStore(current => current.cls === cls && current.value.kind === "ready" ? { cls, value: { ...current.value, pending: true } }
      : { cls, value: hit ? { kind: "ready", data: hit.value, pending: true } : LOADING_CHANGES });
    universeChanges(cls).then(
      data => { if (!live) return; setTtlCache(key, data); setStore({ cls, value: { kind: "ready", data, pending: false, staleError: null } }); },
      error => {
        if (!live) return;
        const message = error instanceof Error ? error.message : "Variações indisponíveis.";
        // A failed refresh keeps the last honest snapshot on screen and labels it as stale.
        setStore(current => current.cls === cls && current.value.kind === "ready" ? { cls, value: { ...current.value, pending: false, staleError: message } } : { cls, value: { kind: "error", message } });
      },
    );
    return () => { live = false; };
  }, [assetClass]);
  const classInfo = heatClasses.find(item => item.key === assetClass) ?? heatClasses[0];
  const isB3 = assetClass === "acao_br";
  const topWord = classInfo.art === "uma" ? `as ${classInfo.many} mais negociadas` : `os ${classInfo.many} mais negociados`;
  const [seenClass, setSeenClass] = useState(assetClass);
  if (seenClass !== assetClass) {
    setSeenClass(assetClass);
    openSector("");
    setActiveCell(null);
    setFocusKey(null);
  }
  // The treemap needs the pane's real box. A collapsed mobile pane removes the box entirely, so the
  // observer alone stays quiet at the 200×100 default; measuring on toggle keeps it exact.
  const measure = useCallback(() => {
    if (!map) return;
    const rect = map.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    setBox(current => Math.abs(current.w - rect.width) < 2 && Math.abs(current.h - rect.height) < 2 ? current : { w: rect.width, h: rect.height });
  }, [map]);
  useEffect(() => {
    if (!map) return;
    // Lay blocks out in the pane's real aspect ratio so they stay close to square.
    const observer = new ResizeObserver(measure);
    observer.observe(map);
    measure();
    const pane = map.closest(".pane");
    const mutations = pane ? new MutationObserver(measure) : null;
    if (pane && mutations) mutations.observe(pane, { attributes: true, attributeFilter: ["data-open"] });
    return () => { observer.disconnect(); mutations?.disconnect(); };
  }, [map, measure]);
  const quotes = changes.kind === "ready" ? changes.data : undefined;
  const classStocks = stocks.filter(stock => stock.asset_class === assetClass && stock.heatmap_eligible);
  const members = isB3 ? classStocks : classStocks.map(stock => ({
    ...stock, liquidity: quotes?.liquidity?.[stock.ticker] ?? null, currency: quotes?.currency?.[stock.ticker] ?? stock.currency,
  }));
  const color = colorOptions[colorBy];
  const { sectors, names, groups, items, missing, unsized } = heatmapView(
    members, only, sizeBy, ticker => quotes?.changes[ticker]?.[colorBy] ?? null,
  );
  const laid = nestedSquarify(groups, { x: 0, y: 0, w: box.w, h: box.h }, headerHeight);
  const labeled = new Set(only && !phone ? laid.flatMap(group => group.items.filter(labelFits).map(block => block.ticker)) : []);
  const listItems = only ? items.filter(item => !labeled.has(item.ticker))
    .sort((a, b) => b.value - a.value || a.ticker.localeCompare(b.ticker, "pt-BR")) : [];
  const pct = (x: number) => `${x / box.w * 100}%`, pctY = (y: number) => `${y / box.h * 100}%`;
  const describe = (block: Block, sector: string) => [`${block.ticker} · ${block.company || "empresa não informada"}`, sector,
    `${isB3 ? "Liquidez 2m" : "Valor negociado 2m"} ${block.liquidity === null ? "indisponível" : formatCompactValue(block.liquidity, "money", 1, block.currency ?? "BRL")}`,
    `${color.short} ${changes.kind === "loading" ? "carregando" : block.change === null ? "sem dado" : formatValue(block.change, "fraction", 2, "BRL", true)}`].join(" · ");
  // Resolve the current quote even when the pointer stays still during a refresh.
  const focusedBlock = focusKey ? items.find(item => item.ticker === focusKey) : null;
  const readout = focusedBlock ? describe(focusedBlock, focusedBlock.sector || UNKNOWN_SECTOR)
    : laid.find(group => `setor:${group.key}` === focusKey)?.key;
  const full = selection.length >= MAX_SELECTION;
  // Roving tabindex: the treemap is one Tab stop. Sector headers and stock blocks are real
  // buttons in DOM order (headers first, then blocks); only the active enabled cell has
  // tabIndex 0. ArrowRight/ArrowLeft step through that DOM order so every enabled cell is
  // reachable; ArrowUp/ArrowDown move spatially by cell centre with the same DOM-order step
  // as a fallback when no cell lies that way. Home/End jump to the ends, and Enter/Space keep
  // the native button activation (the same action as a click).
  const heatCells = [
    ...laid.filter(sector => sector.header && sector.key !== UNKNOWN_SECTOR).map(sector => ({ key: `setor:${sector.key}`, disabled: false })),
    ...laid.flatMap(sector => sector.items.map(block => ({ key: block.ticker, disabled: busy || (!selection.includes(block.ticker) && full) }))),
  ];
  const heatActive = heatCells.find(cell => cell.key === activeCell && !cell.disabled)?.key ?? heatCells.find(cell => !cell.disabled)?.key ?? null;
  const heatCellKey = (el: HTMLElement) => el.dataset.ticker ?? (el.dataset.sector ? `setor:${el.dataset.sector}` : null);
  const onHeatKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].includes(event.key)) return;
    const cells = [...event.currentTarget.querySelectorAll<HTMLButtonElement>("button.hm-block, button.hm-head")].filter(el => !el.disabled && el.getBoundingClientRect().width > 0);
    if (!cells.length) return;
    let target: HTMLButtonElement | undefined;
    if (event.key === "Home") target = cells[0];
    else if (event.key === "End") target = cells[cells.length - 1];
    else {
      const currentIndex = cells.findIndex(el => el === document.activeElement);
      if (currentIndex < 0) return;
      if (event.key === "ArrowRight") target = cells[currentIndex + 1];
      else if (event.key === "ArrowLeft") target = cells[currentIndex - 1];
      else {
        const current = cells[currentIndex];
        const from = current.getBoundingClientRect();
        const cx = from.left + from.width / 2, cy = from.top + from.height / 2;
        const forward = event.key === "ArrowDown";
        let best = Infinity;
        for (const el of cells) {
          if (el === current) continue;
          const rect = el.getBoundingClientRect();
          const dx = rect.left + rect.width / 2 - cx, dy = rect.top + rect.height / 2 - cy;
          const primary = dy, secondary = dx;
          if (forward ? primary <= 2 : primary >= -2) continue;
          const score = Math.abs(primary) + Math.abs(secondary) * 2.5;
          if (score < best) { best = score; target = el; }
        }
        // No cell lies that way: fall back to the next/previous cell in DOM order.
        if (!target) target = forward ? cells[currentIndex + 1] : cells[currentIndex - 1];
      }
    }
    if (!target) return;
    event.preventDefault();
    const key = heatCellKey(target);
    if (key) setActiveCell(key);
    target.focus();
  };
  // Activating a block disables every block while the selection and analysis run, which drops
  // focus to <body>. Once busy clears, hand focus back to that cell — or the nearest enabled
  // cell in DOM order if it is still disabled — but only while focus is still lost: when the
  // user has moved elsewhere, never steal it. The ref stays armed while the restored cell holds
  // focus, so a second busy phase (selection update, then analysis) can lose and regain it again.
  useEffect(() => {
    const pending = heatRestore.current;
    if (!pending || !map) return;
    const focused = document.activeElement;
    const lostFocus = focused === document.body || focused === null || (focused === pending.element && (pending.element as HTMLButtonElement).disabled);
    if (!lostFocus) {
      if (focused !== pending.element) heatRestore.current = null;
      return;
    }
    if (busy) return;
    const buttons = [...map.querySelectorAll<HTMLButtonElement>("button.hm-block, button.hm-head")];
    const pendingIndex = buttons.findIndex(el => el === pending.element || el.dataset.ticker === pending.ticker);
    let target = buttons.find(el => el.dataset.ticker === pending.ticker && !el.disabled);
    if (!target && pendingIndex >= 0) {
      for (let distance = 1; distance < buttons.length && !target; distance++) {
        const after = buttons[pendingIndex + distance];
        if (after && !after.disabled) { target = after; break; }
        const before = buttons[pendingIndex - distance];
        if (before && !before.disabled) { target = before; break; }
      }
    }
    target ??= buttons.find(el => !el.disabled && el.getBoundingClientRect().width > 0);
    if (!target) return;
    const key = heatCellKey(target);
    if (key) setActiveCell(key);
    target.focus();
  });
  // A pointer press outside the map is an intentional exit: drop any pending restoration so a
  // later click on non-focusable content (which blurs to <body>) never pulls focus back here.
  useEffect(() => {
    if (!map) return;
    const leave = (event: PointerEvent) => { if (!map.contains(event.target as Node)) heatRestore.current = null; };
    document.addEventListener("pointerdown", leave, true);
    return () => document.removeEventListener("pointerdown", leave, true);
  }, [map]);
  const changeTone = (value: number | null) => value === null || value === 0 ? "is-neutral" : value > 0 ? "is-positive" : "is-negative";
  const changeGlyph = (value: number | null) => value === null || value === 0 ? "" : value > 0 ? "▲" : "▼";
  const changeText = (value: number | null) => value === null ? (changes.kind === "loading" ? "…" : "s/d") : formatValue(value, "fraction", 2, "BRL", true);
  const sectorRowBody = (item: RankedSector) => <>
    <span className="sector-row-head"><span className="sector-row-name">{item.sector}</span><span className="sector-row-count">{item.count} {item.count === 1 ? classInfo.one : classInfo.many.replace(" B3", "")}</span></span>
    <span className={`sector-row-chg chg ${changeTone(item.weightedChange)}`}>{changeGlyph(item.weightedChange)}{changeGlyph(item.weightedChange) ? " " : ""}{changeText(item.weightedChange)}</span>
    <span className="sector-row-bar" aria-hidden="true"><span style={{ width: `${Math.max(4, item.share * 100)}%` }} /></span>
    {item.topTickers.length > 0 && <span className="sector-row-tickers">{item.topTickers.join(" · ")}</span>}
  </>;
  return <Pane icon="heatmap" title="Mapa de calor" area="sec" className="pane-sectors" narrowCollapsed
    meta={<>{items.length} {items.length === 1 ? classInfo.one : classInfo.many} · {groups.length} {groups.length === 1 ? "setor" : "setores"}{changes.kind === "ready" && changes.pending ? <> <Revalidating /></> : changes.kind === "ready" && changes.staleError ? <> · <span className="stale-chip">! Desatualizado</span></> : null}</>}
    actions={isB3 ? <button type="button" disabled={busy} onClick={onRefresh} title="Limpa o cache compartilhado da Fundamentus e busca novos dados">Atualizar Fundamentus</button> : undefined}>
    <div className="hm-controls">
      <label>Classe<select aria-label="Classe" value={assetClass} onChange={event => onAssetClass(event.target.value as AssetClass)}>{heatClasses.map(item => <option key={item.key} value={item.key}>{item.label}</option>)}</select></label>
      <label>Setor<select aria-label="Setor" value={only} onChange={event => openSector(event.target.value)}><option value="">Todos os setores</option>{names.map(name => <option key={name} value={name}>{name}</option>)}</select></label>
      <details className="hmc-more">
        <summary>Exibição</summary>
        <div className="hmc-panel">
          <label>Tamanho<select aria-label="Tamanho" value={sizeBy} onChange={event => setSizeBy(event.target.value as SizeBy)}>{Object.entries(sizeOptions).map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select></label>
          {!phone && <label>Cor<select aria-label="Cor" value={colorBy} onChange={event => setColorBy(event.target.value as ColorBy)}>{Object.entries(colorOptions).map(([key, option]) => <option key={key} value={key}>{option.label}</option>)}</select></label>}
        </div>
      </details>
    </div>
    <div className="map-help">
      <span>{phone ? (selection.length ? `Toque em ${classInfo.art} ${classInfo.one} para adicioná-${classInfo.pron} à seleção.` : `Toque em ${classInfo.art} ${classInfo.one} para analisar.`) : selection.length ? `Escolha ${classInfo.art} ${classInfo.one} no mapa para adicioná-${classInfo.pron} à seleção.` : `Escolha ${classInfo.art} ${classInfo.one} no mapa para analisar.`}</span>
      {only && only !== UNKNOWN_SECTOR && <button type="button" disabled={busy} onClick={() => onSector(only, assetClass)}>{isB3 ? (selection.length ? "Trocar seleção pelas mais líquidas" : "Selecionar as mais líquidas") : selection.length ? `Trocar seleção ${classInfo.art === "uma" ? "pelas" : "pelos"} mais ${classInfo.art === "uma" ? "negociadas" : "negociados"}` : `Selecionar ${topWord}`}</button>}
      {selection.length > 0 && <a href="#selecao-de-acoes">Ver seleção ↑</a>}
    </div>
    {note}
    {!only && !isB3 && changes.kind === "loading" ? <Loading>Carregando {classInfo.label}…</Loading>
      : !only && !isB3 && changes.kind === "error" ? <Notice tone="negative">Variações indisponíveis. Escolha um setor para consultar os ativos.</Notice>
      : changes.kind === "ready" && !items.length ? <Notice tone="info">Nenhum ativo disponível.</Notice>
      : phone ? !only && <ul className="sector-list" aria-label={isB3 ? "Setores da B3 por liquidez e variação" : `Setores de ${classInfo.label} por valor negociado e variação`}>
        {rankSectors(sectors).map(item => <li className="sector-row" key={item.sector}>
          {item.known
            ? <button type="button" className="sector-row-main" aria-pressed={only === item.sector} onClick={() => openSector(item.sector)} style={{ minHeight: 44 }}>{sectorRowBody(item)}</button>
            : <div className="sector-row-main">{sectorRowBody(item)}</div>}
          {item.known && <div className="sector-row-action">
            <button type="button" disabled={busy}
              aria-label={selection.length ? `Ver ${classInfo.many.replace(" B3", "")} do setor ${item.sector}` : isB3 ? `Selecionar as ações mais líquidas de ${item.sector}` : `Selecionar ${topWord} de ${item.sector}`}
              onClick={() => selection.length ? openSector(item.sector) : onSector(item.sector, assetClass)}
              style={{ minHeight: 44 }}>{selection.length ? `Ver ${classInfo.many.replace(" B3", "")}` : "Selecionar"}</button>
          </div>}
        </li>)}
      </ul>
      : laid.length > 0 && <>
    <a className="hm-skip-link" href="#mapa-de-calor-depois">Pular mapa de calor</a>
    <div className="hmap" ref={setMap} role="group" onKeyDown={onHeatKeyDown} aria-label={`Mapa de calor: área por ${sizeOptions[sizeBy].toLocaleLowerCase("pt-BR")}, cor por ${color.label.toLocaleLowerCase("pt-BR")}. Use as setas do teclado para navegar entre ${classInfo.many.replace(" B3", "")} e Enter para analisar.`}>
      {laid.map(sector => {
        const known = sector.key !== UNKNOWN_SECTOR;
        return <div key={sector.key} className="hm-sector" style={{ left: pct(sector.x), top: pctY(sector.y), width: pct(sector.w), height: pctY(sector.h) }}>
          {sector.header && (known
            ? <button type="button" className="hm-head" data-sector={sector.key} tabIndex={heatActive === `setor:${sector.key}` ? 0 : -1} title={`Filtrar o mapa por ${sector.key}`} aria-label={`Filtrar o mapa por ${sector.key}`} onClick={() => openSector(only === sector.key ? "" : sector.key)} onFocus={() => { setActiveCell(`setor:${sector.key}`); setFocusKey(`setor:${sector.key}`); }} onBlur={() => setFocusKey(null)}>{sector.key} <span aria-hidden="true">›</span></button>
            : <span className="hm-head">{sector.key}</span>)}
        </div>;
      })}
      {laid.flatMap(sector => sector.items.map(block => {
        const level = tone(block.change, color.step);
        const big = block.w >= 64 && block.h >= 52;
        const showLabel = labelFits(block);
        const font = big ? Math.round(Math.min(22, Math.max(11, Math.min(block.w / Math.max(5.5, block.ticker.length * 0.7), block.h / 4.5)))) : 11;
        const logo = showLabel ? logoLayout(block.w, block.h, block.ticker.length, font) : { size: 0, placement: "none" as const };
        const inside = selection.includes(block.ticker);
        const label = describe(block, sector.key);
        const value = changes.kind === "loading" ? "…" : block.change === null ? "s/d" : formatValue(block.change, "fraction", big ? 2 : 1, "BRL", true);
        return <button type="button" key={block.ticker} className={`hm-block${inside ? " is-selected" : ""}`} data-ticker={block.ticker} data-sector={sector.key} data-tone={level ?? "none"} data-change={block.change ?? ""} data-size={block.value}
          style={{ left: pct(block.x), top: pctY(block.y), width: pct(block.w), height: pctY(block.h) }}
          disabled={busy || (!inside && full)} tabIndex={heatActive === block.ticker ? 0 : -1} aria-label={inside ? `${label}. Já está na seleção.` : full ? `${label}. Seleção cheia.` : `${selection.length ? "Adicionar à seleção" : "Analisar"}: ${label}`}
          onClick={event => { setActiveCell(block.ticker); if (!inside) { heatRestore.current = { ticker: block.ticker, element: event.currentTarget }; onAdd(block.ticker); } }} onMouseEnter={() => setFocusKey(block.ticker)} onMouseLeave={() => setFocusKey(null)} onFocus={() => { setFocusKey(block.ticker); setActiveCell(block.ticker); }} onBlur={() => setFocusKey(null)}>
          {showLabel && <span className="hm-body" aria-hidden="true">
            {logo.placement === "stack" && <StockLogo ticker={block.ticker} company={block.company} size={logo.size} />}
            {logo.placement === "inline"
              ? <span className="hm-row"><StockLogo ticker={block.ticker} company={block.company} size={logo.size} /><b style={{ fontSize: font }}>{block.ticker}</b></span>
              : <b style={{ fontSize: font }}>{block.ticker}</b>}
            <span style={{ fontSize: big ? Math.max(11, Math.round(font * .72)) : 11 }}>{value}</span>
          </span>}
        </button>;
      }))}
    </div>
    <div className="hm-legend" id="mapa-de-calor-depois" tabIndex={-1}>
      <span className="hm-readout" aria-hidden="true">{readout ?? <>Área: {sizeOptions[sizeBy].toLocaleLowerCase("pt-BR")}</>}</span>
      <span className="hm-scale" role="img" aria-label={`Escala de ${color.label.toLocaleLowerCase("pt-BR")}: vermelho para queda, cinza para zero, verde para alta, mais forte a cada ${formatValue(color.step, "fraction", 0)}; contorno tracejado sem dado`}>
        <span className="hm-swatches">{[-4, -3, -2, -1, 0, 1, 2, 3, 4].map(level => <i key={level} data-tone={level} />)}</span>
        <span className="hm-ticks" aria-hidden="true">{[[1, -3], [2, -2], [3, -1], [4.5, 0], [6, 1], [7, 2], [8, 3]].map(([at, n]) => <span key={n} style={{ left: at * 24 }}>{n === 0 ? "0" : `${n < 0 ? "−" : "+"}${formatValue(Math.abs(n) * color.step, "fraction", 0)}`}</span>)}</span>
      </span>
      <span className="hm-nodata"><i data-tone="none" aria-hidden="true" />sem dado{quotes && missing ? ` (${missing})` : ""}</span>
    </div>
    </>}
    {listItems.length > 0 && <div className="sector-detail">
        <div className="sector-detail-head">
          <h3 className="pane-sub">{phone || !laid.length ? only : "Outros ativos do setor"}</h3>
          <button type="button" className="sector-clear" onClick={() => openSector("")} style={{ minHeight: 44 }}>Todos os setores</button>
        </div>
        <ul className="sector-stocks" aria-label={`${classInfo.many.replace(" B3", "").replace(/^./, letter => letter.toLocaleUpperCase("pt-BR"))} do setor ${only}`}>
          {listItems.map(block => {
            const inside = selection.includes(block.ticker);
            return <li key={block.ticker} title={describe(block, only)}>
              <button type="button" className={`sector-stock${inside ? " is-selected" : ""}`} aria-pressed={inside} disabled={busy || (!inside && full)}
                onClick={() => { if (!inside) onAdd(block.ticker); }} style={{ minHeight: 44 }}>
                <span className="sector-stock-main"><StockLogo ticker={block.ticker} company={block.company} size={18} /><b>{block.ticker}</b><span className="ell">{block.company || "—"}</span></span>
                <span className="sector-stock-side">
                  <span className={`chg ${changeTone(block.change)}`}>{changeGlyph(block.change)}{changeGlyph(block.change) ? " " : ""}{changeText(block.change)}</span>
                  {inside && <span className="sector-stock-check" aria-hidden="true">✓</span>}
                </span>
              </button>
            </li>;
          })}
        </ul>
      </div>}
    <p className="pane-foot">{changes.kind === "loading" ? "Carregando variações do Yahoo Finance…" : changes.kind === "error" ? `Variações indisponíveis: ${changes.message}` : `${color.label}: ${changes.data.source}${changes.data.session ? `, pregão de ${shortDate(changes.data.session)}` : ""}, atualizado ${brasiliaTime.format(new Date(changes.data.fetched_at))}.`}
      {" "}{sizeBy === "equal" ? "Todos os ativos têm o mesmo tamanho." : isB3 ? "Tamanho: Fundamentus, liquidez média diária em 2 meses." : changes.kind !== "ready" ? "" : `Tamanho: ${changes.kind === "ready" && changes.data.liquidity_source ? changes.data.liquidity_source : "Yahoo Finance · valor médio negociado em ~2 meses"}, na moeda de cotação.`}
      {!phone && unsized > 0 && (isB3 || quotes) ? ` ${unsized} ${unsized === 1 ? "ativo sem bloco" : "ativos sem bloco"} por liquidez zero ou indisponível.` : ""}
      {!isB3 && items.some(stock => (stock.currency ?? "BRL") !== "BRL") ? " Variação na moeda de cotação, sem conversão cambial." : ""}
      {!isB3 && sizeBy === "liquidity" && new Set(items.map(stock => stock.currency ?? "BRL")).size > 1 ? " Áreas em reais e em dólares não são convertidas entre si." : ""}
      {!only && changes.kind === "ready" && (changes.data.excluded_synthetic ?? 0) > 0 ? ` ${changes.data.excluded_synthetic} títulos sem cotação de mercado (Tesouro Direto, CDB, LCI…) ficam fora do mapa.` : ""}</p>
  </Pane>;
}

/** BCB macro series and index quotes from the shell's market strip, each with its reference date. */
export function Macro() {
  const { strip, error, refreshing, refresh } = useMarket();
  const rows = strip ? [...strip.items.filter(item => item.group === "macro"), ...strip.items.filter(item => item.group === "market")] : [];
  const updatedText = strip?.updated_at ? `atualizado ${formatBrasilia(strip.updated_at, false).replace(" (horário de Brasília)", "")}` : "sem horário de coleta";
  return <Pane icon="bank" title="Macro e índices" area="mac" className="pane-macro" meta={strip ? <>{refreshing ? <><Revalidating /> · </> : strip.stale || error ? <><span className="stale-chip">! Desatualizado</span> · </> : null}{updatedText}</> : refreshing ? <Revalidating /> : undefined}
    actions={<button type="button" aria-disabled={refreshing} onClick={() => { if (!refreshing) refresh(); }}><Icon name="refresh" size={14} />Atualizar</button>} flush>
    <div role="status">{strip && error && <Notice tone="warning">{error} Mantivemos os valores da última coleta disponível.</Notice>}</div>
    {!strip ? error ? <Notice tone="warning">Indicadores indisponíveis no momento. {error}</Notice> : <Loading>Carregando indicadores…</Loading> : <ScrollX label="Macro e índices"><table className="grid macro">
      <thead><tr><th scope="col">Série</th><th scope="col" className="num">Valor</th><th scope="col" className="num">Var.</th><th scope="col" className="num">Ref.</th></tr></thead>
      <tbody>{rows.map(item => <tr key={item.key} title={`${item.source}${item.note ? ` · ${item.note}` : ""}${item.change_note ? ` · variação ${item.change_note}` : ""}`}>
        <th scope="row">{item.label}{item.note && <small>{item.note}</small>}</th>
        <td className="num">{formatValue(item.value, item.unit, item.digits, item.currency ?? "BRL")}</td>
        <td className="num">{item.change === null ? <span className="muted">—</span> : <Change value={item.change} unit={item.change_unit} tone={item.group !== "macro"} />}</td>
        <td className="num muted">{shortDate(item.as_of)}</td>
      </tr>)}</tbody>
    </table></ScrollX>}
    {strip && strip.stale && <p className="pane-foot">Alguns dados podem ser de coletas anteriores. Confira as datas de referência.</p>}
    {strip && strip.missing.length > 0 && <p className="pane-foot">Indisponível: {strip.missing.join(", ")}.</p>}
    {strip && <p className="pane-foot">BCB SGS (Selic, IPCA) e Focus (medianas) · Tesouro Transparente · Yahoo Finance com atraso. Variação dos juros e da inflação em p.p.</p>}
  </Pane>;
}

type Feed = { kind: "loading" } | { kind: "ready"; data: MarketNews; pending: boolean; staleError?: string | null } | { kind: "error"; message: string };

const marketScopes: { key: MarketScope; label: string; empty: string; unavailable: string }[] = [
  { key: "brazil", label: "Brasil", empty: "Nenhuma manchete brasileira", unavailable: "Manchetes do Brasil indisponíveis no momento." },
  { key: "global", label: "Global", empty: "Nenhuma manchete global", unavailable: "Manchetes globais indisponíveis no momento." },
];

function HeadlineItem({ article }: { article: MarketHeadline }) {
  return <li>
    <time dateTime={article.published} title={formatBrasilia(article.published)}>{brasiliaTime.format(new Date(article.published))}</time>
    {article.importance_label === "Alta" ? <span className="flag" title="Importância alta por palavras-chave">Alta</span> : <span className="flag is-dim" title={`Importância ${article.importance_label.toLocaleLowerCase("pt-BR")}`}>{article.importance_label}</span>}
    <span className="heads-title">{article.link ? <a href={article.link} target="_blank" rel="noopener noreferrer">{article.title}<span className="visually-hidden"> (abre em nova aba)</span></a> : article.title}<small>{article.provider} · {relativeAge(article.published)}</small></span>
  </li>;
}

/** Both curated sections stay visible; an unavailable feed is labelled, never filled in. */
function MarketSections({ data }: { data: MarketNews }) {
  return <div className="heads-scroll">
    {marketScopes.map(({ key, label, empty, unavailable }) => {
      const section = data.sections[key];
      return <section className="heads-section" key={key} aria-labelledby={`heads-${key}`}>
        <h3 className="heads-head" id={`heads-${key}`}>{label}</h3>
        {!section.ok ? <p className="heads-empty">{unavailable}</p>
          : section.articles.length
            ? <ol className="heads" aria-labelledby={`heads-${key}`}>{section.articles.map(article => <HeadlineItem key={article.id} article={article} />)}</ol>
            : <p className="heads-empty">{empty} nas últimas {data.window_hours} horas.</p>}
      </section>;
    })}
  </div>;
}

/** Curated Brazilian and global market headlines, each section ranked by keyword relevance. */
export function Headlines() {
  const [feed, setFeed] = useState<Feed>(() => {
    const hit = getTtlCache<MarketNews>(NEWS_CACHE_KEY, NEWS_TTL_MS);
    return hit ? { kind: "ready", data: hit.value, pending: !hit.fresh, staleError: null } : { kind: "loading" };
  });
  const request = useRef(0);
  async function load() {
    const current = ++request.current;
    // With a previous list on screen the bar keeps its data and only flags the refresh in the pane meta.
    setFeed(state => state.kind === "ready" ? { ...state, pending: true } : { kind: "loading" });
    try {
      const data = await loadMarketNews();
      if (request.current !== current) return;
      setTtlCache(NEWS_CACHE_KEY, data);
      setFeed({ kind: "ready", data, pending: false, staleError: null });
    } catch (error) {
      if (request.current !== current) return;
      const message = error instanceof Error ? error.message : "Não foi possível carregar as manchetes.";
      setFeed(state => state.kind === "ready" ? { ...state, pending: false, staleError: message } : { kind: "error", message });
    }
  }
  useEffect(() => {
    const hit = getTtlCache<MarketNews>(NEWS_CACHE_KEY, NEWS_TTL_MS);
    if (!hit?.fresh) void load();
    return () => { request.current++; };
  }, []);
  const stale = feed.kind === "ready" && feed.pending;
  return <Pane icon="headlines" title="Manchetes do mercado" className="pane-news" meta={feed.kind === "ready" ? <>{feed.data.window_hours} h · relevância{stale ? <> <Revalidating /></> : feed.staleError ? <> · <span className="stale-chip">! Desatualizado</span></> : null}</> : undefined}
    actions={<button type="button" disabled={feed.kind === "loading"} onClick={() => void load()}><Icon name="refresh" size={14} />Atualizar</button>} flush>
    {feed.kind === "loading" && <Loading>Buscando manchetes…</Loading>}
    {feed.kind === "error" && <Notice tone="negative">{feed.message}</Notice>}
    {feed.kind === "ready" && <MarketSections data={feed.data} />}
    <p className="pane-foot">Google News · fontes financeiras curadas do Brasil e globais · relevância por palavras-chave.</p>
  </Pane>;
}
