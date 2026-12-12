"use client";

import { Icon } from "../../components/Icon";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import Chart, { type PlotFigure } from "../../components/Chart";
import { useApp } from "../../components/AppProvider";
import { formatBrasilia, formatPercent, formatValue, Loading, Metrics, Notice, Pane, relativeAge, Table } from "../../components/ui";
import { tickerColor } from "../../components/Shell";
import { ElapsedLoading, PortfolioRequired } from "../../components/PortfolioParts";
import { Headlines } from "../HomeBoard";
import "../home.css";
import "./news.css";
import { api } from "../../lib/api";
import { getRevisionCache, setRevisionCache } from "../../lib/clientCache";
import { filterArticles, initialFilters, intensityLevels, safeNewsLink, sortModes } from "../../lib/news";
import type { NewsArticle, NewsFilters, NewsSnapshot } from "../../lib/news";

/** Sample and article timestamps older than this ask the reader to refresh. */
const staleAfterMs = 15 * 60000;
/** Idle tabs re-read the clock this often so the age text and the stale notice stay accurate. */
const clockTickMs = 60 * 1000;
/** Session-scoped cache: one snapshot per revision, so leaving F4 and coming back paints the last sample. */
const newsSnapshotKey = "news:snapshot";

/* Sentiment is a reading of the text, not a price move: it gets words and the restrained data palette, never ▲▼ or red/green. */
const sentimentColors: Record<string, string> = { Otimista: "var(--text-muted)", Neutro: "var(--brand-secondary)", Pessimista: "var(--brand-danger)" };
/** Recolours the server's sentiment bars by series name; data and layout stay untouched. */
function sentimentFigure(figure: PlotFigure): PlotFigure {
  return { ...figure, data: figure.data.map(trace => {
    const name = (trace as { name?: string }).name ?? "";
    const color = sentimentColors[name];
    return color ? { ...trace, marker: { ...(trace as { marker?: object }).marker, color }, textfont: { color: "var(--surface-app)" } } as typeof trace : trace;
  }) };
}

/** Engine wording for the chip and summary line; the counts come from the API, one per article. */
function engineSplit(model: NewsSnapshot["model"], total: number): string {
  if (model.jev_count === total) return "Jev em todos os artigos";
  if (model.jev_count === 0) return "PLN Léxico (fallback) em todos os artigos";
  return `Jev em ${model.jev_count} de ${total} artigos · léxico em ${model.lexicon_count}`;
}
const filterNames: Record<keyof NewsFilters, string> = {ticker: "Ativo", sentiment: "Sentimento", intensity: "Intensidade", sort: "Ordenação"};

/** The 0–100 tone score on its own scale, and the article mix as one composition bar; both only restate API numbers. */
function ToneScale({ score, counts }: { score: number | null; counts: { positive: number; neutral: number; negative: number } }) {
  const total = counts.positive + counts.neutral + counts.negative;
  const parts = [["Otimistas", counts.positive, "is-opt"], ["Neutras", counts.neutral, "is-neu"], ["Pessimistas", counts.negative, "is-pes"]] as const;
  return <div className="tone-scale">
    <div className="tone-row">
      <span className="tone-label">Escala do tom</span>
      <div className="tone-track" role="img" aria-label={score === null ? "Nota do tom indisponível" : `Nota do tom ${score} de 100`}>
        <span className="tone-mid" />
        {score !== null && <span className="tone-mark" style={{ left: `${Math.min(100, Math.max(0, score))}%` }}><b>{score}</b></span>}
      </div>
      <div className="tone-ticks" aria-hidden="true"><span>0 pessimista</span><span>50 neutro</span><span>100 otimista</span></div>
    </div>
    {total > 0 && <div className="tone-row">
      <span className="tone-label">Artigos por tom</span>
      <div className="tone-mix" aria-hidden="true">{parts.map(([label, count, tone]) => count > 0 && <span key={label} className={tone} style={{ flexGrow: count }} />)}</div>
      <ul className="tone-legend">{parts.map(([label, count, tone]) => <li key={label}><i className={tone} aria-hidden="true" />{label} {count} · {formatPercent(count / total, 0)}</li>)}</ul>
    </div>}
  </div>;
}

function ExternalIcon() {
  return <svg className="news-external-icon" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false"><path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5" /></svg>;
}

const brasiliaTime = new Intl.DateTimeFormat("pt-BR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit", timeZone: "America/Sao_Paulo" });

function Article({article}: {article: NewsArticle}) {
  const link = safeNewsLink(article.link);
  const tone = article.sentiment === "Otimista" ? "positive" : article.sentiment === "Pessimista" ? "negative" : "neutral";
  return <article className="feed-row" aria-label={article.title}>
    <time dateTime={article.published} title={formatBrasilia(article.published)}>{brasiliaTime.format(new Date(article.published))}</time>
    <span className="feed-tickers">{article.tickers.join(" ")}</span>
    <span className={`feed-tone is-${tone}`}>{article.sentiment}</span>
    <span className={`feed-score is-${tone}`} title="Score de −1 a +1">{formatValue(article.score, "number", 2, "BRL", true)}<span className="feed-bar" aria-hidden="true"><span style={{ "--magnitude": Math.min(1, Math.abs(article.score)) } as CSSProperties} /></span></span>
    <div className="feed-body">
      <h3>{link ? <a href={link} target="_blank" rel="noopener noreferrer">{article.title}<ExternalIcon /><span className="sr-only"> (abre em nova aba)</span></a> : article.title}</h3>
      <p className="feed-meta">{article.provider || "Fonte não informada"} · {relativeAge(article.published)} · importância {article.importance_label.toLocaleLowerCase("pt-BR")} · intensidade {article.intensity.toLocaleLowerCase("pt-BR")} · {article.engine} · texto: {article.text_source}</p>
      {article.summary && !article.summary.startsWith(article.title) && <p className="feed-summary">{article.summary}</p>}
      <details className="feed-model">
        <summary>Algoritmo ({article.is_jev ? "Jev" : "Léxico"} · score {formatValue(article.score)})</summary>
        {article.is_jev ? <div className="feed-model-body">
          {([ ["POSITIVE", "Otimista", "positive"], ["NEGATIVE", "Pessimista", "negative"], ["NEUTRAL", "Neutro", "neutral"] ] as const).map(([label, name, state]) => {
            const score = article.scores.find(item => item.label === label)?.score ?? 0;
            return <div className="prob-row" key={label}><span>{name}</span><span className={`prob-track is-${state}`} aria-hidden="true"><span style={{width: `${score * 100}%`}} /></span><span>{formatPercent(score, 1)}</span></div>;
          })}
          <p>Score = POSITIVE − NEGATIVE; ≥ 0,20 otimista, ≤ −0,20 pessimista, demais neutro. Scores não somam 100% e não são probabilidades calibradas. Texto: {article.raw_text_length} palavras.</p>
        </div> : <div className="feed-model-body">
          <p>Termos positivos: {article.pos_terms.length ? article.pos_terms.map((term, index) => <span className="term is-positive" key={`${index}-${term}`}>{term}</span>) : "nenhum"}</p>
          <p>Termos negativos: {article.neg_terms.length ? article.neg_terms.map((term, index) => <span className="term is-negative" key={`${index}-${term}`}>{term}</span>) : "nenhum"}</p>
          <p>Score = (Pos − Neg) / (Pos + Neg) · {article.evidence_count ? `(${article.pos_terms.length} − ${article.neg_terms.length}) / ${article.evidence_count} = ${formatValue(article.score)}` : "sem termos encontrados: score 0 (sem evidência, não confiança na neutralidade)."}</p>
          <p>{article.evidence_count} evidências · {article.raw_text_length} palavras. Menos de dois termos implica evidência limitada, e a notícia fica fora da nota agregada. Frases, negação e repetições são consideradas.</p>
        </div>}
      </details>
    </div>
  </article>;
}

export default function NewsPage() {
  const {session, loading: bootstrapLoading, refreshSession} = useApp();
  const [snapshot, setSnapshot] = useState<NewsSnapshot | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [filters, setFilters] = useState<NewsFilters>(initialFilters);
  const [limit, setLimit] = useState(15);
  const [restoreKey, setRestoreKey] = useState(0);
  /** Clock read by the sample age and the 15-minute notice; a 60s tick keeps it right on idle tabs. */
  const [now, setNow] = useState(() => Date.now());
  const generation = useRef(0);
  const current = useRef(session);
  const refresh = useRef(refreshSession);
  current.current = session;
  refresh.current = refreshSession;
  const execute = useCallback(async (refresh = false) => {
    const context = current.current;
    if (!context?.portfolio_ready || !context.portfolio_id) return;
    const cacheKey = `${newsSnapshotKey}:${context.portfolio_id}`;
    const request = ++generation.current;
    setBusy(true); setError(null);
    try {
      const result = await api<NewsSnapshot>(`/api/news/${refresh ? "refresh" : "analyze"}`, {revision: context.revision});
      if (request === generation.current && current.current?.revision === context.revision && current.current.portfolio_id === context.portfolio_id && current.current.portfolio_ready) {
        setSnapshot(result);
        setNow(Date.now());
        setRevisionCache(cacheKey, context.revision, result);
      }
    } catch (cause) {
      if (request === generation.current) setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      if (request === generation.current) setBusy(false);
    }
  }, []);
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), clockTickMs);
    return () => window.clearInterval(timer);
  }, []);
  useEffect(() => {
    if (bootstrapLoading || !session) return;
    let active = true;
    queueMicrotask(() => {
      if (!active) return;
      setError(null);
      setFilters(initialFilters); setLimit(15);
      const cacheKey = session.portfolio_id ? `${newsSnapshotKey}:${session.portfolio_id}` : null;
      const cached = session.portfolio_ready && cacheKey ? getRevisionCache<NewsSnapshot>(cacheKey, session.revision) : undefined;
      if (cached) {
        /* Same session revision and portfolio_id as the last visit: paint the cached sample at once; only “Atualizar notícias” asks the backend again. */
        setSnapshot(cached);
        setNow(Date.now());
        setBusy(false);
        return;
      }
      setSnapshot(null);
      if (session.portfolio_ready) { void execute(); }
      else if (session.restored) {
        const request = ++generation.current;
        setBusy(true);
        void api("/api/portfolio/restore", {target: "news", revision: session.revision}).then(async () => {
          if (request === generation.current) await refresh.current();
        }).catch(cause => {
          if (request === generation.current) setError(cause instanceof Error ? cause.message : String(cause));
        }).finally(() => { if (request === generation.current) setBusy(false); });
      } else setBusy(false);
    });
    return () => { active = false; generation.current += 1; };
  }, [bootstrapLoading, session?.revision, session?.portfolio_id, session?.portfolio_ready, session?.restored, execute, restoreKey]);

  const changeFilter = (key: keyof NewsFilters, value: string) => {
    setFilters(previous => ({...previous, [key]: value})); setLimit(15);
  };
  const clearFilters = () => { setFilters(initialFilters); setLimit(15); };
  /** The server figure is recoloured once per snapshot, so filters and pagination never remount the chart. */
  const chart = useMemo(() => snapshot ? sentimentFigure(snapshot.summary.chart) : null, [snapshot]);
  const articles = snapshot ? filterArticles(snapshot.articles, filters) : [];
  const visible = articles.slice(0, limit);
  const positive = articles.filter(article => article.sentiment === "Otimista").length;
  const negative = articles.filter(article => article.sentiment === "Pessimista").length;
  const failed = snapshot?.feeds.filter(feed => !feed.ok).map(feed => feed.ticker) ?? [];
  const coveredFeeds = snapshot?.feeds.filter(feed => !feed.modeled).length ?? 0;
  const allFailed = coveredFeeds > 0 && failed.length === coveredFeeds;
  const retryAt = snapshot?.model.retry_after ? snapshot.model.retry_after * 1000 : 0;
  const jevPaused = !!snapshot && snapshot.model.lexicon_count > 0 && retryAt > now;
  const stale = !!snapshot && now - Date.parse(snapshot.as_of) > staleAfterMs;
  const activeFilters = (["ticker", "sentiment", "intensity"] as const).filter(key => filters[key] !== initialFilters[key]);
  const examples = [["10:42", "Exemplo: manchete otimista sobre resultado trimestral", "positive"], ["09:15", "Exemplo: manchete neutra sobre agenda da empresa", "neutral"], ["08:03", "Exemplo: manchete pessimista sobre revisão de guidance", "negative"]] as const;
  if (bootstrapLoading || (busy && !session?.portfolio_ready)) return <div className="desk"><Loading>Recuperando a carteira…</Loading></div>;
  if (!session?.portfolio_ready) return <>
    {error && <Notice tone="negative">{error}</Notice>}
    <PortfolioRequired count={session?.selection.length ?? 0} feature="acompanhar as notícias dos ativos" allowSetup={!!session && !session.restored}>
      {error && session?.restored && <button type="button" onClick={() => setRestoreKey(key => key + 1)}>Tentar carregar novamente</button>}
      <Headlines />
      <details className="disclosure"><summary>Ver exemplo de lista de notícias</summary>
        <div className="example">{examples.map(([time, title, tone]) => <div className="feed-row is-example" key={time}><time>{time}</time><span className="feed-tickers">ABCD3</span><span className={`feed-tone is-${tone}`}>{tone === "positive" ? "Otimista" : tone === "negative" ? "Pessimista" : "Neutro"}</span><span className="feed-score">—</span><div className="feed-body"><h3>{title}</h3></div></div>)}
          <p>Cada notícia traz horário, ativos citados, avaliação do tom e link para a fonte.</p></div>
      </details>
    </PortfolioRequired>
  </>;
  return <div className="desk desk-split">
    <Pane icon="settings" title="Carteira acompanhada" className="pane-params" meta={snapshot ? `${snapshot.tickers.length} ativos` : undefined}>
      <div className="param-run"><button className="primary" onClick={() => void execute(true)} disabled={busy}><Icon name="refresh" />{busy ? "Atualizando…" : "Atualizar notícias"}</button></div>
      {snapshot && <>
        <div className="news-context-links">
          <a href="#feed-noticias">Ler notícias ↓</a>
          <Link href="/portfolio">Editar carteira →</Link>
        </div>
        <p className="param-hint">Amostra de {formatBrasilia(snapshot.as_of)} · {relativeAge(snapshot.as_of, now)}</p>
        <p className={`engine ${!snapshot.articles.length ? "is-none" : snapshot.model.lexicon_count ? "is-fallback" : ""}`}><span aria-hidden="true">●</span>{snapshot.articles.length ? engineSplit(snapshot.model, snapshot.articles.length) : "Sem notícias classificadas"}</p>
        <details className="disclosure"><summary>Ativos e pesos</summary><div>
          <ul className="weights" aria-label="Carteira e pesos">{snapshot.tickers.map((ticker, index) => <li key={ticker}><i className="swatch" style={{ background: tickerColor(index) }} aria-hidden="true" /><b>{ticker}</b><span className="weights-track" aria-hidden="true"><span style={{ width: `${Math.min(1, snapshot.weights[ticker]) * 100}%` }} /></span><span className="weights-value">{formatPercent(snapshot.weights[ticker], 1)}</span></li>)}</ul>
        </div></details>
        <details className="disclosure"><summary>Fontes e metodologia</summary><div>
          <p>Até {snapshot.max_per_ticker} notícias únicas mais recentes por ativo nos últimos {snapshot.window_days} dias, antes dos filtros: {snapshot.articles.length} artigos únicos · {snapshot.summary.observation_count} observações artigo-ativo. Feeds indisponíveis: {failed.join(", ") || "nenhum"}.</p>
          <p>A cobertura usa somente veículos financeiros curados via Google News. No Brasil: Valor Econômico, Brazil Journal, Bloomberg Línea, Estadão, Folha de S.Paulo, O Globo, Exame, NeoFeed e InfoMoney. Para ativos dos EUA/internacionais, publicadores financeiros globais em inglês: Reuters, Bloomberg, Financial Times, The Wall Street Journal, CNBC, MarketWatch e Barron&apos;s. Menções sem relação com as ações ou a atividade econômica da companhia são filtradas. Sem texto acessível usamos descrição RSS ou título. Importância é triagem por palavras-chave, não materialidade. Sem Jev, o léxico em português exige ao menos dois termos e notícias em inglês ficam marcadas como evidência limitada, fora da nota agregada.</p>
        </div></details>
      </>}
    </Pane>
    <div className="board">
      {error && <div className="span-12"><Notice tone="negative">{error} <button type="button" disabled={busy} onClick={() => void execute(true)}>Tentar novamente</button></Notice></div>}
      {snapshot && (failed.length > 0 || jevPaused || stale || snapshot.feeds.some(feed => feed.ok && !feed.recent_count)) && <div className="span-12 board-notes">
        {snapshot.feeds.map(feed => feed.modeled ? <Notice key={feed.ticker}>{feed.ticker}: exposição modelada, sem feed de notícias próprio.</Notice> : !feed.ok ? <Notice key={feed.ticker} tone="warning">Feed indisponível para {feed.ticker}; nenhum item foi usado na análise.</Notice> : !feed.recent_count ? <Notice key={feed.ticker}>Nenhuma notícia recente (7 dias) para {feed.ticker}.</Notice> : null)}
        {jevPaused && <Notice>Análise avançada indisponível; nova tentativa após {formatBrasilia(new Date(retryAt).toISOString(), false)}.</Notice>}
        {stale && <Notice tone="warning">Amostra com mais de 15 minutos. Use “Atualizar notícias” para buscar os feeds de novo.</Notice>}
        {failed.length > 0 && <Notice tone="warning">Alguns feeds falharam. <button onClick={() => void execute(true)} disabled={busy}>Tentar feeds novamente</button></Notice>}
      </div>}
      {busy && <Pane icon="headlines" title="Notícias da carteira" className="span-12"><ElapsedLoading>Buscando as notícias dos seus ativos e avaliando o tom de cada uma. Pode levar até um minuto.</ElapsedLoading></Pane>}
      {snapshot && <>
        <Pane icon="results" title="Tom da carteira" className="span-8" meta={snapshot.summary.label}>
          <Metrics size="lg" items={[
            {label: "Nota do tom (/100)", value: snapshot.summary.score100, status: snapshot.summary.status, unit: "integer", classification: snapshot.summary.label},
            {label: "Cobertura do peso", value: snapshot.summary.coverage, unit: "fraction", digits: 1},
            {label: "Otimistas", value: snapshot.summary.counts.positive, unit: "integer"},
            {label: "Neutras", value: snapshot.summary.counts.neutral, unit: "integer"},
            {label: "Pessimistas", value: snapshot.summary.counts.negative, unit: "integer"},
          ]} />
          <p className="pane-foot">{snapshot.summary.confidence ? <>Confiança da nota: {snapshot.summary.confidence}{snapshot.summary.confidence_reason ? ` — ${snapshot.summary.confidence_reason}` : ""}</> : "Confiança da nota indisponível"}</p>
          <ToneScale score={snapshot.summary.score100} counts={snapshot.summary.counts} />
          {snapshot.model.jev_count > 0 && snapshot.model.lexicon_count > 0 && <p className="pane-foot">A nota combina Jev e léxico, cujas escalas não são diretamente comparáveis.</p>}
          <p className="pane-foot">Escala 0–100 do tom textual, não previsão de retorno ou risco. Cobertura é disponibilidade de peso, não confiança. Ativos sem notícias ficam fora; sem peso coberto a nota é —, não 50. Contagens de artigos únicos antes dos filtros.</p>
        </Pane>
        <Pane title="Observações por ativo" className="span-4">
          {chart && <Chart figure={chart} title="Observações artigo-ativo por ativo" height={220} />}
          <details className="disclosure"><summary>Dados do gráfico</summary>
            <Table caption="Observações artigo-ativo por ativo" columns={[{key: "ticker", label: "Ativo"}, {key: "positive", label: "Otim.", unit: "integer"}, {key: "neutral", label: "Neutr.", unit: "integer"}, {key: "negative", label: "Pessim.", unit: "integer"}]} rows={snapshot.summary.distribution} />
          </details>
        </Pane>
        <Pane id="feed-noticias" icon="headlines" title="Feed de notícias" className="span-12" meta={<span role="status" aria-live="polite">{visible.length} de {articles.length} após filtros · {positive} {positive === 1 ? "otimista" : "otimistas"} · {articles.length - positive - negative} {articles.length - positive - negative === 1 ? "neutra" : "neutras"} · {negative} {negative === 1 ? "pessimista" : "pessimistas"}</span>} flush>
          <div className="news-filters">
            <h3>Filtrar notícias</h3>
            <div className="news-filter-fields">
              <label>Ativo<select value={filters.ticker} onChange={event => changeFilter("ticker", event.target.value)}><option value="Todos">Todos os ativos</option>{snapshot.tickers.map(ticker => <option key={ticker} value={ticker}>{ticker} ({snapshot.articles.filter(article => article.tickers.includes(ticker)).length})</option>)}</select></label>
              <label>Ordenar por<select value={filters.sort} onChange={event => changeFilter("sort", event.target.value)}>{sortModes.map(sort => <option key={sort}>{sort}</option>)}</select></label>
              <label>Sentimento<select value={filters.sentiment} onChange={event => changeFilter("sentiment", event.target.value)}><option>Todos</option><option value="Otimista">Otimistas</option><option value="Neutro">Neutras</option><option value="Pessimista">Pessimistas</option></select></label>
              <label>Intensidade<select value={filters.intensity} onChange={event => changeFilter("intensity", event.target.value)}><option>Todos</option>{intensityLevels.filter(level => level !== "Evidência limitada" || filters.intensity === level || snapshot.articles.some(article => !article.is_jev)).map(level => <option key={level}>{level}</option>)}</select></label>
            </div>
            {activeFilters.length > 0 && <div className="filter-chips" aria-label="Filtros ativos">
              {activeFilters.map(key => <button type="button" className="chip" key={key} aria-label={`Remover filtro ${filterNames[key]}: ${filters[key]}`} onClick={() => changeFilter(key, initialFilters[key])}>{filterNames[key]}: {filters[key]} <Icon name="close" size={14} /></button>)}
              <button type="button" onClick={clearFilters}>Limpar filtros</button>
            </div>}
            <p className="param-hint">A nota e os gráficos usam a amostra completa. Os filtros se aplicam à lista de notícias.</p>
          </div>
          {!articles.length && <Notice>{snapshot.articles.length ? <>Nenhuma notícia corresponde aos filtros atuais. <button type="button" onClick={clearFilters}>Limpar filtros</button></> : !coveredFeeds ? "A carteira contém apenas exposições modeladas, sem feed próprio." : allFailed ? "Feeds indisponíveis; não foi possível verificar notícias recentes." : "Nenhuma notícia recente encontrada nos feeds disponíveis."}</Notice>}
          {visible.length > 0 && <ul className="feed">{visible.map(article => <li key={article.id}><Article article={article} /></li>)}</ul>}
          {articles.length > limit ? <div className="feed-more"><button onClick={() => setLimit(previous => previous + 15)}>Ver mais {Math.min(15, articles.length - limit)} notícias ({articles.length - limit} restantes)</button></div> : articles.length > 15 ? <p className="pane-foot">Todas as {articles.length} notícias carregadas.</p> : null}
        </Pane>
        <Pane title="Tom por ativo" className="span-12" meta={`nota da carteira ${snapshot.summary.score100 === null ? "— (sem peso coberto)" : `${snapshot.summary.score100}/100`} · cobertura ${formatPercent(snapshot.summary.coverage, 1)} do peso`} flush>
          {!snapshot.articles.length && <Notice>{!coveredFeeds ? "A carteira contém apenas exposições modeladas, sem feed próprio." : allFailed ? "Feeds indisponíveis; não foi possível verificar notícias recentes." : failed.length ? "Nenhuma notícia recente nos feeds acessíveis; alguns feeds falharam." : "Nenhuma notícia recente retornada pelos feeds consultados."}</Notice>}
          <Table caption="Tom por ativo" sortable columns={[{key: "ticker", label: "Ativo"}, {key: "state", label: "Feed"}, {key: "count", label: "Artigos", unit: "integer"}, {key: "positive", label: "Otim. (+)", unit: "integer"}, {key: "neutral", label: "Neutr. (0)", unit: "integer"}, {key: "negative", label: "Pessim. (−)", unit: "integer"}, {key: "mean", label: "Média −1 a +1", unit: "number", digits: 2, plus: true}, {key: "covered_share", label: "% do peso coberto", unit: "fraction", digits: 1}, {key: "contribution", label: "Contribuição vs 50", unit: "number", digits: 2, plus: true}]}
            rows={snapshot.summary.tone} />
          <details className="disclosure flush-disclosure"><summary>Como são calculadas a nota e a cobertura</summary><div>
            <p>Cada notícia recebe score entre −1 e +1. Jev usa probabilidade POSITIVE − NEGATIVE, com as três probabilidades somando 100%. O léxico usa (termos positivos − negativos) / total de termos encontrados; sem termos, score 0. As duas rotas não são medidas diretamente comparáveis.</p>
            <p>Para cada ativo calculamos a média simples das notícias, incluindo artigos compartilhados. Score coberto = Σ(peso × média do ativo) / Σ(pesos dos ativos com notícias). Cada peso entra uma vez, independentemente do número de notícias. Contribuição = 50 × peso/peso coberto × média; nota = int(50 + soma das contribuições), de 0 a 100. Ativos sem notícias são excluídos, não tratados como neutros; sem peso coberto não há nota.</p>
            <p>Cobertura = peso dos ativos com notícias / peso total, não confiança. Contagens e notas usam os dez artigos únicos mais recentes por ativo nos últimos sete dias UTC, sem datas futuras, antes dos filtros e paginação. Google e acesso aos publicadores podem limitar os resultados. Importância é triagem por palavras-chave.</p>
            <p>Atualizar notícias limpa os caches compartilhados de RSS e extração para todos os visitantes e libera nova tentativa de carregar o modelo; preserva o modelo já carregado e o cache de sentimento de uma hora, inclusive fallback de falhas individuais. Sem modelo, novas tentativas ocorrem após cinco minutos ou atualização explícita.</p>
          </div></details>
        </Pane>
      </>}
    </div>
  </div>;
}
