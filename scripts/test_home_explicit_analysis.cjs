// Deterministic browser regression test for B3Lab Início explicit analysis contract.
// Uses an external Playwright installation (no app dependency added):
//   B3LAB_PLAYWRIGHT_MODULE=/path/to/playwright node scripts/test_home_explicit_analysis.cjs [base-url]
// If no base-url is provided, starts `npm --prefix frontend run start` on a free local port.
const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const fs = require("node:fs/promises");
const net = require("node:net");
const path = require("node:path");
const { chromium } = require(process.env.B3LAB_PLAYWRIGHT_MODULE || "playwright");

const ROOT = path.resolve(__dirname, "..");
const SCREENSHOT_DIR = process.env.B3LAB_SCREENSHOT_DIR || "";

const UNIVERSE_STOCKS = [
  { ticker: "PETR4", company: "Petrobras PN", sector: "Petróleo, Gás e Biocombustíveis", asset_class: "acao_br", currency: "BRL", supports_shares: true },
  { ticker: "VALE3", company: "Vale ON", sector: "Mineração", asset_class: "acao_br", currency: "BRL", supports_shares: true },
  { ticker: "WEGE3", company: "WEG ON", sector: "Máquinas e Equipamentos", asset_class: "acao_br", currency: "BRL", supports_shares: true },
  { ticker: "ITUB4", company: "Itaú Unibanco PN", sector: "Intermediários Financeiros", asset_class: "acao_br", currency: "BRL", supports_shares: true },
  { ticker: "BBAS3", company: "Banco do Brasil ON", sector: "Intermediários Financeiros", asset_class: "acao_br", currency: "BRL", supports_shares: true },
  { ticker: "RENT3", company: "Localiza ON", sector: "Diversos", asset_class: "acao_br", currency: "BRL", supports_shares: true },
];

const LIQUIDITY = {
  PETR4: 1_800_000_000,
  VALE3: 1_500_000_000,
  ITUB4: 1_100_000_000,
  BBAS3: 900_000_000,
  WEGE3: 700_000_000,
  RENT3: 500_000_000,
};

function freePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.unref();
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      const port = typeof address === "object" && address ? address.port : 0;
      server.close(() => resolve(port));
    });
  });
}

async function waitForServer(url, timeoutMs = 30_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(url);
      if (response.ok) return;
    } catch {
      // Server still booting.
    }
    await new Promise(resolve => setTimeout(resolve, 150));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

function buildHomeResult(tickers, revision) {
  const byTicker = new Map(UNIVERSE_STOCKS.map(stock => [stock.ticker, stock]));
  return {
    id: `analysis-${revision}-${tickers.join("-")}`,
    revision,
    requested_tickers: [...tickers],
    missing_tickers: [],
    health_summary: "Endividamento e liquidez da empresa.",
    comparison_indicators: [
      { key: "pl", label: "P/L", unit: "multiple" },
      { key: "roe", label: "ROE", unit: "percent" },
      { key: "dy", label: "Dividend Yield", unit: "percent" },
    ],
    companies: tickers.map((ticker, idx) => {
      const meta = byTicker.get(ticker) ?? { company: ticker, sector: "Diversos" };
      const price = 30 + idx * 10;
      return {
        ticker,
        available: true,
        indicators_available: true,
        asset_class: "acao_br",
        source: "Fundamentus",
        fixed_income: null,
        identity: { company: meta.company, sector: meta.sector, subsector: meta.sector },
        market: {
          price,
          low_52w: price - 5,
          high_52w: price + 8,
          volume_2m: LIQUIDITY[ticker] ?? 100_000_000,
          market_cap: 100_000_000_000,
          last_quote_date: "2026-12-03",
          currency: "BRL",
          price_unit: "money",
          quote_pair: null,
          volume_24h: null,
          session_volume: null,
          volume_window: null,
          contract: null,
        },
        fund: null,
        treasury: null,
        history: null,
        indicators: { pl: 8.5 + idx, roe: 18.2, dy: 7.4 },
        indicator_available: { pl: true, roe: true, dy: true },
        metric_groups: {
          Valoração: [{ label: "P/L", value: 8.5 + idx, unit: "multiple", digits: 2, status: "neutral", classification: null }],
          Rentabilidade: [{ label: "ROE", value: 18.2, unit: "percent", digits: 2, status: "positive", classification: "Forte" }],
        },
        health: {
          metrics: [{ label: "Dív. Líquida/PL", value: 0.5, unit: "multiple", status: "positive" }],
          diagnostics: [{ status: "positive", text: "Dívida Líquida/PL de 0,50× é saudável" }],
        },
        synthesis: {
          sector: meta.sector,
          categorias: { Valuation: { percentil: 75, veredicto: "Favorável", indicadores_validos: 1 } },
          categorias_validas: 1,
          indicadores_validos: 1,
          favorable_categories: 1,
          details: [],
        },
      };
    }),
    consensus: {
      rows: tickers.map(ticker => ({
        ticker,
        company: byTicker.get(ticker)?.company ?? ticker,
        currency: "BRL",
        price: 35,
        target_low: 32,
        target_mean: 42,
        target_median: 42,
        target_high: 48,
        upside: 20,
        analyst_count: 8,
        recommendation: "Compra",
      })),
      failed_tickers: [],
      has_targets: true,
      source: "Yahoo Finance",
      institutions: [],
      has_institutional_targets: false,
      institutional_sources: [],
    },
  };
}

function deferred() {
  let resolve;
  const promise = new Promise(r => { resolve = r; });
  return { promise, resolve };
}

async function main() {
  let baseUrl = process.argv[2];
  let serverProc = null;

  if (!baseUrl) {
    const port = await freePort();
    baseUrl = `http://127.0.0.1:${port}`;
    serverProc = spawn("npm", ["--prefix", "frontend", "run", "start", "--", "--port", String(port)], {
      cwd: ROOT,
      env: { ...process.env, NEXT_TELEMETRY_DISABLED: "1" },
      stdio: ["ignore", "pipe", "pipe"],
    });
    await waitForServer(baseUrl);
  }

  const state = {
    selection: [],
    revision: 0,
    watchlist: [],
    savedAnalysis: null,
    analyzePosts: [],
    refreshPosts: 0,
    nextAnalyzeGate: null,
    failNextAnalyze: false,
  };

  if (SCREENSHOT_DIR) {
    await fs.mkdir(SCREENSHOT_DIR, { recursive: true });
  }
  async function snap(name) {
    if (!SCREENSHOT_DIR) return;
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, `${name}.png`), fullPage: false });
  }

  const browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: "reduce" });
  const page = await context.newPage();
  const pageErrors = [];
  page.on("pageerror", error => pageErrors.push(error.message));

  await page.route("**/api/**", async route => {
    const request = route.request();
    const url = new URL(request.url());
    const pathname = url.pathname;
    const method = request.method();

    const json = (body, status = 200) =>
      route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });

    if (pathname === "/api/session" && method === "GET") {
      return json({
        selection: state.selection,
        revision: state.revision,
        watchlist: state.watchlist,
        portfolio_ready: false,
        simulation_ready: false,
        restored: false,
        restoration: null,
      });
    }
    if (pathname === "/api/session/selection" && method === "PUT") {
      const body = request.postDataJSON();
      if (body.revision !== state.revision) {
        return json({ detail: "Revisão desatualizada." }, 409);
      }
      state.selection = [...body.tickers];
      state.revision += 1;
      state.savedAnalysis = null;
      return json({
        selection: state.selection,
        revision: state.revision,
        watchlist: state.watchlist,
        portfolio_ready: false,
        simulation_ready: false,
        restored: false,
        restoration: null,
      });
    }
    if (pathname.startsWith("/api/watchlist/")) {
      const ticker = decodeURIComponent(pathname.slice("/api/watchlist/".length));
      if (method === "PUT" && !state.watchlist.includes(ticker)) state.watchlist.push(ticker);
      if (method === "DELETE") state.watchlist = state.watchlist.filter(item => item !== ticker);
      return json({ watchlist: state.watchlist });
    }
    if (pathname === "/api/universe" && method === "GET") {
      return json({
        source: "multi_asset_catalog",
        stocks: UNIVERSE_STOCKS,
        sectors: [...new Set(UNIVERSE_STOCKS.map(s => s.sector))].sort(),
        asset_classes: ["acao_br"],
        selection_limit: 20,
        sector_autopick_limit: 8,
      });
    }
    if (pathname === "/api/universe/liquidity" && method === "GET") {
      return json({ source: "Fundamentus", fetched_at: "2026-12-04T12:00:00+00:00", liquidity: LIQUIDITY });
    }
    if (pathname === "/api/universe/changes" && method === "GET") {
      const changes = Object.fromEntries(UNIVERSE_STOCKS.map((s, i) => [s.ticker, { day: (i % 2 === 0 ? 0.015 : -0.012), week: 0.02 }]));
      return json({ source: "Yahoo Finance", unit: "fraction", session: "2026-12-03", fetched_at: "2026-12-04T12:00:00+00:00", changes });
    }
    if (pathname === "/api/universe/search" && method === "GET") {
      const q = (url.searchParams.get("q") || "").toUpperCase();
      const items = UNIVERSE_STOCKS.filter(s => s.ticker.includes(q) || s.company.toUpperCase().includes(q));
      return json({ items, query: q });
    }
    if (pathname === "/api/universe/suggestions" && method === "POST") {
      const body = request.postDataJSON();
      const sectors = body.sectors || [];
      const matching = UNIVERSE_STOCKS.filter(s => !sectors.length || sectors.includes(s.sector)).map(s => s.ticker);
      return json({ tickers: matching, count: matching.length, autopick: matching.slice(0, 8), source: "Fundamentus" });
    }
    if (pathname === "/api/market/strip" && method === "GET") {
      return json({
        items: [
          { key: "ibov", group: "market", label: "IBOV", symbol: "^BVSP", value: 130000, unit: "number", currency: null, digits: 0, change: 0.005, change_unit: "fraction", change_note: null, note: null, as_of: "2026-12-03", source: "Yahoo Finance" },
        ],
        missing: [],
        updated_at: "2026-12-04T12:00:00+00:00",
      });
    }
    if (pathname === "/api/market/quotes" && method === "GET") {
      const quotes = Object.fromEntries(UNIVERSE_STOCKS.map((s, i) => [s.ticker, { price: 30 + i * 5, change: 0.01, currency: "BRL", digits: 2, as_of: "2026-12-03", source: "Yahoo Finance", unit: "money", change_unit: "fraction" }]));
      return json({ quotes, unquoted: [] });
    }
    if (pathname === "/api/market/news" || pathname === "/api/news/market") {
      return json({ articles: [], window_hours: 24, fetched_at: "2026-12-04T12:00:00+00:00" });
    }
    if (pathname === "/api/home/current" && method === "GET") {
      const saved = state.savedAnalysis;
      if (saved && saved.revision === state.revision && saved.requested_tickers.join(",") === state.selection.join(",")) {
        return json(saved);
      }
      return json(null);
    }
    if (pathname === "/api/home/analyze" && method === "POST") {
      const body = request.postDataJSON();
      state.analyzePosts.push({ tickers: [...body.tickers], revision: body.revision });
      const gate = state.nextAnalyzeGate;
      state.nextAnalyzeGate = null;
      if (gate) await gate.promise;
      if (state.failNextAnalyze) {
        state.failNextAnalyze = false;
        return json({ detail: "Fonte temporariamente indisponível para teste." }, 503);
      }
      if (body.revision !== state.revision || body.tickers.join(",") !== state.selection.join(",")) {
        return json({ detail: "A seleção mudou; clique em Analisar novamente." }, 409);
      }
      const result = buildHomeResult(body.tickers, body.revision);
      state.savedAnalysis = result;
      return json(result);
    }
    if (pathname === "/api/fundamentus/refresh" && method === "POST") {
      state.refreshPosts += 1;
      return json({ removed: 1, scope: "global Fundamentus; consenso Yahoo não alterado" });
    }
    if (pathname === "/api/screener/config" && method === "GET") {
      return json({
        asset_classes: [{ key: "b3", label: "Ações B3 (Fundamentus)", fields: ["pl", "roe", "dy", "liq2m"] }],
        presets: [{ name: "Padrão", description: "Filtro padrão", criteria: { liq2m_enabled: false } }],
        sorts: [{ field: "liq2m", direction: "desc", label: "Liquidez (maior primeiro)" }],
        columns: [
          { key: "pl", label: "P/L", unit: "multiple", digits: 2, help: "P/L" },
          { key: "liq2m", label: "Liq. 2m", unit: "money", digits: 0, help: "Liquidez" },
        ],
      });
    }
    if (pathname === "/api/screener/query" && method === "POST") {
      return json({
        id: "scr-1",
        matched_count: 2,
        total_count: 6,
        metrics: { mean_dy: 7.0, mean_roe: 18.0 },
        fetched_at: "2026-12-04T12:00:00+00:00",
        age_minutes: 1,
        source: "Fundamentus",
        unavailable_indicators: [],
        default_columns: ["pl", "liq2m"],
        available_columns: [
          { key: "pl", label: "P/L", unit: "multiple", digits: 2, help: "P/L" },
          { key: "liq2m", label: "Liq. 2m", unit: "money", digits: 0, help: "Liquidez" },
        ],
        rows: [
          { ticker: "ITUB4", pl: 8.5, liq2m: 1_100_000_000, source: "Fundamentus", quote_date: "2026-12-03" },
          { ticker: "BBAS3", pl: 5.2, liq2m: 900_000_000, source: "Fundamentus", quote_date: "2026-12-03" },
        ],
      });
    }
    return json({ detail: `Unhandled mock route: ${method} ${pathname}` }, 404);
  });

  try {
    // 1. Initial empty state
    await page.goto(baseUrl, { waitUntil: "networkidle" });
    await page.getByRole("heading", { name: "Análise de ativos" }).waitFor();
    assert.equal(await page.locator(".monitor-start button.primary").count(), 0, "No primary CTA when selection is empty");
    assert.equal(await page.getByLabel("Selecionar ativos").count(), 1, "StockPicker label says Selecionar ativos");
    assert.equal(await page.locator(".monitor-cue.is-empty .monitor-cue-state", { hasText: "Seleção vazia" }).count(), 1, "Empty cue state visible");
    assert.equal(await page.getByRole("heading", { name: "Ativos para seleção rápida" }).count(), 1, "Quick list heading says seleção rápida");
    assert.equal(await page.getByRole("button", { name: "Selecionar PETR4" }).count(), 1, "Quick row aria-label says Selecionar PETR4");
    assert.equal(await page.locator(".quick-action").first().textContent(), "+ Selecionar", "Quick row shows + Selecionar without hover");
    assert.equal(await page.locator(".map-help", { hasText: "Escolha uma ação no mapa para selecioná-la." }).count(), 1, "Map help promises selection only");
    assert.equal(state.analyzePosts.length, 0, "0 analysis POSTs on initial load");
    await snap("home-desktop-empty");
    console.log("ok   1. empty initial state, cue, and labels");

    // 2. First selection via keyboard in Search Picker -> 0 POSTs, no auto-scroll, focus preserved, Tab reaches CTA
    const scrollBefore = await page.evaluate(() => window.scrollY);
    const picker = page.getByLabel("Selecionar ativos");
    await picker.focus();
    await picker.fill("PETR4");
    const petrOption = page.getByRole("option", { name: /PETR4/ });
    await petrOption.waitFor();
    assert.equal((await petrOption.locator(".stock-picker-action").textContent())?.trim(), "+ Selecionar", "First picker option action says + Selecionar");
    await picker.press("ArrowDown");
    await picker.press("Enter");
    await page.getByRole("button", { name: "Analisar PETR4", exact: true }).waitFor();
    await page.waitForTimeout(250);
    assert.equal(state.analyzePosts.length, 0, "0 analysis POSTs after first ticker selection");
    assert.equal(await page.evaluate(() => window.scrollY), scrollBefore, "No auto-scroll on first selection");
    assert.equal(await page.evaluate(() => document.activeElement?.getAttribute("role")), "combobox", "Focus remains in picker after keyboard selection");
    assert.equal(await page.getByRole("tablist", { name: "Seções da análise" }).count(), 0, "No results rendered before manual CTA click");
    assert.equal(await page.locator(".monitor-cue.is-pending .monitor-cue-state", { hasText: "Pronto para analisar" }).count(), 1, "Ready-to-analyze cue visible");
    assert.equal(await page.locator(".row-tool-remove", { hasText: "Remover" }).count(), 1, "Visible Remover affordance without hover");
    assert.equal(await page.getByLabel("Adicionar ativos").count(), 1, "Picker label switches to Adicionar ativos");
    await page.keyboard.press("Escape");
    await page.keyboard.press("Tab");
    assert.equal(await page.evaluate(() => document.activeElement?.textContent?.trim()), "Analisar PETR4", "Escape then Tab moves directly from picker to primary CTA");
    await snap("home-desktop-ready");
    console.log("ok   2. keyboard selection triggers 0 POSTs, keeps focus, Tab reaches primary CTA");

    // 3. Failed analysis -> retry state, then manual CTA click + duplicate click prevention
    state.failNextAnalyze = true;
    await page.getByRole("button", { name: "Analisar PETR4", exact: true }).click();
    await page.locator(".monitor-cue.is-error .monitor-cue-state", { hasText: "Falha na análise" }).waitFor();
    assert.equal(await page.getByRole("button", { name: "Tentar novamente", exact: true }).count(), 1, "Retry button shown on failure");
    assert.equal(state.analyzePosts.length, 1, "Failed attempt recorded as 1 POST");

    const firstGate = deferred();
    state.nextAnalyzeGate = firstGate;
    const cta = page.getByRole("button", { name: "Analisar PETR4", exact: true });
    await cta.evaluate(button => {
      button.click();
      button.click();
    });
    await page.getByRole("button", { name: "Analisando…" }).waitFor();
    assert.equal(await page.locator(".monitor-cue.is-busy .monitor-cue-state", { hasText: "Analisando" }).count(), 1, "Busy cue visible while loading");
    assert.equal(state.analyzePosts.length, 2, "Duplicate click produced only 1 additional analysis POST");
    firstGate.resolve();
    await page.getByRole("tablist", { name: "Seções da análise" }).waitFor();
    await page.getByRole("button", { name: "Atualizar análise", exact: true }).waitFor();
    assert.equal(await page.locator(".monitor-cue.is-ready .monitor-cue-state", { hasText: "Análise atualizada" }).count(), 1, "Current-result cue visible");
    await snap("home-desktop-result");
    console.log("ok   3. failure/retry state, manual CTA click, and duplicate-click guard");

    // 4. Reload restores saved matching analysis without a fresh POST
    await page.reload({ waitUntil: "networkidle" });
    await page.getByRole("tablist", { name: "Seções da análise" }).waitFor();
    await page.waitForTimeout(250);
    assert.equal(state.analyzePosts.length, 2, "Reload restored saved analysis with 0 fresh POSTs");
    console.log("ok   4. reload restores saved analysis without a fresh POST");

    // 5. Adding a second ticker triggers 0 POSTs and hides stale result
    const addPicker = page.getByLabel("Adicionar ativos");
    await addPicker.click();
    await addPicker.fill("VALE3");
    const valeOption = page.getByRole("option", { name: /VALE3/ });
    await valeOption.waitFor();
    assert.equal((await valeOption.locator(".stock-picker-action").textContent())?.trim(), "+ Adicionar", "Subsequent picker option action says + Adicionar");
    await valeOption.click();
    await page.getByRole("button", { name: "Comparar 2 ativos", exact: true }).waitFor();
    await page.waitForTimeout(250);
    assert.equal(state.analyzePosts.length, 2, "Adding second ticker triggers 0 analysis POSTs");
    assert.equal(await page.getByRole("tablist", { name: "Seções da análise" }).count(), 0, "Stale result hidden after adding ticker");
    assert.equal(await page.locator(".monitor-cue.is-stale .monitor-cue-state", { hasText: "Seleção alterada" }).count(), 1, "Selection-changed cue visible");
    await snap("home-desktop-stale");
    console.log("ok   5. add second ticker triggers 0 POSTs, hides stale result, shows stale cue");

    // 6. Removing tickers triggers 0 POSTs; empty hides CTA
    await page.locator(".pane-monitor").getByRole("button", { name: "Remover VALE3", exact: true }).click();
    await page.getByRole("button", { name: "Analisar PETR4", exact: true }).waitFor();
    assert.equal(state.analyzePosts.length, 2, "Removing ticker triggers 0 analysis POSTs");
    assert.equal(await page.getByRole("tablist", { name: "Seções da análise" }).count(), 0, "Result stays hidden after removal");

    // Mark PETR4 as favorite before removing so we can test Favorite selection next
    await page.locator(".pane-monitor").getByRole("button", { name: "Adicionar PETR4 aos favoritos", exact: true }).click();
    await page.locator(".fav-list .sel-badge", { hasText: "Na seleção" }).waitFor();
    await page.locator(".pane-monitor").getByRole("button", { name: "Remover PETR4", exact: true }).click();
    await page.getByRole("heading", { name: "Ativos para seleção rápida" }).waitFor();
    assert.equal(await page.locator(".monitor-start button.primary").count(), 0, "Primary CTA hidden when selection returns to empty");
    assert.equal(state.analyzePosts.length, 2, "Emptying selection triggers 0 analysis POSTs");
    console.log("ok   6. removing tickers triggers 0 POSTs and hides CTA when empty");

    // 7. Quick-list row selection -> 0 POSTs, no auto-scroll
    await page.getByRole("button", { name: "Selecionar WEGE3", exact: true }).click();
    await page.getByRole("button", { name: "Analisar WEGE3", exact: true }).waitFor();
    await page.waitForTimeout(250);
    assert.equal(state.analyzePosts.length, 2, "Quick-list row click triggers 0 analysis POSTs");
    await page.locator(".pane-monitor").getByRole("button", { name: "Remover WEGE3", exact: true }).click();
    await page.getByRole("heading", { name: "Ativos para seleção rápida" }).waitFor();
    console.log("ok   7. quick-list row selection triggers 0 POSTs");

    // 8. Favorite selection -> labeled + Selecionar when empty, 0 POSTs
    const favButton = page.locator(".fav-list").getByRole("button", { name: "Selecionar PETR4", exact: true });
    assert.equal(await favButton.textContent(), "+ Selecionar", "Favorite button says + Selecionar when empty");
    await favButton.click();
    await page.getByRole("button", { name: "Analisar PETR4", exact: true }).waitFor();
    await page.waitForTimeout(250);
    assert.equal(state.analyzePosts.length, 2, "Favorite click triggers 0 analysis POSTs");
    await page.locator(".pane-monitor").getByRole("button", { name: "Remover PETR4", exact: true }).click();
    await page.getByRole("heading", { name: "Ativos para seleção rápida" }).waitFor();
    console.log("ok   8. favorite selection triggers 0 POSTs");

    // 9. Sector map block click (non-color selected check) + bulk pick + undo -> 0 POSTs
    const mapBlock = page.locator('.hm-block[data-ticker="VALE3"]');
    await mapBlock.waitFor();
    const mapLabel = await mapBlock.getAttribute("aria-label");
    assert.ok(mapLabel && mapLabel.startsWith("Selecionar:"), `Map block aria-label should start with Selecionar:, got ${mapLabel}`);
    await mapBlock.click();
    await page.getByRole("button", { name: "Analisar VALE3", exact: true }).waitFor();
    assert.equal(await mapBlock.getAttribute("aria-pressed"), "true", "Selected map block sets aria-pressed=true");
    assert.equal(await mapBlock.locator(".hm-check").textContent(), "✓", "Selected map block shows non-color check mark");
    await page.waitForTimeout(250);
    assert.equal(state.analyzePosts.length, 2, "Sector map block click triggers 0 analysis POSTs");

    await page.locator(".pane-sectors select[aria-label='Setor']").selectOption("Intermediários Financeiros");
    await page.getByRole("button", { name: "Trocar seleção pelas mais líquidas", exact: true }).click();
    await page.getByRole("button", { name: "Comparar 2 ativos", exact: true }).waitFor();
    await page.waitForTimeout(250);
    assert.equal(state.analyzePosts.length, 2, "Sector bulk pick triggers 0 analysis POSTs");

    await page.locator(".pane-sectors").getByRole("button", { name: "Desfazer", exact: true }).click();
    await page.getByRole("button", { name: "Analisar VALE3", exact: true }).waitFor();
    await page.waitForTimeout(250);
    assert.equal(state.analyzePosts.length, 2, "Sector undo triggers 0 analysis POSTs");
    console.log("ok   9. sector map click (with ✓ affordance), bulk pick, and undo trigger 0 POSTs");

    // 10. In-flight stale response guard: edit selection mid-analysis, old response must not render
    const staleGate = deferred();
    state.nextAnalyzeGate = staleGate;
    await page.getByRole("button", { name: "Analisar VALE3", exact: true }).click();
    await page.getByRole("button", { name: "Analisando…" }).waitFor();
    assert.equal(state.analyzePosts.length, 3, "Manual analysis POST started");
    await page.locator(".cmd-count").click();
    await page.locator(".tray").getByRole("button", { name: "Remover VALE3", exact: true }).click();
    await page.getByRole("heading", { name: "Ativos para seleção rápida" }).waitFor();
    staleGate.resolve();
    await page.waitForTimeout(250);
    assert.equal(await page.getByRole("tablist", { name: "Seções da análise" }).count(), 0, "Stale in-flight response was not rendered");
    console.log("ok  10. stale in-flight analysis response ignored after selection change");

    // 11. Explicit cross-page Screener Analisar handoff (both row button and Analisar seleção link) preserved
    await page.goto(new URL("/screener", baseUrl).href, { waitUntil: "networkidle" });
    const screenerAnalyze = page.getByRole("button", { name: "Analisar ITUB4", exact: true });
    await screenerAnalyze.waitFor();
    await screenerAnalyze.click();
    await page.waitForURL(url => url.pathname === "/");
    await page.getByRole("tablist", { name: "Seções da análise" }).waitFor();
    assert.equal(state.analyzePosts.length, 4, "Explicit Screener row Analisar handoff triggered 1 analysis POST");
    assert.equal(new URL(page.url()).searchParams.get("analisar"), null, "analisar query param stripped from URL");

    await page.reload({ waitUntil: "networkidle" });
    await page.getByRole("tablist", { name: "Seções da análise" }).waitFor();
    assert.equal(state.analyzePosts.length, 4, "Reload after handoff restored saved analysis with 0 new POSTs");

    // Test Screener "Analisar seleção →" link handoff
    await page.goto(new URL("/screener", baseUrl).href, { waitUntil: "networkidle" });
    await page.getByRole("button", { name: /Selecionar linha de BBAS3/ }).click();
    await page.getByRole("button", { name: "Adicionar à seleção", exact: true }).click();
    await page.getByRole("link", { name: "Analisar seleção →" }).click();
    await page.waitForURL(url => url.pathname === "/");
    await page.getByRole("tablist", { name: "Seções da análise" }).waitFor();
    assert.equal(state.analyzePosts.length, 5, "Explicit Screener Analisar seleção link triggered 1 analysis POST");
    console.log("ok  11. explicit Screener Analisar row and Analisar seleção link handoffs preserved");

    // 12. Ordinary navigation from Screener after selection-only edit does NOT auto-analyze
    await page.goto(new URL("/screener", baseUrl).href, { waitUntil: "networkidle" });
    await page.getByRole("button", { name: /Selecionar linha de ITUB4/ }).click();
    await page.getByRole("button", { name: "Manter só ITUB4 na seleção", exact: true }).click();
    await page.locator(".scr-undo").waitFor();
    await page.locator('nav a[href="/"]').click();
    await page.waitForURL(url => url.pathname === "/");
    await page.getByRole("button", { name: "Analisar ITUB4", exact: true }).waitFor();
    await page.waitForTimeout(250);
    assert.equal(state.analyzePosts.length, 5, "Ordinary navigation to Início triggered 0 analysis POSTs");
    assert.equal(await page.getByRole("tablist", { name: "Seções da análise" }).count(), 0, "Stale result hidden after selection change");
    console.log("ok  12. ordinary navigation to Início triggers 0 POSTs");

    // 13. 390px mobile viewport layout, CTA height >= 44px, no horizontal overflow
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(150);
    const mobileMetrics = await page.evaluate(() => {
      const ctaButton = document.querySelector(".monitor-cta");
      const rect = ctaButton ? ctaButton.getBoundingClientRect() : null;
      return {
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
        ctaHeight: rect ? Math.round(rect.height) : 0,
        ctaWidth: rect ? Math.round(rect.width) : 0,
      };
    });
    assert.ok(mobileMetrics.scrollWidth <= mobileMetrics.innerWidth, `No horizontal overflow at 390px (scrollWidth=${mobileMetrics.scrollWidth}, innerWidth=${mobileMetrics.innerWidth})`);
    assert.ok(mobileMetrics.ctaHeight >= 44, `Primary CTA height >= 44px at 390px (got ${mobileMetrics.ctaHeight}px)`);
    await snap("home-mobile-390-ready");
    console.log(`ok  13. 390px mobile check passed (${JSON.stringify(mobileMetrics)})`);

    assert.deepEqual(pageErrors, [], "No uncaught browser exceptions");
    console.log("PASS all 13 explicit-analysis UX & regression checks");
  } finally {
    await browser.close();
    if (serverProc) {
      serverProc.kill("SIGTERM");
    }
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
