// Use the same external Playwright installation as verify_ui.cjs.
// B3LAB_UI_ANALYSES=1 additionally exercises real provider analyses and CSV downloads.
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const { chromium } = require(process.env.B3LAB_PLAYWRIGHT_MODULE || "playwright");
const baseURL = process.argv[2] || "http://localhost:3000";
const designs = ["atlas", "caderno"];

async function select(page, ticker) {
  const input = page.locator(".stock-picker").getByRole("combobox");
  await input.fill(ticker);
  await page.locator('.stock-picker [role="listbox"]:not([aria-busy="true"])')
    .getByRole("option").filter({ hasText: ticker }).first().waitFor();
  await input.press("Enter");
  await input.press("Escape");
  await page.locator(".monitor").getByRole("button", { name: `Remover ${ticker}`, exact: true }).waitFor();
}

async function checkWidths(page, design) {
  for (const width of [375, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 940 });
    await page.evaluate(() => document.fonts.ready);
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width, design);
    if (width === 375) {
      const menu = page.getByRole("button", { name: "Menu", exact: true });
      await menu.click();
      await page.getByRole("navigation", { name: "Páginas do B3Lab" }).waitFor();
      const close = page.getByRole("button", { name: "Fechar", exact: true });
      const button = await close.boundingBox();
      const drawer = await page.locator(".cmd-drawer").boundingBox();
      assert.ok(drawer.y >= button.y + button.height - 1, "Menu must leave the close button exposed");
      await close.click();
      await menu.click();
      await page.keyboard.press("Escape");
      await menu.waitFor();
    }
  }
}

async function checkInspector(page) {
  const stock = page.locator('.hm-block[data-ticker="PETR4"]');
  await stock.press("Enter");
  const sector = await stock.getAttribute("data-sector");
  await page.getByRole("button", { name: "Desafixar PETR4" }).waitFor();
  assert.equal(await page.locator(".monitor.is-quick").count(), 1, "Inspection must leave the selection empty");

  await page.setViewportSize({ width: 375, height: 812 });
  await page.getByRole("navigation", { name: "Setores do mapa" }).waitFor();
  assert.equal(await page.getByRole("dialog").count(), 0, "Resizing must not open the detail sheet");
  const filter = page.getByRole("combobox", { name: "Setor", exact: true });
  await filter.selectOption(sector);
  await page.locator(".sector-stock").filter({ hasText: "PETR4" }).click();
  const sheet = page.getByRole("dialog", { name: "PETR4" });
  await sheet.waitFor();
  await page.keyboard.press("Escape");
  await sheet.waitFor({ state: "hidden" });
  assert.equal(await filter.inputValue(), sector);
  await page.setViewportSize({ width: 1440, height: 940 });
  await page.getByRole("button", { name: "Desafixar PETR4" }).waitFor();
}

async function checkClassSwitch(page, design) {
  const map = page.locator(".pane-sectors");
  const assetClass = map.getByRole("combobox", { name: "Classe", exact: true });
  await page.route("**/api/universe/changes?asset_class=fii", route =>
    route.fulfill({ status: 503, json: {} }), { times: 1 });
  await assetClass.selectOption("fii");
  await map.getByText(/FIIs indisponíveis no momento/).waitFor();
  assert.equal(await map.locator(".hm-block").count(), 0);
  assert.equal(await map.getByRole("combobox", { name: "Setor", exact: true }).inputValue(), "");

  // Exercise quote currency and an absent weekly return even if the live feed is rate-limited.
  await page.route("**/api/universe/changes?asset_class=acao_us", route => route.fulfill({
    json: {
      source: "Teste", unit: "fraction", asset_class: "acao_us", session: null,
      fetched_at: new Date().toISOString(), changes: { AAPL: { day: 0.01, week: null } },
      liquidity: { AAPL: 2500000 }, currency: { AAPL: "USD" },
    },
  }), { times: 1 });
  await assetClass.selectOption("acao_us");
  const block = map.locator('.hm-block[data-ticker="AAPL"]');
  assert.match(await block.getAttribute("aria-label"), /Valor negociado 2m US\$/);
  if (design === "atlas") {
    await block.press("Enter");
    const figures = await map.locator(".atlas-figures").innerText();
    assert.match(figures, /US\$/);
    assert.match(figures, /sem dado/);
  }
  await assetClass.selectOption("acao_br");
  await map.locator('.hm-block[data-ticker="PETR4"]').waitFor();
  assert.equal(await map.getByRole("button", { name: /^Desafixar / }).count(), 0);
}

async function checkAnalysis(page, design) {
  // Only fail the initial request. The retry, results and download use the real backend.
  await page.route("**/api/home/analyze", route => route.fulfill({ status: 503, json: {} }), { times: 1 });
  await select(page, "WEGE3");
  await page.locator(".home-result").getByRole("button", { name: "Tentar novamente" }).click();
  await page.getByRole("tablist", { name: "Seções da análise" }).waitFor();
  await page.locator(".monitor").getByRole("button", { name: "Adicionar WEGE3 aos favoritos" }).click();
  await page.locator(".fav-list").getByText("WEGE3").waitFor();
  await select(page, "PETR4");
  await page.getByText("Seleção alterada · resultado anterior abaixo.").waitFor();
  await page.getByRole("button", { name: "Comparar 2 ativos" }).click();
  await page.getByRole("tab", { name: "Comparação" }).click();
  await checkWidths(page, design);
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "CSV", exact: true }).click();
  const file = await download;
  const csv = await fs.readFile(await file.path(), "utf8");
  for (const ticker of ["WEGE3", "PETR4"]) assert.ok(csv.includes(ticker), ticker);
}

async function main() {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ baseURL, reducedMotion: "reduce" });
    page.setDefaultTimeout(30000);
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const chooser = page.getByRole("navigation", { name: "Protótipos da página inicial" });
    for (const url of ["/", "/?preview=unknown"]) {
      await page.goto(url);
      await page.locator(".desk-home").waitFor();
      assert.equal(await chooser.count(), 0);
    }
    await page.goto("/?preview=atlas");
    for (const design of designs) {
      await chooser.locator(`a[href="/?preview=${design}"]`).click();
      await page.locator(`[data-preview="${design}"] .pane-monitor`).waitFor();
      assert.equal(await page.locator(".pane-monitor").count(), 1);
      await checkWidths(page, design);
      console.log(design, "ok");
    }
    await chooser.getByRole("link", { name: "Original" }).click();
    await page.locator(".desk-home").waitFor();
    assert.equal(await chooser.count(), 0);
    if (process.env.B3LAB_UI_ANALYSES === "1") {
      for (const design of designs) {
        const trial = await browser.newPage({ baseURL, reducedMotion: "reduce" });
        trial.setDefaultTimeout(90000);
        trial.on("pageerror", error => errors.push(error.message));
        await trial.goto(`/?preview=${design}`);
        if (design === "atlas") await checkInspector(trial);
        await checkClassSwitch(trial, design);
        await checkAnalysis(trial, design);
        for (const next of designs) {
          await trial.locator(`.preview-switch a[href="/?preview=${next}"]`).click();
          await trial.locator(`[data-preview="${next}"] .fav-list`).getByText("WEGE3").waitFor();
          await trial.getByRole("tab", { name: "Comparação" }).waitFor();
        }
        await trial.close();
        console.log(design, "analysis, CSV and preview switching ok");
      }
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
