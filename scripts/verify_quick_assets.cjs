// Uses external Playwright, like verify_ui.cjs. Run against a local B3Lab.
const assert = require("node:assert/strict");
const { chromium } = require(process.env.B3LAB_PLAYWRIGHT_MODULE || "playwright");
const baseUrl = process.argv[2] || "http://127.0.0.1:3000";

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.B3LAB_CHROMIUM });
  try {
    const page = await browser.newPage({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" });
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(baseUrl, { waitUntil: "domcontentloaded" });
    const table = page.getByRole("table", { name: "Ativos para análise rápida" });
    const firstAction = () => table.getByRole("button", { name: /^Analisar .* agora$/ }).first();
    await firstAction().waitFor();
    const checks = [];
    for (const width of [320, 390, 768, 1440]) {
      await page.setViewportSize({ width, height: 900 });
      const layout = await table.evaluate(el => {
        const scroller = el.parentElement;
        const action = el.querySelector(".row-btn");
        return { overflow: scroller.scrollWidth - scroller.clientWidth, actionHeight: action.getBoundingClientRect().height };
      });
      if (width <= 390) {
        checks.push([layout.overflow <= 1, `${width}px: tabela transborda ${layout.overflow}px`]);
        checks.push([layout.actionHeight >= 44, `${width}px: ação mede ${layout.actionHeight}px de altura`]);
      }
      console.log(`${width}px: ${JSON.stringify(layout)}`);
    }
    assert.equal(await table.getByRole("columnheader", { name: "Nome / Setor" }).isVisible(), true);
    await page.setViewportSize({ width: 390, height: 844 });
    const categories = page.getByRole("group", { name: "Classes de ativos em destaque" });
    await categories.getByRole("button", { name: "FIIs", exact: true }).click();
    assert.equal(await categories.getByRole("button", { name: "FIIs", exact: true }).getAttribute("aria-pressed"), "true");
    assert.notEqual(await firstAction().getAttribute("aria-label"), "Analisar WEGE3 agora");
    const menu = page.locator(".cmd-menu");
    await menu.click();
    await menu.press("Escape");
    checks.push([(await menu.getAttribute("aria-expanded")) === "false", "Escape no botão não fecha o menu"]);
    checks.push([await menu.evaluate(el => el === document.activeElement), "Escape deve preservar o foco no botão"]);
    if (process.env.B3LAB_UI_SCREENSHOT) await page.screenshot({ path: process.env.B3LAB_UI_SCREENSHOT });
    assert.deepEqual(errors, [], "Erros de JavaScript");
    assert.deepEqual(checks.filter(([passed]) => !passed).map(([, message]) => message), []);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
