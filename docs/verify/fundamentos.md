# Fundamentos

Fundamentos is the home page. The user selects up to 20 tickers (by search, quick picks, sectors, or favorites) and clicks `Analisar`. The page then shows sector identity, market data, financial indicators, debt health, a multiples comparison chart, Yahoo price-target consensus, and an analyst synthesis per company. The user can favorite tickers and export the raw fundamentals CSV.

## Sub-features

- `home-select` builds the selection via the `Qual ativo você quer analisar?` combobox (options are `[role=option]` buttons starting with the ticker; chips have `Remover <T>`) or the quick-list rows `Analisar <T> agora` shown while the selection is empty.
- `home-class` is one asset class shared by the quick-list tabs (`role=group` `Classes de ativos em destaque`: a `Mercado` switch showing `R$` | `US$` (accessible names `Brasil, em reais` | `Exterior, em dólares`), then only that market's tabs — Brasil: `Ações B3`, `FIIs`, `Títulos e RF`, `ETFs e BDRs`; Exterior: `Ações EUA`, `REITs`, `Outros`; pressed buttons have `aria-pressed=true`; switching market selects `Ações B3` or `Ações EUA`) and the `Mapa de calor` select `Classe`. Either control switches both, resets the map's `Setor` filter and collapses the quick list's `Ver mais`. The class survives a reload (`localStorage` `b3lab.heatmap.class`) and a selection: changing `Classe` while tickers are selected shows that tab once the selection is cleared. The switch and tabs share one row; the tabs size to their labels and scroll sideways if the pane is too narrow.
- `home-sectors` opens `Setores e favoritos` and uses the multi-select `Escolha um ou mais setores` or the sector buttons (`Bancos`, `Petróleo e Gás`, …). These auto-pick the most liquid tickers and show `Selecionamos os N ativos mais líquidos…`.
- `home-analyze` uses `Analisar` to show sections `Setor`, `Informações de Mercado`, `Indicadores Financeiros`, `Saúde Financeira`, `Preço-alvo e consenso`, and `Síntese do Analista`. With 2 or more tickers it also shows `Comparação Gráfica de Múltiplos`.
- `home-favorite` toggles `☆ Favoritar · <T>` / `★ Favoritado · <T>`. The ticker then appears under `Favoritos` with a `Remover <T> dos favoritos` button.
- `home-export` downloads the raw fundamentals CSV via `Exportar dados fundamentalistas (CSV bruto)`.
- `home-consensus` refreshes Yahoo targets only via `Atualizar consensos`.
- `home-source` runs `Atualizar dados Fundamentus`, which clears the Fundamentus cache and shows `Cache Fundamentus atualizado (…)`.
- `home-clear` empties the selection with `Limpar`.

## How to get to it (user POV)

- Click `Fundamentos` or the `B3Lab, página inicial` logo link in the sidebar.
- Click `Ver preço-alvo` on a selected Screener row. This replaces the selection with that ticker.
- Deep link `/?unavailable=<T>` shows the "fora da lista local B3" notice. It is reached from the Screener for unlisted tickers.

## Driving it with b3lab-verify

Preconditions:

- Baseline from `README.md` with an empty selection.
- Fundamentus and Yahoo Finance reachable.

- **Open page.** Run `$V browser open /` and `$V browser wait-text "Ações EUA"`. The quick-list class tabs and the `Mapa de calor` pane are visible.
- **Class, tab to map.** Run `$V browser click "FIIs"`. The `FIIs` tab is pressed, the quick list shows `HGLG11`, `KNRI11`, …, and `$V browser eval 'document.querySelector("select[aria-label=Classe]").value'` returns `fii`; the map meta reads `N fundos · M setores`.
- **Class, map to tab.** Run `$V browser select "Classe" "Ações EUA"`. The `Ações EUA` tab is pressed and the quick list shows `AAPL`, `MSFT`, …. The sector options and header counts come from the eligible catalog even while prices load.
- **Sector filter.** Run `$V browser select "Classe" "Ações B3"` then `$V browser click "Setor"` then `$V browser click "Energia Elétrica" --role option`. Check that `Tamanho` switches to `Igual`, the header counts just this sector, and the visible tickers match its catalog entries. Select `Liquidez 2m` and compare the combined block labels and supplementary list to the same entries. On a phone, check the complete sector list instead. Clearing the sector restores the previous overview size and leaves the analysis selection unchanged.
- **Sector without weights.** Switch to `Outros` and check that the filter resets. Choose `Moedas e Câmbio` then `Liquidez 2m`. The dollar ticker remains accessible in the list even without traded value. No other sectors appear.
- **Class persistence.** Reload with `$V browser open /`. Both controls come back on the last class.
- **Class through a selection.** Run `$V browser fill "Qual ativo você quer analisar?" PETR4`, `$V browser click PETR4 --role option --contains`, `$V browser select "Classe" "REITs"`, then `$V browser click "Remover PETR4" --contains`. The quick list returns on the pressed `REITs` tab (`O`, `PLD`, `AMT`, …).
- **Market tabs.** At 1440×1000, 1024×800, 800×900 and 375×812, no `.quick-cats button` truncates its label (`scrollWidth <= clientWidth`), including the bold pressed `ETFs e BDRs` at 1024 (320px pane); `.quick-classes` may scroll sideways but `.quick-cats` never overflows its pane.
- **Quick pick.** Run `$V browser click "WEGE3" --role button --contains`. The chip `WEGE3` and `1/20 ativos selecionados.` show, and so does the notice `Clique em Analisar para buscar os indicadores…`.
- **Search add.** Run `$V browser fill "Qual ativo você quer analisar?" ITUB4` and `$V browser press Enter`. The caption reads `2/20 ativos selecionados.`
- **Analyze.** Run `$V browser click "Analisar"` and `$V browser wait-text "Preço-alvo e consenso" --timeout 300`. Sections `Setor`, `Informações de Mercado`, `Comparação Gráfica de Múltiplos`, and `Síntese do Analista` show cards `WEGE3 · …` and `ITUB4 · …`. Capture `snapshot` + `screenshot --full` to `$EV/fundamentos/`.
- **Export.** Run `$V browser click "Exportar dados fundamentalistas (CSV bruto)" --download`. A CSV lands in `$EV/downloads/` with one row per analyzed ticker.
- **Favorite.** Run `$V browser click "☆ Favoritar · WEGE3"` then `$V browser wait-text "★ Favoritado · WEGE3"`. Second view: `$V db "select uid, ticker from watchlist"` lists `WEGE3`. `$V browser click "Setores e favoritos" --role summary` then shows `WEGE3` with `Remover WEGE3 dos favoritos`.
- **Sector auto-pick.** Run `$V browser click "Limpar"`, `$V browser click "Setores e favoritos" --role summary`, and `$V browser click "Bancos"`. The notice `Selecionamos os N ativos mais líquidos de M disponíveis…` shows and the chips are filled.

## Gotchas

- Changing the selection discards results immediately. `Analisar` must be clicked again; results never auto-refresh.
- Quick-pick and sector buttons render only while the selection is empty.
- Below 901px the `Mapa de calor` pane starts collapsed: `$V browser click "Mapa de calor" --contains` before addressing `Classe` or `Setor`.
- Fundamentos favorites and Screener favorites share the same `watchlist` table for the session.
- A ticker missing from Fundamentus shows a `Dados Fundamentus indisponíveis para …` warning. That is a source failure to report, not a pass.
- The selection is shared with Portfólio. Analyzing here does **not** load a portfolio.
