# Notícias

Notícias fetches Google News RSS for each ticker in the selection (last 7 days, up to 10 unique items per ticker). It classifies each article with Jev, or with a clearly labelled lexical fallback, and shows a weight-based tone score (0–100), coverage, per-ticker tone, and a filterable, paginated article feed.

## Sub-features

- `news-selection` shows market headlines and the asset picker with an empty selection.
- `news-analyze` runs automatically when the page opens with selected assets and shows `Tom da seleção`.
- `news-engine` shows the badge `Jev disponível` or `PLN Léxico (fallback)`. Each article's `Detalhes do algoritmo PLN (…)` names its engine.
- `news-filters` covers `Filtrar por ativo`, `Ordenar por`, `Filtrar por sentimento`, and `Filtrar por intensidade`. They do not change the score.
- `news-paging` uses `Ver mais N notícias (M restantes)`.
- `news-refresh` uses `Atualizar notícias`, which clears the shared RSS caches and reclassifies.

## How to get to it (user POV)

- Click `Notícias` in the sidebar nav.
- Click `Abrir Notícias` in the Simulação analyst synthesis.

## Driving it with b3lab-verify

Preconditions:

- Start from the baseline in `README.md` with an empty selection.
- Google News reachable. `TYPESAFE_API_KEY` must be set for Jev; without it the lexical fallback is used.

- **Selection.** Open `/noticias` and choose PETR4 in `Adicionar ativos` without visiting Carteira.
- **Analyze.** Run `$V browser wait-text "Tom da seleção" --timeout 600`. Check for PETR4 with 100% weight under `Ativos e pesos`.
- **Filter.** Run `$V browser select "Filtrar por sentimento" Otimista`. The line `X de Y notícias após filtros` changes, while `Nota do tom da carteira: …` stays identical.
- **Paging.** If more than 15 articles match, run `$V browser click "Ver mais" --contains`. The visible count grows by up to 15.
- **Refresh.** Run `$V browser click "Atualizar notícias"`, then `$V browser wait-text "Buscando feeds" --timeout 30` and `$V browser wait-text "Buscando feeds" --gone --timeout 600`. A new `Amostra em <timestamp>` shows.

## Gotchas

- A cold load can take minutes. Use `--timeout 600`, and do not mistake the loading status for a hang.
- A per-ticker `Feed de notícias indisponível para <T>` warning is a real source failure. Report it; do not count it as a pass.
- `PLN Léxico (fallback)` is a legitimate state when the model is unavailable. Verify it is labelled, never presented as Jev.
- News content changes hourly. Assert structure, labels, and invariants (score unaffected by filters), not specific headlines.
- `Atualizar notícias` clears caches shared by all sessions in this process. That is harmless in an isolated run.
