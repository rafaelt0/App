Head: cbf997b8c45e9ca6fe99d864546f158131c58e6d
Base 47fb7f54f0f188212080fd296a11fe7e0e250694
- f138458 em utils/assets.py e tests/test_multi_assets.py. Teste do catálogo em pytest falhou com o conjunto vazio e passou com símbolos das sete classes, sem CDI ou Tesouro sintético.
- HomeBoard.tsx, AppProvider.tsx, heatmapView.ts, heatmapView.test.ts e docs/verify/fundamentos.md. Os quatro testes do mapa falharam com a filtragem antiga e passaram após separar os membros dos pesos. Contagem local, detalhes sem pesos, códigos longos e troca de tamanho.
- .venv/bin/python -m pytest -q passou com 1430 testes e 4 xfail. node --test frontend/lib/*.test.ts passou com 20 testes. npm --prefix frontend run typecheck e npm --prefix frontend run build passaram. Nenhum script de lint no projeto frontend.
- HomeBoard.tsx passa a resolver o código em foco com os dados atuais. O teste de legenda em Chromium falhou com MXRF11 antes da mudança. Depois, CPTS11 acompanhou dia, cinco pregões e dia novamente. Os 20 testes Node, tipos e build passaram novamente.
