Head: 4df31abf134211a49afd70f5b36d862e61e0ad1e
Base 47fb7f54f0f188212080fd296a11fe7e0e250694
- f138458 em utils/assets.py e tests/test_multi_assets.py. Teste do catálogo em pytest falhou com o conjunto vazio e passou com símbolos das sete classes, sem CDI ou Tesouro sintético.
- HomeBoard.tsx, AppProvider.tsx, heatmapView.ts, heatmapView.test.ts e docs/verify/fundamentos.md. Os quatro testes do mapa falharam com a filtragem antiga e passaram após separar os membros dos pesos. Contagem local, detalhes sem pesos, códigos longos e troca de tamanho.
- .venv/bin/python -m pytest -q passou com 1430 testes e 4 xfail. node --test frontend/lib/*.test.ts passou com 20 testes. npm --prefix frontend run typecheck e npm --prefix frontend run build passaram. Nenhum script de lint no projeto frontend.
