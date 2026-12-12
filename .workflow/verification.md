# Verification

Verdict: PASS
Head: de80540ab733841fb45f875c8b2082df31e0a07e
Approval: 37141f5cb60372528eba9d5c83f3015cbdac93ecd9d2ca6d8d7e5733bcb92b6a
Plan: 0b51b42808a58e9677db4af104fa724067eb098c833607f50d0193dbac565745
Implementation: 02ec82b4937bb9ef36580a74fa4cbd7fbc219cd5f646fd102d70d69f9cccccd8
Risk: medium
Formal: na
AC-1: PASS | Catálogo de utils.assets e /api/universe conferidos com as opções reais de Setor. 573 ativos em 172 grupos das sete classes. O teste de grupo sem classificação manteve Setor não informado.
AC-2: PASS | Chromium, scripts/verify/b3lab-verify, Home. O seletor e o cabeçalho de Energia Elétrica exibiram os mesmos 36 códigos. Cada cenário compara o conjunto exato com o catálogo e verifica a seleção.
AC-3: PASS | Em 641 × 420, os 172 setores com todas as cotações e pesos ausentes mantiveram todos os códigos em Igual. No Chromium, 36 de Energia Elétrica incluindo AXIA6 com s/d, 9 de Telecomunicações e 15 de FII · Papel e CRI.
AC-4: PASS | Em Energia Elétrica, a área por liquidez mostrou 35 blocos, 12 códigos nos blocos e 24 na lista, total de 36 sem duplicar rótulos. Moedas e Câmbio mantém USDBRL=X na lista sem bloco. No celular, a lista mantém todos sob os dois tamanhos.
AC-5: PASS | Com 36 ativos de Energia Elétrica o cabeçalho mudou para 36 ações B3 · 1 setor. O contador sem dado (2) correspondeu a AXIA6 e EMAE4. Testado também em Node com 2 de 3 sem variação e outro grupo sem dado.
AC-6: PASS | Home em Chromium passou de Telecomunicações a Todos os setores com 332 ações B3 e Liquidez 2m. Mudanças de classe limparam Setor. No celular, após alterar o tamanho do detalhe, a visão geral voltou ao tamanho Igual anterior.
Behavior: PASS | 20 testes Node, 1430 testes Python aprovados com 4 xfail existentes, npm typecheck e build concluídos. Sem alterações de backend após a suíte Python.
Artifact: PASS | scripts/verify/b3lab-verify doctor e browser open / em heatmap-7924-check. Após a última edição, página recarregada. Conferências em .workflow/desktop-final.log, mobile.log e final-ui.log, capturas e árvores em /tmp/b3lab-verify/evidence/heatmap-7924-check/fundamentos.
Blast radius: PASS | Os testes de catálogo multiclasse e busca continuam incluindo os títulos sintéticos fora do mapa. O filtro do mapa preservou a seleção e não aplicou o limite de oito sugestões. Sem alteração de fontes, fórmulas ou IDs.
Code review: PASS | Diff de 47fb7f54 até de80540 revisado incluindo testes, documentação e rotas consumidoras. git diff --check limpo. Inverter a condição de setor em cópia isolada quebrou 3 testes de 4. Sem dependências adicionais.
Interrogate: PASS | 344 casos do catálogo sem liquidez, dois tamanhos por setor. Foco mantido ao mudar de período em CPTS11 refletiu −0,15%, −3,03%, −0,15%. Correções verificadas na legenda, largura da lista de FIIs e contagem móvel. Um alerta de largura descartado no mapa, isolado no cabeçalho global.
Findings: 4df31ab manteve texto antigo ao receber cotações. Corrigido em cbf997b. O contador e a largura de FIIs foram corrigidos em de80540. Consulte history.md.
Open blockers: none
Residual risks: Variações dependem do provedor. O Yahoo limitou consultas individuais. A largura do cabeçalho global excedeu a janela em uma medição no desktop com o painel do mapa dentro dos limites. A medição final retornou 1440 de 1440 px e 704 de 704 px no mapa.
