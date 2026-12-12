## Problem Statement

Ao filtrar o mapa de calor da Home por setor, faltam ações B3 e o cabeçalho continua com o total geral. Em Liquidez 2m, ações sem peso positivo saem antes da filtragem e blocos pequenos perdem o código. Um setor inteiro pode desaparecer do seletor.

## Solution

Ao abrir um setor de qualquer classe, mostrar todos os seus ativos elegíveis para o mapa com códigos legíveis, em tamanho igual por padrão. Permitir voltar à área por liquidez sem perder acesso às ações menores ou sem peso. Ao limpar o filtro, restaurar o tamanho usado na visão geral.

## Acceptance criteria

AC-1: O seletor Setor oferece todos os setores da classe de ativo atual mesmo durante a carga ou indisponibilidade da liquidez. Ações sem setor continuam em “Setor não informado”.
AC-2: Abrir um setor pelo seletor ou pelo mapa ou ranking mostra somente os ativos desse grupo no computador e no celular, sem alterar a seleção de análise nem aplicar o limite das mais líquidas.
AC-3: Ao entrar em um setor, Tamanho indica Igual e cada código do grupo aparece de forma legível e acessível, inclusive com liquidez nula ou zero. Variação ausente continua indicada como sem dado.
AC-4: Se a pessoa escolher Liquidez 2m no setor, os blocos mantêm áreas proporcionais à liquidez positiva. Uma lista complementar identifica os ativos sem bloco ou sem espaço para o código. No celular, a lista do setor permanece completa.
AC-5: O cabeçalho e os avisos de dados ausentes refletem o setor filtrado. Mesmo sem nenhuma liquidez disponível, o mapa não retorna sozinho a todos os setores.
AC-6: “Todos os setores” restaura a visão geral e o tamanho anterior. Trocar de classe limpa o filtro.

## Out of Scope

Mudar cálculos, provedores, cadastro de setores, regras de seleção automática, ou a distribuição de áreas da visão geral.

## Further Notes

Base local 47fb7f54f0f188212080fd296a11fe7e0e250694. Diagnóstico de 12/12/2026 com catálogo local e Fundamentus, executando a lógica do componente em área de 900 × 420 px. Em Telecomunicações, 9 ações cadastradas, 7 blocos, 4 códigos visíveis. Em Energia Elétrica, 36 ações, 35 blocos, 12 códigos visíveis. Em ambos o cabeçalho indica 332. Entrega proposta local com testes e commit, sem push, PR ou merge. Usuário aprovou “sim, pode seguir. para toda classe de ativo”. Aplica-se às sete classes, mantendo a elegibilidade do catálogo definida em Python, inclusive a exclusão de títulos sintéticos.
