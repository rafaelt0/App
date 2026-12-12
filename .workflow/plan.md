# Plano de implementação
Base 47fb7f54f0f188212080fd296a11fe7e0e250694. Entrega local. Escopo em .workflow/spec.md.
Risk: medium
Risk reason: O catálogo público recebe uma indicação de elegibilidade e o mapa é compartilhado pelas sete classes.
Formal: na
Formal reason: Filtragem de apresentação e metadado de catálogo sem modelo formal associado, sem alteração de cálculos, concorrência ou persistência.

1. AC-1, AC-2. Expor a elegibilidade para o mapa pelo catálogo Python, sem depender da resposta de preços nem recalcular as regras no cliente. Testar o catálogo em pytest com símbolos elegíveis e sintéticos. Arquivos de catálogo, tipo Stock e testes. Escopo pequeno, independente.
2. AC-1, AC-2, AC-3, AC-4, AC-5, AC-6. Separar a lista completa por setor dos pesos e rótulos do mapa, com tamanho independente na visão filtrada. Testar setor sem liquidez, pesos nulos, exclusividade, tamanhos e retorno. Integrar no HomeBoard e reutilizar a lista no celular e em blocos sem texto. Verificar contagens e avisos locais. Depende de 1. Escopo médio.
3. Conferir todos os critérios com Node, pytest, npm --prefix frontend run typecheck e build, depois scripts/verify/b3lab-verify em Chromium. Verificar troca de classes, desktop, celular, setores inteiros sem pesos, preservação da seleção e filtro limpo. Revisar o diff completo e executar interrogate e o gate local. Não publicar.
