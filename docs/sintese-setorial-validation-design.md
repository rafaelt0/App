# Síntese setorial — Nota de desenho de validação (não produção)

> **Status:** documento de pesquisa e validação offline. **Nenhuma** das variantes abaixo (`m=5`, agrupamento por família ou shrinkage) altera o comportamento de produção.

## 1. Linha de base em produção (preservada)

A Síntese setorial em produção mantém:

- **Elegibilidade por indicador:** `m >= 2` outros emissores do mesmo setor (`n = m + 1 >= 3` observações incluindo o ativo analisado), sem fallback para o mercado total.
- **Representante por emissor:** um papel por raiz de emissor por setor e indicador, escolhido *após* restringir ao mesmo setor pela maior liquidez utilizável (`Liq_2meses` finita e não negativa), com desempate determinístico por ticker ascendente.
- **Percentil e bandas:** midrank `p = 100 * (superados + 0,5 * empates) / m`, mediana dos percentis dos indicadores por categoria e classificação pelos valores **sem arredondamento** (`>= 70` Favorável, `>= 40` Neutro, `< 40` Desfavorável).

No catálogo local `acoes-listadas-b3.csv` (332 linhas, 274 raízes de emissores em 38 grupos setoriais não vazios), 10 setores têm `< 3` emissores (inalcançáveis já no piso atual `m >= 2`) e 18 setores têm `< 6` emissores (inalcançáveis sob `m >= 5`, antes mesmo de dados ausentes por indicador).

## 2. Protocolo conjunto Leave-One-Issuer-Out (LOO)

Para medir estabilidade frente à entrada/saída de um único emissor comparável (ou falha pontual de provedor):

1. Para cada ativo-alvo `i` em seu setor `S`, calcule a síntese completa com o conjunto de outros emissores `P_i = union_j P_{i,j}` presentes em pelo menos um indicador elegível.
2. Para cada emissor comparável `k in P_i`, remova **`k` conjuntamente de todos os indicadores e categorias** ao mesmo tempo e recalcule os percentis dos indicadores e as medianas por categoria.
3. Registre por categoria e por ativo:
   - **Amplitude LOO:** `[min_k score_{-k}, max_k score_{-k}]` e deslocamento máximo `max_k |score_{-k} - score|`.
   - **Taxa de inversão de banda (band-flip):** proporção de ativos em que ao menos um `k` altera a faixa (`+` / `=` / `-`) da categoria ou o veredicto agregado (`ATRATIVO` / `NEUTRO` / `FRACO`).
   - **Cobertura efetiva:** fração de emissores e de setores B3 que atingem `>= 2` categorias válidas.
4. Estratifique os resultados por faixa de tamanho do setor (`m = 2..4`, `m = 5..9`, `m >= 10`) e por setor específico (incluindo bancos/seguradoras onde múltiplos de EV ou margens podem ser inaplicáveis).

## 3. Matriz de comparação offline (4 braços)

Qualquer estudo futuro deve comparar os quatro braços sobre o mesmo snapshot real da B3 e o mesmo conjunto de fixtures determinísticas:

| Braço | Regra avaliada | Pergunta de validação |
|---|---|---|
| **Baseline (produção)** | `m >= 2`, midrank bruto, mediana simples dos indicadores, bandas `70`/`40` sem arredondamento | Referência de cobertura e taxa base de band-flip sob LOO conjunto |
| **Piso elevado (`m = 5`)** | Exigir `m >= 5` (`n >= 6`) outros emissores por indicador | Quanto reduz os band-flips em setores pequenos versus a perda de cobertura em 18+ dos 38 setores B3 |
| **Famílias correlacionadas (`family`)** | Mediana intra-família antes da mediana da categoria (`EV_EBITDA` + `EV_EBIT` → `EV`; `Marg_EBIT` + `Marg_Liquida` → `Margins`) | Quanto reduz o peso duplo de múltiplos quase colineares em `Valuation` e `Rentabilidade` sem distorcer setores com cobertura parcial |
| **Shrinkage para neutro (`shrink`, ex. `lambda = 4`)** | `p_shrunk = (p * m + 50 * lambda) / (m + lambda)` | Quanto contém extremos em `m = 2` versus a compressão de desempenho real em setores médios (ex.: `4/5 = 80%` cai para `66,7%`, abaixo de `70`) |

## 4. Critérios antes de qualquer mudança de política

Nenhuma variante deve ser promovida para produção sem:

1. Avaliação sobre múltiplos snapshots históricos reais do Fundamentus (não apenas fixtures sintéticas), reportando cobertura por setor e taxa de band-flip LOO conjunto por estrato de `m`.
2. Evidência de que o ganho de estabilidade compensa a perda de cobertura (para `m = 5`) ou a compressão de sinais legítimos (para `shrinkage`).
3. Decisão explícita de produto sobre transparência na interface para qualquer transformação adicional além do midrank setorial puro.
