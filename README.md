# B3Lab

B3Lab analisa ativos e carteiras com várias classes de investimento. A interface usa React em Next.js e segue o sistema visual definido em `DESIGN.md`. A API FastAPI faz os cálculos financeiros em Python.

## Funcionalidades

- **Análise de ativos.** Ações B3 usam Fundamentus, com Yahoo Finance quando falta a ficha do ativo. FIIs compartilham um painel próprio do Fundamentus; ações dos EUA, REITs, ETFs e BDRs exibem apenas os indicadores aplicáveis. Renda fixa listada, cripto, commodities, índices e câmbio usam cotações em lote, sem pedir fundamentos corporativos. Exposições modeladas (como CDI, CDB personalizado e Tesouro no modelo) mostram suas premissas, não cotações ou taxas de mercado.
- **Portfólio.** Mínima volatilidade, Markowitz com regularização L2, HRP e cotas manuais. Inclui alocação, estimativa de compra por cotas, fronteira eficiente, desempenho histórico, retornos mensais, Sharpe, Sortino, drawdown, beta, alpha, VaR diário, concentração, regime recente e crises históricas. Escolha as ações na própria página. A ação **Calcular carteira** libera as análises seguintes.
- **Simulação.** De 10 a 3.000 trajetórias, com até 10 anos de horizonte. Compara o modelo normal multivariado com a reamostragem conjunta dos dias históricos. Mostra trajetórias, percentis, distribuição final, sensibilidade da calibração e média da cauda inferior. P5 não é VaR nem perda máxima. Alterar o número de trajetórias exibidas não executa novamente os modelos.
- **Notícias.** Feeds brasileiros dos últimos sete dias, até dez notícias por ativo, deduplicação, classificação com Jev via API e fallback léxico identificado. Filtros e paginação não alteram a nota ponderada da amostra completa. A nota mede tom textual, não retorno esperado.
- **Screener.** Presets de ações B3 e filtros de FIIs usam painéis separados do Fundamentus. As demais classes mantêm valores de referência, não cotações ao vivo. Valores monetários são exibidos e ordenados por moeda; indicadores e critérios não aplicáveis são omitidos.

Exposições modeladas podem compor carteiras e simulações, mas suas séries não são cotações históricas. O B3Lab não estima compras em cotas para essas exposições nem para a classe de criptoativos, commodities e câmbio.

A carteira e a simulação calculam em reais. O histórico de ativos em dólar usa o câmbio USD/BRL do Yahoo Finance e admite o último câmbio publicado em até quatro dias corridos. A estimativa de compra usa o câmbio da data da cotação. Para os títulos do Tesouro Direto identificados pelo prefixo `TD-`, os retornos usam o PU Base Manhã e as estimativas de compra usam o PU Compra Manhã, em frações de 0,01 título. A simulação mantém os pesos ao longo do horizonte, inclusive após o vencimento. [Histórico oficial de preços e taxas](https://www.tesourotransparente.gov.br/ckan/dataset/taxas-dos-titulos-ofertados-pelo-tesouro-direto).

As cinco exportações disponíveis são CSV de fundamentos, alocação, resumo da simulação, percentis por data e resultados completos do screener. Não há geração de relatório HTML.

## Executar localmente

Use Python 3.11 e Node.js 26. A instalação JavaScript usa o `package-lock.json` versionado.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
npm --prefix frontend ci
python run.py
```

Abra http://localhost:3000. O comando inicia o Next.js e a API privada em http://127.0.0.1:8000. Ao encerrar o comando, os dois processos terminam.

### Prévias da página inicial

Com a aplicação local em execução, abra o [Atlas Setorial](http://localhost:3000/?preview=atlas) ou o [Caderno de Pesquisa](http://localhost:3000/?preview=caderno). A barra de prévia troca a apresentação. **Original** volta à [página inicial](http://localhost:3000/). As duas prévias usam os dados e a sessão do B3Lab. Alterações na seleção e nos favoritos valem para todas as versões.

### Fontes de dados

O catálogo inicial é local. Fundamentus, Yahoo Finance, Nasdaq, Tesouro Transparente, Banco Central, Google News e a API do Jev precisam de acesso à rede. A interface identifica falhas de fonte e resultados da classificação léxica.

Veja a [matriz de fontes e os critérios de adoção](docs/fontes-de-dados.md) para o benchmark com brapi, as alternativas de produção e as restrições de licenciamento.

Exporte `TYPESAFE_API_KEY` no ambiente antes de iniciar a aplicação. O backend envia o título e até 12.000 caracteres do texto combinado à [API TypeSafe](https://docs.typesafe.ai/api), usando `jev-latest`. Probabilidades positivas menos negativas produzem o score. Resultados válidos ficam em cache por uma hora; falhas usam o léxico e suspendem novas chamadas por cinco minutos na sessão. “Atualizar notícias” libera nova tentativa imediatamente.

Para executar os processos separadamente, use dois terminais na raiz do projeto.

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --workers 1
```

```bash
npm --prefix frontend run dev
```

## Executar o build de produção

Com as dependências instaladas, execute os comandos na raiz.

```bash
npm --prefix frontend run build
python run.py --production
```

O launcher usa um único worker Python. Os resultados de análise pertencem a esse processo. Adicionar workers sem compartilhar o estado quebra essa arquitetura.

O launcher mantém os dois processos vivos: se o Next.js ou a API encerrar, ele libera a porta do processo que caiu, espera de 1 a 30 segundos conforme as tentativas seguidas e inicia apenas esse processo de novo. Um processo que ficou 60 segundos no ar zera a contagem. Após 5 saídas precoces seguidas, o launcher encerra com código 1 para que a plataforma reinicie o contêiner inteiro. Uma falha transitória ao criar o processo entra na mesma espera, sem derrubar o processo saudável. No desligamento, o launcher dá até 28 segundos para as requisições em andamento terminarem e só então encerra os processos à força. O log registra cada queda, cada reinício e a confirmação de que painel e API respondem em duas verificações seguidas. O Next.js é iniciado pelo binário em `frontend/node_modules/.bin/next`, sem o processo do npm, para economizar memória na instância de 512 MB.

O caminho `/health` no Next.js é a prontidão do serviço. Ele responde 200 somente quando a API Python responde e o SQLite aceita uma escrita. Enquanto a API não aceita conexão, ele responde 503 com `{"status":"starting"}`, o que cobre a inicialização lenta de uma instância de 0,1 CPU sem que a plataforma envie tráfego para uma instância pela metade; passada a janela de 60 segundos, o corpo vira `{"status":"degraded"}`. Uma API que responde 503, por exemplo com o SQLite somente leitura, também aparece como 503 imediatamente. A sonda de escrita fica em cache por 15 segundos. Use esse caminho em monitores de disponibilidade e no health check da plataforma.

Para publicar atrás de um proxy HTTPS, mantenha a API privada e configure `B3LAB_ENV=production` e `B3LAB_ORIGIN` com a origem pública exata. A interface e os pedidos `/api` compartilham a mesma origem. O proxy precisa admitir a duração das análises, incluindo as chamadas à API do Jev. Não há fila de execução nem promessa de implantação serverless.

### Render

O `render.yaml` cria um serviço web Docker no plano gratuito. O contêiner usa `PORT` e `RENDER_EXTERNAL_URL` do Render como porta e origem pública, e `B3LAB_HOST=0.0.0.0` expõe o Next.js. A API continua privada em `127.0.0.1`. O health check do Render usa `/health`, que falha quando a API Python ou a escrita no SQLite seguem indisponíveis depois da janela de inicialização.

Configure `TYPESAFE_API_KEY` como segredo no Render para classificar notícias com Jev. O contêiner não carrega modelos locais. Sem a chave ou quando a API falha, as notícias usam o fallback léxico identificado.

**Limitação do plano gratuito no Render e armazenamento durável para SQLite.** O `render.yaml` permanece em `plan: free` por padrão. No plano gratuito, o sistema de arquivos do contêiner é **efêmero** e o Render **não oferece Persistent Disk** — portanto, mesmo com o cookie persistente no navegador, o arquivo SQLite (`b3_data.db`, com carteiras salvas, favoritos e sessões `browser_sessions`) é apagado a cada deploy, reinício ou recriação do contêiner. Para manter carteiras e favoritos entre reinícios do serviço usando o SQLite já existente (em um plano pago do Render com Persistent Disk ou em qualquer host/Docker com volume persistente):

1. Monte um disco ou volume persistente gravável (por exemplo, `/var/data`).
2. Configure `B3LAB_DB=/var/data/b3_data.db` mantendo um único worker Python (`--workers 1`); o SQLite cria os arquivos WAL (`-wal` e `-shm`) no mesmo diretório.
3. Mantenha `B3LAB_ENV=production` e `B3LAB_ORIGIN` com a origem HTTPS pública exata para que o cookie `HttpOnly; SameSite=Lax; Secure; Max-Age=2592000` persista entre fechamentos do navegador.
4. Verifique que `/health` responde `200 {"status":"ok","database":"ok"}`, confirmando escrita no disco montado.

O plano gratuito suspende o serviço após 15 minutos sem tráfego. Para evitar a suspensão, o launcher acessa a própria URL pública (`RENDER_EXTERNAL_URL`) a cada 10 minutos. O workflow `keep-render-awake.yml` acessa `/health` da URL da variável de repositório `B3LAB_URL` como reserva, mas o GitHub executa agendamentos com atraso e pode passar horas sem rodar. Um monitor externo de disponibilidade apontado para `/health` a cada 5 minutos é a reserva confiável; o mesmo monitor acusa quando o serviço responde 503. As 750 horas mensais do plano gratuito cobrem um serviço ativo o mês inteiro.

## Configuração

| Variável | Padrão | Uso |
|---|---|---|
| `TYPESAFE_API_KEY` | Não definido | Chave da API TypeSafe, usada somente no backend para Jev |
| `B3LAB_PORT` | `3000` | Porta do Next.js no launcher |
| `B3LAB_API_PORT` | `8000` | Porta da API no launcher |
| `B3LAB_API_URL` | `http://127.0.0.1:8000` | Endereço privado usado pelo proxy Next.js |
| `B3LAB_ORIGIN` | `http://localhost:3000` | Origem autorizada para mutações; o launcher adapta a porta |
| `B3LAB_DB` | `b3_data.db` na raiz | Arquivo SQLite gravável e persistente |
| `B3LAB_ENV` | Não definido | `production` exige cookie Secure e a origem configurada |
| `B3LAB_HOST` | `127.0.0.1` | Endereço de escuta do Next.js no launcher |
| `B3LAB_KEEPALIVE_URL` | `RENDER_EXTERNAL_URL` no contêiner | URL acessada pelo launcher a cada 10 minutos; vazio desativa |

O launcher configura `B3LAB_API_URL` a partir de `B3LAB_API_PORT` quando não há endereço explícito. Portas personalizadas devem usar uma origem correspondente; `localhost` e `127.0.0.1` são origens distintas.

Mutações exigem a origem autorizada e o cabeçalho `X-B3Lab-Request: 1`. A API não aceita um identificador de usuário em URL ou corpo como autorização.

## Sessões e persistência

A API emite um cookie anônimo persistente (`b3lab_session`) com `HttpOnly`, `SameSite=Lax`, `Path=/` e `Max-Age=2592000` (30 dias, renovado em uso ativo). Em produção (`B3LAB_ENV=production`), o cookie também é `Secure`. A identidade é compartilhada entre abas, recarregamentos e fechamentos do mesmo navegador, e sobrevive a reinícios da aplicação quando `B3LAB_DB` aponta para um disco durável. Não é uma conta entre dispositivos, e limpar os cookies ou ficar mais de 30 dias sem uso impede recuperar os registros anônimos.

O SQLite guarda favoritos, sessões anônimas (`browser_sessions`, expirando após 30 dias de inatividade) e a última carteira salva (ativos e pesos) por identidade. Cálculos bem-sucedidos de portfólio salvam a carteira por padrão, com opção explícita na tela de Portfólio para executar um cálculo temporário sem alterar a carteira salva. Execuções com erro, análises desatualizadas e alterações de seleção feitas sem recalcular o portfólio não sobrescrevem a carteira salva. A opção **Limpar carteira salva** (`DELETE /api/portfolio`) remove o registro salvo no SQLite e limpa a seleção da sessão. Registros antigos da identidade Streamlit não são atribuídos a um novo visitante, e o banco existente não é apagado pela migração.

Resultados pesados são temporários. O processo mantém até 32 contextos ativos e descarta contextos ociosos após duas horas ou sob pressão de capacidade. Uma solicitação em andamento protege seu contexto contra descarte. Após perda de resultados, a carteira salva pode ser restaurada; mudar a seleção exige uma nova análise.

A API admite duas análises pesadas simultâneas. Uma terceira recebe uma resposta explícita de indisponibilidade. Simulação e notícias usam a carteira atual da sessão, não pesos enviados livremente pelo navegador.

## Verificar alterações

```bash
PYTHONPATH=. pytest
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

Os testes Python isolam o banco e as fontes de rede. Com a aplicação em execução, o smoke abaixo usa fontes reais e uma sessão independente.

```bash
python scripts/smoke_api.py --url http://localhost:3000
```

Ele executa portfólio, ambos os modelos de simulação, screener e fundamentos. Verifica os cinco CSVs, unidades numéricas, ordenação, acesso por outra sessão e rejeição de resultados desatualizados. Uma falha de fonte é uma falha do smoke, não um conjunto fictício de dados.

A verificação visual cobre as cinco rotas nas larguras 375, 768, 1024 e 1440, além de teclado, foco, ícones visíveis, controles de 44px, tabelas com rolagem interna e movimento reduzido.

## Estrutura

```text
backend/                  API, sessão e serviços por domínio
frontend/app/             Cinco páginas React e proxy de API
frontend/components/      Navegação, estado e componentes compartilhados
frontend/public/          Marca e ícones SVG
utils/                    Fontes, cálculos financeiros, cache e SQLite
scripts/smoke_api.py       Verificação HTTP com fontes reais
run.py                    Launcher dos dois processos
requirements*.txt         Dependências Python
```

O frontend não refaz cálculos financeiros. As unidades distinguem frações, pontos percentuais, múltiplos e valores monetários. Gráficos usam resultados calculados em Python e renderização Plotly no navegador. A barra de ferramentas permite operações locais, sem envio de gráficos para a nuvem.

## Contato

Desenvolvido por Rafael Eiki Teruya. [rafael_teruya@usp.br](mailto:rafael_teruya@usp.br).
