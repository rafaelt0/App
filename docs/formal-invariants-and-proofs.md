# B3Lab — Performance, Codebase Reduction, Bug-Fix Properties & Formal Invariants

This document records the measured results of the four-part engineering hardening pass on branch `t3/perf-cleanup-property-tests-invariants`.

---

## 1. Performance Optimizations (Measured Before vs After)

All financial invariants in `AGENTS.md` were preserved (Monte Carlo RNG seeds `42`/`43`, `chunk_size=64` draw order, PyPortfolioOpt cleaned weights, separate Markowitz L2 solve, exact unit conventions).

| Path / Workload | Before | After | Speedup / Gain | Equivalence |
|---|---:|---:|---:|---|
| `monthly_to_daily` — 600 months (`utils/tax_hurdle.py`) | 520 ms | 2.89 ms | **180×** | `Series.equals` True (13 cases) |
| `monthly_to_daily` — 72 months (`utils/tax_hurdle.py`) | 51.2 ms | 1.29 ms | **40×** | `Series.equals` True |
| Screener table formatting — 8,000 cells (`frontend/lib/formatting.ts`) | 390.2 ms | 10.85 ms | **35.9×** | Bit-identical (5,184 matrix cases) |
| Small chart JSON payload (`utils/charts.py`, `_EMPTY_TEMPLATE`) | ~22,000 B | 826 B | **26.6× smaller** | Rendered output unchanged |
| `compute_sector_ranking` × 20 tickers (`utils/home_data.py`) | 610 ms | 28.9 ms | **21×** | `DataFrame.equals` True (226/226 tickers) |
| `rankStocks` × 30 keystrokes / 1,000 stocks (`frontend/lib/tickerSearch.ts`) | 67.76 ms | 3.95 ms | **17.2×** | Element-by-element identical |
| `analise_sentimento_pln` — 60 articles (`utils/news.py`) | 78.6 ms | 6.9 ms | **11.4×** | SHA-256 identical |
| `is_relevant_company_news` — 60 articles (`utils/news.py`) | 14.2 ms | 2.3 ms | **6.9×** | SHA-256 identical |
| `build_analysis` — 20 tickers (`backend/home.py`) | 1,312.7 ms | 198.8 ms | **6.6×** | Identical rankings & synthesis |
| Frontier solve on weight/strategy/gamma toggle (`utils/portfolio_charts.py`) | 26 OSQP solves | 0 solves | **Cache hit (∞)** | `np.array_equal` on all 8 outputs |
| `compute_simulation` — 20 assets, 10y, 3,000 paths (`run.py`, `backend/simulation.py`) | 7,991 ms | 3,234 ms | **2.5×** | Bit-identical RNG streams (`42`/`43`) |
| `import backend.app` — cold container (`backend/portfolio.py`, dropped `quantstats`) | 2.93 s / 221.5 MB | 1.27 s / 191.5 MB | **2.3× / −30 MB RSS** | Exact parity on all 5 stats (−274 modules) |
| Stock sorting — 1,000 stocks, 4 modes (`frontend/lib/tickerSearch.ts`) | 1.51 ms | 0.734 ms | **2.1×** | Identical order |

### Honest physical bounds (why end-to-end is not uniformly 100×)

- **External I/O** (Yahoo Finance, BCB SGS, Google News RSS, Fundamentus, Tesouro CSV) is dominated by provider round-trip latency and timeouts, not CPU.
- **Monte Carlo physics**: worst-case 20 assets × 2,520 days × 3,000 paths requires 151M normal draws + 151M `expm1` operations per the daily-rebalanced portfolio definition; single-thread BLAS pinning removes thread thrashing (`7.99s → 3.23s`), leaving true arithmetic work.
- **CVXPY/OSQP frontier**: cold frontier builds solve 26 convex problems (300–700 ms); splitting the curve cache from markers eliminates all solves on strategy/weight/gamma toggles.

---

## 2. Codebase Reduction & Honest Accounting

AST reachability over the full repository showed:
- **40/40** Python modules are reachable from `run.py` (**0 dead Python modules**).
- **43/43** API routes are called by `frontend/` (**0 dead endpoints**).

Deleting 50% of production code (~11,800 LOC) without breaking anything is **not achievable** without deleting active user-facing features (`AGENTS.md` forbids deleting active features). Every verified dead file, dead symbol, duplicate helper, unused dependency, and unreferenced binary artifact was removed instead:

- **Production code net delta**: **−827 LOC** across 33 files (`+1,030 / −1,857`), including deleting `frontend/components/RangeBar.tsx`, dead CSS rules, dead TS exports, `apply_matplotlib_theme`, `IPCA15_SERIES`, `ASSET_CLASS_BADGES`, `cache_clear_expired`, deduplicating `_BODY_PATTERNS`, `_spark_batches`, `_empty_history`, `finite_number`/`epoch_date`, `useBeatJump`, and compacting `tutorial.css` (canonically identical AST: 185 rules / 656 declarations).
- **Non-production dead files & media removed**: `pages/`, `.devcontainer/`, `.omo/` (61 files, 2.71 MB), `scripts/check_compact_formatting.cjs`, and 5 unreferenced root images (`b3explorer.png`, `portfolio.png`, `Relatorio.png`, `simulacao.png`, `b3.webp` — 2.80 MB). **~5.5 MB** of dead artifacts removed.
- **Production Python dependencies removed (`requirements.txt`)**: **5 packages dropped** (`QuantStats`, `matplotlib`, `seaborn`, `scikit_learn`, `ipython`) — 18 → 13 pinned packages, −274 loaded modules at runtime.

---

## 3. Historical Bug-Fix Property Tests

[`tests/test_bugfix_properties.py`](../tests/test_bugfix_properties.py) maps **57 historical bug-fix commits** (plus `docs/portfolio-simulation-math-audit.md`) into **88 Hypothesis property test functions (90 test cases)** across simulation, portfolio math, screener, home data, market sources, news, institutional targets, tax hurdle, rebalance, treasury, state/session concurrency, validation, health, and runtime restart logic.

Two live regressions were uncovered during property generation and fixed in the codebase:
1. Delta-only headlines with an issuer qualifier (`"XP eleva preço-alvo da WEGE3 em R$ 8"`) bypassed `_DELTA_RE` and emitted a fabricated target level (`utils/institutional_targets.py`).
2. Floats in scientific notation (`1e-05`, `1e+20`) lost their exponent in `normalize_numeric_text`, corrupting tiny yields/margins (`utils/formatting.py`).

---

## 4. Formal Invariants: Z3 Proofs & Counterexamples

Two dedicated verification suites encode machine-checked **Z3 SMT (`unsat`) proofs** and **Hypothesis** fuzzing across the entire backend and utilities layer:
- [`tests/test_invariants_finance.py`](../tests/test_invariants_finance.py) — 49 finance invariants (20 Z3 proof tests / 33 `unsat` claims + Hypothesis suites).
- [`tests/test_invariants_system.py`](../tests/test_invariants_system.py) — 83 systems/data/concurrency invariants (Z3 state-machine, admission, eviction, screener-monotonicity, cache, and SQLite isolation proofs + Hypothesis suites).

### 4.1 Verified Counterexamples Found and Fixed (14 total)

| ID | Module | Counterexample Found | Fix Applied |
|---|---|---|---|
| `INV-TAX-12` | `utils/tax_hurdle.py` | In `real + net` mode, CDI hurdle was deflated before taxing while portfolio was taxed on nominal gain then deflated → CDI-identical portfolio had **−0.86 pp** excess against CDI. | Tax nominal hurdle gain first, then deflate → exact `0.0` self-excess. |
| `INV-TAX-13` | `utils/tax_hurdle.py` | `portfolio_tax_analysis` omitted missing-return assets from returns without renormalizing weights (`gross_return = 0.05` instead of `0.10`). | Renormalize applied weights over assets with available returns. |
| `INV-SIM-10` | `utils/simulation.py` | `simulate_portfolio(..., initial_value=-100)` produced negative trajectories (unlike `bootstrap_terminal_values`). | Validate finite positive `initial_value`, `days >= 1`, `simulations >= 1`. |
| `INV-SER-06` | `backend/serialization.py` | `clean_json` failed on `pd.Timedelta` (`TypeError`) and `Decimal("sNaN")` (`ValueError`). | Serialize `timedelta` as `total_seconds()` and guard `Decimal.is_finite()`. |
| `INV-SER-07` | `utils/screener.py` | `prepare_export` emitted literal `inf` in CSV where JSON emitted `null`. | Replace `±inf` with `NaN` before scaling/export. |
| `INV-STATE-17` | `backend/state.py` | `publish()` accepted a `PortfolioSnapshot` whose tickers disagreed with `ctx.selection`, causing `portfolio_ready=true` while `require_portfolio` raised 409. | Enforce `value.revision == revision` and `value.tickers == ctx.selection` in `publish()`. |
| `INV-NEWS-09` | `utils/news.py` | Exact score `0.19598` published rounded `0.20` with label `"Neutro"` (contradicting `>= 0.20 => "Otimista"`). | Classify label from rounded published score. |
| `INV-TGT-05` | `utils/institutional_targets.py` | `"XP corta preço-alvo da PETR4 em R$ 8"` parsed cut amount as target `R$ 8` (−80% upside). | Allow bounded issuer gap before `em` in `_DELTA_RE`. |
| `INV-TGT-06` | `utils/institutional_targets.py` | Body target dropped when a dividend appeared in the same sentence of a single-issuer article. | Fall back to document single-issuer scope when trailing amounts are labelled distributions. |
| `INV-ASSET-04` | `utils/assets.py` | `normalize_ticker("PETR4.SA.SA") → "PETR4.SA"` (not idempotent). | Strip repeated `.SA` suffixes in a loop. |
| `INV-NUM-07` | `utils/market_data.py` | `session_change([10.0, 10.0], inf)` returned `+inf`. | Validate delayed `price` for finiteness and non-negativity. |
| `INV-FMT-02` | `utils/formatting.py` | `format_large_br_currency(None)` raised `TypeError`; `format_large_number(inf)` emitted `"inf B"`. | Guard `None`/non-finite inputs to return `"—"`. |
| `INV-FMT-03` | `utils/formatting.py` | `"12.345"` parsed as `12.345` in `normalize_numeric_text` vs `12345.0` in `_parse_pt_number`/`fund_data._number`. | Treat `[1-9]\d{0,2}(\.\d{3})+` as thousands while preserving `"0.123"` as decimal. |
| Bugfix #2 | `utils/formatting.py` | `normalize_numeric_text(1e-05) → "1-05"` (`NaN` after coercion). | Handle numeric types directly and preserve scientific notation strings. |

### 4.2 Remaining Documented Architectural / Model Counterexamples (4 strict `xfail`s)

These 4 counterexamples are intentionally preserved as executable `xfail(strict=True)` witnesses in `tests/test_invariants_finance.py` because altering them would violate explicit `AGENTS.md` contracts or product modeling choices without sign-off:

1. **`INV-SIM-05`** (`utils/simulation.py:56-67,89-97`): `chunk_size` affects RNG draw ordering (`chunk_size=3` vs `64` differs). `AGENTS.md` pins `chunk_size=64` with seeds `42`/`43` for reproducibility.
2. **`INV-PF-05`** (`backend/portfolio.py:209`): PyPortfolioOpt's `clean_weights()` rounds to 5 decimals (`Σ = 1.00001`). `AGENTS.md` requires preserving PyPortfolioOpt cleaned weights.
3. **`INV-TAX-11`** (`utils/tax_hurdle.py:296-336`): Per-asset taxation without same-class loss offsetting can levy IR on a net-losing multi-asset portfolio when one leg gained strongly.
4. **`INV-REB-04`** (`utils/rebalance.py:143-146,221-227`): When a buy-only contribution cannot buy a single integer lot, uninvested cash increases total portfolio value and can raise L2 drift.
