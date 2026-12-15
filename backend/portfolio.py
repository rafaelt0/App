"""Portfolio orchestration; optimizer and historical-return conventions are unchanged."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
import logging
import uuid
from typing import Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import Field, StrictBool, StrictFloat, StrictInt, field_validator
from pypfopt import objective_functions
from pypfopt.efficient_frontier import EfficientFrontier
from pypfopt.hierarchical_portfolio import HRPOpt
from scipy.cluster import hierarchy as sch
from scipy.spatial import distance as ssd
from scipy.stats import linregress, norm

from backend.hot_cache import encode_json_bytes
from backend.serialization import StrictModel, clean_json, csv_response, figure
from backend.state import PortfolioSnapshot, artifact, begin, publish, require_portfolio, session
from utils import db, l2_cache
from utils.assets import (
    asset_currency, is_synthetic_fixed_income, is_valid_asset_ticker, modeled_history_notice,
    normalize_ticker, provider_symbol, supports_share_allocation,
)
from utils.market_data import get_listed_stocks
from utils.portfolio_data import (
    align_benchmark_returns, align_daily_rates, align_weights_to_columns, bound_efficient_return,
    calculate_historical_stress, daily_returns, drawdown_from_returns, estimate_markowitz_inputs,
    evaluate_portfolio_health, find_crisis_history_gaps, finite_or_none, get_benchmark_prices,
    get_cdi_daily_rates, get_portfolio_prices, get_portfolio_trade_prices, get_selic_rate,
    historical_var_cvar,
)
from utils.portfolio_charts import efficient_frontier_figure
from utils.treasury_data import TREASURY_SHARE_STEP, TREASURY_TITLES, get_treasury_history
from utils.charts import (
    CHART_ACCENT, CHART_DANGER, CHART_DANGER_FILL, CHART_GRID, CHART_MUTED,
    CHART_POSITIVE, CHART_PRIMARY, CHART_SECONDARY, apply_plotly_theme, plotly_layout,
)

router = APIRouter(prefix="/api/portfolio", tags=["portfolio"])
logger = logging.getLogger(__name__)
_DEFAULT_HRPOPT = HRPOpt
Strategy = Literal["min_volatility", "markowitz", "hrp", "manual"]
MODES = {
    "min_volatility": "Otimização de Mínima Volatilidade",
    "markowitz": "Otimização de Markowitz (Média-Variância)",
    "hrp": "Otimização Hierarchical Risk Parity (HRP)",
    "manual": "Alocação Manual",
}
CRISES = {
    "COVID-19 (2020)": ("2020-01-17", "2020-03-23"),
    "Recessão/Impeachment (2015–16)": ("2014-12-31", "2016-12-31"),
    "Joesley Day (2017)": ("2017-05-17", "2017-06-30"),
    "Crise Global (2008–09)": ("2008-08-01", "2009-03-31"),
    "Crise fiscal brasileira (2024)": ("2024-11-26", "2024-12-30"),
}


class AnalyzeRequest(StrictModel):
    tickers: list[str] = Field(min_length=2, max_length=20)
    revision: int = Field(ge=0)
    strategy: Strategy = "min_volatility"
    capital: float = Field(default=10000, ge=100, le=1000000, allow_inf_nan=False)
    lookback_days: int = Field(default=730, ge=60, le=5000)
    manual_shares: dict[str, StrictInt | StrictFloat] = Field(default_factory=dict)
    gamma: float = Field(default=1, ge=0, le=3, allow_inf_nan=False)
    save: StrictBool = True

    @field_validator("manual_shares")
    @classmethod
    def validate_share_units(cls, shares):
        for ticker, quantity in shares.items():
            if ticker in TREASURY_TITLES:
                amount = Decimal(str(quantity))
                if not amount.is_finite() or amount < 0 or amount.normalize().as_tuple().exponent < -2:
                    raise ValueError("Títulos do Tesouro Direto aceitam múltiplos não negativos de 0,01 título.")
            elif not isinstance(quantity, int) or quantity < 0:
                raise ValueError("Cotas de ativos de bolsa devem ser inteiros não negativos.")
        return shares


class RestoreRequest(StrictModel):
    target: Literal["simulation", "news"]
    revision: int = Field(ge=0)


class StressRequest(StrictModel):
    long_history: bool = False


class RefreshRequest(StrictModel):
    pass


def price_frame(prices, tickers):
    if prices is None:
        return pd.DataFrame()
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])
    if isinstance(prices.columns, pd.MultiIndex):
        prices = prices.copy()
        prices.columns = ["_".join(map(str, column)).strip() for column in prices.columns]
    return prices


def history(tickers, start):
    try:
        prices = price_frame(get_portfolio_prices(tuple(tickers), start), tickers)
    except Exception as exc:
        # Yahoo/Tesouro/FX/BCB failing is a retryable upstream outage, not a bad selection.
        raise HTTPException(503, f"Cotações indisponíveis no momento: {exc}. Tente novamente em instantes.") from exc
    if prices.empty:
        raise HTTPException(422, "Nenhuma cotação retornada para os ativos selecionados. Verifique os tickers e o período escolhido.")
    missing = [normalize_ticker(ticker) for ticker in tickers if ticker not in prices.columns or prices[ticker].isna().all()]
    if missing:
        raise HTTPException(422, f"Não foi possível obter cotações para: {', '.join(missing)}. Remova esses ativos ou tente novamente mais tarde.")
    prices = prices.loc[:, tickers]
    returns = daily_returns(prices)
    if len(returns) < 30:
        first = prices.apply(lambda column: column.first_valid_index())
        suspects = [f"{ticker.removesuffix('.SA')} (sem cotações)" for ticker in first[first.isna()].index]
        suspects += [f"{ticker.removesuffix('.SA')} (dados desde {value:%d/%m/%Y})" for ticker, value in first.dropna().sort_values(ascending=False).head(5).items()]
        raise HTTPException(422, f"Histórico de cotações em comum insuficiente: apenas {len(returns)} dia(s) com dados completos. IPO recente, deslistagem ou falha na fonte podem reduzir a amostra. Possíveis responsáveis: {'; '.join(suspects)}. Remova ativos com histórico curto ou ajuste o lookback.")
    return prices, returns


def trade_quotes(tickers):
    try:
        prices = price_frame(get_portfolio_trade_prices(tuple(tickers)), tickers)
    except Exception:
        return {}, True
    quotes = {}
    for ticker in tickers:
        if ticker not in prices:
            continue
        values = prices[ticker].dropna()
        if not values.empty:
            value = finite_or_none(values.iloc[-1])
            if value is not None and value > 0:
                quotes[ticker] = (value, values.index[-1])
    return quotes, False


def purchase_suggestion(weights, capital, quotes, failed=False):
    total_weight = sum(weights.values())
    if not np.isfinite(total_weight) or total_weight <= 0 or any(
        not np.isfinite(weight) or weight < 0 for weight in weights.values()
    ):
        raise ValueError("Portfolio weights must be finite, nonnegative, and have positive total.")
    weights = {ticker: weight / total_weight for ticker, weight in weights.items()}
    missing = [normalize_ticker(ticker) for ticker, weight in weights.items() if weight > 0 and ticker not in quotes]
    unavailable = failed or bool(missing)
    rows, total = [], 0.0
    for ticker, weight in weights.items():
        suggested = weight * capital
        quote = quotes.get(ticker) if weight > 0 else None
        price, stamp, shares, cost = None, None, None, None
        if weight <= 0:
            shares, cost = 0, 0.0
        elif quote is not None:
            price, stamp = quote
            if ticker in TREASURY_TITLES:
                step = Decimal(str(TREASURY_SHARE_STEP))
                shares = float((Decimal(str(suggested)) // (Decimal(str(price)) * step)) * step)
            else:
                shares = int(np.floor(suggested / price))
            cost = shares * price
            total += cost
        rows.append({"ticker": normalize_ticker(ticker), "price": price, "quote_date": pd.Timestamp(stamp).date().isoformat() if stamp is not None else None, "shares": shares, "effective_value": cost, "suggested_value": suggested, "suggested_weight": weight, "effective_weight": None})
    for row in rows:
        row["effective_weight"] = None if unavailable and row["suggested_weight"] > 0 else row["effective_value"] / total if total > 0 else 0.0
    totals = None if unavailable else {"allocated": total, "cash": capital - total, "efficiency": total / capital}
    return rows, totals, missing


def _hrp_optimize(returns):
    """Return the exact HRPOpt allocation without its per-cluster pandas slicing."""
    if not isinstance(returns, pd.DataFrame) or len(returns.columns) == 0:
        return dict(HRPOpt(returns).optimize())
    corr, cov = returns.corr(), returns.cov()
    matrix = np.sqrt(np.clip((1.0 - corr) / 2.0, a_min=0.0, a_max=1.0))
    distance = ssd.squareform(matrix, checks=False)
    clusters = sch.linkage(distance, "single")
    sort_ix = HRPOpt._get_quasi_diag(clusters)
    ordered = corr.index[sort_ix].tolist()
    covariance = cov.to_numpy(dtype=float)
    positions = {name: position for position, name in enumerate(cov.index)}
    ordered_positions = [positions[name] for name in ordered]
    count = len(ordered)
    weights = np.ones(count, dtype=float)

    def cluster_variance(start, end):
        indices = ordered_positions[start:end]
        block = covariance[np.ix_(indices, indices)]
        inverse = 1 / np.diag(block)
        inverse /= inverse.sum()
        return np.linalg.multi_dot((inverse, block, inverse))

    ranges = [(0, count)]
    while ranges:
        next_ranges = []
        for start, end in ranges:
            if end - start > 1:
                middle = start + (end - start) // 2
                next_ranges.append((start, middle))
                next_ranges.append((middle, end))
        ranges = next_ranges
        for position in range(0, len(ranges), 2):
            first_start, first_end = ranges[position]
            second_start, second_end = ranges[position + 1]
            first_variance = cluster_variance(first_start, first_end)
            second_variance = cluster_variance(second_start, second_end)
            alpha = 1 - first_variance / (first_variance + second_variance)
            weights[first_start:first_end] *= alpha
            weights[second_start:second_end] *= 1 - alpha

    by_ticker = {name: float(weights[position]) for position, name in enumerate(ordered)}
    return {name: by_ticker[name] for name in sorted(by_ticker)}


def optimize(strategy, returns, manual_weights, rf, gamma, warnings):
    if strategy == "manual":
        return manual_weights, "Alocação Manual", None, None
    if strategy == "hrp":
        allocation = HRPOpt(returns).optimize() if HRPOpt is not _DEFAULT_HRPOPT else _hrp_optimize(returns)
        return dict(allocation), MODES[strategy], None, None
    mu, covariance = estimate_markowitz_inputs(returns)
    frontier = EfficientFrontier(mu, covariance)
    label = "Mínima Volatilidade"
    if strategy == "min_volatility":
        frontier.min_volatility()
    else:
        try:
            frontier.max_sharpe(risk_free_rate=rf)
            label = "Max Sharpe (Markowitz)"
            if gamma > 0:
                max_return = frontier.portfolio_performance(risk_free_rate=rf)[0]
                floor = EfficientFrontier(mu, covariance)
                floor.min_volatility()
                min_return = floor.portfolio_performance()[0]
                # Level 0 targets the Max Sharpe return; level 3 targets the Min Volatility return.
                level = min(gamma / 3, 1.0)
                target = bound_efficient_return(min_return + (1 - level) * (max_return - min_return), min_return, max_return)
                frontier = EfficientFrontier(mu, covariance)
                if target is None:
                    warnings.append("Não foi possível atingir o retorno-alvo; usada Mínima Volatilidade.")
                    frontier.min_volatility()
                    label = "Mínima Volatilidade"
                else:
                    frontier.add_objective(objective_functions.L2_reg, gamma=gamma)
                    # Avoid efficient_return's extra max-return validation solve:
                    # the target is already bounded by the Max Sharpe return.
                    frontier._max_return_value = max(float(np.max(mu)), float(max_return))
                    frontier.efficient_return(target_return=target)
                    label = "Retorno-alvo com regularização L2"
        except Exception as exc:
            warnings.append(f"Otimização de Max Sharpe falhou (motivo: {exc}). Usando carteira de Mínima Volatilidade.")
            frontier = EfficientFrontier(mu, covariance)
            if gamma > 0:
                frontier.add_objective(objective_functions.L2_reg, gamma=gamma)
            frontier.min_volatility()
            label = "Mínima Volatilidade"
    return dict(frontier.clean_weights()), label, mu, covariance


NO_DATA = "Sem dados"
POSITIVE_LABELS = {"Positivo", "Baixa", "Excelente", "Bom", "Controlado", "OK"}
NEGATIVE_LABELS = {"Negativo", "Alta", "Baixo", "Severo", "Concentrado", "Alto"}
METRIC_HELP = {
    "total_return": "Variação do valor do portfólio no período, sem taxas nem impostos.",
    "annual_return": "Retorno composto anualizado, pela variação do valor no período.",
    "volatility": "Desvio padrão anualizado dos retornos diários. Abaixo de 15% é baixa; acima de 25%, alta.",
    "sharpe": "Retorno acima da taxa livre de risco por unidade de risco total. Acima de 1,0 é excelente.",
    "sortino": "Como o Sharpe, mas penaliza só a volatilidade negativa. Acima de 1,0 é excelente.",
    "max_drawdown": "Maior queda do pico ao vale no período. Acima de −15% é controlado; abaixo de −30% é severo.",
    "beta": "Sensibilidade dos retornos diários ao IBOVESPA. Beta 1,0 acompanha o índice.",
    "annual_alpha": "Retorno anual não explicado pelo beta frente ao IBOVESPA, com taxa livre de risco histórica.",
    "daily_var": "Perda diária que não deve ser excedida em 95% dos dias, pela aproximação normal.",
    "historical_var_95": "Perda diária que não foi excedida em 95% dos dias históricos.",
    "cvar_95": "Média das perdas diárias nos 5% piores dias históricos.",
    "information_ratio": "Retorno acima do IBOVESPA dividido pelo erro de acompanhamento, anualizado.",
}


def signal_for(label):
    if label == NO_DATA:
        return "neutral"
    return "positive" if label in POSITIVE_LABELS else "negative" if label in NEGATIVE_LABELS else "warning"


# Performance statistics: quantstats' five scalar ratios, inlined.
# Importing quantstats loads matplotlib, seaborn and yfinance into the API
# process (≈1.3 s of start-up and ≈31 MB of RSS) to produce these five numbers.
# Formulas, ddof, the implicit "prices instead of returns" guard, the NaN/inf
# cleanup and the degenerate-series edge cases mirror quantstats exactly.
TRADING_DAYS = 252
_SQRT_TRADING_DAYS = np.sqrt(TRADING_DAYS)
# quantstats passes `1 - confidence` to scipy, not the literal 0.05.
_VAR_QUANTILE = 1 - 0.95


def prepared_returns(values, dropna=False):
    """quantstats' `_prepare_returns` for an already-return series with rf=0."""
    data = pd.Series(values).dropna() if dropna else pd.Series(values)
    if data.min() >= 0 and data.max() > 1:  # price levels slipped in: convert them
        data = data.pct_change()
    data = data.replace([np.inf, -np.inf], np.nan)
    return data.fillna(0).replace([np.inf, -np.inf], np.nan)


def sharpe_ratio(returns):
    """Annualized excess return per unit of total risk (quantstats `sharpe`)."""
    values = prepared_returns(returns).to_numpy(dtype=float)
    if values.size < 2:
        return float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(values.mean() / values.std(ddof=1) * _SQRT_TRADING_DAYS)


def sortino_ratio(returns):
    """Annualized excess return per unit of downside risk (quantstats `sortino`)."""
    values = prepared_returns(returns).to_numpy(dtype=float)
    if values.size == 0:
        return float("nan")
    negative = values[values < 0]
    downside = np.sqrt(float((negative * negative).sum()) / values.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.float64(values.mean()) / downside * _SQRT_TRADING_DAYS)


def value_at_risk(returns):
    """Normal variance-covariance daily VaR at 95% (quantstats `var`), as a fraction."""
    values = prepared_returns(returns).to_numpy(dtype=float)
    if values.size == 0:
        return float("nan")
    mean, scale = float(values.mean()), float(values.std(ddof=1))
    if not scale > 0:  # scipy's normal ppf is undefined for a non-positive scale
        return float("nan")
    return float(norm.ppf(_VAR_QUANTILE, mean, scale))


def r_squared(returns, benchmark):
    """Squared linear fit of the portfolio on the benchmark (quantstats `r_squared`)."""
    portfolio = prepared_returns(returns).to_numpy(dtype=float)
    reference = prepared_returns(benchmark, dropna=True).to_numpy(dtype=float)
    if portfolio.size != reference.size:
        raise ValueError("Portfolio and benchmark must share the same observations.")
    return float(linregress(portfolio, reference)[2] ** 2)


def information_ratio(returns, benchmark):
    """Daily tracking-error ratio (quantstats `information_ratio`); not annualized."""
    difference = prepared_returns(returns) - prepared_returns(benchmark, dropna=True)
    values = difference.to_numpy(dtype=float)
    values = values[~np.isnan(values)]
    if values.size < 2:
        return float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(values.mean() / values.std(ddof=1))


def sample_info(returns):
    return {"count": len(returns), "start": returns.index.min().date().isoformat(), "end": returns.index.max().date().isoformat()}


_UNSET = object()


def historical_risk_free(index, start, daily_rf, warnings, prefetched_cdi=_UNSET):
    """Daily risk-free rates for historical metrics: CDI by date, else a flagged constant Selic."""
    try:
        if prefetched_cdi is _UNSET:
            rates = get_cdi_daily_rates(start)
        elif isinstance(prefetched_cdi, Exception):
            raise prefetched_cdi
        else:
            rates = prefetched_cdi
        return align_daily_rates(rates, index), "BCB SGS 12 (CDI diário, alinhado por data)"
    except Exception as exc:
        warnings.append(f"Não foi possível buscar o CDI diário no BCB ({exc}). Sharpe, Sortino e alfa históricos usam a Selic atual constante, que não reflete a taxa de cada dia.")
        return pd.Series(daily_rf, index=index), "Selic atual constante (CDI diário indisponível)"


def _axis_values(index):
    if isinstance(index, pd.DatetimeIndex):
        if index.tz is None:
            return np.datetime_as_string(index.to_numpy(dtype="datetime64[s]"), unit="s").tolist()
        return index.strftime("%Y-%m-%dT%H:%M:%S").tolist()
    return index.tolist()


def line_chart(series, title, name, color=CHART_PRIMARY, percent=False, fill=False, reference=None):
    trace = {
        "type": "scatter",
        "x": _axis_values(series.index),
        "y": series.to_numpy().tolist(),
        "mode": "lines",
        "name": name,
        "line": {"color": color, "width": 2},
    }
    if fill:
        trace["fill"] = "tozeroy"
        trace["fillcolor"] = CHART_DANGER_FILL
    if percent:
        trace["hovertemplate"] = "%{x|%d/%m/%Y}<br>%{y:.2%}<extra></extra>"
    yaxis = {"tickformat": ".0%"} if percent else None
    layout = plotly_layout(title=title, x_title="Data", y_title=name, yaxis=yaxis)
    if reference is not None:
        layout["shapes"] = [{
            "line": {"color": CHART_ACCENT if reference else CHART_GRID, "dash": "dash"},
            "type": "line", "x0": 0, "x1": 1, "xref": "x domain",
            "y0": reference, "y1": reference, "yref": "y",
        }]
    return {"data": [trace], "layout": layout}


def stress_result(prices, benchmark, weights, start, warnings=None):
    warnings = list(warnings or [])
    gaps = find_crisis_history_gaps(prices, CRISES, start)
    for crisis, missing in gaps.items():
        warnings.append(f"{crisis} — histórico incompleto: " + "; ".join(f"{ticker}: {reason}" for ticker, reason in missing.items()))
    raw = calculate_historical_stress(prices, benchmark, weights, CRISES)
    rows = [{"crisis": row["Crise"], "period": row["Período"], "portfolio": row["Portfólio"], "benchmark": row["IBOV"], "difference_pp": (row["Portfólio"] - row["IBOV"]) * 100 if row["IBOV"] is not None else None} for row in raw]
    chart = None
    if len(rows) >= 2:
        names = [row["crisis"].split(" (")[0] for row in rows]
        values = [row["portfolio"] * 100 for row in rows]
        bench_values = [row["benchmark"] * 100 if row["benchmark"] is not None else None for row in rows]
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Portfólio", x=names, y=values, marker_color=[CHART_POSITIVE if value >= 0 else CHART_DANGER for value in values], text=[f"{value:+.1f}%" for value in values], textposition="outside"))
        fig.add_trace(go.Bar(name="IBOVESPA", x=names, y=bench_values, marker_color=CHART_MUTED, text=[f"{value:+.1f}%" if value is not None else "" for value in bench_values], textposition="outside"))
        visible = values + [value for value in bench_values if value is not None]
        padding = max((max(visible) - min(visible)) * .12, 1)
        fig.update_layout(title="Portfólio vs IBOVESPA durante Crises Históricas", barmode="group", yaxis_title="Retorno (%)", height=380)
        fig.update_yaxes(range=[min(visible) - padding, max(visible) + padding])
        apply_plotly_theme(fig)
        chart = figure(fig)
    return {"rows": rows, "warnings": warnings, "gaps": gaps, "chart": chart, "history_start": str(start)}


def health_result(metrics, max_weight):
    score, coverage = evaluate_portfolio_health(metrics["sharpe"], metrics["sortino"], metrics["max_drawdown"], metrics["annual_alpha"], max_weight)
    diagnostics = []
    for key, label in (("sharpe", "Sharpe"), ("sortino", "Sortino")):
        value = metrics[key]
        text, status = (f"{label} indisponível — risco não definido", "warning") if value is None else (f"{label} excelente (>1.0)", "positive") if value > 1 else (f"{label} razoável (0.5–1.0)", "warning") if value > .5 else (f"{label} baixo — revise a alocação", "negative")
        diagnostics.append({"text": text, "status": status})
    dd, alpha = metrics["max_drawdown"], metrics["annual_alpha"]
    diagnostics.append({"text": "Drawdown indisponível" if dd is None else "Drawdown controlado (<10%)" if dd > -10 else "Drawdown moderado (10–20%)" if dd > -20 else "Drawdown severo (>20%) — perda de pico a vale elevada", "status": "warning" if dd is None else "positive" if dd > -10 else "warning" if dd > -20 else "negative"})
    diagnostics.append({"text": "Alfa indisponível — variação insuficiente do IBOVESPA" if alpha is None else f"Alfa anual positivo: {alpha:.1f}%" if alpha > 5 else f"Alfa marginal: {alpha:.1f}%" if alpha > 0 else f"Alfa negativo ({alpha:.1f}%) — abaixo do retorno ajustado ao risco do IBOVESPA", "status": "warning" if alpha is None else "positive" if alpha > 5 else "warning" if alpha > 0 else "negative"})
    diagnostics.append({"text": f"Maior posição: {max_weight:.1f}% (concentração " + ("baixa)" if max_weight <= 30 else "elevada)" if max_weight <= 50 else "muito alta)"), "status": "positive" if max_weight <= 30 else "warning" if max_weight <= 50 else "negative"})
    return {"score": score, "coverage": coverage, "label": "Dados insuficientes" if score is None else "Favorável" if score >= 70 else "Intermediário" if score >= 40 else "Desfavorável", "diagnostics": diagnostics}


def calculate_analysis(payload, prices, returns, weights, quotes, quote_failed, daily_rf, rf_source, warnings, label, mu, covariance,
                       *, prefetched_benchmark=_UNSET, prefetched_cdi=_UNSET):
    start = date.today() - timedelta(days=payload.lookback_days)
    daily = returns.dot(align_weights_to_columns(weights, returns.columns))
    has_treasury = any(ticker in TREASURY_TITLES for ticker in returns.columns)
    foreign_currencies = sorted({
        asset_currency(ticker) for ticker in returns.columns
    } - {"BRL"})
    mixed_calendar = has_treasury or bool(foreign_currencies)
    comparison_daily, benchmark_prices, benchmark = daily, None, None
    try:
        if prefetched_benchmark is _UNSET:
            benchmark_prices = get_benchmark_prices(start)
        elif isinstance(prefetched_benchmark, Exception):
            raise prefetched_benchmark
        else:
            benchmark_prices = prefetched_benchmark
        comparison_prices = benchmark_prices
        if mixed_calendar and benchmark_prices is not None and not benchmark_prices.empty:
            # Keep foreign-market moves during B3 holidays without extending the benchmark past its last close.
            joined = benchmark_prices.reindex(benchmark_prices.index.union(prices.index)).sort_index()
            comparison_prices = joined.ffill().where(joined.bfill().notna()).reindex(prices.index)
        comparison_daily, benchmark = align_benchmark_returns(daily, comparison_prices)
        if not mixed_calendar:
            daily = comparison_daily
    except Exception:
        pass
    available = benchmark is not None and not benchmark.empty
    if not available:
        warnings.append("Dados do IBOVESPA indisponíveis no momento; métricas relativas e análises que dependem do índice ficam indisponíveis. As métricas próprias do portfólio continuam disponíveis.")
    rf = (1 + daily_rf) ** 252 - 1
    historical_rf, historical_rf_source = historical_risk_free(daily.index, start, daily_rf, warnings, prefetched_cdi=prefetched_cdi)
    excess = daily - historical_rf
    cumulative = (1 + daily).cumprod()
    value = cumulative * payload.capital
    drawdown = drawdown_from_returns(daily)
    first_return = daily.index[0] if len(daily) else None
    prior_closes = prices.index[prices.index < first_return] if first_return is not None else []
    elapsed = (daily.index[-1] - prior_closes[-1]).days if len(daily) and len(prior_closes) else 0
    historical_var, expected_shortfall = historical_var_cvar(daily)
    metrics = {
        "total_return": finite_or_none((value.iloc[-1] / payload.capital - 1) * 100),
        "annual_return": finite_or_none(((value.iloc[-1] / payload.capital) ** (365.25 / elapsed) - 1) * 100) if elapsed > 0 else None,
        "volatility": finite_or_none(daily.std() * np.sqrt(252) * 100),
        "sharpe": finite_or_none(sharpe_ratio(excess)),
        "sortino": finite_or_none(sortino_ratio(excess)),
        "max_drawdown": finite_or_none(drawdown.min() * 100),
        "daily_var": finite_or_none(value_at_risk(daily) * 100),
        "historical_var_95": finite_or_none(historical_var * 100),
        "cvar_95": finite_or_none(expected_shortfall * 100),
    }
    metric_status = {
        "total_return": NO_DATA if metrics["total_return"] is None else "Positivo" if metrics["total_return"] > 0 else "Negativo",
        "volatility": NO_DATA if metrics["volatility"] is None else "Baixa" if metrics["volatility"] < 15 else "Alta" if metrics["volatility"] > 25 else "Moderada",
        "max_drawdown": NO_DATA if metrics["max_drawdown"] is None else "Controlado" if metrics["max_drawdown"] > -15 else "Severo" if metrics["max_drawdown"] < -30 else "Moderado",
    }
    for key in ("sharpe", "sortino"):
        v = metrics[key]
        metric_status[key] = NO_DATA if v is None else "Excelente" if v > 1 else "Bom" if v > .5 else "Baixo"
    if isinstance(daily.index, pd.DatetimeIndex) and not daily.empty:
        values = daily.to_numpy(dtype=float)
        year_values = daily.index.year.to_numpy()
        month_values = daily.index.month.to_numpy()
        month_keys = year_values * 100 + month_values
        boundaries = np.flatnonzero(month_keys[1:] != month_keys[:-1]) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(values)]))
        monthly = {
            (int(year_values[start]), int(month_values[start])): float(np.prod(1 + values[start:end]) - 1)
            for start, end in zip(starts, ends)
        }
        years = []
        for year in sorted(set(int(value) for value in year_values)):
            months = {month: value * 100 for (row_year, month), value in monthly.items() if row_year == year}
            year_mask = year_values == year
            years.append({
                "year": year, **{f"m{i}": months.get(i) for i in range(1, 13)},
                "ytd": float(np.prod(1 + values[year_mask]) - 1) * 100,
            })
    else:
        monthly = daily.resample("ME").apply(lambda values: (1 + values).prod() - 1)
        years = []
        for year, values in monthly.groupby(monthly.index.year):
            months = {int(stamp.month): float(v) * 100 for stamp, v in values.items()}
            years.append({"year": int(year), **{f"m{i}": months.get(i) for i in range(1, 13)}, "ytd": ((1 + daily[daily.index.year == year]).prod() - 1) * 100})
    value_fig = line_chart(value, "Evolução do Valor do Portfólio" + (" vs Benchmark" if available else ""), "Portfólio")
    value_fig["layout"]["yaxis"]["title"]["text"] = "Valor (R$)"
    if available:
        before_comparison = value.loc[value.index < benchmark.index[0]]
        comparison_base = before_comparison.iloc[-1] if not before_comparison.empty else payload.capital
        value_fig["data"].append({
            "type": "scatter", "x": _axis_values(benchmark.index),
            "y": ((1 + benchmark).cumprod() * comparison_base).to_numpy().tolist(),
            "mode": "lines", "name": "IBOVESPA",
            "line": {"color": CHART_SECONDARY, "width": 1.5, "dash": "dash"},
        })
    charts = {"value": value_fig}
    if payload.strategy == "markowitz":
        charts["frontier"] = efficient_frontier_figure(mu, covariance, weights, rf, label)
    purchases, totals, missing = purchase_suggestion(weights, payload.capital, quotes, quote_failed)
    if quote_failed or missing:
        warnings.append("Estimativa de cotas indisponível para " + ", ".join(missing or [normalize_ticker(ticker) for ticker, weight in weights.items() if weight > 0]) + "; cotas e totais aparecem como “—”.")
    adjusted_sources, trade_sources = [], []
    if any(ticker not in TREASURY_TITLES and not is_synthetic_fixed_income(ticker) for ticker in returns.columns):
        adjusted_sources.append("Yahoo Finance Close ajustado")
    if any(ticker not in TREASURY_TITLES and weight > 0 and supports_share_allocation(ticker) for ticker, weight in weights.items()):
        trade_sources.append("Yahoo Finance Close bruto (últimos 14 dias)")
    if modeled_history_notice(returns.columns):
        adjusted_sources.append("Modelo B3Lab para renda fixa sem cotação")
    if has_treasury:
        adjusted_sources.append("Tesouro Transparente · PU Base Manhã (marcação a mercado)")
    if any(ticker in TREASURY_TITLES and weight > 0 for ticker, weight in weights.items()):
        trade_sources.append("Tesouro Transparente · PU Compra Manhã (últimos 14 dias)")
    if foreign_currencies:
        adjusted_sources.append(
            "Câmbio " + ", ".join(f"{currency}/BRL" for currency in foreign_currencies)
            + " do Yahoo Finance, com último câmbio de até 4 dias corridos"
        )
    if any(
        weight > 0 and asset_currency(ticker) != "BRL" and supports_share_allocation(ticker)
        for ticker, weight in weights.items()
    ):
        trade_sources.append("Câmbio da moeda de origem na data da cotação")
    result = {"strategy": payload.strategy, "mode": MODES[payload.strategy], "allocation_label": label, "capital": payload.capital, "lookback_days": payload.lookback_days, "tickers": payload.tickers, "weights": [{"ticker": normalize_ticker(ticker), "weight": weight} for ticker, weight in weights.items()], "sample": {**sample_info(returns), "selected_count": len(payload.tickers), "zero_excluded": payload.strategy == "manual" and len(returns.columns) < len(payload.tickers)}, "comparison_sample": sample_info(comparison_daily) if available else None, "source": {"adjusted_prices": " + ".join(adjusted_sources), "trade_quotes": " + ".join(trade_sources) or "Não se aplica aos ativos da carteira", "selic_source": rf_source, "selic_daily": daily_rf, "selic_annual": rf, "historical_rf": historical_rf_source}, "trade_suggestions": purchases, "trade_totals": totals, "metrics": metrics, "metric_status": metric_status, "metric_signal": {key: signal_for(label) for key, label in metric_status.items()}, "metric_help": METRIC_HELP, "inputs": {"strategy": payload.strategy, "capital": payload.capital, "lookback_days": payload.lookback_days, "gamma": payload.gamma, "manual_shares": payload.manual_shares}, "monthly_returns": years, "benchmark_available": available, "charts": charts, "warnings": warnings, "health": None, "stress": None, "regime": None, "concentration": None, "asset_drawdowns": []}
    max_weight = max(weights.values()) * 100
    squares = sum(weight ** 2 for weight in weights.values())
    hhi, effective = squares * 10000, round(1 / squares, 1)
    diagnosis = "Alta Concentração: Portfólio fortemente concentrado. Adicione ativos ou redistribua os pesos." if hhi > 5000 else f"Concentração Moderada: Apenas {effective:.1f} ativos efetivos de {len(weights)}." if hhi > 2500 else f"Boa Diversificação: {effective:.1f} ativos efetivos — distribuição equilibrada."
    result["concentration"] = {"hhi": hhi, "effective_assets": effective, "selected_assets": len(weights), "largest_weight": max_weight, "level": "Baixo" if hhi < 2500 else "Moderado" if hhi < 5000 else "Alto", "diagnosis": diagnosis, "diagnostic_status": "negative" if hhi > 5000 else "warning" if hhi > 2500 else "positive", "largest_status": "OK" if max_weight <= 35 else "Concentrado", "largest_signal": "positive" if max_weight <= 35 else "negative"}
    charts["drawdown"] = line_chart(drawdown, "Evolução do Drawdown do Portfólio", "Drawdown", CHART_DANGER, percent=True, fill=True)
    wealth = (1 + returns).cumprod()
    asset_dd = wealth / wealth.cummax().clip(lower=1.0) - 1
    minima, troughs = asset_dd.min(), asset_dd.idxmin()
    result["asset_drawdowns"] = sorted(
        [{"ticker": normalize_ticker(ticker), "max_drawdown": minima[ticker] * 100,
          "date": troughs[ticker].date().isoformat()} for ticker in returns.columns],
        key=lambda row: row["max_drawdown"],
    )
    if not available:
        return result
    cov = np.cov(comparison_daily, benchmark)
    variance = float(cov[1, 1])
    relative_valid = np.isfinite(variance) and variance > 1e-12
    beta = finite_or_none(cov[0, 1] / variance) if relative_valid else None
    comparison_rf = historical_rf.reindex(comparison_daily.index)
    alpha = finite_or_none((comparison_daily - comparison_rf).mean() - beta * (benchmark - comparison_rf).mean()) if beta is not None else None
    r2, ir = None, None
    if relative_valid:
        try:
            r2 = finite_or_none(r_squared(comparison_daily, benchmark))
            # information_ratio is daily mean/std; annualize with the same 252-day basis as the other ratios.
            ir = finite_or_none(information_ratio(comparison_daily, benchmark) * _SQRT_TRADING_DAYS)
        except Exception:
            pass
    else:
        warnings.append("A variação do IBOVESPA é insuficiente; beta, alfa, R² e information ratio ficaram indisponíveis.")
    metrics.update({"beta": beta, "daily_alpha": alpha, "annual_alpha": finite_or_none(alpha * 252 * 100) if alpha is not None else None, "r_squared": r2, "information_ratio": ir})
    result["health"] = health_result(metrics, max_weight)
    active = [ticker for ticker, weight in weights.items() if weight > 0]
    result["stress"] = stress_result(prices.reindex(columns=active), benchmark_prices, weights, start)
    recent = (1 + comparison_daily.tail(21)).prod() - 1
    recent_bench = (1 + benchmark.tail(21)).prod() - 1
    regime, advice = ("Alta", "Nos últimos 21 pregões, a carteira acumulou retorno acima de 3%.") if recent > .03 else ("Queda", "Nos últimos 21 pregões, a carteira acumulou retorno abaixo de −3%.") if recent < -.03 else ("Lateral", "Nos últimos 21 pregões, a carteira acumulou retorno entre −3% e 3%.")
    result["regime"] = {"label": regime, "portfolio": recent * 100, "benchmark": recent_bench * 100, "difference_pp": (recent - recent_bench) * 100, "volatility": comparison_daily.tail(21).std() * np.sqrt(252) * 100, "advice": advice}
    rolling_var = benchmark.rolling(60).var()
    rolling_beta = comparison_daily.rolling(60).cov(benchmark) / rolling_var.where(rolling_var.abs() > 1e-12)
    rolling_excess = excess.rolling(60)
    rolling_sharpe = (rolling_excess.mean() / rolling_excess.std()) * np.sqrt(252)
    charts["rolling_beta"] = line_chart(rolling_beta, "Beta Móvel (60 dias) vs IBOVESPA", "Beta Móvel", CHART_SECONDARY, reference=1)
    charts["rolling_sharpe"] = line_chart(rolling_sharpe, "Índice de Sharpe Móvel Anualizado (60 dias)", "Sharpe anualizado", reference=0)
    return result


def analyze(payload: AnalyzeRequest, request: Request):
    ctx = session(request)
    with ctx.lock:
        if payload.tickers != ctx.selection or payload.revision != ctx.revision:
            raise HTTPException(409, "A seleção mudou. Carregue o portfólio novamente.")
        generation = begin(ctx, "portfolio", payload.revision)
    try:
        universe = set(get_listed_stocks()["Ticker"])
    except (OSError, ValueError) as exc:
        raise HTTPException(503, f"Não foi possível carregar a lista de ações da B3: {exc}") from exc
    if len(set(payload.tickers)) != len(payload.tickers) or any(not is_valid_asset_ticker(ticker, universe) for ticker in payload.tickers):
        raise HTTPException(422, "Selecione de 2 a 20 ativos distintos válidos.")
    if any(ticker not in payload.tickers for ticker in payload.manual_shares):
        raise HTTPException(422, "Informe quantidades apenas para os ativos selecionados.")
    tickers = [provider_symbol(ticker, universe) for ticker in payload.tickers]
    required = [ticker for ticker in tickers if payload.manual_shares.get(normalize_ticker(ticker), 0) > 0] if payload.strategy == "manual" else tickers
    if not required:
        raise HTTPException(422, "A alocação manual precisa ter ao menos uma cota positiva.")
    start = date.today() - timedelta(days=payload.lookback_days)
    modeled = modeled_history_notice(required)
    warnings = [modeled] if modeled else []
    # Price history, Selic, daily CDI and IBOVESPA are independent providers: prefetching
    # them together hides the slowest source behind the others. Each call keeps its own
    # cache entry and its own fallback, so the analysis output is unchanged.
    providers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="portfolio-provider")
    try:
        selic_future = providers.submit(get_selic_rate)
        cdi_future = providers.submit(get_cdi_daily_rates, start)
        benchmark_future = providers.submit(get_benchmark_prices, start)
        quotes, failed, manual_weights = {}, False, {}
        if payload.strategy == "manual":
            unsupported = [normalize_ticker(ticker) for ticker in required if not supports_share_allocation(ticker)]
            if unsupported:
                raise HTTPException(422, f"Alocação manual por cotas não se aplica a {', '.join(unsupported)} (renda fixa modelada ou cripto/commodities/câmbio). Zere as cotas desses ativos ou escolha outra estratégia.")
            quotes, failed = trade_quotes(required)
            missing = [normalize_ticker(ticker) for ticker in required if ticker not in quotes]
            if failed:
                raise HTTPException(503, f"Cotações indisponíveis no momento para {', '.join(missing or [t.removesuffix('.SA') for t in required])}; tente novamente.")
            if missing:
                raise HTTPException(422, f"Não foi possível obter cotações atuais para {', '.join(missing)}; elas são necessárias para calcular os pesos por cotas.")
            values = {ticker: payload.manual_shares[normalize_ticker(ticker)] * quotes[ticker][0] for ticker in required}
            total = sum(values.values())
            manual_weights = {ticker: values.get(ticker, 0.0) / total for ticker in tickers}
        prices, returns = providers.submit(history, required, start).result()
        try:
            daily_rf, rf_source = selic_future.result(), "BCB SGS 432"
        except Exception as exc:
            daily_rf, rf_source = (1 + .1375) ** (1 / 252) - 1, "Referência 13,75% a.a. (BCB indisponível)"
            warnings.append(f"Não foi possível buscar a taxa Selic no BCB ({exc}). Usando valor de referência: 13,75% a.a.")
        try:
            prefetched_cdi = cdi_future.result()
        except Exception as exc:
            prefetched_cdi = exc
        try:
            prefetched_benchmark = benchmark_future.result()
        except Exception as exc:
            prefetched_benchmark = exc
    finally:
        providers.shutdown(wait=False, cancel_futures=True)
    rf = (1 + daily_rf) ** 252 - 1
    try:
        weights, label, mu, covariance = optimize(payload.strategy, returns, manual_weights, rf, payload.gamma, warnings)
        if payload.strategy != "manual":
            quotes, failed = trade_quotes([ticker for ticker, weight in weights.items() if weight > 0])
        result = calculate_analysis(
            payload, prices, returns, weights, quotes, failed, daily_rf, rf_source, warnings, label, mu, covariance,
            prefetched_benchmark=prefetched_benchmark, prefetched_cdi=prefetched_cdi,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"Não foi possível concluir a análise do portfólio: {exc}") from exc
    identifier = uuid.uuid4().hex
    result.update({"id": identifier, "portfolio_id": identifier, "revision": payload.revision, "saved": False, "save_requested": payload.save})
    snapshot = PortfolioSnapshot(id=identifier, revision=payload.revision, tickers=list(payload.tickers), weights={normalize_ticker(ticker): float(weight) for ticker, weight in weights.items()}, mode=MODES[payload.strategy], returns=returns, prices=prices, lookback_days=payload.lookback_days, result=clean_json(result))
    with ctx.lock:
        publish(ctx, "portfolio", payload.revision, generation, snapshot)
        if payload.save:
            try:
                saved = db.portfolio_save(ctx.uid, payload.tickers, weights)
                snapshot.result["saved"] = saved is True
            except Exception:
                snapshot.result["saved"] = False
            if not snapshot.result["saved"]:
                snapshot.result["warnings"].append("A análise foi concluída, mas não foi possível salvar a alocação no banco de dados.")
    return snapshot.result


@router.post("/analyze")
def analyze_endpoint(payload: AnalyzeRequest, request: Request):
    return Response(content=encode_json_bytes(analyze(payload, request)), media_type="application/json")


def saved_weights(saved):
    valid = {}
    for ticker, raw in (saved or {}).items():
        value = finite_or_none(raw)
        if value is not None and value >= 0:
            valid[normalize_ticker(ticker)] = value
    return valid


def restored_weights(tickers, saved, target):
    valid = saved_weights(saved)
    default = 1 / len(tickers)
    weights = {ticker: valid.get(ticker, default if target == "simulation" else 0.0) for ticker in tickers}
    total = sum(weights.values())
    return {ticker: weight / total for ticker, weight in weights.items()} if total > 0 else {ticker: default for ticker in tickers}


def restored_mode(tickers, saved, target):
    """Names where the restored weights come from; the saved record never stores an optimizer or its window."""
    if target != "simulation":
        return "Carteira restaurada"
    valid = saved_weights(saved)
    covered = [ticker for ticker in tickers if valid.get(ticker, 0) > 0]
    if not covered:
        return "Pesos iguais (sem otimização)"
    if len(covered) == len(tickers):
        return "Pesos salvos (restaurados)"
    return "Pesos salvos com complemento igual (restaurados)"


@dataclass
class SelectionSnapshot:
    revision: int
    tickers: list[str]
    weights: dict[str, float]
    mode: str
    id: None = None
    returns: pd.DataFrame = field(default_factory=pd.DataFrame)


def analysis_selection(ctx, target: Literal["simulation", "news"]) -> PortfolioSnapshot | SelectionSnapshot:
    """Read the current allocation without calculating or publishing a portfolio."""
    with ctx.lock:
        if ctx.portfolio is not None:
            return require_portfolio(ctx)
        tickers = list(ctx.selection)
        if not tickers:
            raise HTTPException(422, "Selecione pelo menos um ativo.")
        if ctx.restored:
            saved_tickers, saved = db.portfolio_get(ctx.uid)
            if [normalize_ticker(ticker) for ticker in saved_tickers] == tickers:
                return SelectionSnapshot(ctx.revision, tickers, restored_weights(tickers, saved, target),
                                         restored_mode(tickers, saved, target))
        return SelectionSnapshot(ctx.revision, tickers, dict.fromkeys(tickers, 1 / len(tickers)), "Pesos iguais")


def restore_portfolio(ctx, target, revision):
    if target not in ("news", "simulation"):
        raise HTTPException(422, "Destino de restauração inválido.")
    with ctx.lock:
        if revision != ctx.revision:
            raise HTTPException(409, "A seleção mudou.")
        if ctx.portfolio is not None and (target == "news" or not ctx.portfolio.returns.empty):
            return ctx.portfolio
        if not ctx.restored and not (ctx.portfolio is not None and ctx.portfolio.result.get("restored") and ctx.portfolio.returns.empty):
            raise HTTPException(409, "A seleção foi alterada. Carregue a carteira em Portfolio.")
        selection = list(ctx.selection)
        saved_tickers, saved = db.portfolio_get(ctx.uid)
        tickers = [normalize_ticker(ticker) for ticker in saved_tickers]
        if tickers != selection or len(tickers) < (2 if target == "simulation" else 1):
            raise HTTPException(422, "Não há carteira salva válida para restaurar.")
        generation = begin(ctx, "portfolio", revision, keep_portfolio=True)
    weights = restored_weights(tickers, saved, target)
    prices, returns = pd.DataFrame(), pd.DataFrame()
    if target == "simulation":
        try:
            b3_set = set(get_listed_stocks()["Ticker"])
        except Exception:
            b3_set = None
        active = [provider_symbol(ticker, b3_set) for ticker, weight in weights.items() if weight > 0]
        prices, returns = history(active, date.today() - timedelta(days=730))
    # The saved record stores only tickers and weights, so the original strategy and lookback are unknown.
    mode = restored_mode(tickers, saved, target)
    identifier = uuid.uuid4().hex
    result = {"id": identifier, "portfolio_id": identifier, "revision": revision, "restored": True, "target": target, "mode": mode, "weights": [{"ticker": ticker, "weight": weight} for ticker, weight in weights.items()], "sample": sample_info(returns) if not returns.empty else None, "warnings": ["Carteira salva restaurada. Confira os ativos e pesos antes de continuar."]}
    snapshot = PortfolioSnapshot(id=identifier, revision=revision, tickers=tickers, weights=weights, mode=result["mode"], returns=returns, prices=prices, lookback_days=730, result=result)
    publish(ctx, "portfolio", revision, generation, snapshot)
    return snapshot


@router.post("/restore")
def restore(payload: RestoreRequest, request: Request):
    return clean_json(restore_portfolio(session(request), payload.target, payload.revision).result)


def _clear_source_cache(provider) -> None:
    """Clear a source's L1 cache and, when supported, its persisted L2 entries.

    Callers and tests may replace ``clear`` with a double that only accepts the
    legacy no-argument signature, so fall back to it instead of requiring L2.
    """
    clear = provider.clear
    try:
        clear(include_l2=True)
    except TypeError:
        clear()


@router.post("/refresh")
def refresh(payload: RefreshRequest, request: Request):
    ctx = session(request)
    with ctx.lock:
        begin(ctx, "portfolio", ctx.revision)
        ctx.restored = False
        selection = list(ctx.selection)
    invalidate_ohlcv = getattr(l2_cache, "invalidate_ohlcv", None)
    if invalidate_ohlcv is not None:
        from utils.portfolio_data import foreign_currency_groups, fx_brl_symbol

        provider_symbols = [provider_symbol(ticker) for ticker in selection]
        currency_groups, _ = foreign_currency_groups(provider_symbols)
        fx_symbols = [
            fx_sym
            for currency in currency_groups
            if (fx_sym := fx_brl_symbol(currency)) is not None
        ]
        symbols = list(dict.fromkeys(provider_symbols + fx_symbols + ["^BVSP"]))
        try:
            invalidate_ohlcv(symbols)
        except Exception:
            logger.warning("L2 OHLCV invalidation failed for %s", ", ".join(symbols), exc_info=True)
    for provider in (get_treasury_history, get_portfolio_prices, get_portfolio_trade_prices, get_benchmark_prices, get_selic_rate, get_cdi_daily_rates):
        _clear_source_cache(provider)
    return {"message": "Cotações atualizadas. Clique em Carregar portfólio para recalcular a análise. A Simulação também precisará da análise recarregada."}


def current(request: Request):
    """The owned analysis for the current selection, or null; nothing is recalculated."""
    ctx = session(request)
    with ctx.lock:
        portfolio = ctx.portfolio
        if portfolio is None or portfolio.revision != ctx.revision or portfolio.tickers != ctx.selection:
            return None
        return clean_json(portfolio.result)


@router.get("/current")
def current_endpoint(request: Request):
    value = current(request)
    if value is None:
        return Response(content=b"null", media_type="application/json")
    return Response(content=encode_json_bytes(value), media_type="application/json")


@router.post("/{identifier}/stress")
def stress(identifier: str, payload: StressRequest, request: Request):
    ctx = session(request)
    snapshot = artifact(ctx, "portfolio", identifier)
    if not snapshot.result.get("benchmark_available"):
        raise HTTPException(422, "Stress test indisponível enquanto o IBOVESPA não responder.")
    def _col(ticker: str) -> str:
        if f"{ticker}.SA" in snapshot.prices.columns:
            return f"{ticker}.SA"
        if ticker in snapshot.prices.columns:
            return ticker
        return provider_symbol(ticker)
    weights = {_col(ticker): weight for ticker, weight in snapshot.weights.items()}
    active = [ticker for ticker, weight in weights.items() if weight > 0]
    prices = snapshot.prices.reindex(columns=active)
    start = date.today() - timedelta(days=snapshot.lookback_days)
    benchmark, warnings = None, []
    modeled = modeled_history_notice(active)
    if modeled:
        warnings.append(modeled)
    try:
        benchmark = get_benchmark_prices(start)
    except Exception:
        warnings.append("IBOVESPA indisponível para comparação.")
    if payload.long_history:
        long_start = min(pd.Timestamp(value[0]) for value in CRISES.values()).date()
        try:
            prices = price_frame(get_portfolio_prices(tuple(active), long_start), active).reindex(columns=active)
            start = long_start
        except Exception:
            warnings.append("Não foi possível carregar o histórico longo para o stress test.")
        try:
            benchmark = get_benchmark_prices(long_start)
        except Exception:
            warnings.append("IBOV histórico indisponível; comparação limitada ao lookback selecionado.")
    result = clean_json(stress_result(prices, benchmark, weights, start, warnings))
    with ctx.lock:
        if ctx.portfolio is None or ctx.portfolio.id != identifier or ctx.revision != snapshot.revision:
            raise HTTPException(409, "O portfólio mudou durante o stress test.")
    return result

@router.get("/{identifier}/allocation.csv")
def allocation_csv(identifier: str, request: Request):
    snapshot = artifact(session(request), "portfolio", identifier)
    frame = pd.DataFrame({"Peso (%)": [round(weight * 100, 2) for weight in snapshot.weights.values()]}, index=list(snapshot.weights))
    return csv_response(frame, f"portfolio_alocacao_{date.today()}.csv")


@router.get("/{identifier}/trades.csv")
def trades_csv(identifier: str, request: Request):
    snapshot = artifact(session(request), "portfolio", identifier)
    suggestions = snapshot.result.get("trade_suggestions")
    if suggestions is None:
        raise HTTPException(404, "Sugestão de compra indisponível para esta análise.")
    def percent(value):
        return None if value is None else round(value * 100, 2)
    has_treasury = any(ticker in TREASURY_TITLES for ticker in snapshot.tickers)
    price_header = "Preço de referência (R$)" if has_treasury else "Preço bruto de fechamento (R$)"
    date_header = "Data do preço de referência" if has_treasury else "Data da cotação bruta"
    frame = pd.DataFrame([{
        "Ativo": row["ticker"], price_header: row["price"], date_header: row["quote_date"],
        "Cotas a comprar": row["shares"], "Valor efetivo (R$)": row["effective_value"], "Valor sugerido (R$)": row["suggested_value"],
        "Peso sugerido (%)": percent(row["suggested_weight"]), "Peso efetivo (%)": percent(row["effective_weight"]),
    } for row in suggestions])
    return csv_response(frame, f"portfolio_compras_{date.today()}.csv", index=False)
