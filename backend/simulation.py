"""Owned, selection-based Monte Carlo analysis and its two CSV exports."""
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import Field

from backend.hot_cache import encode_json_bytes
from backend.serialization import StrictModel, clean_json, csv_response
from backend.portfolio import analysis_selection
from backend.state import artifact, begin, publish, session
from utils.assets import modeled_history_notice, provider_symbol
from utils.charts import (
    CHART_MUTED, CHART_PRIMARY, CHART_PRIMARY_FILL, CHART_PRIMARY_FILL_STRONG,
    CHART_PRIMARY_LIGHT, CHART_PRIMARY_TRACE, CHART_TEXT, plotly_layout,
)
from utils.portfolio_data import daily_returns, get_portfolio_prices
from utils.treasury_data import TREASURY_TITLES
from utils.simulation import annualized_log_return_stats, bootstrap_terminal_values, simulate_portfolio

router = APIRouter(prefix="/api/simulation", tags=["simulation"])


class SimulationRequest(StrictModel):
    revision: int = Field(ge=0, strict=True)
    portfolio_id: str | None = Field(default=None, min_length=1)
    calibration: Literal["portfolio", 2, 3, 5] = "portfolio"
    simulations: int = Field(default=2000, ge=10, le=3000, strict=True)
    initial_capital: float = Field(default=10000, ge=100)
    years: int = Field(default=1, ge=1, le=10, strict=True)


@dataclass
class SimulationArtifact:
    id: str
    revision: int
    portfolio_id: str | None
    result: dict
    summary: pd.DataFrame
    percentiles: pd.DataFrame
    created: dt.date
    body: bytes = b""


def _invalid(message):
    raise HTTPException(status_code=422, detail=message)


def calibration_sample(portfolio, calibration, today):
    """Align strictly positive canonical weights; exact zeros do not shorten history."""
    tickers = list(portfolio.tickers)
    try:
        raw = np.asarray([portfolio.weights[ticker] for ticker in tickers], dtype=float)
    except (KeyError, TypeError, ValueError):
        _invalid("Os pesos da carteira analisada estão indisponíveis.")
    total = raw.sum()
    if not len(raw) or not np.isfinite(raw).all() or (raw < 0).any() or not np.isfinite(total) or total <= 0:
        _invalid("Os pesos analisados devem ser finitos, não negativos e somar um valor positivo.")
    normalized = raw / total
    active = raw > 0
    returns = portfolio.returns
    def _col(ticker: str) -> str:
        if not returns.empty:
            if f"{ticker}.SA" in returns.columns:
                return f"{ticker}.SA"
            if ticker in returns.columns:
                return ticker
        return provider_symbol(ticker)
    columns = [_col(ticker) for ticker, included in zip(tickers, active) if included]
    weights = normalized[active]
    if calibration != "portfolio":
        try:
            prices = get_portfolio_prices(tuple(columns), today - dt.timedelta(days=365 * calibration))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Não foi possível carregar o histórico de calibração: {exc}") from exc
        if prices is None or prices.empty:
            raise HTTPException(status_code=502, detail="A fonte não retornou preços para a janela de calibração escolhida.")
        if isinstance(prices, pd.Series) and len(columns) == 1:
            prices = prices.to_frame(name=columns[0])
        if isinstance(prices.columns, pd.MultiIndex):
            prices = prices.copy()
            prices.columns = ["_".join(map(str, column)).strip() for column in prices.columns]
        # Only positive-weight columns shape the sample, so a zero-weight ticker's gaps cannot shorten it.
        returns = daily_returns(prices.loc[:, [column for column in columns if column in prices.columns]])
    missing = [column.removesuffix(".SA") for column in columns if column not in returns.columns]
    if missing:
        _invalid(f"Não há retornos disponíveis para todos os ativos com peso positivo: {', '.join(missing)}.")
    aligned = returns.loc[:, columns].dropna()
    if len(aligned) < 30:
        _invalid(f"Histórico insuficiente para calibrar a simulação: apenas {len(aligned)} retornos completos nos ativos com peso positivo.")
    values = aligned.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= -1).any():
        _invalid("Retornos históricos inválidos: verifique preços ausentes ou retornos de -100% ou menos.")
    return aligned, weights, [{"ticker": ticker, "weight": float(weight)} for ticker, weight in zip(tickers, normalized)]


def _period(frame):
    if isinstance(frame.index, pd.DatetimeIndex):
        return {"start": frame.index.min().date().isoformat(), "end": frame.index.max().date().isoformat()}
    return {"start": None, "end": None}


def compute_simulation(portfolio, params: SimulationRequest, today=None):
    today = today or dt.date.today()
    aligned, weights, allocation = calibration_sample(portfolio, params.calibration, today)
    logs = np.log1p(aligned)
    mu, covariance = logs.mean().to_numpy(), logs.cov().to_numpy()
    if not np.isfinite(mu).all() or not np.isfinite(covariance).all():
        _invalid("Não foi possível estimar retornos e covariância finitos com este histórico.")
    annual_mean, standard_error = annualized_log_return_stats(aligned.to_numpy(), weights)
    calibration = {"window": params.calibration, "count": len(aligned), **_period(aligned),
                   "annual_log_mean": annual_mean, "iid_standard_error": standard_error, "sensitivity": []}
    if isinstance(aligned.index, pd.DatetimeIndex) and (
        params.calibration == 5 or (aligned.index.max() - aligned.index.min()).days >= 365 * 4
    ):
        endpoint = aligned.index.max()
        for years in (2, 3, 5):
            window = aligned.loc[aligned.index >= endpoint - pd.DateOffset(years=years)]
            if len(window) >= 2:
                mean, error = annualized_log_return_stats(window.to_numpy(), weights)
                calibration["sensitivity"].append({"years": years, "count": len(window), **_period(window),
                                                    "annual_log_mean": mean, "iid_standard_error": error})
    days = params.years * 252
    modeled = modeled_history_notice(ticker for ticker, weight in portfolio.weights.items() if weight > 0)
    warnings = [modeled] if modeled else []
    if any(ticker in TREASURY_TITLES and weight > 0 for ticker, weight in portfolio.weights.items()):
        warnings.append("O Tesouro Direto entra com retornos históricos de marcação a mercado. A simulação mantém os pesos, inclusive após o vencimento dos títulos.")
    if len(aligned) < 252 or days > len(aligned):
        warnings.append("A amostra histórica é curta para este horizonte. Médias e riscos estimados podem mudar muito com outra janela; estas trajetórias não são previsões.")
    if params.simulations < 1000:
        tail_count = max(1, int(np.ceil(params.simulations * 0.05)))
        warnings.append(f"Com {params.simulations} trajetórias, apenas cerca de {tail_count} compõem os 5% inferiores; prefira 1.000 ou mais para comparar a cauda.")
    # The bootstrap (seed 43) and the normal paths (seed 42) draw from separate
    # generators and numpy releases the GIL, so both run side by side.
    with ThreadPoolExecutor(max_workers=2) as pool:
        bootstrap_job = pool.submit(bootstrap_terminal_values, aligned.to_numpy(), weights, days,
                                    params.simulations, float(params.initial_capital), 64)
        paths = simulate_portfolio(tuple(mu), tuple(map(tuple, covariance)), tuple(weights), days,
                                   params.simulations, float(params.initial_capital), today.isoformat(), chunk_size=64)
        bootstrap = bootstrap_job.result()
    if not np.isfinite(paths.to_numpy()).all() or not np.isfinite(bootstrap).all():
        _invalid("Os parâmetros e o histórico produziram valores não finitos; não é possível apresentar estes cenários.")
    final = paths.iloc[-1]
    p5, p75, p95 = np.percentile(final, [5, 75, 95])
    capital = params.initial_capital
    stats = {
        "mean_terminal": float(final.mean()), "gain_probability": float((final > capital).mean()),
        "mean_implied_cagr": float((final.mean() / capital) ** (1 / params.years) - 1),
        "p75_implied_cagr": float((p75 / capital) ** (1 / params.years) - 1),
        "p5_terminal": float(p5), "p5_return": float(p5 / capital - 1),
        "lower_tail_mean": float(final[final <= p5].mean()), "minimum": float(final.min()), "maximum": float(final.max()),
    }
    comparison = [
        {"model": "Normal multivariado", "p5": float(p5), "p95": float(p95), "gain_probability": stats["gain_probability"]},
        {"model": "Reamostragem histórica", "p5": float(np.percentile(bootstrap, 5)), "p95": float(np.percentile(bootstrap, 95)),
         "gain_probability": float((bootstrap > capital).mean())},
    ]
    distribution = {"minimum": stats["minimum"], "q1": float(final.quantile(.25)), "median": float(final.quantile(.5)),
                    "q3": float(final.quantile(.75)), "maximum": stats["maximum"], "mean": stats["mean_terminal"],
                    "standard_deviation": float(final.std(ddof=1))}
    # Percentile selection copies its input. Limit each copy to 128 days, still using every path.
    percentiles = [5, 25, 50, 75, 95]
    path_values = paths.to_numpy()
    fan_values = np.empty((len(paths), len(percentiles)))
    count = path_values.shape[1]
    positions = [q / 100 * (count - 1) for q in percentiles]
    lower = [int(np.floor(position)) for position in positions]
    upper = [int(np.ceil(position)) for position in positions]
    fractions = [position - low for position, low in zip(positions, lower)]
    kth = sorted(set(lower) | set(upper))
    for first in range(0, len(paths), 128):
        rows = path_values[first:first + 128]
        if count > 1:
            partitioned = np.partition(rows, kth, axis=1)
            columns = {index: partitioned[:, index] for index in kth}
            for column, (low, high, fraction) in enumerate(zip(lower, upper, fractions)):
                if low == high:
                    fan_values[first:first + len(rows), column] = columns[low]
                else:
                    a, b = columns[low], columns[high]
                    diff = b - a
                    interpolated = a + diff * fraction
                    np.subtract(b, diff * (1 - fraction), out=interpolated, where=fraction >= 0.5)
                    fan_values[first:first + len(rows), column] = interpolated
        else:
            fan_values[first:first + len(rows)] = rows[:, 0][:, None]
    fan = pd.DataFrame(fan_values, index=paths.index, columns=["P5", "P25", "P50", "P75", "P95"])
    # Plotly deep-copies each trace. Reusing ISO strings avoids copying and serializing
    # tens of thousands of Python datetime objects for long simulation horizons.
    chart_dates = paths.index.strftime("%Y-%m-%d").tolist()
    individual_chart = {
        "data": [
            {"type": "scatter", "x": chart_dates, "y": values, "mode": "lines",
             "name": f"Simulação {index + 1}", "line": {"width": 1, "color": CHART_PRIMARY_TRACE}}
            for index, values in enumerate(paths.iloc[:, :min(50, params.simulations)].to_numpy().T.tolist())
        ],
        "layout": plotly_layout(
            title="Exemplos de trajetórias simuladas (modelo normal)",
            x_title="Data", y_title="Valor do Portfólio (R$)",
            margin={"b": 55}, showlegend=False,
        ),
    }
    fan_data = []
    for name, fill, fillcolor, label in (
        ("P95", None, None, None), ("P5", "tonexty", CHART_PRIMARY_FILL, "Faixa 5%–95%"),
        ("P75", None, None, None), ("P25", "tonexty", CHART_PRIMARY_FILL_STRONG, "Faixa 25%–75%"),
        ("P50", None, None, "Mediana"),
    ):
        trace = {
            "type": "scatter", "x": chart_dates, "y": fan[name].to_numpy().tolist(),
            "name": label or name, "showlegend": label is not None,
            "line": {"color": CHART_PRIMARY_LIGHT if name == "P50" else CHART_PRIMARY_FILL_STRONG,
                     "width": 2 if name == "P50" else .75},
        }
        if fill is not None:
            trace["fill"] = fill
            trace["fillcolor"] = fillcolor
        fan_data.append(trace)
    fan_layout = plotly_layout(
        title="Faixas de percentis (modelo normal)",
        x_title="Data", y_title="Valor do Portfólio (R$)",
    )
    fan_layout["shapes"] = [{
        "line": {"color": CHART_MUTED, "dash": "dash", "width": 1.5},
        "type": "line", "x0": 0, "x1": 1, "xref": "x domain",
        "y0": capital, "y1": capital, "yref": "y",
    }]
    fan_layout["annotations"] = [{
        "showarrow": False, "text": f"Capital inicial: R$ {capital:,.0f}".replace(",", "."),
        "x": 1, "xanchor": "right", "xref": "x domain",
        "y": capital, "yanchor": "top", "yref": "y",
    }]
    histogram_layout = plotly_layout(
        title="Distribuição dos valores finais (modelo normal)",
        x_title="Valor final do portfólio (R$)", y_title="Frequência",
        margin={"t": 120},
    )
    histogram_layout["bargap"] = .05
    histogram_layout["title"] = {
        "text": "Distribuição dos valores finais (modelo normal)", "y": .97, "yanchor": "top",
    }
    histogram_layout["shapes"] = []
    histogram_layout["annotations"] = []
    for key, text, color, position, shift in (
        ("q1", "Q1 (25%)", CHART_MUTED, "top left", 0),
        ("median", "Mediana (50%)", CHART_TEXT, "top", 18),
        ("q3", "Q3 (75%)", CHART_MUTED, "top right", 36),
    ):
        x = distribution[key]
        histogram_layout["shapes"].append({
            "line": {"color": color, "dash": "solid" if key == "median" else "dash",
                     "width": 2.5 if key == "median" else 2},
            "type": "line", "x0": x, "x1": x, "xref": "x",
            "y0": 0, "y1": 1, "yref": "y domain",
        })
        histogram_layout["annotations"].append({
            "showarrow": False, "text": text, "x": x,
            "xanchor": "right" if position == "top left" else "left" if position == "top right" else "center",
            "xref": "x", "y": 1,
            "yanchor": "bottom" if key == "median" else "top",
            "yref": "y domain", "yshift": shift,
        })
    histogram_chart = {
        "data": [{
            "type": "histogram", "x": final.to_numpy().tolist(), "nbinsx": 30,
            "marker": {"color": CHART_PRIMARY}, "opacity": .7,
        }],
        "layout": histogram_layout,
    }
    # Parameters come first so a saved CSV explains itself; values are numbers with the unit in the label.
    window = "Histórico do Portfólio" if params.calibration == "portfolio" else f"{params.calibration} anos"
    summary_values = [
        ("Capital inicial (R$)", capital), ("Trajetórias", params.simulations), ("Horizonte (anos)", params.years),
        ("Janela de calibração", window), ("Retornos diários na calibração", len(aligned)),
        ("Período de calibração", f"{calibration['start']} a {calibration['end']}"), ("Data da simulação", today.isoformat()),
        ("Valor esperado final (R$)", round(stats["mean_terminal"], 2)),
        ("Probabilidade de ganho (%)", round(stats["gain_probability"] * 100, 2)),
        ("CAGR do valor final médio (% a.a.)", round(stats["mean_implied_cagr"] * 100, 2)),
        ("CAGR do valor final P75 (% a.a.)", round(stats["p75_implied_cagr"] * 100, 2)),
        ("Valor final P5 (R$)", round(float(p5), 2)), ("Retorno final P5 (%)", round(stats["p5_return"] * 100, 2)),
        ("Média dos 5% menores valores (R$)", round(stats["lower_tail_mean"], 2)),
        ("Menor valor simulado (R$)", round(stats["minimum"], 2)), ("Maior valor simulado (R$)", round(stats["maximum"], 2)),
    ]
    for row in comparison:
        for label, value in (("Valor final P5 (R$)", row["p5"]), ("Valor final P95 (R$)", row["p95"]),
                             ("Ganho sobre o capital inicial (%)", row["gain_probability"] * 100)):
            summary_values.append((f"{row['model']} — {label}", round(float(value), 2)))
    result = clean_json({
        "id": uuid4().hex, "portfolio_id": portfolio.id, "revision": params.revision,
        "inputs": params.model_dump(), "mode": portfolio.mode, "allocation": allocation, "calibration": calibration,
        "stats": stats, "comparison": comparison, "distribution": distribution, "warnings": warnings,
        "monte_carlo_error_pp": float(98 / np.sqrt(params.simulations)),
        "spread_fraction": float((p95 - p5) / capital),
    })
    result["charts"] = {
        "individual": individual_chart,
        "fan": {"data": fan_data, "layout": fan_layout},
        "histogram": histogram_chart,
    }
    fan.index = fan.index.strftime("%Y-%m-%d")
    return SimulationArtifact(result["id"], params.revision, portfolio.id, result,
                              pd.DataFrame(summary_values, columns=["Métrica", "Valor"]), fan, today,
                              encode_json_bytes(result))


@router.get("/context")
def simulation_context(request: Request):
    selection = analysis_selection(session(request), "simulation")
    return {"id": selection.id, "revision": selection.revision, "tickers": selection.tickers,
            "weights": selection.weights, "mode": selection.mode, "simulation_ready": not selection.returns.empty}


@router.post("/run")
def run_simulation(params: SimulationRequest, request: Request):
    ctx = session(request)
    with ctx.lock:
        portfolio = analysis_selection(ctx, "simulation")
        if portfolio.id != params.portfolio_id:
            raise HTTPException(status_code=409, detail="A carteira mudou. Carregue a análise atual antes de simular.")
        if portfolio.returns.empty and params.calibration == "portfolio":
            if portfolio.id is not None:
                raise HTTPException(409, "Escolha uma janela de calibração em anos.")
            params = params.model_copy(update={"calibration": 2})
        generation = begin(ctx, "simulation", params.revision)
    calculated = compute_simulation(portfolio, params)
    publish(ctx, "simulation", params.revision, generation, calculated, portfolio_id=portfolio.id)
    # The artifact is pre-encoded once, avoiding repeated stdlib JSON work on every read.
    body = calculated.body or encode_json_bytes(calculated.result)
    return Response(content=body, media_type="application/json")


@router.get("/current")
def current_simulation(request: Request):
    """The last simulation for the current portfolio and selection, or null; nothing is recalculated."""
    ctx = session(request)
    with ctx.lock:
        saved = ctx.artifacts.get("simulation")
        portfolio = ctx.portfolio
        if saved is None or saved.portfolio_id != (portfolio.id if portfolio else None) or saved.revision != ctx.revision:
            return None
    body = saved.body or encode_json_bytes(saved.result)
    return Response(content=body, media_type="application/json")


@router.get("/{simulation_id}/summary.csv")
def summary_csv(simulation_id: str, request: Request):
    saved = artifact(session(request), "simulation", simulation_id)
    return csv_response(saved.summary, f"monte_carlo_resumo_{saved.created}.csv", index=False)


@router.get("/{simulation_id}/percentiles.csv")
def percentiles_csv(simulation_id: str, request: Request):
    saved = artifact(session(request), "simulation", simulation_id)
    return csv_response(saved.percentiles, f"monte_carlo_percentis_{saved.created}.csv")
