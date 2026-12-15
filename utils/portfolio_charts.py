"""Plotly frontier figures and their cached numerical calculations."""

import logging

import numpy as np
import plotly.graph_objects as go
from utils.cache import cache_data
from pypfopt.efficient_frontier import EfficientFrontier

from utils.charts import (
    CHART_ACCENT,
    CHART_PRIMARY,
    CHART_SECONDARY,
    CHART_SEQUENTIAL,
    CHART_SURFACE,
    CHART_TEXT,
    plotly_layout,
)

logger = logging.getLogger(__name__)


@cache_data(ttl=3600)
def _random_portfolios(mu_tuple, S_tuple, rf, num_portfolios=5000):
    """Cache the 5,000 random portfolios; their Sharpe ratio is the only rf-dependent part."""
    mu = np.array(mu_tuple)
    S = np.array(S_tuple)

    # Vectorized Monte Carlo: draw all 5,000 portfolios' weights at once
    # instead of looping in Python, then compute return/vol/Sharpe for the
    # whole batch with matrix ops (np.einsum for the quadratic form w'Sw).
    rng = np.random.default_rng(42)
    weights = rng.dirichlet(np.ones(len(mu)), size=num_portfolios)
    port_returns = weights @ mu
    port_variances = np.einsum("ij,jk,ik->i", weights, S, weights)
    port_stddevs = np.sqrt(port_variances)
    port_sharpe = np.divide(
        port_returns - rf,
        port_stddevs,
        out=np.zeros_like(port_returns),
        where=port_stddevs > 0,
    )
    return np.vstack([port_stddevs, port_returns, port_sharpe])


@cache_data(ttl=3600)
def _efficient_frontier_curve(mu_tuple, S_tuple):
    """Cache the 1 min-variance solve and the 25 target-return solves by ``(mu, S)``.

    The curve is a property of the opportunity set alone: the selected weights,
    the strategy and gamma only move the markers drawn on top of it.
    """
    mu = np.array(mu_tuple)
    S = np.array(S_tuple)

    try:
        ef_min = EfficientFrontier(mu, S)
        min_weights = ef_min.min_volatility()
        min_weights_arr = np.array(list(min_weights.values()))
        min_return = np.sum(min_weights_arr * mu)
        min_stddev = np.sqrt(np.dot(min_weights_arr.T, np.dot(S, min_weights_arr)))
    except Exception:
        logger.debug("efficient frontier min-volatility solve failed", exc_info=True)
        min_return = min(mu)
        min_stddev = np.sqrt(np.min(np.diag(S)))

    efficient_vols = []
    efficient_returns = []
    target_returns = np.linspace(min_return, max(mu), 25)
    # ``efficient_return`` otherwise solves a throwaway max-return problem on
    # every fresh frontier to validate its target. One identical probe result
    # serves all 25 points and keeps the exact same feasible target set.
    max_return = None
    probe = EfficientFrontier(mu, S)
    if hasattr(probe, "_max_return"):
        try:
            max_return = probe._max_return()
        except Exception:
            logger.debug("efficient frontier max-return probe failed", exc_info=True)
    ef_target = None
    for target in target_returns:
        try:
            if ef_target is None:
                ef_target = EfficientFrontier(mu, S)
                if max_return is not None:
                    ef_target._max_return_value = max_return
                solver_options = getattr(ef_target, "_solver_options", None)
                if isinstance(solver_options, dict):
                    # Reusing the CVXPY problem is much faster, but disable warm
                    # starts so each target matches a fresh solve exactly.
                    solver_options["warm_start"] = False
            ef_target.efficient_return(target)
            w_target = np.array(list(ef_target.clean_weights().values()))
            vol = np.sqrt(np.dot(w_target.T, np.dot(S, w_target)))
            efficient_vols.append(vol)
            # Keep each solved volatility paired with the target return that
            # produced it — otherwise skipped (failed) targets shift the curve.
            efficient_returns.append(target)
        except Exception:
            logger.debug("efficient frontier target-return point failed", exc_info=True)
            ef_target = None

    return np.array(efficient_vols), np.array(efficient_returns), min_return, min_stddev


def _frontier_markers(mu_tuple, S_tuple, weights_tuple, rf):
    """Position of the selected portfolio; arithmetic only, no optimizer call."""
    mu = np.array(mu_tuple)
    S = np.array(S_tuple)
    opt_weights = np.array(weights_tuple)
    opt_return = np.sum(opt_weights * mu)
    opt_stddev = np.sqrt(np.dot(opt_weights.T, np.dot(S, opt_weights)))
    opt_sharpe = (opt_return - rf) / opt_stddev if opt_stddev > 0 else 0
    return opt_return, opt_stddev, opt_sharpe


def _compute_frontier_data(mu_tuple, S_tuple, weights_tuple, rf, num_portfolios=5000):
    """Assemble the cached curve and cloud with the current allocation's markers."""
    results = _random_portfolios(mu_tuple, S_tuple, rf, num_portfolios)
    efficient_vols, efficient_returns, min_return, min_stddev = _efficient_frontier_curve(mu_tuple, S_tuple)
    opt_return, opt_stddev, opt_sharpe = _frontier_markers(mu_tuple, S_tuple, weights_tuple, rf)
    return (
        results,
        efficient_vols,
        efficient_returns,
        opt_return,
        opt_stddev,
        opt_sharpe,
        min_return,
        min_stddev,
    )


def _clear_frontier_data(*args, **kwargs):
    """Drop every cached frontier layer; a test that swaps the optimizer needs all of them gone."""
    _random_portfolios.clear(*args, **kwargs)
    _efficient_frontier_curve.clear()


_compute_frontier_data.clear = _clear_frontier_data


def efficient_frontier_figure(mu, S, cleaned_weights, rf, allocation_label):
    """Return the frontier chart as JSON-ready Plotly dicts (no Python-side figure copy)."""
    (
        results,
        efficient_vols,
        efficient_returns,
        opt_return,
        opt_stddev,
        opt_sharpe,
        min_return,
        min_stddev,
    ) = _compute_frontier_data(
        tuple(mu.values if hasattr(mu, "values") else mu),
        tuple(map(tuple, S.values if hasattr(S, "values") else S)),
        tuple(cleaned_weights.values()),
        rf,
    )

    data = [{
        "type": "scatter",
        "x": results[0, :].tolist(),
        "y": results[1, :].tolist(),
        "mode": "markers",
        "marker": {
            "size": 4,
            "color": results[2, :].tolist(),
            "colorscale": [list(stop) for stop in CHART_SEQUENTIAL],
            "showscale": True,
            "colorbar": {
                "title": {"text": "Índice Sharpe", "font": {"color": CHART_TEXT}},
                "tickfont": {"color": CHART_TEXT},
                "thickness": 10,
                "outlinewidth": 0,
            },
            "opacity": 0.65,
        },
        "name": "Portfólios Aleatórios",
        "text": [
            f"Retorno Anual: {r:.2%}<br>Vol Anual: {v:.2%}<br>Sharpe: {s:.2f}"
            for v, r, s in zip(results[0, :], results[1, :], results[2, :])
        ],
        "hoverinfo": "text",
    }]

    if len(efficient_vols) > 0:
        data.append({
            "type": "scatter",
            "x": efficient_vols.tolist(),
            "y": efficient_returns.tolist(),
            "mode": "lines",
            "line": {"color": CHART_PRIMARY, "width": 2},
            "name": "Fronteira Eficiente",
        })

    data.append({
        "type": "scatter",
        "x": [opt_stddev],
        "y": [opt_return],
        "mode": "markers",
        "marker": {
            "color": CHART_ACCENT,
            "size": 14,
            "symbol": "star",
            "line": {"color": CHART_SURFACE, "width": 2},
        },
        "name": allocation_label,
        "text": [
            f"{allocation_label}<br>Retorno: {opt_return:.2%}<br>Vol: {opt_stddev:.2%}<br>Sharpe: {opt_sharpe:.2f}"
        ],
        "hoverinfo": "text",
    })

    data.append({
        "type": "scatter",
        "x": [min_stddev],
        "y": [min_return],
        "mode": "markers",
        "marker": {
            "color": CHART_TEXT,
            "size": 10,
            "symbol": "diamond",
            "line": {"color": CHART_SURFACE, "width": 1.5},
        },
        "name": "Mínima Volatilidade",
        "text": [
            f"Mínima Volatilidade<br>Retorno: {min_return:.2%}<br>Vol: {min_stddev:.2%}"
        ],
        "hoverinfo": "text",
    })

    # Linha de alocação entre Rf e a carteira selecionada (só tangente se Max Sharpe).
    if opt_stddev > 0:
        lac_slope = (opt_return - rf) / opt_stddev
        lac_x_end = opt_stddev * 1.8
        data.append({
            "type": "scatter",
            "x": [0, lac_x_end],
            "y": [rf, rf + lac_slope * lac_x_end],
            "mode": "lines",
            "line": {"color": CHART_SECONDARY, "width": 2, "dash": "dash"},
            "name": "Linha de alocação (carteira selecionada)",
            "hovertemplate": "Alocação<br>Vol: %{x:.2%}<br>Retorno: %{y:.2%}<extra></extra>",
        })
        data.append({
            "type": "scatter",
            "x": [0],
            "y": [rf],
            "mode": "markers+text",
            "marker": {"color": CHART_SECONDARY, "size": 8, "symbol": "circle"},
            "text": ["Rf (Selic)"],
            "textposition": "top right",
            "textfont": {"color": CHART_SECONDARY, "size": 10},
            "name": "Taxa Livre de Risco (Rf)",
            "hovertemplate": f"Rf (Selic) = {rf:.2%}<extra></extra>",
        })

    layout = plotly_layout(
        title="Fronteira Eficiente de Markowitz · Carteira Selecionada",
        x_title="Volatilidade Anualizada (Desvio Padrão)",
        y_title="Retorno Esperado Anualizado",
        # Give the x-axis title breathing room below the wrapped multi-row legend.
        xaxis={"title": {"text": "Volatilidade Anualizada (Desvio Padrão)", "standoff": 18}},
        legend={"orientation": "h", "yanchor": "top", "y": -0.28, "xanchor": "center", "x": 0.5},
        margin={"b": 200, "t": 70},
        height=620,
    )
    return {"data": data, "layout": layout}


def plot_efficient_frontier_and_random_portfolios(mu, S, cleaned_weights, rf, allocation_label):
    """Plotly ``Figure`` wrapper kept for callers/tests that inspect figure objects."""
    return go.Figure(efficient_frontier_figure(mu, S, cleaned_weights, rf, allocation_label))
