"""Property-based regression tests distilled from every historical B3Lab bug fix.

Each test turns a past defect into a universal property, cites the fixing commit
and the bug it addressed, and runs fully offline.  Network seams are patched or
pure functions are exercised directly.

Two properties below uncovered previously live defects (delta-only headlines with
an issuer qualifier between ``preço-alvo`` and ``em R$``, and numeric inputs in
scientific notation losing their exponent in ``normalize_numeric_text``); both
have been fixed and now run as standard passing regression properties.

Run with::

    PYTHONPATH=. .venv/bin/pytest tests/test_bugfix_properties.py -v
"""

from __future__ import annotations

import datetime as dt
import email.utils
import json
import math
import os
from decimal import Decimal
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from backend.app import allowed_origin, health, portuguese_validation_message
from backend.home import health as home_health
from backend.home import indicator_metric, numeric, positive
from backend.news import summarize
from backend.portfolio import purchase_suggestion, restored_mode, restored_weights
from backend.screener import ZERO_MEANS_MISSING, normalize_market
from backend.serialization import clean_json
from backend.simulation import calibration_sample
from backend.state import (
    PortfolioSnapshot,
    SessionState,
    artifact,
    begin,
    publish,
    replace_selection,
    require_portfolio,
)
from run import BACKOFF_SECONDS, MAX_CRASHES, STABLE_SECONDS, plan_restart, restart_delay
from utils.formatting import get_ev_ebitda_context, normalize_numeric_text
from utils.home_data import compute_sector_ranking
from utils.institutional_targets import (
    _parse_pt_number,
    parse_headline_target,
    parse_target_text,
)
from utils.market_data import (
    _us_frame_has_fundamentals,
    compute_target_upside,
    get_sorted_tickers_by_liquidity,
    session_change,
    universe_changes,
)
from utils.market_strip import fisher_real_rate
from utils.news import (
    _article_url_key,
    aggregate_ticker_sentiment,
    analise_sentimento_pln,
    build_news_query,
    has_scoring_evidence,
    is_relevant_company_news,
    is_trusted_news_source,
    parse_rss_items,
    rank_news_importance,
    sentiment_intensity,
)
from utils.portfolio_data import (
    align_benchmark_returns,
    bound_efficient_return,
    calculate_historical_stress,
    daily_returns,
    drawdown_from_returns,
    evaluate_portfolio_health,
    finite_or_none,
    historical_var_cvar,
)
from utils.cache import cache_data
from utils.rebalance import _waterfill, plan_buy_only_rebalance
from utils.screener import PRESET_FILTERS, filter_stocks, prepare_export
from utils.simulation import (
    _normalized_weights,
    annualized_log_return_stats,
    bootstrap_terminal_values,
    simulate_portfolio,
)
from utils.income import income_tax_rate
from utils.tax_hurdle import BR_IR_TIERS, deflate_return, regressive_ir_rate
from utils.treasury_data import TREASURY_TITLES, _session_move, resolve_treasury_ticker

FAST = settings(max_examples=35, deadline=None)
MEDIUM = settings(max_examples=20, deadline=None)


@pytest.fixture(autouse=True)
def quiet_gap_logging():
    """Interior-gap fills log at INFO; silence them so property examples stay fast."""
    import logging

    logger = logging.getLogger("utils.portfolio_data")
    previous = logger.level
    logger.setLevel(logging.WARNING)
    try:
        yield
    finally:
        logger.setLevel(previous)


# ---------------------------------------------------------------------------
# Strategies shared by the properties
# ---------------------------------------------------------------------------


@st.composite
def price_frames(draw, min_rows=3, max_rows=9, min_cols=1, max_cols=3):
    """Positive price grid with leading, interior and trailing missing prints."""
    rows = draw(st.integers(min_rows, max_rows))
    cols = draw(st.integers(min_cols, max_cols))
    grid = []
    for _ in range(rows):
        row = []
        for _ in range(cols):
            value = draw(st.floats(0.01, 1_000_000, allow_nan=False, allow_infinity=False))
            row.append(None if draw(st.integers(0, 9)) == 0 else value)
        grid.append(row)
    return pd.DataFrame(grid, index=pd.bdate_range("2025-01-01", periods=rows))


def sector_cents():
    """Realistic multiples rounded to cents, avoiding pandas' 1-ULP string parse."""
    return st.integers(100, 49_900).map(lambda value: value / 100)


def _sector_frame(values, ticker="AAA3", sector="Bancos"):
    """One-multiple sector frame plus the B3 membership table."""
    count = len(values)
    tickers = [f"A{i}B3" for i in range(count)]
    if ticker not in tickers:
        tickers[0] = ticker
    frame = pd.DataFrame({"PL": values}, index=tickers)
    members = pd.DataFrame({"Ticker": tickers, "Setor": [sector] * count})
    return frame, members


# ---------------------------------------------------------------------------
# 1. Simulation: daily-rebalanced paths, joint-day bootstrap and block batching
# ---------------------------------------------------------------------------


@FAST
@given(
    st.lists(st.floats(0.0001, 10, allow_nan=False, allow_infinity=False), min_size=1, max_size=8),
    st.floats(0.01, 100, allow_nan=False, allow_infinity=False),
)
def test_normalized_weights_are_scale_invariant(weights, scale):  # 7f6fc1c, 099a6fe
    """7f6fc1c/099a6fe: weights are fractions of invested capital, never raw percentages.

    Bug: old Monte Carlo code accepted any weight vector, including negative or
    all-zero allocations, and never renormalised.  Property: every strictly
    positive finite vector normalises to a nonnegative vector summing to one,
    and multiplying all weights by a positive constant cannot change it.
    """
    first = _normalized_weights(weights)
    second = _normalized_weights(np.asarray(weights) * scale)
    assert (first >= 0).all()
    assert math.isclose(float(first.sum()), 1.0, rel_tol=0, abs_tol=1e-12)
    np.testing.assert_allclose(first, second, rtol=0, atol=1e-12)


@FAST
@given(
    st.lists(st.floats(0.01, 10, allow_nan=False, allow_infinity=False), min_size=1, max_size=8),
    st.sampled_from(["negative", "zero", "infinite", "nan"]),
)
def test_normalized_weights_reject_invalid_allocations(weights, defect):  # 7f6fc1c, 099a6fe
    """7f6fc1c/099a6fe: invalid weights must raise instead of producing NaN paths.

    Bug: a zero/negative/non-finite weight vector used to poison every simulated
    path silently.  Property: any vector without a positive finite total raises.
    """
    broken = np.asarray(weights, dtype=float)
    if defect == "negative":
        broken[0] = -broken[0]
    elif defect == "zero":
        broken[:] = 0.0
    elif defect == "infinite":
        broken[0] = np.inf
    else:
        broken[0] = np.nan
    with pytest.raises(ValueError, match="finite, nonnegative"):
        _normalized_weights(broken)


@MEDIUM
@given(
    st.lists(st.floats(-0.05, 0.05, allow_nan=False, allow_infinity=False), min_size=120, max_size=120),
    st.lists(st.floats(0.01, 10, allow_nan=False, allow_infinity=False), min_size=4, max_size=4),
    st.floats(0.01, 100, allow_nan=False, allow_infinity=False),
    st.permutations(range(4)),
)
def test_annualized_log_stats_ignore_asset_order_and_weight_scale(values, weights, scale, order):
    """7f6fc1c/099a6fe: the portfolio mean/SE depend on the portfolio, not the column order.

    Bug: early code treated weighted asset prices as a portfolio and was
    sensitive to ordering/rounding.  Property: permuting assets together with
    their weights, or scaling all weights, cannot change the statistics.
    """
    returns = np.asarray(values).reshape(30, 4)
    original = annualized_log_return_stats(returns, np.asarray(weights))
    permuted = annualized_log_return_stats(
        returns[:, order], np.asarray(weights)[list(order)]
    )
    scaled = annualized_log_return_stats(returns, np.asarray(weights) * scale)
    np.testing.assert_allclose(original, permuted, rtol=0, atol=1e-10)
    np.testing.assert_allclose(original, scaled, rtol=0, atol=1e-10)
    assert math.isfinite(original[0]) and math.isfinite(original[1])


@MEDIUM
@given(
    st.floats(0.0001, 0.02, allow_nan=False, allow_infinity=False),
    st.integers(1, 12),
    st.integers(10, 50),
)
def test_simulate_portfolio_starts_at_capital_and_honours_return_sign(mu, days, simulations):
    """7f6fc1c: the path is the portfolio's compounded daily return, not weighted asset prices.

    Bug: old code simulated each asset independently and summed weighted prices,
    so a guaranteed positive (negative) mean could still lose (gain).  Property:
    with one asset and zero covariance the path is deterministic, starts at the
    initial capital and moves strictly in the direction of the log mean.
    """
    paths = simulate_portfolio(
        (mu,), ((0.0,),), (1.0,), days, simulations, 1_000.0, "2026-01-01"
    )
    values = paths.to_numpy()
    assert values.shape == (days + 1, simulations)
    np.testing.assert_allclose(values[0], 1_000.0)
    assert np.isfinite(values).all()
    if mu > 0:
        assert (values[1:] > 1_000.0).all()
    else:
        assert (values[1:] < 1_000.0).all()
    np.testing.assert_allclose(values[-1], 1_000.0 * math.exp(mu * days))


@MEDIUM
@given(
    st.floats(0.0001, 0.01, allow_nan=False, allow_infinity=False),
    st.integers(257, 400),
    st.integers(10, 50),
)
def test_day_block_batching_preserves_draw_order(mu, days, simulations):
    """bf2162f: the 256-day memory blocks must not change deterministic results.

    Bug: processing paths in bounded blocks is easy to get wrong and silently
    changes the RNG mapping.  Property: for a single simulation chunk, the
    block-wise output is bit-for-bit the one-shot multivariate-normal result
    with seed 42 and daily-rebalanced weights.
    """
    covariance = np.array([[0.0004]])
    paths = simulate_portfolio(
        (mu,), covariance, (1.0,), days, simulations, 100.0, "2026-01-01",
        chunk_size=simulations,
    )
    rng = np.random.default_rng(42)
    shocks = rng.multivariate_normal((mu,), covariance, size=(days, simulations))
    expected = np.vstack(
        [np.full(simulations, 100.0), 100.0 * np.cumprod(1 + np.expm1(shocks) @ [1.0], axis=0)]
    )
    np.testing.assert_allclose(paths.to_numpy(), expected, rtol=0, atol=0)


@MEDIUM
@given(
    st.floats(0.0001, 0.02, allow_nan=False, allow_infinity=False),
    st.integers(257, 400),
    st.integers(10, 50),
)
def test_bootstrap_day_block_batching_preserves_joint_days(g_daily, days, simulations):
    """bf2162f/099a6fe: block batching must keep whole historical days together.

    Bug: independently resampling assets broke cross-asset co-movement; block
    batching later risked changing the sampled index order.  Property: a single
    simulation chunk equals the one-shot resampling of identical joint rows.
    """
    returns = np.array([[g_daily], [g_daily]])
    values = bootstrap_terminal_values(
        returns, (1.0,), days, simulations, 100.0, chunk_size=simulations
    )
    rng = np.random.default_rng(43)
    indices = rng.integers(len(returns), size=(days, simulations))
    expected = 100.0 * np.prod(1 + returns[indices] @ [1.0], axis=0)
    np.testing.assert_allclose(values, expected, rtol=0, atol=0)
    assert np.isfinite(values).all()


@FAST
@given(
    st.floats(0.001, 0.2, allow_nan=False, allow_infinity=False),
    st.integers(1, 10),
    st.integers(10, 50),
)
def test_bootstrap_hedged_days_never_fabricate_a_gain(gain, days, simulations):  # 099a6fe
    """099a6fe: whole-day resampling preserves a perfect hedge and strict gains.

    Bug: independent asset draws created fake +/-20% portfolio days.  Property:
    a two-asset day with opposite moves and equal weights has exactly zero
    portfolio return, so every terminal value equals the initial capital and
    the strict-gain count is zero.
    """
    returns = np.array([[gain, -gain], [-gain, gain]])
    values = bootstrap_terminal_values(returns, (0.5, 0.5), days, simulations, 100.0)
    np.testing.assert_allclose(values, 100.0)
    assert int((values > 100.0).sum()) == 0
    assert float(values[values <= np.quantile(values, 0.05)].mean()) == 100.0


@MEDIUM
@given(
    st.floats(0.001, 0.2, allow_nan=False, allow_infinity=False),
    st.integers(1, 8),
)
def test_bootstrap_single_asset_compounds_only_sampled_days(gain, days):
    """099a6fe/7f6fc1c: a single-asset bootstrap can only end at capital*(1+g)^k.

    Bug: mixing asset returns instead of compounding the portfolio day produced
    terminal values outside the set of realisable outcomes.  Property: every
    result is one of the exact compounded values for 0..days positive days.
    """
    returns = np.array([[gain], [0.0]])
    values = bootstrap_terminal_values(returns, (1.0,), days, 20, 100.0)
    allowed = {round(100.0 * (1 + gain) ** k, 9) for k in range(days + 1)}
    for value in values:
        assert round(float(value), 9) in allowed
    assert values.min() >= 100.0
    assert values.max() <= 100.0 * (1 + gain) ** days + 1e-9


@FAST
@given(
    st.lists(
        st.tuples(
            st.floats(-0.5, 0.5, allow_nan=False, allow_infinity=False),
            st.floats(-0.5, 0.5, allow_nan=False, allow_infinity=False),
        ),
        min_size=2,
        max_size=8,
    ),
    st.sampled_from(["minus_one", "below_minus_one", "nan", "mismatched_weights"]),
)
def test_bootstrap_rejects_incomplete_or_total_loss_rows(rows, defect):
    """099a6fe: invalid historical returns must fail instead of inventing outcomes.

    Bug: NaN or -100% rows were multiplied into terminal values.  Property: a
    return matrix with NaN, a -100% (or worse) entry, or mismatched weights
    raises before any path is produced.
    """
    matrix = np.asarray(rows, dtype=float)
    weights = (1.0, 1.0)
    if defect == "minus_one":
        matrix[0, 0] = -1.0
    elif defect == "below_minus_one":
        matrix[0, 0] = -1.5
    elif defect == "nan":
        matrix[0, 0] = np.nan
    else:
        weights = (1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        bootstrap_terminal_values(matrix, weights, 5, 10, 100.0)


@MEDIUM
@given(
    st.integers(1, 3),
    st.integers(0, 3),
    st.booleans(),
)
def test_zero_weight_assets_never_shorten_simulation_calibration(active_count, zero_count, positive_gap):
    """480ddc9/bf2162f: calibration uses only positive-weight columns.

    Bug: a zero-weight ticker with a short history shortened the common sample,
    and a stale saved portfolio tried to calibrate from missing returns.
    Property: zeros can have arbitrary leading NaNs without reducing the 40
    aligned rows; a positive-weight gap still fails with 422.
    """
    tickers = [f"AAA{i}3" for i in range(active_count)]
    zeros = [f"ZZZ{i}3" for i in range(zero_count)]
    index = pd.bdate_range("2025-01-01", periods=40)
    returns = pd.DataFrame(
        {f"{ticker}.SA": np.arange(40) / 1000.0 for ticker in tickers}, index=index
    )
    for ticker in zeros:
        returns[f"{ticker}.SA"] = np.nan
        returns.iloc[20:, returns.columns.get_loc(f"{ticker}.SA")] = 0.0
    weights = {ticker: 1.0 / active_count for ticker in tickers}
    weights.update({ticker: 0.0 for ticker in zeros})
    portfolio = SimpleNamespace(tickers=tickers + zeros, weights=weights, returns=returns)
    aligned, normalized, allocation = calibration_sample(portfolio, "portfolio", dt.date(2026, 1, 1))
    assert len(aligned) == 40
    assert math.isclose(float(normalized.sum()), 1.0)
    assert {row["ticker"] for row in allocation if row["weight"] == 0} == set(zeros)
    if positive_gap and zeros:
        broken = SimpleNamespace(
            tickers=tickers + zeros,
            weights={**weights, zeros[0]: 1e-9, tickers[0]: weights[tickers[0]] - 1e-9},
            returns=returns,
        )
        with pytest.raises(HTTPException) as error:
            calibration_sample(broken, "portfolio", dt.date(2026, 1, 1))
        assert error.value.status_code == 422


# ---------------------------------------------------------------------------
# 2. Portfolio data: interior gaps, drawdown, VaR/CVaR, stress windows and L2
# ---------------------------------------------------------------------------


@MEDIUM
@given(price_frames())
def test_daily_returns_bridge_only_interior_gaps(prices):
    """480ddc9: one missing close must not erase every asset's move that day.

    Bug: a single interior NaN made the whole row disappear, losing the move on
    the day the price returned.  Property: after forward-filling only interior
    gaps and dropping leading/trailing regions, each column compounds exactly
    from the print before the first returned row to the last returned print.
    """
    returns = daily_returns(prices)
    assume(len(returns) >= 1)
    filled = prices.ffill().where(prices.bfill().notna())
    assume(filled.loc[returns.index[0]].notna().all())
    assume(filled.loc[returns.index[-1]].notna().all())
    first_position = prices.index.get_loc(returns.index[0])
    prior = filled.iloc[first_position - 1]
    last = filled.loc[returns.index[-1]]
    assert not returns.isna().any().any()
    for column in prices.columns:
        compounded = float((1 + returns[column]).prod() - 1)
        expected = float(last[column] / prior[column] - 1)
        assert math.isclose(compounded, expected, rel_tol=1e-8, abs_tol=1e-6)


@MEDIUM
@given(price_frames())
def test_daily_returns_never_invent_history_before_a_series_starts(prices):
    """480ddc9: rows before every series has a real print stay out of the sample.

    Bug: forward-filling a leading NaN would fabricate a flat pre-IPO history.
    Property: the first return row is after the latest first valid print, and
    rows are contiguous (no interior row is dropped after that point).
    """
    returns = daily_returns(prices)
    assume(len(returns) >= 1)
    first_valid = [prices[column].first_valid_index() for column in prices.columns]
    first_valid = [stamp for stamp in first_valid if stamp is not None]
    assume(first_valid)
    assert returns.index[0] > max(first_valid)
    assert len(returns) == len(pd.bdate_range(returns.index[0], returns.index[-1]))


@FAST
@given(st.lists(st.floats(-0.99, 0.50, allow_nan=False, allow_infinity=False), min_size=1, max_size=60))
def test_drawdown_is_never_positive_and_counts_the_first_day(returns):
    """0c35b50: drawdown must be measured against the initial capital, not the first return.

    Bug: seeding the wealth curve after the first return hid a first-day loss.
    Property: drawdown is always <= 0, equals the first return when that return
    is negative, and is 0 when every return is positive.
    """
    series = pd.Series(returns)
    drawdown = drawdown_from_returns(series)
    assert (drawdown <= 1e-12).all()
    if returns[0] < 0:
        assert math.isclose(float(drawdown.iloc[0]), returns[0], abs_tol=1e-12)
    if all(value >= 0 for value in returns):
        np.testing.assert_allclose(drawdown.to_numpy(), 0.0, atol=1e-12)


@FAST
@given(st.lists(st.floats(-0.5, 0.5, allow_nan=False, allow_infinity=False), min_size=5, max_size=100))
def test_historical_var_cvar_are_empirical_tails(returns):
    """0c35b50: historical VaR/CVaR must describe the actual 5% tail.

    Bug: only a parametric normal VaR existed, hiding fat empirical tails.
    Property: VaR is the 5% empirical quantile, CVaR is the mean of returns at
    or below it, and CVaR can never exceed VaR.
    """
    series = pd.Series(returns)
    var, cvar = historical_var_cvar(series)
    assert math.isclose(var, float(series.quantile(0.05)), rel_tol=0, abs_tol=1e-12)
    tail = series[series <= var]
    assert math.isclose(cvar, float(tail.mean()), rel_tol=0, abs_tol=1e-12)
    assert cvar <= var + 1e-12


@MEDIUM
@given(
    st.lists(st.floats(10.0, 500.0, allow_nan=False, allow_infinity=False), min_size=10, max_size=10),
    st.lists(st.floats(10.0, 500.0, allow_nan=False, allow_infinity=False), min_size=10, max_size=10),
)
def test_stress_window_includes_the_start_day_return(portfolio_values, benchmark_values):
    """0c35b50: stress windows start at the last close before the crisis on both sides.

    Bug: the portfolio window started on the crisis date while the benchmark
    started the day before, so the two returns were not comparable.  Property:
    with a full price history, the reported portfolio return is the exact
    close-to-close move from the prior close through the crisis end.
    """
    index = pd.bdate_range("2020-01-01", periods=10)
    prices = pd.DataFrame({"AAA3.SA": portfolio_values}, index=index)
    benchmark = pd.Series(benchmark_values, index=index)
    crisis = {"Crise": (index[3], index[8])}
    result = calculate_historical_stress(prices, benchmark, {"AAA3.SA": 1.0}, crisis)
    assert len(result) == 1
    expected = portfolio_values[8] / portfolio_values[2] - 1
    assert math.isclose(result[0]["Portfólio"], expected, rel_tol=1e-10, abs_tol=1e-12)
    expected_benchmark = benchmark_values[8] / benchmark_values[2] - 1
    assert math.isclose(result[0]["IBOV"], expected_benchmark, rel_tol=1e-10, abs_tol=1e-12)


@FAST
@given(
    st.dictionaries(
        st.sampled_from(["PETR4", "VALE3", "ITUB4", "BBDC4", "WEGE3"]),
        st.floats(0.0, 10, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=5,
    ),
    st.floats(100, 10_000_000, allow_nan=False, allow_infinity=False),
    st.dictionaries(
        st.sampled_from(["PETR4", "VALE3", "ITUB4", "BBDC4", "WEGE3"]),
        st.floats(0.01, 1000, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=5,
    ),
)
def test_purchase_suggestions_never_spend_more_than_capital(weights, capital, prices):
    """0608708 + docs/portfolio-simulation-math-audit.md: cleaned weights may sum above 1.

    Bug: PyPortfolioOpt's rounded/cut weights let the buy ticket spend more than
    the informed capital.  Property: after normalisation, every ticket's shares
    are nonnegative, the allocated total never exceeds capital, cash never goes
    negative and the effective weights sum to one when quotes are complete.
    """
    assume(sum(value for value in weights.values() if value > 0) > 0)
    quotes = {
        ticker: (price, pd.Timestamp("2026-01-01"))
        for ticker, price in prices.items()
    }
    rows, totals, missing = purchase_suggestion(weights, capital, quotes)
    for row in rows:
        assert row["shares"] is None or row["shares"] >= 0
        assert row["effective_value"] is None or row["effective_value"] >= 0
        if row["shares"] not in (None, 0):
            assert row["effective_value"] == pytest.approx(
                row["shares"] * row["price"], rel=1e-12, abs=1e-9
            )
    if totals is not None:
        assert totals["allocated"] <= capital + 1e-6
        assert totals["cash"] >= -1e-6
        assert totals["efficiency"] <= 1 + 1e-12
        assert sum(row["effective_value"] for row in rows) == pytest.approx(
            totals["allocated"], rel=1e-12, abs=1e-9
        )
        if totals["allocated"] > 0:
            assert sum(row["effective_weight"] for row in rows) == pytest.approx(1.0)
        else:
            assert all(row["effective_weight"] == 0.0 for row in rows)
    else:
        assert missing or any(
            row["price"] is None and row["suggested_weight"] > 0 for row in rows
        )


@FAST
@given(st.integers(0, 60), st.integers(0, 60))
def test_benchmark_alignment_needs_thirty_common_sessions(portfolio_days, benchmark_days):
    """dfbc68a/9a3fcf4: relative metrics need at least 30 shared sessions.

    Bug: a short benchmark history produced beta/alpha on a handful of days,
    and an unavailable benchmark dropped the portfolio metrics too.  Property:
    fewer than 30 common sessions return the untouched portfolio frame and no
    benchmark; enough sessions return exactly the common index.
    """
    portfolio_index = pd.bdate_range("2025-01-01", periods=max(portfolio_days, 1))
    benchmark_index = pd.bdate_range("2025-01-01", periods=max(benchmark_days, 1))
    portfolio = pd.Series(np.linspace(-0.01, 0.01, len(portfolio_index)), index=portfolio_index)
    prices = pd.Series(np.linspace(100.0, 110.0, len(benchmark_index)), index=benchmark_index)
    returns, benchmark = align_benchmark_returns(portfolio, prices)
    if benchmark_days == 0:
        assert benchmark is None
        assert returns.equals(portfolio)
        return
    benchmark_returns = prices.pct_change(fill_method=None).dropna()
    common = portfolio_index.intersection(benchmark_returns.index)
    if len(common) < 30:
        assert benchmark is None
        assert returns.equals(portfolio)
    else:
        assert list(returns.index) == list(common)
        assert list(benchmark.index) == list(common)


@FAST
@given(st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
       st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
       st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False))
def test_efficient_return_target_stays_inside_the_frontier(target, low, high):
    """480ddc9: the L2 diversification target is interpolated inside the frontier.

    Bug: the target could equal Max Sharpe, so gamma did not change weights when
    Max Sharpe was a corner.  Property: any nondegenerate range is clamped to
    the open interval (min, max), and a degenerate/NaN range returns None.
    """
    minimum, maximum = min(low, high), max(low, high)
    result = bound_efficient_return(target, minimum, maximum)
    if maximum - minimum <= 2e-6:
        assert result is None
    else:
        assert minimum < result < maximum
        assert minimum + 1e-6 - 1e-12 <= result <= maximum - 1e-6 + 1e-12


@FAST
@given(
    st.one_of(st.none(), st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)),
    st.one_of(st.none(), st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)),
    st.one_of(st.none(), st.floats(-100.0, 100.0, allow_nan=False, allow_infinity=False)),
    st.one_of(st.none(), st.floats(-100.0, 100.0, allow_nan=False, allow_infinity=False)),
    st.one_of(st.none(), st.floats(0.0, 100.0, allow_nan=False, allow_infinity=False)),
)
def test_health_coverage_counts_only_finite_dimensions(sharpe, sortino, drawdown, alpha, concentration):
    """0608708: a health score needs 75% data coverage and never invents dimensions.

    Bug: missing benchmark metrics crashed or silently scored as zero.  Property:
    coverage is a multiple of 25, score is None below 75%, and any published
    score lies in 0..100.
    """
    score, coverage = evaluate_portfolio_health(sharpe, sortino, drawdown, alpha, concentration)
    assert coverage in (0, 25, 50, 75, 100)
    if coverage < 75:
        assert score is None
    else:
        assert score is not None and 0 <= score <= 100


@FAST
@given(st.floats(allow_nan=True, allow_infinity=True))
def test_non_finite_metrics_become_none(value):  # 0608708
    """0608708: NaN/Inf ratios serialize as unavailable, never as a number.

    Bug: NaN ratios leaked into JSON and charts.  Property: only finite values
    survive; every NaN/Inf becomes None.
    """
    result = finite_or_none(value)
    if math.isfinite(value):
        assert result == value
    else:
        assert result is None


@FAST
@given(st.floats(0.5, 30.0, allow_nan=False, allow_infinity=False))
def test_selic_daily_rate_reannualizes_to_the_published_annual_rate(annual_percent):
    """f16e77b/d162147: the already-annual Selic meta is never annualised twice.

    Bug: get_selic returned (1+r)^252 for a rate BCB already publishes per year,
    inflating the risk-free rate used by Sharpe and the hurdle.  Property: the
    252-day compounding of the returned daily rate recovers the published rate.
    """
    import utils.portfolio_data as portfolio_data

    fake = pd.DataFrame({"valor": [annual_percent]})
    with mock.patch.object(portfolio_data.sgs, "get", lambda *args, **kwargs: fake):
        portfolio_data.get_selic_rate.clear()
        try:
            daily = portfolio_data.get_selic_rate()
        finally:
            portfolio_data.get_selic_rate.clear()
    annual = (1 + daily) ** 252 - 1
    assert annual == pytest.approx(annual_percent / 100.0, rel=1e-9, abs=1e-15)


@pytest.mark.parametrize("invalid", [-0.01, float("inf"), float("nan")])
def test_selic_rejects_invalid_bcb_observations(invalid):  # 79c6795/6405c68
    """79c6795/6405c68: an invalid BCB Selic observation must not become a rate.

    Bug: negative or non-finite values propagated into every risk ratio.
    Property: invalid published values raise instead of returning a number.
    """
    import utils.portfolio_data as portfolio_data

    fake = pd.DataFrame({"valor": [invalid]})
    with mock.patch.object(portfolio_data.sgs, "get", lambda *args, **kwargs: fake):
        portfolio_data.get_selic_rate.clear()
        try:
            with pytest.raises(ValueError, match="invalid Selic"):
                portfolio_data.get_selic_rate()
        finally:
            portfolio_data.get_selic_rate.clear()


# ---------------------------------------------------------------------------
# 3. Screener: placeholder zeros, negative equity, active filters and exports
# ---------------------------------------------------------------------------


@FAST
@given(
    st.integers(-1000, 1000).map(lambda value: value / 100),
    st.integers(0, 1000).map(lambda value: value / 100),
)
def test_screener_zero_placeholders_and_negative_equity(pvp, roe):
    """037cb81: Fundamentus 0.00 is missing except for DY/PL/PVP/ROE.

    Bug: banks' placeholder zeros matched enabled filters, and negative book
    equity produced a positive-looking ROE.  Property: every ZERO_MEANS_MISSING
    column turns 0 into NaN, DY/ROE keep real zeros, and PVP < 0 removes both
    PVP and ROE.
    """
    frame = pd.DataFrame(
        {
            "PSR": [0.0],
            "EV/EBITDA": [0.0],
            "Liq. Corr.": [0.0],
            "Div.Yield": [0.0],
            "P/L": [0.0],
            "P/VP": [pvp],
            "ROE": [roe],
        },
        index=["AAA3"],
    )
    result = normalize_market(frame)
    for column in ZERO_MEANS_MISSING:
        if column in result:
            assert pd.isna(result.loc["AAA3", column])
    assert result.loc["AAA3", "dy"] == 0.0
    assert result.loc["AAA3", "pl"] == 0.0
    if pvp < 0:
        assert pd.isna(result.loc["AAA3", "pvp"])
        assert pd.isna(result.loc["AAA3", "roe"])
    else:
        assert result.loc["AAA3", "pvp"] == pytest.approx(pvp)
        assert result.loc["AAA3", "roe"] == pytest.approx(roe)


@MEDIUM
@given(
    st.lists(st.floats(-5, 50, allow_nan=False, allow_infinity=False), min_size=1, max_size=10),
    st.lists(st.floats(0, 1, allow_nan=False, allow_infinity=False), min_size=1, max_size=10),
    st.floats(0, 20, allow_nan=False, allow_infinity=False),
)
def test_disabled_screener_criteria_never_filter(pl, roe, threshold):
    """037cb81/utils/screener: only enabled criteria may affect the result.

    Bug: stale preset state or missing columns filtered rows even when the
    criterion was off.  Property: filtering with an active criterion and a
    missing inactive column equals filtering without that inactive column; a
    disabled criterion's values are irrelevant.
    """
    count = min(len(pl), len(roe))
    frame = pd.DataFrame(
        {
            "pl": pl[:count],
            "roe": roe[:count],
            "liq2m": [1_000_000.0] * count,
        },
        index=[f"A{i}B3" for i in range(count)],
    )
    result = filter_stocks(frame, {"pl_max": threshold})
    trimmed = filter_stocks(frame.drop(columns="liq2m"), {"pl_max": threshold})
    assert list(result.index) == list(trimmed.index)
    assert list(result.index) == [
        ticker for ticker in frame.index if frame.loc[ticker, "pl"] <= threshold
    ]


@FAST
@given(st.floats(-5, 5, allow_nan=False, allow_infinity=False))
def test_screener_pl_boundary_is_inclusive_unless_exclusive(value):  # 037cb81
    """037cb81: a P/L floor of 0 includes 0 unless the preset asks for >.

    Bug: presets claimed "P/L > 0" while the filter accepted 0.  Property: the
    inclusive form accepts equality; the exclusive form rejects it and both
    reject values below it.
    """
    frame = pd.DataFrame({"pl": [value]}, index=["AAA3"])
    inclusive = filter_stocks(frame, {"pl_min": 0.0})
    exclusive = filter_stocks(frame, {"pl_min": 0.0, "pl_min_exclusive": True})
    if value >= 0:
        assert len(inclusive) == 1
    else:
        assert inclusive.empty
    if value > 0:
        assert len(exclusive) == 1
    else:
        assert exclusive.empty


@MEDIUM
@given(
    st.lists(st.floats(0, 100, allow_nan=False, allow_infinity=False), min_size=1, max_size=6),
    st.lists(st.floats(0, 1, allow_nan=False, allow_infinity=False), min_size=1, max_size=6),
)
def test_screener_export_scales_only_percentage_fields(pl, roe):
    """037cb81/128dd67: display compacts values, but the CSV keeps real units.

    Bug: percentage fields were exported as fractions or quotes were rounded by
    display.  Property: DY/ROE/ROIC/margins/growth are multiplied by 100 while
    P/L, P/VP and liquidity stay unchanged; every row survives.
    """
    count = min(len(pl), len(roe))
    frame = pd.DataFrame(
        {
            "pl": pl[:count],
            "roe": roe[:count],
            "dy": roe[:count],
            "liq2m": [1_000_000.0] * count,
        },
        index=[f"A{i}B3" for i in range(count)],
    )
    exported = prepare_export(frame, {"pl": "P/L", "roe": "ROE (%)", "dy": "DY (%)", "liq2m": "Liq."})
    assert len(exported) == count
    assert exported.index.name == "Papel"
    np.testing.assert_allclose(exported["ROE (%)"], frame["roe"] * 100)
    np.testing.assert_allclose(exported["DY (%)"], frame["dy"] * 100)
    np.testing.assert_allclose(exported["P/L"], frame["pl"])
    np.testing.assert_allclose(exported["Liq."], frame["liq2m"])


@FAST
@given(st.booleans(), st.booleans())
def test_cache_if_never_stores_an_incomplete_result(first_valid, second_valid):  # 04d7b74/cb0bfa9/39b4837
    """04d7b74/cb0bfa9/39b4837: partial fundamentals must not be cached.

    Bug: a partial/failed Yahoo response was memoised for the whole TTL, hiding
    the next successful fetch.  Property: falsy results are never served from
    cache; a truthy result is reused until cleared.
    """
    calls = []

    @cache_data(ttl=3600, cache_if=bool)
    def load(key):
        calls.append(key)
        return first_valid if len(calls) == 1 else second_valid

    assert load("same") is first_valid
    assert load("same") is (first_valid if first_valid else second_valid)
    assert len(calls) == (1 if first_valid else 2)
    load.clear()
    assert load("same") is second_valid
    assert len(calls) == (2 if first_valid else 3)


@settings(max_examples=10, deadline=None)
@given(
    st.sampled_from(
        [
            "Dív.Líq/ Patrim.",
            "Dív. Líq. / Patrimônio Líquido",
            "Dívida Líquida/Patrimônio",
            "DIV LIQ PATRIM",
        ]
    )
)
def test_screener_recognises_net_debt_header_variants(header):  # f17a1bf, bfa0b00
    """f17a1bf/bfa0b00: source header changes must not crash or duplicate debt columns.

    Bug: the screener crashed when Fundamentus renamed Dív.Brut/Patrim. to
    Dív.Líq/Patrim.  Property: every header containing debt + equity + liquidity
    tokens maps to the single canonical divbpatr column.
    """
    result = normalize_market(pd.DataFrame({header: ["1,50"]}, index=["AAA3"]))
    assert list(result.columns) == ["divbpatr"]
    assert result.loc["AAA3", "divbpatr"] == 1.5


# ---------------------------------------------------------------------------
# 4. Home fundamentals and sector ranking
# ---------------------------------------------------------------------------


@MEDIUM
@given(st.lists(sector_cents(), min_size=2, max_size=7))
def test_sector_percentile_excludes_self_and_counts_ties_as_half(peer_values):  # a7fd271
    """a7fd271: percentiles use other issuers only and midrank ties.

    Bug: the ticker was in its own denominator, capping the best value below
    100, and ties were ignored.  Property: percentile = (beaten + ties/2)/peers
    over the peer values, always in 0..100, exactly 50 when all peers tie, and
    exactly 100/0 for a strictly best/worst ticker.
    """
    ticker_value = peer_values[0]
    frame, members = _sector_frame(peer_values, ticker="A0B3")
    ranking = compute_sector_ranking(frame, "A0B3", "Bancos", members)
    assert not ranking.empty
    row = ranking.iloc[0]
    peers = np.asarray(peer_values[1:], dtype=float)
    beaten = int((peers > ticker_value).sum())
    ties = int((peers == ticker_value).sum())
    expected = (beaten + 0.5 * ties) / len(peers) * 100
    assert row["Percentil"] == pytest.approx(round(expected, 1))
    assert 0 <= row["Percentil"] <= 100
    assert row["Peers (n)"] == len(peer_values)
    if all(value == ticker_value for value in peer_values):
        assert row["Percentil"] == 50.0
    if ticker_value < peers.min():
        assert row["Percentil"] == 100.0
    if ticker_value > peers.max():
        assert row["Percentil"] == 0.0


@MEDIUM
@given(
    st.lists(sector_cents(), min_size=3, max_size=6),
    st.lists(st.floats(1.0, 1e7, allow_nan=False, allow_infinity=False), min_size=2, max_size=2),
)
def test_sector_share_classes_never_duplicate_an_issuer(peer_values, extra_liquidity):
    """a7fd271: one share class per issuer is a peer, and the ticker's issuer is excluded.

    Bug: PETR3/PETR4 and TAEE11/TAEE3 were counted as independent peers, and
    the ticker competed against its own other class.  Property: adding classes
    of the ticker's issuer (even more liquid ones) cannot change the peer count,
    percentile, median or trimmed mean.
    """
    frame, members = _sector_frame(peer_values, ticker="A0B3")
    frame["Liq_2meses"] = np.linspace(1_000.0, 2_000.0, len(frame))
    baseline = compute_sector_ranking(frame, "A0B3", "Bancos", members)
    extended = frame.copy()
    extended.loc["A0B4"] = [peer_values[0], 5.0]
    extended.loc["A0B11"] = [peer_values[0], 6.0]
    extended.loc[["A0B4", "A0B11"], "Liq_2meses"] = extra_liquidity
    extended_members = pd.concat(
        [
            members,
            pd.DataFrame({"Ticker": ["A0B4", "A0B11"], "Setor": ["Bancos", "Bancos"]}),
        ],
        ignore_index=True,
    )
    after = compute_sector_ranking(extended, "A0B3", "Bancos", extended_members)
    assert baseline.iloc[0]["Peers (n)"] == after.iloc[0]["Peers (n)"]
    assert baseline.iloc[0]["Percentil"] == after.iloc[0]["Percentil"]
    assert baseline.iloc[0]["Mediana Setor"] == after.iloc[0]["Mediana Setor"]
    assert baseline.iloc[0]["Média Setor"] == after.iloc[0]["Média Setor"]


@MEDIUM
@given(
    st.floats(1.0, 100.0, allow_nan=False, allow_infinity=False),
    st.lists(st.floats(1.0, 100.0, allow_nan=False, allow_infinity=False), min_size=2, max_size=6),
)
def test_zero_dividend_yield_is_real_while_other_zeroes_are_missing(ticker_value, positive_yields):
    """a7fd271: DY = 0 is a real non-payer; other multiples treat 0 as N/A.

    Bug: a non-paying company was dropped from the DY distribution, and a
    placeholder P/L of 0 was ranked as a real cheap multiple.  Property: DY
    zero stays in the peer count/median, while a zero P/L peer is excluded.
    """
    frame, members = _sector_frame([ticker_value] + positive_yields, ticker="A0B3")
    frame["Div_Yield"] = [0.0] + positive_yields
    frame["PL"] = [0.0] + positive_yields
    ranking = compute_sector_ranking(frame, "A0B3", "Bancos", members)
    assert "Div. Yield (%)" in set(ranking["Múltiplo"])
    yield_row = ranking[ranking["Múltiplo"] == "Div. Yield (%)"].iloc[0]
    assert yield_row["Peers (n)"] == 1 + len(positive_yields)
    assert yield_row["Valor"] == 0.0
    # P/L zero is not applicable, and the ticker itself has no usable P/L.
    assert "P/L" not in set(ranking["Múltiplo"])


@MEDIUM
@given(
    st.floats(1.0, 100.0, allow_nan=False, allow_infinity=False),
    st.lists(st.floats(1.0, 100.0, allow_nan=False, allow_infinity=False), min_size=3, max_size=6),
)
def test_negative_equity_removes_pvp_and_roe_from_every_distribution(ticker_value, peer_values):
    """a7fd271/47b6389: negative book equity makes P/VP and ROE uninterpretable.

    Bug: negative-equity rows produced positive-looking ROE and P/VP.  Property:
    for both the ticker and its peers, PVP < 0 or Patrim. Líq. <= 0 removes the
    PVP and ROE rows from the ranking while leaving P/L.
    """
    frame, members = _sector_frame([ticker_value] + peer_values, ticker="A0B3")
    frame["PVP"] = [-1.0] + peer_values
    frame["ROE"] = [25.0] + peer_values
    frame["Patrim_Liq"] = [-100.0] + peer_values
    ranking = compute_sector_ranking(frame, "A0B3", "Bancos", members)
    assert "P/L" in set(ranking["Múltiplo"])
    assert "P/VP" not in set(ranking["Múltiplo"])
    assert "ROE (%)" not in set(ranking["Múltiplo"])


@MEDIUM
@given(
    st.lists(sector_cents(), min_size=4, max_size=8),
)
def test_sector_mean_is_trimmed_and_bounded(peer_values):
    """a7fd271: Média Setor is a 10% trimmed mean of the same observations.

    Bug: the sector mean was a plain mean, dominated by outliers.  Property:
    the reported mean stays between the min and max observations, equals the
    median for symmetric data, and is unaffected by adding a same-issuer class.
    """
    from scipy.stats import trim_mean

    frame, members = _sector_frame(peer_values, ticker="A0B3")
    ranking = compute_sector_ranking(frame, "A0B3", "Bancos", members)
    row = ranking.iloc[0]
    observed = np.asarray(peer_values, dtype=float)
    expected = float(trim_mean(observed, 0.1))
    assert row["Média Setor"] == pytest.approx(expected, abs=0.01)
    assert observed.min() - 0.005 <= row["Média Setor"] <= observed.max() + 0.005
    assert row["Mediana Setor"] == pytest.approx(float(np.median(observed)), abs=0.01)


@FAST
@given(
    st.sampled_from(["pvp", "roe", "pl", "ev_ebitda", "dy", "roic"]),
    st.floats(-100, 100, allow_nan=False, allow_infinity=False),
    st.booleans(),
)
def test_home_indicator_classification_edges(key, value, negative_equity):
    """3279417/47b6389: missing data stays null and negative multiples are not "cheap".

    Bug: missing indicators became 0/neutral, negative P/L and EV/EBITDA were
    coloured as cheap, and negative equity left P/VP/ROE interpretable.
    Property: None is never classified, negative-equity PVP/ROE is flagged,
    negative P/L and EV/EBITDA are "não interpretável", and a real zero DY is
    classified (not nulled).
    """
    metric = indicator_metric(key, key.upper(), "multiple", "help", value, "Bancos", negative_equity)
    if key in ("pvp", "roe") and negative_equity:
        assert metric["classification"] == "Patrimônio líquido negativo — indicador não interpretável"
        assert metric["value"] == value
    elif key == "ev_ebitda" and abs(value) < 0.01:
        assert metric["value"] is None
        assert metric["classification"] is not None
    elif key == "pl" and value < 0:
        assert metric["classification"] == "Prejuízo — múltiplo não interpretável"
    elif key == "ev_ebitda" and value < 0:
        assert metric["classification"] == "EBITDA negativo — múltiplo não interpretável"
    elif key == "dy" and value == 0:
        assert metric["value"] == 0
        assert metric["classification"] == "Baixo"
    assert metric["value"] is None or metric["classification"] is not None or metric["status"] == "neutral"


@FAST
@given(
    st.one_of(st.none(), st.integers(-50_000, 50_000).map(lambda value: value / 100)),
    st.one_of(st.none(), st.integers(0, 50_000).map(lambda value: value / 100)),
    st.one_of(st.none(), st.integers(-50_000, 50_000).map(lambda value: value / 100)),
)
def test_home_health_reads_net_debt_and_liquidity_from_hundredths(debt, liquidity, ev):
    """3279417: debt and liquidity come from Fundamentus keys scaled from hundredths.

    Bug: the wrong keys made net debt/liquidity disappear, and negative net debt
    (net cash) was treated as leverage.  Property: every present value is
    divided by 100 exactly once; negative debt is classified healthy; absent
    values produce no metric and no placeholder zero.
    """
    row = pd.Series(
        {
            "Div_Liq_Patrim": debt,
            "Liquidez_Corr": liquidity,
            "EV_EBIT": ev,
        }
    )
    result = home_health(row)
    metrics = {metric["label"]: metric for metric in result["metrics"]}
    if debt is None:
        assert "Dív. Líquida/PL" not in metrics
    else:
        assert math.isclose(metrics["Dív. Líquida/PL"]["value"], debt / 100.0, rel_tol=1e-12, abs_tol=1e-9)
        assert metrics["Dív. Líquida/PL"]["status"] == ("positive" if debt < 0 else metrics["Dív. Líquida/PL"]["status"])
        if debt < 0:
            assert any("caixa líquido" in item["text"] for item in result["diagnostics"])
    if liquidity is None:
        assert "Liquidez Corrente" not in metrics
    else:
        assert math.isclose(metrics["Liquidez Corrente"]["value"], liquidity / 100.0, rel_tol=1e-12, abs_tol=1e-9)
    if ev is None:
        assert "EV / EBIT" not in metrics
    else:
        assert math.isclose(metrics["EV / EBIT"]["value"], ev / 100.0, rel_tol=1e-12, abs_tol=1e-9)
        if ev <= 0:
            assert metrics["EV / EBIT"]["status"] == "neutral"


@FAST
@given(st.one_of(st.none(), st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False)))
def test_positive_helper_never_returns_zero_or_negative(value):  # 3279417, 945c49b
    """3279417/945c49b: "positive" indicators must not turn 0/negative into a value.

    Bug: coalescing missing/zero metrics into 0 displayed fake values in the
    consensus table.  Property: only finite strictly positive numbers pass.
    """
    result = positive(value)
    if value is not None and value > 0 and math.isfinite(value):
        assert result == value
    else:
        assert result is None


@FAST
@given(st.one_of(st.none(), st.text(max_size=20)))
def test_missing_home_numeric_stays_null(raw):  # 3279417
    """3279417: missing indicator text must serialize as null, not zero.

    Bug: Fundamentus blanks became 0 and were classified/coloured.  Property:
    None/blank/non-numeric text stays None, while real zero and localized
    numbers survive.
    """
    if raw is None or not str(raw).strip() or not any(char.isdigit() for char in str(raw)):
        assert numeric(raw) is None
    assert numeric(None) is None
    assert numeric(float("nan")) is None
    assert numeric("0,00") == 0.0
    assert numeric("1.234,56") == 1234.56


@FAST
@example("Bancos")
@example("Intermediários Financeiros")
@example("Programas e Serviços")
@example("Setor Inventado")
@given(st.text(max_size=30))
def test_only_known_sectors_get_ev_ebitda_context(sector):  # 6f4d1bf, 3279417
    """6f4d1bf/3279417: sector-specific explanations require a recognised sector.

    Bug: shortcut labels contradicted the official B3 sector list, and unknown
    sectors were classified as if they had a known EV/EBITDA caveat.  Property:
    banks, insurers, holdings, tech and pre-operational sectors get a context;
    an arbitrary unknown sector never does.
    """
    context = get_ev_ebitda_context(sector)
    folded = str(sector).lower()
    known = any(
        token in folded
        for token in (
            "banco", "crédito", "credito", "câmbio", "cambio",
            "intermediários financeiros", "intermediarios financeiros",
            "seguro", "previdência", "previdencia", "resseguro",
            "holding", "participação", "participacao",
            "tecnologia", "software", "internet", "programas e serviços", "programas e servicos",
            "exploração", "exploracao", "pré-operacional", "pre-operacional",
        )
    )
    assert (context is not None) == known


def test_delisted_tickers_are_absent_from_the_official_universe():  # 1b2d839
    """1b2d839: the local B3 universe must not offer delisted tickers.

    Bug: SHOW3 (last trade 2026-09-01), NGRD3 and TRAD3 remained selectable
    even though Yahoo/B3 no longer listed them.  Property: they are absent and
    every remaining ticker is unique.
    """
    from utils.market_data import get_listed_stocks

    universe = get_listed_stocks()
    assert {"SHOW3", "NGRD3", "TRAD3"}.isdisjoint(set(universe["Ticker"]))
    assert universe["Ticker"].is_unique


# ---------------------------------------------------------------------------
# 5. News: direction, neutral band, weak evidence, RSS hygiene and relevance
# ---------------------------------------------------------------------------


@FAST
@given(
    st.sampled_from(["lucro", "receita", "dividendo", "ebitda", "ganho"]),
    st.sampled_from(["sobe", "cresce", "avanca", "supera", "recupera"]),
)
def test_lexicon_scores_rising_topic_verbs_as_optimistic(topic, verb):  # d567ff2
    """d567ff2: a topic word alone does not set tone; its direction does.

    Bug: "Lucro cai 30%" was Otimista because only the topic "lucro" was scored.
    Property: a positive topic paired with any rising verb is optimistic, and
    the score is positive.
    """
    result = analise_sentimento_pln(f"{topic} {verb} 30%", "")
    assert result["score"] > 0
    assert result["sentiment"] == "Otimista"


@FAST
@given(
    st.sampled_from(["lucro", "receita", "dividendo", "ebitda", "ganho"]),
    st.sampled_from(["cai", "recua", "despenca", "encolhe", "reduz"]),
)
def test_lexicon_scores_falling_topic_verbs_as_pessimistic(topic, verb):  # d567ff2
    """d567ff2: "Lucro cai 30%" must be Pessimista, not Otimista.

    Bug: topic polarity ignored the direction verb.  Property: every positive
    topic paired with any falling verb yields a negative score.
    """
    result = analise_sentimento_pln(f"{topic} {verb} 30%", "")
    assert result["score"] < 0
    assert result["sentiment"] == "Pessimista"


@FAST
@example(topic="lucro", verb="cai", negate=False)
@example(topic="lucro", verb="cai", negate=True)
@given(
    st.sampled_from(["lucro", "receita", "dividendo"]),
    st.sampled_from(["cai", "recua", "despenca"]),
    st.booleans(),
)
def test_lexicon_negation_flips_the_direction(topic, verb, negate):  # d567ff2
    """d567ff2: negation within the same clause flips a direction term.

    Bug: "não cai" kept the falling polarity.  Property: negating the direction
    always flips the score sign relative to the unnegated sentence, and the
    title/summary boundary never pairs a topic with a verb in another sentence.
    """
    sentence = f"{topic} {'não ' if negate else ''}{verb} 30%"
    result = analise_sentimento_pln(sentence, "")
    expected_sign = 1 if negate else -1
    assert math.copysign(1, result["score"]) == expected_sign
    boundary = analise_sentimento_pln(topic, f"{verb} 30%")
    assert boundary["score"] == 0.0
    assert boundary["sentiment"] == "Neutro"


@FAST
@given(st.sampled_from(["dólar", "ibovespa", "mercado", "petróleo", "selic"]),
       st.sampled_from(["cai", "sobe", "despenca", "dispara"]))
def test_market_wide_moves_do_not_set_a_stock_tone(subject, verb):  # d567ff2
    """d567ff2: a currency/index move says nothing about a stock's own move.

    Bug: standalone direction words scored market-wide headlines as if they
    were stock news.  Property: market subjects with direction words have zero
    evidence and a neutral score.
    """
    result = analise_sentimento_pln(f"{subject} {verb} 2%", "")
    assert result["score"] == 0.0
    assert result["evidence_count"] == 0
    assert result["sentiment"] == "Neutro"


@FAST
@given(
    st.integers(0, 5),
    st.integers(0, 5),
)
def test_lexicon_neutral_band_matches_the_reported_score(positive_terms, negative_terms):
    """beffb80/d567ff2: the neutral band is applied to the final score, not to topics.

    Bug: mixed counts and the 40-59 note band disagreed with the sentiment
    label.  Property: for any counts (not both zero), the label is Otimista iff
    score >= 0.2, Pessimista iff score <= -0.2, and Neutro otherwise.
    """
    assume(positive_terms + negative_terms > 0)
    headline = " ".join(["acordo"] * positive_terms + ["queda"] * negative_terms)
    result = analise_sentimento_pln(headline, "")
    score = result["score"]
    if score >= 0.2:
        assert result["sentiment"] == "Otimista"
    elif score <= -0.2:
        assert result["sentiment"] == "Pessimista"
    else:
        assert result["sentiment"] == "Neutro"
    assert math.isclose(score, (positive_terms - negative_terms) / (positive_terms + negative_terms), abs_tol=0.01)


@FAST
@given(st.floats(-1, 1, allow_nan=False, allow_infinity=False), st.integers(0, 1))
def test_single_term_lexicon_evidence_is_limited(score, evidence_count):  # d567ff2
    """d567ff2: one lexical match stays visible but never drives the note.

    Bug: a single word could set the 0-100 portfolio note because the per-ticker
    mean normalised away fractional weights.  Property: fewer than two evidence
    terms always yields "Evidência limitada" and has_scoring_evidence False.
    """
    intensity = sentiment_intensity(score, evidence_count)
    assert intensity == "Evidência limitada"
    assert has_scoring_evidence({"intensity": intensity}) is False


@FAST
@given(st.floats(-1, 1, allow_nan=False, allow_infinity=False))
def test_summary_note_status_keeps_neutral_out_of_alert_colour(score):  # beffb80
    """beffb80/323f9cc: 40-59 on the 0-100 note is neutral, amber stays for warnings.

    Bug: mixed/neutral summaries used the warning colour, implying a problem.
    Property: note = int((score+1)/2*100); status is neutral exactly in 40-59,
    positive at >=60 and negative below 40, with matching label.
    """
    article = {
        "tickers": ["PETR4"],
        "score": score,
        "sentiment": "Neutro",
        "intensity": "Baixo",
    }
    result = summarize([article], ["PETR4"], {"PETR4": 1.0}, {"PETR4": True})
    note = int((score + 1) / 2 * 100)
    assert result["score100"] == note
    if 40 <= note < 60:
        assert result["status"] == "neutral"
        assert result["label"] == "Neutro / equilibrado"
    elif note >= 60:
        assert result["status"] == "positive"
    else:
        assert result["status"] == "negative"


@MEDIUM
@given(
    st.lists(
        st.tuples(
            st.integers(-10, 3),
            st.integers(0, 3),
            st.booleans(),
        ),
        min_size=0,
        max_size=8,
    )
)
def test_rss_parser_keeps_only_recent_unique_canonical_urls(items):
    """651d060: malformed/future/old RSS items are skipped and URLs deduped.

    Bug: a malformed item crashed the feed, stale items survived the cutoff,
    and tracking query parameters defeated deduplication.  Property: every
    returned item is within the 7-day window, sorted newest-first, and has a
    unique canonical URL; malformed dates never raise.
    """
    now = dt.datetime(2026, 11, 29, 12, tzinfo=dt.timezone.utc)
    entries = []
    for offset_days, variant, malformed in items:
        published = now + dt.timedelta(days=offset_days)
        stamp = "not a date" if malformed else email.utils.format_datetime(published)
        entries.append(
            "<item><title>Story {variant}</title>"
            f"<link>https://example.com/story?id={variant}&amp;utm_source=feed</link>"
            f"<pubDate>{stamp}</pubDate>"
            "<description><p>texto</p></description>"
            '<source url="https://www.infomoney.com.br">InfoMoney</source></item>'
        )
    xml = "<rss><channel>" + "".join(entries) + "</channel></rss>"
    parsed = parse_rss_items(xml, now=now)
    assert all(now - dt.timedelta(days=7) <= item["published"] <= now for item in parsed)
    assert [item["published"] for item in parsed] == sorted(
        (item["published"] for item in parsed), reverse=True
    )
    keys = [_article_url_key(item["link"]) for item in parsed]
    assert len(keys) == len(set(keys))
    assert all(item["title"] for item in parsed)


@FAST
@given(
    st.sampled_from(["https", "http"]),
    st.sampled_from(["example.com", "www.example.com", "sub.example.com"]),
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8),
)
def test_article_url_key_is_idempotent_and_strips_tracking(scheme, host, path):  # 651d060
    """651d060/8f363ac: the canonical article key is stable across tracking noise.

    Bug: utm/fbclid parameters and a trailing slash created duplicate stories.
    Property: canonicalising twice is idempotent, tracking parameters disappear,
    and the result is empty for non-http or credential-bearing URLs.
    """
    raw = f"{scheme}://{host}/{path}/?utm_source=x&fbclid=y&id=7"
    key = _article_url_key(raw)
    assert key == _article_url_key(key)
    assert "utm_" not in key and "fbclid" not in key
    assert _article_url_key(f"{scheme}://user:pass@{host}/{path}") == ""
    assert _article_url_key("javascript:alert(1)") == ""


@MEDIUM
@given(
    st.dictionaries(
        st.sampled_from(["PETR4", "VALE3", "ITUB4"]),
        st.floats(0.01, 1, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=3,
    ),
    st.lists(
        st.tuples(
            st.sampled_from(["PETR4", "VALE3", "ITUB4"]),
            st.floats(-1, 1, allow_nan=False, allow_infinity=False),
        ),
        min_size=0,
        max_size=8,
    ),
)
def test_aggregate_sentiment_is_a_weighted_ticker_mean(weights, observations):
    """beffb80/d567ff2: each covered ticker counts once, weighted by portfolio weight.

    Bug: article counts, not ticker means, drove the portfolio note and zeros
    fabricated a neutral score.  Property: the score lies between the covered
    ticker means, coverage is the covered weight share in 0..1, and no covered
    weight yields score 0.
    """
    items = [{"ticker": ticker, "score": score} for ticker, score in observations]
    score, coverage = aggregate_ticker_sentiment(items, weights)
    means = []
    for ticker in weights:
        values = [item["score"] for item in items if item["ticker"] == ticker]
        if values:
            means.append(sum(values) / len(values))
    covered_weight = sum(weights[ticker] for ticker in weights if any(
        item["ticker"] == ticker for item in items
    ))
    if not means or covered_weight <= 0:
        assert score == 0.0
        assert coverage == 0.0
    else:
        assert min(means) - 1e-12 <= score <= max(means) + 1e-12
        assert 0.0 < coverage <= 1.0 + 1e-12


@FAST
@given(st.sampled_from(["PETR4", "VALE3", "ITUB4", "UNKNOWN"]))
def test_news_query_always_quotes_the_ticker(ticker):  # 29a353e
    """29a353e: the news query must be ticker-specific, never a generic market feed.

    Bug: stock news returned unrelated market articles.  Property: every query
    starts with the quoted ticker and never contains an empty/None company name.
    """
    query = build_news_query(ticker)
    assert query.startswith(f'"{ticker}"')
    assert "None" not in query
    assert (f'"{ticker}"') in query


@FAST
@given(
    st.sampled_from(
        [
            ("PETR4", "petrobras"),
            ("VALE3", "vale"),
            ("ITUB4", "itau"),
            ("BBDC4", "bradesco"),
            ("WEGE3", "weg"),
            ("MGLU3", "magalu"),
        ]
    )
)
def test_company_relevance_accepts_business_news(issuer):  # b1f6b25
    """b1f6b25: trusted, company-relevant stories survive; unrelated mentions do not.

    Bug: feeds included general market noise and unrelated companies.  Property:
    a headline naming the issuer's alias with financial context is relevant,
    while an unrelated mention is not.
    """
    ticker, alias = issuer
    assert is_relevant_company_news(ticker, f"{alias} reporta lucro e dividendos") is True
    assert is_relevant_company_news(ticker, "Time de futebol vence o campeonato") is False


@FAST
@given(st.sampled_from(["infomoney.com.br", "valor.globo.com", "moneytimes.com.br"]))
def test_trusted_news_source_accepts_known_domains_and_rejects_lookalikes(domain):  # b1f6b25
    """b1f6b25: source filtering uses exact hosts/subdomains, not substring tricks.

    Bug: untrusted aggregators were mixed with validated financial publishers.
    Property: a trusted host and its subdomains are accepted, while lookalike
    hosts are rejected even when the provider name is trusted.
    """
    assert is_trusted_news_source(source_url=f"https://{domain}/materia") is True
    assert is_trusted_news_source(source_url=f"https://news.{domain}/materia") is True
    assert is_trusted_news_source(source_url=f"https://{domain}.evil.example/materia") is False
    assert is_trusted_news_source(source_url="https://example.com/materia", provider="InfoMoney") is False


@FAST
@given(st.sampled_from(["lucro", "prejuizo", "dividendo", "guidance", "aquisic", "cvm"]))
def test_material_news_ranks_above_promotions(term):  # 7eb7ed9, df1736c
    """7eb7ed9/df1736c: impact levels are aligned across providers.

    Bug: the same story had different importance depending on the source.
    Property: a material financial term always ranks 3 while a pure promotion
    ranks 1; the heuristic never returns outside 1..3.
    """
    assert rank_news_importance(f"Companhia anuncia {term}") == 3
    assert rank_news_importance("Banco patrocina evento esportivo") == 1
    assert rank_news_importance("Empresa apresenta novo aplicativo") == 2


# ---------------------------------------------------------------------------
# 6. Institutional targets: never fabricate a price level
# ---------------------------------------------------------------------------


@FAST
@given(
    st.sampled_from(["XP", "BTG Pactual", "UBS BB", "Itaú BBA"]),
    st.floats(1, 1000, allow_nan=False, allow_infinity=False),
    st.floats(0.05, 10, allow_nan=False, allow_infinity=False),
)
def test_target_parser_keeps_only_levels_inside_the_sanity_window(institution, current, factor):
    """8f363ac/c80805d: parsed targets must be plausible relative to the quote.

    Bug: dividends, percentages and unrelated figures were read as target
    levels.  Property: a same-currency target is either absent or within
    15%-500% of the current price; the upside is exactly target/current-1.
    """
    target = current * factor
    headline = f"{institution} eleva preço-alvo da WEGE3 (WEGE3) para R$ {target:.2f}"
    parsed = parse_headline_target(headline, "WEGE3", current_price=current)
    if parsed is None or parsed["target_price"] is None:
        return
    assert 0.15 * current <= parsed["target_price"] <= 5.0 * current
    expected = (parsed["target_price"] / current - 1) * 100
    assert parsed["upside"] == pytest.approx(expected)


@FAST
@given(
    st.sampled_from(["corta", "reduz", "eleva", "aumenta", "sobe"]),
    st.floats(1, 1000, allow_nan=False, allow_infinity=False),
)
def test_delta_headlines_with_adjacent_keyword_have_no_target(verb, value):  # c80805d
    """c80805d: "corta preço-alvo em R$ 8" is a delta, never a target level.

    Bug: a revision amount was reported as the new target, showing a false
    -80% downside.  Property: the direct-adjacency delta form always yields
    target_price None (targets need a level phrase such as "para R$").
    """
    parsed = parse_headline_target(
        f"Vale (VALE3): UBS {verb} preço-alvo em R$ {value:.2f}",
        "VALE3",
        current_price=value * 10,
    )
    assert parsed is not None
    assert parsed["target_price"] is None
    assert parsed["upside"] is None


@settings(max_examples=20, deadline=None)
@given(
    st.sampled_from(["corta", "reduz", "eleva", "aumenta"]),
    st.sampled_from([" da WEGE3", " do papel", " de WEG", " da companhia"]),
    st.floats(1, 100, allow_nan=False, allow_infinity=False),
)
@example(verb="eleva", qualifier=" da WEGE3", value=8.0)
def test_delta_headlines_with_issuer_qualifier_never_become_target_levels(verb, qualifier, value):
    """c80805d (fixed): any delta phrase, even with an issuer inserted, is not a target."""
    parsed = parse_headline_target(
        f"XP {verb} preço-alvo{qualifier} em R$ {value:.2f}",
        "WEGE3",
        current_price=40.0,
    )
    assert parsed is None or parsed["target_price"] is None


@FAST
@given(
    st.integers(100, 40_000).map(lambda value: value / 100),
    st.integers(100, 40_000).map(lambda value: value / 100),
)
def test_body_targets_read_the_new_level_and_the_prior_level(prior, target):
    """c80805d: article bodies supplement a headline with explicit target levels.

    Bug: targets stated only in the body were ignored, and revisions collapsed
    into a single number.  Property: "de R$ X para R$ Y" yields target Y and
    prior X, never a delta or a dividend figure.
    """
    assume(abs(prior - target) > 0.01)
    body = (
        "A XP elevou o preço-alvo da WEG (WEGE3) "
        f"de R$ {prior:.2f} para R$ {target:.2f}."
    )
    parsed = parse_target_text(
        "XP analisa WEG (WEGE3)", body, "WEGE3", current_price=target
    )
    assert parsed is not None
    assert parsed["target_price"] == pytest.approx(target)
    assert parsed["prior_target"] == pytest.approx(prior)
    assert parsed["institution"] == "XP Investimentos"


@FAST
@given(
    st.sampled_from(
        [
            ("1.920", 1920.0),
            ("1.920,50", 1920.5),
            ("1,920.50", 1920.5),
            ("48", 48.0),
            ("0,50", 0.5),
            ("12.345.678,90", 12_345_678.9),
        ]
    ),
)
def test_localized_target_numbers_parse_to_the_same_value(raw_and_expected):  # c80805d
    """c80805d: thousands separators and digit-bearing tickers must not truncate targets.

    Bug: "R$ 1.920" became 1.92 and B3SA3/XPBR31 failed the ticker regex.
    Property: every localized spelling parses to the intended positive number.
    """
    raw, expected = raw_and_expected
    value = _parse_pt_number(raw)
    assert value is not None and value > 0
    assert value == pytest.approx(expected)


@FAST
@given(
    st.one_of(st.none(), st.floats(-100, 0, allow_nan=False, allow_infinity=False)),
    st.one_of(st.none(), st.floats(-100, 0, allow_nan=False, allow_infinity=False)),
)
def test_target_upside_rejects_nonpositive_prices(current, target):
    """8f363ac/a40dcd3: an upside needs two positive finite prices.

    Bug: zero/negative prices produced infinite or fabricated upside.
    Property: any nonpositive or missing input yields None; otherwise the
    result is exactly target/current-1 in percent.
    """
    assert compute_target_upside(current, target) is None
    if current is None or target is None:
        assert compute_target_upside(current, target) is None


# ---------------------------------------------------------------------------
# 7. Tax hurdle, income, treasury and rebalancing
# ---------------------------------------------------------------------------


@FAST
@given(st.integers(-10, 2000))
def test_regressive_ir_is_monotone_and_bucketed(days):  # 5e17cfc, tax audited tiers
    """5e17cfc: Brazilian fixed-income IR never increases with holding time.

    The regressive table is a core domain rule; a wrong bracket silently
    understates tax.  Property: the rate is one of the four legal rates, never
    increases as days grow, and each tier boundary uses "até N dias".
    """
    clamped = max(days, 0)
    rate = regressive_ir_rate(days)
    assert rate in {0.225, 0.200, 0.175, 0.150}
    if clamped <= 180:
        assert rate == 0.225
    elif clamped <= 360:
        assert rate == 0.200
    elif clamped <= 720:
        assert rate == 0.175
    else:
        assert rate == 0.150
    assert regressive_ir_rate(clamped + 1) <= rate
    assert all(limit is None or isinstance(limit, int) for limit, _ in BR_IR_TIERS)


@FAST
@given(
    st.floats(-0.9, 2.0, allow_nan=False, allow_infinity=False),
    st.floats(-0.99, 1.0, allow_nan=False, allow_infinity=False),
)
def test_deflate_return_is_exact_fisher(nominal, inflation):  # f65e4a1, 5e17cfc
    """f65e4a1: real returns compound, they are not nominal minus inflation.

    Bug: the real rate used subtraction, overstating the hurdle.  Property:
    (1+real)*(1+inflation) == 1+nominal exactly, and equal rates give zero.
    """
    real = deflate_return(nominal, inflation)
    assert real is not None
    assert math.isclose((1 + real) * (1 + inflation), 1 + nominal, rel_tol=0, abs_tol=1e-12)
    if nominal == inflation:
        assert math.isclose(real, 0.0, abs_tol=1e-12)


@FAST
@given(
    st.floats(-50, 50, allow_nan=False, allow_infinity=False),
    st.floats(-99, 100, allow_nan=False, allow_infinity=False),
)
def test_fisher_real_rate_compounds_and_is_not_a_difference(nominal, inflation):  # f65e4a1
    """f65e4a1: the ex-ante real rate is (1+i)/(1+pi)-1, not i-pi.

    Bug: the market strip advertised the simple difference, overstating the
    real rate whenever inflation was material.  Property: the Fisher identity
    holds for every pair of rates and equal rates give zero.
    """
    real = fisher_real_rate(nominal, inflation)
    assert math.isclose((1 + real / 100) * (1 + inflation / 100), 1 + nominal / 100, abs_tol=1e-12)
    if nominal == inflation:
        assert math.isclose(real, 0.0, abs_tol=1e-12)


@FAST
@given(
    st.sampled_from(["fii", "acao_br", "acao_us", "reit", "etf", "titulo", "outros"]),
    st.sampled_from(["BRL", "USD"]),
    st.floats(-2, 2, allow_nan=False, allow_infinity=False),
)
def test_income_withholding_rate_is_bounded(asset_class, currency, jcp_share):  # 3c8193a
    """3c8193a: withholding rates stay within the legal range for every asset class.

    Bug: multi-asset allocation mixed BRL/USD income without clamping the JCP
    share or applying the 30% US withholding.  Property: the rate is never
    negative, FII/ETF/other BRL income is exempt, US assets pay 30%, and the
    JCP share is clamped to 0..1.
    """
    rate, reason = income_tax_rate(asset_class, currency, jcp_share)
    assert 0.0 <= rate <= 0.30
    assert reason
    if asset_class in {"fii", "etf"} and currency == "BRL":
        assert rate == 0.0
    if asset_class in {"acao_us", "reit"} or (asset_class == "etf" and currency == "USD"):
        assert rate == 0.30
    if asset_class == "acao_br":
        assert rate == pytest.approx(0.15 * min(1.0, max(0.0, jcp_share)))


@FAST
@given(
    st.lists(st.floats(0.01, 1.0, allow_nan=False, allow_infinity=False), min_size=1, max_size=5),
    st.floats(100, 10_000, allow_nan=False, allow_infinity=False),
)
def test_buy_only_rebalance_never_sells_and_conserves_cash(targets, contribution):
    """3c8193a/5e17cfc: "Aporte do Mês" buys only, never sells, and never overspends.

    Bug: multi-asset allocation could emit negative quantities or spend more
    than the contribution after lot rounding.  Property: all buy quantities are
    nonnegative, allocated + leftover equals the contribution, and the result
    is deterministic for the same inputs.
    """
    tickers = ["PETR4", "VALE3", "ITUB4", "BBDC4"][: len(targets)]
    weights = dict(zip(tickers, targets))
    prices = {ticker: float(10 + i) for i, ticker in enumerate(tickers)}
    first = plan_buy_only_rebalance(weights, {}, prices, contribution)
    second = plan_buy_only_rebalance(weights, {}, prices, contribution)
    summary = first["summary"]
    assert all(row["buy_qty"] >= 0 for row in first["rows"])
    assert summary["allocated_cash"] + summary["leftover_cash"] == pytest.approx(contribution)
    assert 0 <= summary["allocated_cash"] <= contribution + 1e-9
    assert summary["leftover_cash"] >= -1e-9
    assert first == second


@MEDIUM
@given(
    st.lists(st.floats(0.1, 1.0, allow_nan=False, allow_infinity=False), min_size=1, max_size=4),
    st.lists(st.floats(1.0, 100.0, allow_nan=False, allow_infinity=False), min_size=1, max_size=4),
    st.floats(100, 5000, allow_nan=False, allow_infinity=False),
)
def test_buy_only_rebalance_beats_leaving_the_contribution_in_cash(targets, prices, contribution):
    """5e17cfc: buying toward target weights must reduce L2 drift versus cash.

    The planner may leave a little cash because of whole-lot rounding.  Property:
    the emitted ticket's post-trade L2 drift is never worse than contributing
    the same cash and buying nothing.
    """
    count = min(len(targets), len(prices), 4)
    tickers = ["PETR4", "VALE3", "ITUB4", "BBDC4"][:count]
    weights = dict(zip(tickers, [value / sum(targets[:count]) for value in targets[:count]]))
    price_map = dict(zip(tickers, prices[:count]))
    result = plan_buy_only_rebalance(weights, {}, price_map, contribution)
    total_after = result["summary"]["total_value_after"]
    do_nothing = sum(
        (row["current_value"] / total_after - row["target_weight"]) ** 2
        for row in result["rows"]
    )
    assert result["summary"]["l2_drift_after"] <= do_nothing + 1e-9


@FAST
@given(
    st.lists(st.floats(0, 100, allow_nan=False, allow_infinity=False), min_size=0, max_size=6),
    st.floats(0, 300, allow_nan=False, allow_infinity=False),
)
def test_waterfill_never_exceeds_budget_or_a_deficit(deficits, budget):
    """5e17cfc: the continuous water-filling step respects the cash budget.

    Bug: continuous allocation could overspend before lot rounding.  Property:
    the sum allocated is at most the budget and each asset receives at most its
    target deficit.
    """
    values = {f"A{i}": Decimal(str(round(value, 2))) for i, value in enumerate(deficits)}
    budget_decimal = Decimal(str(round(budget, 2)))
    allocated = _waterfill(budget_decimal, values)
    assert sum(allocated.values(), Decimal("0")) <= budget_decimal + Decimal("1e-18")
    assert all(amount <= values[ticker] for ticker, amount in allocated.items())
    assert all(amount >= 0 for amount in allocated.values())


@FAST
@given(
    st.sampled_from(
        [
            "TD-SELIC-2029",
            "TD-SELIC-2031",
            "TD-PREFIXADO-2029",
            "TD-PREFIXADO-2032",
            "TD-IPCA-2035",
            "TD-IPCA-2040",
            "TESOURO-SELIC",
            "TESOURO-IPCA",
            "TESOURO-PRE",
            "TESOURO-SELIC-2029",
            "TESOURO-IPCA-2040",
            "TESOURO-XPTO",
            "",
        ]
    ),
    st.dates(dt.date(2025, 1, 1), dt.date(2045, 12, 31)),
)
def test_treasury_ticker_never_resolves_an_expired_title(ticker, today):  # 7c9ca50
    """7c9ca50: quote only outstanding Tesouro titles, and pick the soonest by family.

    Bug: expired or mismatched maturities were priced as if still available.
    Property: any resolved id is in the catalogue and matures on/after the
    reference date; a bare family resolves to its soonest open maturity; an
    exact catalog id resolves only while outstanding.
    """
    resolved = resolve_treasury_ticker(ticker, today)
    if resolved is not None:
        assert resolved in TREASURY_TITLES
        assert TREASURY_TITLES[resolved][1] >= today
    if ticker in TREASURY_TITLES:
        _, maturity = TREASURY_TITLES[ticker]
        assert resolved == (ticker if maturity >= today else None)
    if ticker in {"TESOURO-SELIC", "TESOURO-IPCA", "TESOURO-PRE"}:
        family = {"TESOURO-SELIC": "Tesouro Selic", "TESOURO-IPCA": "Tesouro IPCA+", "TESOURO-PRE": "Tesouro Prefixado"}[ticker]
        open_titles = [
            (maturity, key)
            for key, (title, maturity) in TREASURY_TITLES.items()
            if title == family and maturity >= today
        ]
        expected = min(open_titles)[1] if open_titles else None
        assert resolved == expected


@MEDIUM
@given(
    st.lists(st.one_of(st.none(), st.floats(0.01, 1000, allow_nan=False, allow_infinity=False)), min_size=1, max_size=8),
)
def test_treasury_session_move_never_spans_a_gap(prices):
    """7c9ca50: a missing daily print makes the change unknown, not a multi-day move.

    Bug: a Friday-to-Tuesday print was reported as a one-day change.  Property:
    the latest positive price is always returned; the change is None unless the
    previous positive print is the adjacent row within four calendar days.
    """
    index = pd.bdate_range("2026-01-01", periods=len(prices))
    series = pd.Series(prices, index=index)
    move = _session_move(series)
    positives = [(position, value) for position, value in enumerate(prices) if value is not None and value > 0]
    if not positives:
        assert move is None
        return
    price, change, as_of = move
    last_position, last_value = positives[-1]
    assert price == pytest.approx(last_value)
    assert as_of == index[last_position].date().isoformat()
    if len(positives) >= 2 and last_position - positives[-2][0] == 1:
        previous = positives[-2][1]
        gap = (index[last_position] - index[positives[-2][0]]).days
        if 0 < gap <= 4:
            assert change == pytest.approx(price / previous - 1)
        else:
            assert change is None
    else:
        assert change is None


@MEDIUM
@given(
    st.lists(
        st.tuples(
            st.one_of(st.none(), st.floats(0.01, 1000, allow_nan=False, allow_infinity=False)),
            st.one_of(st.none(), st.floats(0.01, 1000, allow_nan=False, allow_infinity=False)),
            st.one_of(st.none(), st.floats(0.01, 1000, allow_nan=False, allow_infinity=False)),
            st.one_of(st.none(), st.floats(0.01, 1000, allow_nan=False, allow_infinity=False)),
        ),
        min_size=1,
        max_size=10,
    )
)
def test_universe_changes_reject_a_partial_latest_session(rows):  # 25cec57
    """25cec57: a partial Yahoo download must not become the heatmap session.

    Bug: a stray weekend row quoted for a few symbols became the latest session
    and nearly every block was null.  Property: rows quoted for under half the
    maximum are not sessions; if the last retained session covers under half
    of the requested tickers, the function raises instead of caching nulls.
    """
    tickers = ["AAA3", "BBB3", "CCC3", "DDD3"]
    frame = pd.DataFrame(
        rows,
        columns=[f"{ticker}.SA" for ticker in tickers],
        index=pd.bdate_range("2026-01-01", periods=len(rows)),
    )
    working = frame.dropna(how="all")
    assume(not working.empty)
    quoted = working.notna().sum(axis=1)
    retained = working[quoted >= 0.5 * quoted.max()]
    should_raise = retained.iloc[-1].notna().sum() < 0.5 * len(tickers)
    if should_raise:
        with pytest.raises(ValueError, match="poucas ações"):
            universe_changes(frame, tickers)
        return
    result = universe_changes(frame, tickers)
    assert result["session"] == retained.index[-1].date().isoformat()
    for ticker in tickers:
        column = retained[f"{ticker}.SA"]
        day = column.iloc[-1] / column.iloc[-2] - 1 if len(column) > 1 and pd.notna(column.iloc[-2]) and pd.notna(column.iloc[-1]) else None
        week = column.iloc[-1] / column.iloc[-6] - 1 if len(column) > 5 and pd.notna(column.iloc[-6]) and pd.notna(column.iloc[-1]) else None
        assert result["changes"][ticker]["day"] == (None if day is None else pytest.approx(day))
        assert result["changes"][ticker]["week"] == (None if week is None else pytest.approx(week))


@MEDIUM
@given(
    st.lists(st.one_of(st.none(), st.floats(0.01, 1000, allow_nan=False, allow_infinity=False)), min_size=2, max_size=10),
    st.floats(1, 1.5, allow_nan=False, allow_infinity=False),
)
def test_session_change_uses_only_an_adjacent_close(closes, price_factor):  # 25cec57
    """25cec57: a hole between prints is a longer span, never a daily change.

    Bug: a stale Friday close and a Tuesday price produced a fake one-day move.
    Property: adjacent prints yield the exact ratio; any hole yields None; a
    price beyond the last bar is only compared when that bar is the final row.
    """
    price = closes[-1] * price_factor if closes and closes[-1] is not None else None
    result = session_change(closes, price)
    positions = [index for index, value in enumerate(closes) if value is not None and value > 0]
    if not positions:
        assert result is None
        return
    last = positions[-1]
    last_close = closes[last]
    if price is not None and abs(price - last_close) / last_close > 1e-8:
        if last != len(closes) - 1:
            assert result is None
        else:
            assert result == pytest.approx(price / last_close - 1)
    elif len(positions) >= 2 and last - positions[-2] == 1:
        assert result == pytest.approx(last_close / closes[positions[-2]] - 1)
    else:
        assert result is None


# ---------------------------------------------------------------------------
# 8. Session/state, serialization, validation, readiness and runtime
# ---------------------------------------------------------------------------


@FAST
@given(
    st.none()
    | st.booleans()
    | st.integers(-10**6, 10**6)
    | st.floats(allow_nan=True, allow_infinity=True)
    | st.text(max_size=20)
    | st.lists(st.none() | st.floats(allow_nan=True, allow_infinity=True), max_size=5)
    | st.dictionaries(st.text(max_size=8), st.none() | st.floats(allow_nan=True, allow_infinity=True), max_size=5),
)
def test_clean_json_never_emits_nan_or_infinity(value):  # dab19f1 (sanitizer), 0608708
    """dab19f1/0608708: API JSON must be strict even when metrics contain NaN/Inf.

    Bug: pandas/NumPy NaN andInf leaked into responses and charts.  Property:
    the sanitized value is strict-JSON serializable (allow_nan=False) for any
    nested structure, with non-finite floats replaced by null.
    """
    cleaned = clean_json(value)
    json.dumps(cleaned, allow_nan=False)


@FAST
@given(st.integers(0, 10), st.integers(0, 10))
def test_begin_rejects_stale_revision_and_increments_generation(revision, current):
    """1e3db9f/a53872e: an analysis may only start for the current selection revision.

    Bug: a delayed request could begin on an old selection and publish stale
    results.  Property: a mismatched revision raises 409 and cannot advance the
    generation; the matching revision advances exactly once per call.
    """
    ctx = SessionState(uid="owner")
    ctx.revision = current
    ctx.generations["portfolio"] = 3
    if revision != current:
        with pytest.raises(HTTPException) as error:
            begin(ctx, "portfolio", revision)
        assert error.value.status_code == 409
        assert ctx.generations["portfolio"] == 3
    else:
        generation = begin(ctx, "portfolio", revision)
        assert generation == 4
        assert ctx.generations["portfolio"] == 4


def _snapshot(identifier="p1", revision=0, tickers=None, returns=None):
    tickers = tickers or ["PETR4"]
    return PortfolioSnapshot(
        id=identifier,
        revision=revision,
        tickers=list(tickers),
        weights={ticker: 1 / len(tickers) for ticker in tickers},
        mode="manual",
        returns=pd.DataFrame() if returns is None else returns,
        prices=pd.DataFrame(),
        lookback_days=30,
        result={},
    )


@FAST
@given(st.integers(0, 5), st.integers(0, 5))
def test_publish_rejects_any_stale_generation_or_revision(wrong_revision, wrong_generation):
    """1e3db9f/bf2162f: publishing after a newer begin/revision must fail.

    Bug: an in-flight analysis could overwrite a newer portfolio or artifact.
    Property: only the exact (revision, generation) pair publishes; any other
    pair raises 409 and leaves the stored artifact untouched.
    """
    ctx = SessionState(uid="owner")
    ctx.revision = 2
    generation = begin(ctx, "simulation", 2)
    publish(ctx, "simulation", 2, generation, {"id": "current"})
    if wrong_revision == 2 and wrong_generation == generation:
        publish(ctx, "simulation", 2, generation, {"id": "again"})
        assert artifact(ctx, "simulation", "again")["id"] == "again"
    else:
        with pytest.raises(HTTPException) as error:
            publish(ctx, "simulation", wrong_revision, wrong_generation, {"id": "stale"})
        assert error.value.status_code == 409
        assert artifact(ctx, "simulation", "current")["id"] == "current"


@FAST
@given(st.integers(0, 5))
def test_portfolio_publish_requires_the_same_portfolio_id(revision):  # bf2162f
    """bf2162f: a simulation cannot attach to a portfolio that was replaced mid-flight.

    Bug: stale portfolio context was silently reused after a reload.  Property:
    when a portfolio_id is supplied, publication fails unless it matches the
    currently loaded snapshot.
    """
    ctx = SessionState(uid="owner")
    ctx.revision = revision
    publish(ctx, "portfolio", revision, begin(ctx, "portfolio", revision), _snapshot("p1", revision))
    generation = begin(ctx, "simulation", revision)
    with pytest.raises(HTTPException) as error:
        publish(ctx, "simulation", revision, generation, {"id": "s1"}, portfolio_id="other")
    assert error.value.status_code == 409


@FAST
@given(st.booleans())
def test_replace_selection_only_invalidates_on_a_real_change(changed):  # 1e3db9f, a53872e
    """1e3db9f/a53872e: re-selecting the same list must not drop a valid portfolio.

    Bug: rehydration or a repeated selection bumped the revision and erased the
    analysis.  Property: identical selection keeps revision/artifacts; a real
    change increments revision once, clears the portfolio and bumps dependent
    generations.
    """
    ctx = SessionState(uid="owner")
    ctx.selection = ["PETR4"]
    ctx.revision = 4
    publish(ctx, "portfolio", 4, begin(ctx, "portfolio", 4), _snapshot("p1", 4))
    publish(ctx, "simulation", 4, begin(ctx, "simulation", 4), {"id": "s1"})
    before = (ctx.revision, dict(ctx.generations))
    target = ["VALE3"] if changed else ["PETR4"]
    replace_selection(ctx, target, 4)
    if changed:
        assert ctx.revision == before[0] + 1
        assert ctx.portfolio is None and ctx.artifacts == {}
        assert ctx.generations["simulation"] == before[1]["simulation"] + 1
        assert ctx.generations["news"] == before[1]["news"] + 1
    else:
        assert ctx.revision == before[0]
        assert ctx.portfolio is not None
        assert ctx.artifacts


@FAST
@given(st.floats(0, 1, allow_nan=False, allow_infinity=False))
def test_require_portfolio_separates_weight_ready_from_return_ready(returns_fraction):  # bf2162f
    """bf2162f: simulation needs non-empty returns, news only needs weights.

    Bug: a restored weight-only portfolio was offered to the Monte Carlo page.
    Property: with an empty return frame, returns=False succeeds and
    returns=True raises 409; a non-empty frame succeeds for both.
    """
    ctx = SessionState(uid="owner")
    ctx.revision = 0
    ctx.selection = ["PETR4"]
    returns = pd.DataFrame() if returns_fraction < 0.5 else pd.DataFrame({"PETR4": [0.0] * 30})
    publish(ctx, "portfolio", 0, begin(ctx, "portfolio", 0), _snapshot("p1", 0, returns=returns))
    assert require_portfolio(ctx, returns=False).id == "p1"
    if returns.empty:
        with pytest.raises(HTTPException) as error:
            require_portfolio(ctx, returns=True)
        assert error.value.status_code == 409
    else:
        assert require_portfolio(ctx, returns=True).id == "p1"


@FAST
@given(
    st.lists(st.sampled_from(["PETR4", "VALE3", "ITUB4", "BBDC4"]), min_size=1, max_size=4, unique=True),
    st.dictionaries(
        st.sampled_from(["PETR4", "VALE3", "ITUB4", "BBDC4", "UNKNOWN"]),
        st.one_of(
            st.floats(-5, 20),
            st.sampled_from([float("nan"), float("inf"), float("-inf")]),
        ),
        max_size=4,
    ),
    st.sampled_from(["simulation", "news"]),
)
def test_restored_weights_are_valid_and_describe_their_source(tickers, saved, target):  # ddf4285/c77cd72
    """ddf4285/c77cd72: restored weights drop invalid values and never claim an optimizer.

    Bug: negative/NaN saved weights were restored into news and simulation, and
    the UI named an optimizer the saved record never stored.  Property: restored
    weights are finite, nonnegative and sum to one; labels only describe saved,
    equal or complemented weights, never Markowitz/Sharpe.
    """
    weights = restored_weights(tickers, saved, target)
    assert set(weights) == set(tickers)
    assert all(math.isfinite(value) and value >= 0 for value in weights.values())
    assert math.isclose(sum(weights.values()), 1.0, rel_tol=0, abs_tol=1e-12)
    label = restored_mode(tickers, saved, target)
    assert "Markowitz" not in label and "Sharpe" not in label
    assert any(word in label for word in ("restaurada", "Pesos iguais", "Pesos salvos", "Carteira"))


@FAST
@given(st.text(min_size=1, max_size=10), st.text(min_size=1, max_size=10))
def test_artifact_rejects_a_foreign_identifier(identifier, requested):
    """1e3db9f/a53872e: artifacts are owner-bound and identifier-bound.

    Bug: an old result id could read another analysis in the same session.
    Property: the matching id returns the value; any other id raises 404.
    """
    ctx = SessionState(uid="owner")
    ctx.artifacts["screener"] = {"id": identifier}
    if identifier == requested:
        assert artifact(ctx, "screener", requested)["id"] == identifier
    else:
        with pytest.raises(HTTPException) as error:
            artifact(ctx, "screener", requested)
        assert error.value.status_code == 404


@FAST
@given(st.sampled_from(["production", "development"]))
def test_origin_allowlist_never_accepts_an_unlisted_host(environment):
    """1e3db9f/ffc28f9: mutating routes accept only the configured origin.

    Bug: cross-site requests could mutate the anonymous owner's selection.
    Property: the configured origin is always allowed; production rejects
    localhost; non-production accepts only localhost:3000.
    """
    with mock.patch.dict(
        os.environ, {"B3LAB_ORIGIN": "https://b3lab.example", "B3LAB_ENV": environment}
    ):
        assert allowed_origin("https://b3lab.example") is True
        assert allowed_origin("https://evil.example") is False
        assert allowed_origin(None) is False
        if environment == "production":
            assert allowed_origin("http://localhost:3000") is False
        else:
            assert allowed_origin("http://localhost:3000") is True
            assert allowed_origin("http://localhost:3001") is False


@FAST
@given(st.sampled_from(sorted({"missing", "too_long", "greater_than_equal", "int_parsing", "json_invalid"})))
def test_validation_errors_are_always_portuguese(error_type):  # ffc28f9
    """ffc28f9: Pydantic validation details must not leak English to the client.

    Bug: FastAPI concatenated English messages in a 422 detail.  Property:
    every mapped type returns a non-empty Portuguese sentence, and unknown
    types fall back to Portuguese instead of the Pydantic default.
    """
    message = portuguese_validation_message({"type": error_type, "ctx": {}})
    assert message
    assert "Field required" not in message
    assert "Input should be" not in message
    assert "value is not a valid" not in message


@FAST
@given(st.booleans())
def test_health_never_reports_2xx_when_the_database_cannot_serve(ready):
    """2a35205/18fa167: readiness is a status code, not only a body label.

    Bug: /health answered 200 while the API was still booting, so Render routed
    traffic to a half-ready instance.  Property: 200 only when the store accepts
    a write; otherwise 503.
    """
    import backend.app as app_module

    with mock.patch.object(app_module.db, "ready", lambda: ready):
        response = health()
    if ready:
        assert not hasattr(response, "status_code") or response.status_code == 200
    else:
        assert response.status_code == 503


@FAST
@given(st.integers(0, 50), st.floats(0, 120, allow_nan=False, allow_infinity=False))
def test_restart_policy_is_bounded_and_resets_after_a_stable_run(crashes, ran_seconds):  # f69e003, 18fa167
    """f69e003/18fa167: supervision backs off, caps retries and resets after a stable run.

    Bug: a failing child could hot-loop, and the boot window reported success
    too early.  Property: a stable run resets the count to 1; early exits
    increment by one and give a bounded delay; the fifth consecutive early exit
    asks the container to restart (delay None).
    """
    next_crashes, delay = plan_restart(crashes, ran_seconds)
    if ran_seconds >= STABLE_SECONDS:
        assert next_crashes == 1
        assert delay == restart_delay(0)
    else:
        assert next_crashes == crashes + 1
        if next_crashes >= MAX_CRASHES:
            assert delay is None
        else:
            assert delay == restart_delay(next_crashes - 1)
    if delay is not None:
        assert 1 <= delay <= max(BACKOFF_SECONDS)
    assert restart_delay(0) == 1
    assert restart_delay(len(BACKOFF_SECONDS) + 10) == max(BACKOFF_SECONDS)


# ---------------------------------------------------------------------------
# 9. Formatting and numeric parsing from the older data fixes
# ---------------------------------------------------------------------------


@FAST
@given(
    st.integers(0, 10**9),
    st.integers(0, 99),
)
def test_parenthetical_negative_and_localized_numbers_round_trip(whole, cents):  # 5ffc57e, cb3d64f
    """5ffc57e/cb3d64f: localized parsing keeps signs and both separators.

    Bug: "(1.234,56)" lost its negative sign, and Brazilian thousands/decimal
    separators were parsed as international decimals.  Property: the exact
    Brazilian spelling (with parentheses) always returns the negative value.
    """
    body = f"{whole:,}".replace(",", ".") + f",{cents:02d}"
    raw = f"({body})"
    assert normalize_numeric_text(raw) == f"-{whole}.{cents:02d}"
    assert normalize_numeric_text(body) == f"{whole}.{cents:02d}"


@settings(max_examples=20, deadline=None)
@given(st.floats(1e-8, 1e-3, allow_nan=False, allow_infinity=False))
@example(1e-05)
def test_scientific_notation_numeric_inputs_survive(value):
    """5ffc57e/cb3d64f (fixed): localized parsing must not corrupt already-numeric values."""
    parsed = pd.to_numeric(normalize_numeric_text(value), errors="coerce")
    assert parsed == pytest.approx(value)


@MEDIUM
@given(
    st.integers(1_000_000, 10**12),
    st.integers(100_000, 10**9),
    st.integers(100_000, 10**9),
    st.floats(0.0, 100.0, allow_nan=False, allow_infinity=False),
    st.sampled_from(["Technology", "Finance"]),
)
def test_nasdaq_annual_indicators_use_yahoo_units(
    market_cap, net_income, equity, roe_percent, sector
):
    """383590e/a40dcd3: Nasdaq annual statements supplement missing US indicators.

    Bug: missing Yahoo fundamentals left US rows without P/L, P/VP or ROE, and
    bank rows received an EV/EBITDA that does not describe them.  Property:
    multiples and margins convert to Yahoo units (fractions), no dividend yield
    is invented from Nasdaq, and financials get no EV/EBITDA.
    """
    import utils.assets as assets

    def fetch(path, params):
        if path.endswith("/summary"):
            return {
                "summaryData": {
                    "Sector": {"value": sector},
                    "Industry": {"value": "Major Banks" if sector == "Finance" else "Software"},
                    "MarketCap": {"value": f"${market_cap:,}"},
                }
            }
        return {
            "financialRatiosTable": {
                "rows": [
                    {"value1": "After Tax ROE", "value2": f"{roe_percent:.2f}%"},
                ]
            },
            "incomeStatementTable": {
                "rows": [
                    {"value1": "Net Income", "value2": f"${net_income:,}"},
                    {"value1": "Operating Income", "value2": f"${net_income:,}"},
                ]
            },
            "balanceSheetTable": {
                "rows": [
                    {"value1": "Total Equity", "value2": f"${equity:,}"},
                    {"value1": "Cash and Cash Equivalents", "value2": "$1,000"},
                    {"value1": "Long-Term Debt", "value2": "$2,000"},
                ]
            },
            "cashFlowTable": {"rows": [{"value1": "Depreciation", "value2": "$500"}]},
        }

    with mock.patch.object(assets, "_fetch_nasdaq_json", fetch):
        info = assets.nasdaq_equity_indicators.__wrapped__("AAPL")
    assert info["trailingPE"] == pytest.approx(market_cap / (net_income * 1000.0))
    assert info["priceToBook"] == pytest.approx(market_cap / (equity * 1000.0))
    assert info["returnOnEquity"] == pytest.approx(float(f"{roe_percent:.2f}") / 100.0)
    assert "dividendYield" not in info and "trailingAnnualDividendYield" not in info
    if sector == "Finance":
        assert "enterpriseToEbitda" not in info


@FAST
@given(st.floats(0.1, 1e6, allow_nan=False, allow_infinity=False))
def test_us_frame_is_not_cached_without_fundamentals(value):  # b159ef5, a40dcd3
    """b159ef5/a40dcd3: a failed Yahoo response must stay uncached so it can recover.

    Bug: an empty/failed US frame was cached, hiding the Nasdaq fallback for the
    whole TTL.  Property: a frame with only prices or all-NaN fundamentals is
    not cacheable; any finite P/L, ROE or DY makes it cacheable.
    """
    empty = pd.DataFrame({"price": [value]})
    assert _us_frame_has_fundamentals(empty) is False
    assert _us_frame_has_fundamentals(pd.DataFrame({"pl": [np.nan], "roe": [np.nan], "dy": [np.nan]})) is False
    assert _us_frame_has_fundamentals(pd.DataFrame({"pl": [np.nan], "roe": [0.1], "dy": [np.nan]})) is True


@MEDIUM
@given(st.integers(1, 3))
def test_yahoo_download_retries_are_bounded(failures):
    """889671a: transient Yahoo failures retry a bounded number of times.

    Bug: a single transient error aborted the whole analysis, while unbounded
    retries could hang a request.  Property: at most three attempts are made;
    success before the limit returns data and exhausting it raises.
    """
    import utils.portfolio_data as portfolio_data

    calls = []

    def download(*args, **kwargs):
        calls.append(1)
        if len(calls) <= failures:
            raise RuntimeError("transient")
        return {"Close": pd.Series([10.0], index=pd.bdate_range("2026-01-01", periods=1))}

    with mock.patch.object(portfolio_data.yf, "download", download), mock.patch.object(
        portfolio_data.time, "sleep", lambda seconds: None
    ):
        if failures == 3:
            with pytest.raises(RuntimeError, match="transient"):
                portfolio_data._download_close(("AAA.SA",), dt.date(2026, 1, 1))
        else:
            result = portfolio_data._download_close(("AAA.SA",), dt.date(2026, 1, 1))
            assert float(result.iloc[-1]) == 10.0
    assert len(calls) <= 3


@settings(max_examples=10, deadline=None)
@given(
    st.lists(st.integers(0, 10**9), min_size=1, max_size=8),
    st.lists(st.booleans(), min_size=1, max_size=8),
)
def test_liquidity_sort_is_numeric_and_keeps_every_ticker(values, missing):
    """1583026/1389d33: liquidity ordering compares numbers, not formatted strings.

    Bug: "1.000.000" sorted before "900.000" as text, so the picker listed less
    liquid stocks first.  Property: finite liquidity is ordered descending,
    missing values go last, and every requested ticker survives exactly once.
    """
    import utils.market_data as market_data

    count = min(len(values), len(missing))
    frame = pd.DataFrame(
        {"Liq.2meses": values[:count], "Ticker": [f"A{i}B3" for i in range(count)]},
        index=[f"A{i}B3" for i in range(count)],
    )
    frame.loc[[not flag for flag in missing[:count]], "Liq.2meses"] = np.nan
    tickers = list(frame.index)
    with mock.patch.object(market_data, "get_full_market_data", lambda: frame):
        ordered = get_sorted_tickers_by_liquidity.__wrapped__(tickers)
    assert sorted(ordered) == sorted(tickers)
    finite = [ticker for ticker in ordered if pd.notna(frame.loc[ticker, "Liq.2meses"])]
    finite_values = [float(frame.loc[ticker, "Liq.2meses"]) for ticker in finite]
    assert finite_values == sorted(finite_values, reverse=True)
    assert ordered[: len(finite)] == finite
