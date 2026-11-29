"""Formal invariants and counterexamples for the financial math modules.

Every test here documents one implicit invariant of the running code.  The
``test_z3_proof_*`` cases encode the algebraic/piecewise-linear model of the
implementation in Z3 and assert ``unsat`` for the negation, which is a
machine-checked proof (not a sample).  The ``test_invariant_*`` cases exercise
the real Python functions, and the ``test_counterexample_*`` cases pin a
concrete input where the invariant does not hold.

Invariant map (module:line refers to the revision under test)
--------------------------------------------------------------
INV-SIM-01  utils/simulation.py:10-17   normalized weights form a simplex.
INV-SIM-02  utils/simulation.py:54-55   the initial row is exactly ``initial_value``.
INV-SIM-03  utils/simulation.py:62-67   every simulated path stays strictly positive.
INV-SIM-04  utils/simulation.py:52,87   determinism: seeds 42 and 43 are local.
INV-SIM-05  utils/simulation.py:56-67   ``chunk_size`` is only a batching knob.
INV-SIM-06  utils/simulation.py:32-38   portfolio return is ``asset_returns @ weights``;
                                        a zero weight cannot change it.
INV-SIM-07  utils/simulation.py:97      bootstrap terminal value is ``V0 * prod(1 + r)``.
INV-SIM-08  backend/simulation.py:149-173 quantile chain, CVaR <= P5, gain prob in [0,1].
INV-SIM-09  backend/simulation.py:53-96 a zero-weight ticker cannot change the analysis.
INV-SIM-10  utils/simulation.py:42-55 simulate_portfolio validates a positive initial value.
INV-PF-01   utils/portfolio_data.py:174-178 drawdown is in (-1, 0].
INV-PF-02   utils/portfolio_data.py:181-185 CVaR <= VaR.
INV-PF-03   utils/portfolio_data.py:369-374 covariance is symmetric PSD.
INV-PF-04   utils/portfolio_data.py:108-119 efficient target stays inside the bounds.
INV-PF-05   backend/portfolio.py:171-209 optimizer weights are nonnegative and sum to one.
INV-PF-06   backend/portfolio.py:139-168 purchase budget: cash >= 0.
INV-PF-07   utils/portfolio_data.py:70-105 health score/coverage bounds.
INV-PF-08   utils/portfolio_data.py:166-171 aligned rates are complete and nonnegative.
INV-PF-09   utils/portfolio_charts.py:72-107 min-vol <= every frontier point.
INV-TAX-01  utils/tax_hurdle.py:82-88   regressive IR tiers and monotonicity.
INV-TAX-02  utils/tax_hurdle.py:159-205 tax rules by asset class.
INV-TAX-03  utils/tax_hurdle.py:296-336 net <= gross; losses are not taxed per asset.
INV-TAX-04  utils/tax_hurdle.py:287-304 weight-scale and zero-weight invariance.
INV-TAX-05  utils/tax_hurdle.py:336      effective rate <= max applied rate (all gains >= 0).
INV-TAX-06  utils/tax_hurdle.py:356-378 exact Fisher relation, cumulative consistency.
INV-TAX-07  utils/tax_hurdle.py:406-417 monthly rates compound back exactly.
INV-TAX-08  utils/tax_hurdle.py:420-445 missing inflation is never fabricated.
INV-TAX-09  utils/tax_hurdle.py:509-586 hurdle series units and identities.
INV-TAX-10  utils/tax_hurdle.py:731-801 portfolio/hurdle return identities.
INV-TAX-11  utils/tax_hurdle.py:296-336 a losing portfolio must not pay IR.
INV-TAX-12  utils/tax_hurdle.py:607-619,784-794 the hurdle must be taxed on the same
                                        (nominal) base as the portfolio in real mode.
INV-TAX-13  utils/tax_hurdle.py:287-304 applied weights must account for the whole portfolio.
INV-REB-01  utils/rebalance.py:280-292 cash and value conservation.
INV-REB-02  utils/rebalance.py:165-211 no sells; lots are whole multiples.
INV-REB-03  utils/rebalance.py:64-81  water-filling allocates exactly min(budget, deficits).
INV-REB-04  utils/rebalance.py:1-7    a full allocation reduces L2 drift.
INV-INC-01  utils/income.py:278-293 withholding rates by asset class.
INV-INC-02  utils/income.py:610-674 calendar sums equal the annual totals.
INV-INC-03  utils/income.py:442-507 zero-weight tickers are inert.
INV-INC-04  utils/income.py:465-471 weights are treated as a simplex.
INV-MAC-01  utils/macro_shock.py:292-331 zero shock => zero impact.
INV-MAC-02  utils/macro_shock.py:505-541 portfolio shock == weighted asset shocks.
INV-MAC-03  utils/macro_shock.py:292-331 duration is a function of the real rate only.
INV-MAC-04  utils/macro_shock.py:88-126 shocks are clamped to the documented ranges.
INV-MAC-05  utils/macro_shock.py:386-413 missing history never fabricates an impact.
INV-TRS-01  utils/treasury_data.py:98-149 catalog resolution and session moves.
INV-REG-01  utils/regime.py:18-66     metadata covers every literal.
INV-EQ-01   utils/equity_history.py:106-160 dividend window/calendar consistency.
INV-EQ-02   utils/equity_history.py:138-160 statements are bounded and ordered.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

try:  # z3-solver and hypothesis are dev extras; keep collection safe when absent.
    import z3
except ImportError:  # pragma: no cover - exercised only in minimal environments
    z3 = None

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st
except ImportError:  # pragma: no cover
    given = None

requires_z3 = pytest.mark.skipif(z3 is None, reason="z3-solver is required for the formal proofs")
requires_hypothesis = pytest.mark.skipif(given is None, reason="hypothesis is required for fuzzing")

from backend import portfolio as portfolio_backend
from backend import simulation as _SIMULATION_MODULE
from backend.portfolio import optimize, purchase_suggestion
from backend.simulation import SimulationRequest, calibration_sample, compute_simulation
from backend.state import PortfolioSnapshot
from utils import income as income_engine
from utils import tax_hurdle
from utils import treasury_data
from utils.equity_history import _dividends, _statements, get_equity_history
from utils.income import build_income_calendar, income_tax_rate
from utils.macro_shock import (
    MACRO_PRESETS,
    SHOCK_FIELDS,
    SHOCK_LIMITS,
    MacroShockInput,
    _ridge_betas,
    presets,
    simulate_macro_shock,
)
from utils.portfolio_charts import _compute_frontier_data
from utils.portfolio_data import (
    align_daily_rates,
    bound_efficient_return,
    daily_returns,
    drawdown_from_returns,
    estimate_markowitz_inputs,
    evaluate_portfolio_health,
    historical_var_cvar,
)
from utils.rebalance import _waterfill, plan_buy_only_rebalance
from utils.regime import (
    CURRENCY_METADATA,
    HURDLE_METADATA,
    TAX_PROFILE_METADATA,
    RegimeConfig,
    default_hurdle_label,
)
from utils.simulation import annualized_log_return_stats, bootstrap_terminal_values, simulate_portfolio
from utils.treasury_data import TREASURY_TITLES, _session_move, resolve_treasury_ticker, treasury_prices

TODAY = dt.date(2026, 1, 1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _prove(assumptions, goal) -> None:
    """Assert that ``assumptions => goal`` is valid (``unsat`` of its negation)."""
    solver = z3.Solver()
    solver.add(*assumptions)
    solver.add(z3.Not(goal))
    assert solver.check() == z3.unsat, f"counterexample to the invariant: {solver.model()}"


def _snapshot(weights, returns, tickers=None, identifier="portfolio-1", revision=0):
    return PortfolioSnapshot(
        id=identifier,
        revision=revision,
        tickers=list(tickers or weights),
        weights=dict(weights),
        mode="markowitz",
        returns=returns,
        prices=pd.DataFrame(),
        lookback_days=730,
        result={},
    )


def _simulation_params(**changes):
    payload = {"revision": 0, "portfolio_id": "portfolio-1", "simulations": 40}
    payload.update(changes)
    return SimulationRequest(**payload)


def _sine_history(periods=300, columns=("AAA3.SA", "BBB4.SA", "CCC3.SA")):
    steps = np.arange(periods)
    data = {}
    for offset, column in enumerate(columns):
        data[column] = 0.0004 + 0.01 * np.sin(steps / (3 + offset)) + 0.0002 * offset
    return pd.DataFrame(data, index=pd.bdate_range("2024-01-01", periods=periods))


def _daily_frame(periods=120, columns=("PETR4.SA", "VALE3.SA"), seed=5):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(0.0004, 0.01, (periods, len(columns))),
        columns=list(columns),
        index=pd.bdate_range("2024-01-01", periods=periods),
    )


# ---------------------------------------------------------------------------
# Z3 formal proofs
# ---------------------------------------------------------------------------


@requires_z3
def test_z3_proof_normalized_weights_form_a_simplex():
    """INV-SIM-01: w >= 0, S = sum(w) > 0 => w/S is inside the unit simplex."""
    w1, w2, w3 = z3.Reals("w1 w2 w3")
    total = w1 + w2 + w3
    normalized = [w / total for w in (w1, w2, w3)]
    _prove(
        [w1 >= 0, w2 >= 0, w3 >= 0, total > 0],
        z3.And(
            z3.Sum(normalized) == 1,
            normalized[0] >= 0,
            normalized[1] >= 0,
            normalized[2] >= 0,
        ),
    )


@requires_z3
def test_z3_proof_hhi_and_effective_assets_are_bounded():
    """INV-PF-05: with sum(w)=1, w>=0: 1/n <= sum(w^2) <= 1 and hhi*effective == 10000."""
    w1, w2, w3 = z3.Reals("w1 w2 w3")
    squares = w1 * w1 + w2 * w2 + w3 * w3
    # 3*sum(w^2) - (sum w)^2 = sum_{i<j}(wi-wj)^2 is an algebraic identity.
    _prove([w1 >= 0, w2 >= 0, w3 >= 0, w1 + w2 + w3 == 1], squares <= 1)
    _prove(
        [
            w1 >= 0,
            w2 >= 0,
            w3 >= 0,
            w1 + w2 + w3 == 1,
            # The identity is added as a lemma so the lower bound is linear.
            3 * squares - 1 == (w1 - w2) ** 2 + (w1 - w3) ** 2 + (w2 - w3) ** 2,
        ],
        3 * squares >= 1,
    )
    _prove([squares > 0], (squares * 10000) * (1 / squares) == 10000)


@requires_z3
def test_z3_proof_drawdown_is_nonpositive_and_above_minus_one():
    """INV-PF-01: dd = wealth/peak - 1 with r > -1 is in (-1, 0] for three steps."""
    r1, r2, r3 = z3.Reals("r1 r2 r3")
    wealth1 = 1 * (1 + r1)
    wealth2 = wealth1 * (1 + r2)
    wealth3 = wealth2 * (1 + r3)
    peak1 = z3.If(wealth1 >= 1, wealth1, 1)
    peak2 = z3.If(wealth2 >= peak1, wealth2, peak1)
    peak3 = z3.If(wealth3 >= peak2, wealth3, peak2)
    assumptions = [r1 > -1, r2 > -1, r3 > -1]
    _prove(assumptions, z3.And(wealth1 / peak1 - 1 <= 0, wealth2 / peak2 - 1 <= 0, wealth3 / peak3 - 1 <= 0))
    _prove(assumptions, z3.And(wealth1 / peak1 - 1 > -1, wealth2 / peak2 - 1 > -1, wealth3 / peak3 - 1 > -1))


@requires_z3
def test_z3_proof_quantile_chain_min_p5_q1_p50_q3_p95_max():
    """INV-SIM-08: numpy's linear interpolation at n=5 preserves the quantile order."""
    x0, x1, x2, x3, x4 = z3.Reals("x0 x1 x2 x3 x4")
    p5 = 0.8 * x0 + 0.2 * x1   # position (5-1)*0.05 = 0.2
    p95 = 0.2 * x3 + 0.8 * x4  # position (5-1)*0.95 = 3.8
    _prove(
        [x0 <= x1, x1 <= x2, x2 <= x3, x3 <= x4],
        z3.And(x0 <= p5, p5 <= x1, x1 <= x2, x2 <= x3, x3 <= p95, p95 <= x4),
    )


@requires_z3
def test_z3_proof_historical_cvar_never_exceeds_var():
    """INV-PF-02: the mean of the values at or below q is at most q."""
    q = z3.Real("q")
    sample = [z3.Real(f"x{i}") for i in range(4)]
    numerator = z3.Sum([z3.If(x <= q, x, 0) for x in sample])
    count = z3.Sum([z3.If(x <= q, 1, 0) for x in sample])
    _prove([count > 0], numerator / count <= q)


@requires_z3
def test_z3_proof_fisher_deflation_is_exact():
    """INV-TAX-06: (1+nominal) = (1+real)(1+inflation) => deflate(nominal) == real."""
    nominal, inflation, real = z3.Reals("nominal inflation real")
    _prove(
        [inflation > -1, (1 + nominal) == (1 + real) * (1 + inflation)],
        (1 + nominal) / (1 + inflation) - 1 == real,
    )


@requires_z3
def test_z3_proof_regressive_ir_is_monotone_and_bounded():
    """INV-TAX-01: the 22.5/20/17.5/15 % table is non-increasing in holding days."""
    first, second = z3.Ints("first second")

    def rate(days):
        return z3.If(
            days <= 180,
            0.225,
            z3.If(days <= 360, 0.2, z3.If(days <= 720, 0.175, 0.15)),
        )

    _prove([first >= 0, second >= 0, first <= second], rate(first) >= rate(second))
    _prove([first >= 0], z3.And(rate(first) >= 0.15, rate(first) <= 0.225))


@requires_z3
def test_z3_proof_net_of_tax_wealth_is_bounded():
    """INV-TAX-03: a loss is not taxed; a gain loses at most the 22.5% top rate."""
    gain, rate = z3.Reals("gain rate")
    net = z3.If(gain <= 0, gain, gain - gain * rate)
    _prove([gain > -1, rate >= 0, rate <= 0.225], z3.And(net > -1, net <= gain))
    _prove([gain <= 0, rate >= 0, rate <= 0.225], net == gain)
    _prove([gain > 0, rate >= 0, rate <= 0.225], net >= gain * (1 - 0.225))


@requires_z3
def test_z3_proof_effective_tax_rate_is_bounded_when_every_gain_is_positive():
    """INV-TAX-05: with nonnegative contributions, tax <= max(rate) * gross gain."""
    w1, w2, g1, g2, r1, r2 = z3.Reals("w1 w2 g1 g2 r1 r2")
    tax = w1 * g1 * r1 + w2 * g2 * r2
    gross = w1 * g1 + w2 * g2
    _prove(
        [w1 >= 0, w2 >= 0, g1 >= 0, g2 >= 0, r1 >= 0, r1 <= 0.2, r2 >= 0, r2 <= 0.2],
        tax <= 0.2 * gross,
    )


@requires_z3
def test_z3_proof_rebalance_never_spends_more_than_the_budget():
    """INV-REB-01: a whole-lot purchase costs at most the cash available to it."""
    units1, units2 = z3.Ints("units1 units2")
    price1, price2, available1, available2 = z3.Reals("price1 price2 available1 available2")
    cost1 = z3.ToReal(units1) * price1
    cost2 = z3.ToReal(units2) * price2
    _prove(
        [
            price1 > 0,
            price2 > 0,
            units1 >= 0,
            units2 >= 0,
            available1 >= 0,
            available2 >= 0,
            cost1 <= available1,
            cost2 <= available2,
        ],
        z3.And(
            available1 - cost1 >= 0,
            available1 + available2 - cost1 - cost2 >= 0,
            cost1 + cost2 <= available1 + available2,
        ),
    )


@requires_z3
def test_z3_proof_efficient_return_target_is_feasible_and_monotone():
    """INV-PF-04: bound_efficient_return stays inside (min+eps, max-eps) and is monotone."""
    target, target2, low, high, epsilon = z3.Reals("target target2 low high epsilon")

    def bound(value):
        return z3.If(
            z3.And(value <= high - epsilon, value >= low + epsilon),
            value,
            z3.If(value < low + epsilon, low + epsilon, high - epsilon),
        )

    _prove([epsilon > 0, high - low > 2 * epsilon], z3.And(bound(target) >= low + epsilon, bound(target) <= high - epsilon))
    _prove(
        [epsilon > 0, high - low > 2 * epsilon, target >= low + epsilon, target <= high - epsilon],
        bound(target) == target,
    )
    _prove([epsilon > 0, high - low > 2 * epsilon, target <= target2], bound(target) <= bound(target2))


@requires_z3
def test_z3_proof_macro_shock_clamp_and_zero_identity():
    """INV-MAC-01/04: clamped shocks stay in range, are idempotent, and 0 maps to 0."""
    value, low, high = z3.Reals("value low high")
    clamped = z3.If(value < low, low, z3.If(value > high, high, value))
    _prove([low <= high], z3.And(clamped >= low, clamped <= high))
    _prove([low <= high, value >= low, value <= high], clamped == value)
    _prove(
        [low <= high],
        z3.If(clamped < low, low, z3.If(clamped > high, high, clamped)) == clamped,
    )
    _prove([low <= 0, high >= 0, value == 0], clamped == 0)

    # A zero rate move cancels both duration and convexity terms exactly.
    duration, convexity, move = z3.Reals("duration convexity move")
    _prove([move == 0], -duration * move + 0.5 * convexity * move * move == 0)


@requires_z3
def test_z3_proof_macro_factor_parts_sum_to_the_asset_impact():
    """INV-MAC-02: each asset's factor parts add up to its total impact."""
    impact = z3.Real("impact")
    selic_share, ipca_share = z3.Reals("selic_share ipca_share")
    _prove([selic_share + ipca_share == 1], impact * selic_share + impact * ipca_share == impact)


@requires_z3
def test_z3_proof_duration_impact_is_monotone_in_the_rate_shock():
    """INV-MAC-03: f(x) = -md*x + 0.5*conv*x^2 is decreasing while md >= 0.06*conv."""
    duration, convexity, x1, x2 = z3.Reals("duration convexity x1 x2")

    def impact(move):
        return -duration * move + 0.5 * convexity * move * move

    _prove(
        [
            duration >= 0.06 * convexity,
            convexity >= 0,
            x1 >= -0.06,
            x2 <= 0.06,
            x1 < x2,
            # Exact factorization of the difference, used as a linear hint.
            impact(x1) - impact(x2) == (x2 - x1) * (duration + 0.5 * convexity * (x1 + x2)),
        ],
        impact(x1) >= impact(x2),
    )


@requires_z3
def test_z3_proof_income_net_never_exceeds_gross_and_calendar_sums():
    """INV-INC-01/02: net = gross*(1-rate) with rate in [0,1], and 12 buckets sum to annual."""
    gross, rate = z3.Reals("gross rate")
    _prove([gross >= 0, rate >= 0, rate <= 1], z3.And(gross * (1 - rate) <= gross, gross * (1 - rate) >= 0))

    annual = z3.Real("annual")
    buckets = [z3.Real(f"bucket{i}") for i in range(12)]
    _prove([z3.Sum(buckets) == 1], z3.Sum([annual * bucket for bucket in buckets]) == annual)

    share = z3.Real("share")
    _prove([share >= 0, share <= 1], z3.And(0.15 * share >= 0, 0.15 * share <= 0.30))


@requires_z3
def test_z3_proof_purchase_budget_never_exceeds_capital():
    """INV-PF-06: floor(suggested/price) shares cost at most the suggested value."""
    weight_a, weight_b, capital, price_a, price_b = z3.Reals("weight_a weight_b capital price_a price_b")
    shares_a, shares_b = z3.Ints("shares_a shares_b")
    cost_a = z3.ToReal(shares_a) * price_a
    cost_b = z3.ToReal(shares_b) * price_b
    _prove(
        [
            weight_a >= 0,
            weight_b >= 0,
            weight_a + weight_b == 1,
            capital > 0,
            price_a > 0,
            price_b > 0,
            cost_a <= weight_a * capital,
            cost_b <= weight_b * capital,
        ],
        z3.And(cost_a + cost_b <= capital, capital - cost_a - cost_b >= 0),
    )


@requires_z3
def test_z3_proof_simulated_paths_stay_positive():
    """INV-SIM-03: V0>0 and positive lognormal factors keep every terminal value > 0."""
    weight_a, weight_b, v0 = z3.Reals("weight_a weight_b v0")
    factors = {name: z3.Real(name) for name in ("la1", "lb1", "la2", "lb2")}
    day_one = weight_a * factors["la1"] + weight_b * factors["lb1"]
    day_two = weight_a * factors["la2"] + weight_b * factors["lb2"]
    _prove(
        [
            weight_a >= 0,
            weight_b >= 0,
            weight_a + weight_b == 1,
            v0 > 0,
            *[factor > 0 for factor in factors.values()],
        ],
        z3.And(day_one > 0, day_two > 0, v0 * day_one * day_two > 0),
    )


@requires_z3
def test_z3_proof_bootstrap_paths_stay_positive():
    """INV-SIM-07: returns above -100% keep 1 + sum(w*r) > 0 and the product positive."""
    weight_a, weight_b, v0 = z3.Reals("weight_a weight_b v0")
    returns = {name: z3.Real(name) for name in ("ra1", "rb1", "ra2", "rb2")}
    day_one = weight_a * returns["ra1"] + weight_b * returns["rb1"]
    day_two = weight_a * returns["ra2"] + weight_b * returns["rb2"]
    _prove(
        [
            weight_a >= 0,
            weight_b >= 0,
            weight_a + weight_b == 1,
            v0 > 0,
            *[value > -1 for value in returns.values()],
        ],
        z3.And(1 + day_one > 0, 1 + day_two > 0, v0 * (1 + day_one) * (1 + day_two) > 0),
    )


@requires_z3
def test_z3_proof_zero_weight_asset_is_inert():
    """INV-SIM-06: a zero weight contributes nothing to the return or the variance."""
    w1, w2, r1, r2, r3 = z3.Reals("w1 w2 r1 r2 r3")
    s11, s22, s12, s33 = z3.Reals("s11 s22 s12 s33")
    with_zero = w1 * r1 + w2 * r2 + 0 * r3
    variance_with_zero = (
        w1 * w1 * s11 + w2 * w2 * s22 + 2 * w1 * w2 * s12 + 0 * 0 * s33
    )
    _prove([], z3.And(with_zero == w1 * r1 + w2 * r2, variance_with_zero == w1 * w1 * s11 + w2 * w2 * s22 + 2 * w1 * w2 * s12))


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def test_invariant_simulation_shape_initial_value_and_positivity():
    """INV-SIM-02/03: shape (days+1, simulations), exact initial row, strictly positive."""
    mu = (0.0004, 0.0003)
    covariance = ((0.0002, 0.00005), (0.00005, 0.0003))
    paths = simulate_portfolio(mu, covariance, (0.6, 0.4), 60, 25, 12345.0, "2026-01-05")
    assert paths.shape == (61, 25)
    assert (paths.iloc[0].to_numpy() == 12345.0).all()
    assert np.isfinite(paths.to_numpy()).all()
    assert (paths.to_numpy() > 0).all()
    assert paths.index[0] == pd.Timestamp("2026-01-05")


def test_invariant_simulation_seeds_are_pinned_to_42_and_43():
    """INV-SIM-04: the Monte Carlo stream is exactly default_rng(42), bootstrap is default_rng(43)."""
    mu = np.array([0.0004, 0.0003])
    covariance = np.array([[0.0002, 0.00005], [0.00005, 0.0003]])
    weights = np.array([0.6, 0.4])
    days, simulations = 20, 8
    paths = simulate_portfolio(tuple(mu), tuple(map(tuple, covariance)), tuple(weights), days, simulations, 1000.0, "2026-01-05")
    draws = np.random.default_rng(42).multivariate_normal(mu, covariance, size=(days, simulations))
    expected = 1000.0 * np.cumprod(1 + np.expm1(draws) @ weights, axis=0)
    np.testing.assert_allclose(paths.to_numpy()[1:], expected, rtol=1e-12, atol=1e-10)

    history = np.array([[0.01, -0.005], [0.02, 0.001], [-0.01, 0.004], [0.003, 0.0]])
    terminal = bootstrap_terminal_values(history, (0.5, 0.5), 12, 7, 500.0)
    indices = np.random.default_rng(43).integers(len(history), size=(12, 7))
    expected_terminal = 500.0 * np.prod(1 + history[indices] @ np.array([0.5, 0.5]), axis=0)
    np.testing.assert_allclose(terminal, expected_terminal, rtol=1e-12)


def test_invariant_simulation_input_validation():
    """INV-SIM-01/07: invalid weights, returns and chunk sizes fail loudly."""
    mu = (0.001, 0.002)
    covariance = ((0.0001, 0.0), (0.0, 0.0002))
    with pytest.raises(ValueError):
        simulate_portfolio(mu, covariance, (1.1, -0.1), 5, 2, 100.0, "2026-01-05")
    with pytest.raises(ValueError):
        simulate_portfolio(mu, covariance, (1.0,), 5, 2, 100.0, "2026-01-05")
    with pytest.raises(ValueError):
        simulate_portfolio(mu, covariance, (0.0, 0.0), 5, 2, 100.0, "2026-01-05")
    with pytest.raises(ValueError):
        simulate_portfolio(mu, covariance, (0.5, 0.5), 5, 2, 100.0, "2026-01-05", chunk_size=0)
    with pytest.raises(ValueError):
        bootstrap_terminal_values(np.array([[-1.0, 0.0], [0.0, 0.0]]), (0.5, 0.5), 3, 2, 100.0)
    with pytest.raises(ValueError):
        bootstrap_terminal_values(np.array([[0.01, 0.0]]), (0.5, 0.5), 3, 2, 100.0)
    with pytest.raises(ValueError):
        bootstrap_terminal_values(np.array([[0.01, 0.0], [0.0, 0.0]]), (0.5, 0.5), 3, 2, 0.0)
    with pytest.raises(ValueError):
        annualized_log_return_stats(np.array([[-2.0], [0.0]]), (1.0,))


def test_invariant_simulation_is_deterministic_and_ignores_the_global_rng():
    """INV-SIM-04: local generators make the run independent of np.random state."""
    mu = (0.0004, 0.0003)
    covariance = ((0.0002, 0.00005), (0.00005, 0.0003))
    state = np.random.get_state()
    try:
        np.random.seed(7)
        first = simulate_portfolio(mu, covariance, (0.6, 0.4), 30, 12, 1000.0, "2026-01-05")
        np.random.seed(999)
        second = simulate_portfolio(mu, covariance, (0.6, 0.4), 30, 12, 1000.0, "2026-01-05")
        np.testing.assert_array_equal(first.to_numpy(), second.to_numpy())
        expected = bootstrap_terminal_values(np.zeros((3, 2)), (0.6, 0.4), 10, 12, 1000.0)
        np.random.seed(999)
        again = bootstrap_terminal_values(np.zeros((3, 2)), (0.6, 0.4), 10, 12, 1000.0)
        np.testing.assert_array_equal(expected, again)
        np.testing.assert_array_equal(expected, np.full(12, 1000.0))
    finally:
        np.random.set_state(state)


def test_invariant_simulation_closed_form_with_zero_covariance():
    """INV-SIM-03: with zero covariance every path is V0 * exp(mu)^t exactly."""
    mu = (math.log(1.001), math.log(0.9995))
    paths = simulate_portfolio(mu, ((0.0, 0.0), (0.0, 0.0)), (0.75, 0.25), 20, 5, 100.0, "2026-01-05")
    daily = 0.75 * math.exp(mu[0]) + 0.25 * math.exp(mu[1])
    expected = 100.0 * daily ** np.arange(21)
    np.testing.assert_allclose(paths.iloc[:, 0].to_numpy(), expected, rtol=1e-12, atol=1e-12)


def test_invariant_bootstrap_closed_form_and_positivity():
    """INV-SIM-07: a constant history compounds deterministically and never goes negative."""
    returns = np.full((5, 2), 0.01)
    terminal = bootstrap_terminal_values(returns, (0.5, 0.5), 7, 9, 1000.0)
    np.testing.assert_allclose(terminal, np.full(9, 1000.0 * 1.01 ** 7), rtol=1e-12)
    rng = np.random.default_rng(11)
    random_history = rng.normal(0.0, 0.02, (200, 3)).clip(-0.95, 0.5)
    values = bootstrap_terminal_values(random_history, (0.3, 0.3, 0.4), 252, 200, 10000.0)
    assert (values > 0).all() and np.isfinite(values).all()


def test_invariant_annualized_log_return_stats_zero_weight_and_scale():
    """INV-SIM-06: zero weights are inert and scaling all weights does not change the stats."""
    rng = np.random.default_rng(3)
    returns = rng.normal(0.0, 0.01, (60, 2)).clip(-0.5, 0.5)
    base = annualized_log_return_stats(returns, (0.6, 0.4))
    zero = annualized_log_return_stats(np.column_stack([returns, rng.normal(0, .1, 60)]), (0.6, 0.4, 0.0))
    scaled = annualized_log_return_stats(returns, (6.0, 4.0))
    assert base == pytest.approx(zero)
    assert base == pytest.approx(scaled)
    assert base[1] >= 0
    manual = np.log1p(returns @ np.array([0.6, 0.4]))
    assert base[0] == pytest.approx(252 * manual.mean())
    assert base[1] == pytest.approx(252 * manual.std(ddof=1) / math.sqrt(len(manual)))


def test_invariant_api_simulation_statistics_chain():
    """INV-SIM-08: quantile chain, CVaR <= P5, gain probability in [0,1], mean inside [min,max]."""
    history = _sine_history()
    result = compute_simulation(
        _snapshot({"AAA3": 0.6, "BBB4": 0.4}, history[["AAA3.SA", "BBB4.SA"]]),
        _simulation_params(simulations=200),
        today=TODAY,
    ).result
    stats, distribution = result["stats"], result["distribution"]
    chain = [
        distribution["minimum"],
        stats["p5_terminal"],
        distribution["q1"],
        distribution["median"],
        distribution["q3"],
        result["comparison"][0]["p95"],
        distribution["maximum"],
    ]
    assert chain == sorted(chain)
    assert stats["lower_tail_mean"] <= stats["p5_terminal"]
    assert 0 <= stats["gain_probability"] <= 1
    assert distribution["minimum"] <= distribution["mean"] <= distribution["maximum"]
    assert distribution["standard_deviation"] >= 0
    assert result["spread_fraction"] >= 0
    assert result["monte_carlo_error_pp"] == pytest.approx(98 / math.sqrt(200))
    assert result["stats"]["minimum"] == distribution["minimum"]
    assert result["stats"]["maximum"] == distribution["maximum"]
    # Percentile bands are pointwise ordered (fan traces: P95, P5, P75, P25, P50).
    fan = result["charts"]["fan"]["data"]
    p95, p5, p75, p25, p50 = (np.asarray(trace["y"], dtype=float) for trace in fan)
    assert (p5 <= p25).all()
    assert (p25 <= p50).all()
    assert (p50 <= p75).all()
    assert (p75 <= p95).all()


def test_invariant_api_simulation_ignores_a_zero_weight_ticker():
    """INV-SIM-09: a zero-weight ticker, even with gaps, cannot change the analysis."""
    history = _sine_history()
    history.loc[history.index[10:20], "CCC3.SA"] = np.nan
    base = compute_simulation(
        _snapshot({"AAA3": 0.6, "BBB4": 0.4}, history[["AAA3.SA", "BBB4.SA"]]),
        _simulation_params(simulations=50),
        today=TODAY,
    ).result
    with_zero = compute_simulation(
        _snapshot({"AAA3": 0.6, "BBB4": 0.4, "CCC3": 0.0}, history),
        _simulation_params(simulations=50),
        today=TODAY,
    ).result
    assert with_zero["stats"] == base["stats"]
    assert with_zero["distribution"] == base["distribution"]
    assert with_zero["comparison"] == base["comparison"]
    assert [row["weight"] for row in with_zero["allocation"]] == [0.6, 0.4, 0.0]
    assert sum(row["weight"] for row in with_zero["allocation"]) == pytest.approx(1)


def test_invariant_calibration_sample_keeps_only_positive_weights():
    """INV-SIM-09: ``calibration_sample`` excludes zeros before estimating anything."""
    history = _sine_history()
    history.loc[history.index[5:15], "CCC3.SA"] = np.nan
    aligned, weights, allocation = calibration_sample(
        _snapshot({"AAA3": 0.5, "BBB4": 0.5, "CCC3": 0.0}, history), "portfolio", TODAY
    )
    assert list(aligned.columns) == ["AAA3.SA", "BBB4.SA"]
    assert weights.sum() == pytest.approx(1)
    assert allocation[-1] == {"ticker": "CCC3", "weight": 0.0}


@pytest.mark.xfail(
    strict=True,
    reason=(
        "COUNTEREXAMPLE: chunk_size is not a pure batching knob. utils/simulation.py:56-67 draws "
        "fresh normals per chunk and utils/simulation.py:89-97 draws fresh indices per chunk, so "
        "the same (mu, covariance, weights, days, simulations, seed) produces different paths for "
        "chunk_size=3 and chunk_size=64. The API pins 64, so only that value is reproducible."
    ),
)
def test_counterexample_simulation_chunk_size_changes_the_results():
    """INV-SIM-05: changing only ``chunk_size`` must not change a Monte Carlo run."""
    history = np.array([[0.01, -0.005], [0.02, 0.001], [-0.01, 0.004], [0.003, 0.0]])
    bootstrap_small = bootstrap_terminal_values(history, (0.5, 0.5), 20, 6, 100.0, chunk_size=3)
    bootstrap_large = bootstrap_terminal_values(history, (0.5, 0.5), 20, 6, 100.0, chunk_size=64)
    assert not np.array_equal(bootstrap_small, bootstrap_large)

    mu = (0.001, 0.002)
    covariance = ((0.0001, 0.00002), (0.00002, 0.0003))
    small = simulate_portfolio(mu, covariance, (0.5, 0.5), 30, 6, 100.0, "2026-01-01", chunk_size=3)
    large = simulate_portfolio(mu, covariance, (0.5, 0.5), 30, 6, 100.0, "2026-01-01", chunk_size=64)
    # Concrete evidence: terminal values differ by up to R$ 10.05 on a R$ 100 capital.
    assert np.abs(small.to_numpy() - large.to_numpy()).max() > 1.0
    np.testing.assert_array_equal(small.to_numpy(), large.to_numpy())


def test_invariant_api_pins_the_documented_chunk_size(monkeypatch):
    """INV-SIM-05: the HTTP workflow always calls the simulator with chunk_size=64."""
    captured = {}
    original = _SIMULATION_MODULE.simulate_portfolio

    def spy(*args, **kwargs):
        captured["args"] = args
        captured.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(_SIMULATION_MODULE, "simulate_portfolio", spy)
    history = _sine_history()
    compute_simulation(
        _snapshot({"AAA3": 0.6, "BBB4": 0.4}, history[["AAA3.SA", "BBB4.SA"]]),
        _simulation_params(simulations=30),
        today=TODAY,
    )
    assert captured["chunk_size"] == 64
    assert captured["args"][3] == 252  # days = years * 252


def test_counterexample_zero_weight_asset_changes_mc_paths_but_not_the_distribution():
    """INV-SIM-06 (pathwise): a zero-weight column changes the RNG stream, not the law.

    This is inherent to drawing a k-dimensional normal: adding a coordinate changes
    the number of draws, so paths are not identical even though the portfolio return
    formula is.  The API excludes zero-weight assets before calling the simulator
    (``calibration_sample``), so this is a documented property, not a defect.
    """
    mu = (0.0004, 0.0003)
    covariance = ((0.0002, 0.00005), (0.00005, 0.0003))
    base = simulate_portfolio(mu, covariance, (0.6, 0.4), 40, 200, 1000.0, "2026-01-05")
    zero = simulate_portfolio(
        (*mu, 0.0),
        ((*covariance[0], 0.0), (*covariance[1], 0.0), (0.0, 0.0, 0.0)),
        (0.6, 0.4, 0.0),
        40,
        200,
        1000.0,
        "2026-01-05",
    )
    assert not np.array_equal(base.to_numpy(), zero.to_numpy())
    # Distribution-level invariant: means agree within Monte Carlo error.
    assert abs(base.iloc[-1].mean() - zero.iloc[-1].mean()) < 0.05 * base.iloc[-1].mean()


def test_counterexample_simulate_portfolio_accepts_a_negative_initial_value():
    """INV-SIM-10 (fixed): the simulator rejects nonpositive/nonfinite initial values."""
    with pytest.raises(ValueError):
        simulate_portfolio((0.001,), ((0.0001,),), (1.0,), 3, 3, -100.0, "2026-01-01")
    with pytest.raises(ValueError):
        simulate_portfolio((0.001,), ((0.0001,),), (1.0,), 3, 3, 0.0, "2026-01-01")


# ---------------------------------------------------------------------------
# Portfolio metrics
# ---------------------------------------------------------------------------


def test_invariant_drawdown_bounds_and_first_day_formula():
    """INV-PF-01: dd in (-1, 0], dd[0] = min(r0,0)/(1+max(r0,0))."""
    rng = np.random.default_rng(17)
    for _ in range(100):
        returns = pd.Series(rng.normal(0, 0.02, int(rng.integers(2, 120))))
        drawdown = drawdown_from_returns(returns)
        assert drawdown.max() <= 1e-15
        assert drawdown.min() > -1
        first = float(returns.iloc[0])
        assert drawdown.iloc[0] == pytest.approx(min(first, 0) / (1 + max(first, 0)))
    flat = drawdown_from_returns(pd.Series([0.0, 0.0, 0.0]))
    assert (flat == 0).all()


def test_invariant_var_and_cvar_ordering():
    """INV-PF-02: the empirical CVaR is never above the empirical VaR."""
    rng = np.random.default_rng(23)
    for _ in range(100):
        returns = pd.Series(rng.normal(0, 0.02, int(rng.integers(5, 200))))
        var, cvar = historical_var_cvar(returns)
        assert cvar <= var + 1e-15
        assert math.isfinite(var) and math.isfinite(cvar)
        assert (returns <= var).sum() >= 1


def test_invariant_markowitz_inputs_are_symmetric_and_psd():
    """INV-PF-03: the sample covariance is symmetric with nonnegative eigenvalues."""
    returns = _daily_frame(600, ("A.SA", "B.SA", "C.SA", "D.SA"), seed=31)
    mu, covariance = estimate_markowitz_inputs(returns)
    values = covariance.to_numpy()
    assert np.isfinite(mu.to_numpy()).all()
    assert np.allclose(values, values.T)
    assert np.linalg.eigvalsh(values).min() >= -1e-12
    assert (np.diag(values) >= 0).all()


@requires_hypothesis
@settings(max_examples=100, deadline=None)
@given(
    target=st.floats(-2, 2, allow_nan=False, allow_infinity=False),
    low=st.floats(-1, 1, allow_nan=False, allow_infinity=False),
    high=st.floats(-1, 1, allow_nan=False, allow_infinity=False),
    epsilon=st.floats(1e-9, 1e-2, allow_nan=False, allow_infinity=False),
)
def test_invariant_bound_efficient_return_is_feasible_and_monotone(target, low, high, epsilon):
    """INV-PF-04: the bounded target is feasible; it is the identity inside the range."""
    if high - low <= 2 * epsilon:
        assert bound_efficient_return(target, low, high, epsilon) is None
        return
    value = bound_efficient_return(target, low, high, epsilon)
    assert low + epsilon <= value <= high - epsilon
    if low + epsilon <= target <= high - epsilon:
        assert value == pytest.approx(target)
    assert bound_efficient_return(target, low, high, epsilon) <= bound_efficient_return(target + 1.0, low, high, epsilon)
    assert bound_efficient_return(float("nan"), low, high, epsilon) is None
    assert bound_efficient_return(target, float("inf"), high, epsilon) is None


def test_invariant_optimize_weights_are_a_simplex_and_respect_the_l2_target():
    """INV-PF-05: nonnegative weights, total 1 (to rounding), return inside [min, max]."""
    returns = _daily_frame(500, ("A.SA", "B.SA", "C.SA"), seed=41)
    mu, covariance = estimate_markowitz_inputs(returns)
    frontier = portfolio_backend.EfficientFrontier(mu, covariance)
    frontier.min_volatility()
    min_weights = dict(frontier.clean_weights())
    min_return = float(np.array(list(min_weights.values())) @ mu.to_numpy())
    frontier = portfolio_backend.EfficientFrontier(mu, covariance)
    frontier.max_sharpe(risk_free_rate=0.1375)
    max_return = float(frontier.portfolio_performance(risk_free_rate=0.1375)[0])
    realized_returns = []
    for gamma in (0.0, 0.5, 1.0, 2.0, 3.0):
        warnings = []
        weights, label, mu_out, covariance_out = optimize("markowitz", returns, {}, 0.1375, gamma, warnings)
        array = np.array(list(weights.values()))
        assert (array >= 0).all() and (array <= 1).all()
        assert array.sum() == pytest.approx(1, abs=1e-4)
        realized = float(array @ mu.to_numpy())
        assert min_return - 1e-4 <= realized <= max_return + 1e-4
        assert mu_out is not None and covariance_out is not None
        realized_returns.append(realized)
    # Higher gamma regularizes towards equal weights, so the realized return is
    # non-increasing; ``efficient_return`` treats the target as a floor, so the
    # gamma=3 point can sit slightly above the minimum-variance return.
    assert all(a >= b - 1e-9 for a, b in zip(realized_returns, realized_returns[1:]))
    assert realized_returns[0] == pytest.approx(max_return, abs=1e-4)
    assert realized_returns[-1] >= min_return - 1e-4
    # HRP and manual are also simplexes.
    hrp, hrp_label, _, _ = optimize("hrp", returns, {}, 0.1375, 1, [])
    assert (np.array(list(hrp.values())) >= 0).all()
    assert np.array(list(hrp.values())).sum() == pytest.approx(1, abs=1e-6)
    manual = {"A.SA": 0.2, "B.SA": 0.3, "C.SA": 0.5}
    manual_out, manual_label, _, _ = optimize("manual", returns, manual, 0.1375, 1, [])
    assert manual_out == manual and manual_label == "Alocação Manual"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "COUNTEREXAMPLE: PyPortfolioOpt clean_weights() rounds each weight to 5 decimals without "
        "renormalizing, and backend/portfolio.py:209 returns dict(frontier.clean_weights()) "
        "unchanged. Sum is 1.00001 for gamma=0.5 on this data, so the returned allocation is not "
        "a simplex; simulation renormalizes it while the analysis/income paths do not."
    ),
)
def test_counterexample_optimizer_weights_do_not_always_sum_to_one():
    returns = _daily_frame(400, ("A0.SA", "A1.SA", "A2.SA"), seed=0)
    sums = []
    for gamma in (0.0, 0.5, 1.0, 2.0, 3.0):
        weights, _, _, _ = optimize("markowitz", returns, {}, 0.1375, gamma, [])
        sums.append(sum(weights.values()))
    # Observed: 1.00001 for gamma=0.5 (clean_weights residual), 1.0 for the others.
    assert all(total == pytest.approx(1, abs=1e-12) for total in sums)
    assert max(abs(total - 1) for total in sums) > 1e-9


@requires_hypothesis
@settings(max_examples=80, deadline=None)
@given(
    weights=st.lists(st.floats(1e-6, 1.0, allow_nan=False), min_size=1, max_size=4),
    prices=st.lists(st.floats(0.5, 500.0, allow_nan=False), min_size=1, max_size=4),
    capital=st.floats(100.0, 1_000_000.0, allow_nan=False),
)
def test_invariant_purchase_budget_conserves_capital(weights, prices, capital):
    """INV-PF-06: allocated <= capital, cash >= 0, allocated + cash == capital."""
    size = min(len(weights), len(prices))
    tickers = [f"T{i}" for i in range(size)]
    normalized = {ticker: value / sum(weights[:size]) for ticker, value in zip(tickers, weights)}
    quotes = {ticker: (price, pd.Timestamp("2026-01-01")) for ticker, price in zip(tickers, prices)}
    rows, totals, missing = purchase_suggestion(normalized, capital, quotes)
    assert missing == []
    assert totals is not None
    assert totals["cash"] >= -1e-9
    assert totals["allocated"] <= capital * (1 + 1e-12)
    assert totals["allocated"] + totals["cash"] == pytest.approx(capital, rel=1e-12)
    assert 0 <= totals["efficiency"] <= 1 + 1e-12
    assert sum(row["effective_value"] for row in rows) == pytest.approx(totals["allocated"], rel=1e-12)
    effective_weights = sum(row["effective_weight"] for row in rows)
    if totals["allocated"] > 0:
        assert effective_weights == pytest.approx(1, rel=1e-12)
    else:
        assert effective_weights == 0.0
    # Scaling every weight by a constant cannot change the ticket (exact halves).
    base = {"A": 0.5, "B": 0.5}
    scaled = {"A": 5.0, "B": 5.0}
    exact_quotes = {"A": (10.0, pd.Timestamp("2026-01-01")), "B": (20.0, pd.Timestamp("2026-01-01"))}
    base_rows, base_totals, _ = purchase_suggestion(base, 1000.0, exact_quotes)
    scaled_rows, scaled_totals, _ = purchase_suggestion(scaled, 1000.0, exact_quotes)
    assert [row["effective_value"] for row in scaled_rows] == [row["effective_value"] for row in base_rows]
    assert scaled_totals == base_totals


def test_invariant_purchase_suggestion_treasury_lots_are_multiples_of_one_percent():
    """INV-PF-06: Treasury shares are multiples of 0.01 and the total never exceeds capital."""
    weights = {"TD-SELIC-2029": 0.5, "TD-IPCA-2035": 0.5}
    quotes = {
        "TD-SELIC-2029": (15000.0, pd.Timestamp("2026-01-01")),
        "TD-IPCA-2035": (3000.0, pd.Timestamp("2026-01-01")),
    }
    rows, totals, _ = purchase_suggestion(weights, 10000.0, quotes)
    for row in rows:
        assert row["shares"] * 100 == pytest.approx(round(row["shares"] * 100))
        assert row["effective_value"] == pytest.approx(row["shares"] * row["price"])
    assert totals["allocated"] <= 10000.0 and totals["cash"] >= 0


def test_invariant_portfolio_health_score_and_coverage():
    """INV-PF-07: score in [0,100] or None; coverage in {0,25,50,75,100}; gate at 75."""
    cases = [
        (1.2, 1.5, -8, 6, 25),
        (None, None, -25, None, 60),
        (0.6, 0.4, -12, 2, 40),
        (None, None, None, None, None),
        (2.0, 2.0, 0.0, 10.0, 10.0),
        (float("inf"), float("nan"), float("-inf"), float("nan"), float("inf")),
    ]
    for arguments in cases:
        score, coverage = evaluate_portfolio_health(*arguments)
        assert coverage in {0, 25, 50, 75, 100}
        assert (score is None) == (coverage < 75)
        if score is not None:
            assert 0 <= score <= 100


def test_invariant_align_daily_rates_is_complete_and_nonnegative():
    """INV-PF-08: alignment returns exactly the requested index, forward-filled, no NaN."""
    index = pd.bdate_range("2024-01-01", periods=10)
    rates = pd.Series(
        [0.0004, 0.0005, 0.0006],
        index=[pd.Timestamp("2023-12-28"), pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-04")],
    )
    aligned = align_daily_rates(rates, index)
    assert aligned.index.equals(index)
    assert not aligned.isna().any()
    assert (aligned >= 0).all()
    assert aligned.iloc[0] == pytest.approx(0.0004)
    assert aligned.iloc[2] == pytest.approx(0.0005)
    with pytest.raises(ValueError):
        align_daily_rates(pd.Series([0.0005], index=[pd.Timestamp("2024-01-20")]), index)


def test_invariant_daily_returns_keeps_interior_gap_moves():
    """INV-PF-08: positive prices produce returns > -1 and no NaN rows."""
    prices = pd.DataFrame(
        {"A": [100.0, np.nan, 110.0, 121.0], "B": [50.0, 51.0, np.nan, 53.0]},
        index=pd.bdate_range("2026-01-01", periods=4),
    )
    returns = daily_returns(prices)
    assert not returns.isna().any().any()
    assert (returns > -1).all().all()
    # The two-day move 100 -> 110 is kept on the day the price reappears.
    assert returns.loc[returns.index[0], "A"] == pytest.approx(0.0)
    assert returns.loc[returns.index[1], "A"] == pytest.approx(0.10)
    assert returns.loc[returns.index[2], "A"] == pytest.approx(0.10)


def test_invariant_frontier_min_volatility_dominates_every_point():
    """INV-PF-09: every frontier point has volatility >= the minimum-variance portfolio."""
    returns = _daily_frame(600, ("A.SA", "B.SA", "C.SA", "D.SA"), seed=51)
    mu, covariance = estimate_markowitz_inputs(returns)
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
        tuple(mu.to_numpy()),
        tuple(map(tuple, covariance.to_numpy())),
        (0.25, 0.25, 0.25, 0.25),
        0.13,
    )
    assert results.shape == (3, 5000)
    assert (results[0] >= 0).all()
    assert len(efficient_vols) > 0
    assert (efficient_vols >= min_stddev - 1e-9).all()
    assert (np.diff(efficient_returns) >= 0).all()
    assert opt_stddev >= min_stddev - 1e-9
    assert min_stddev <= opt_stddev
    assert opt_sharpe == pytest.approx((opt_return - 0.13) / opt_stddev)


# ---------------------------------------------------------------------------
# Tax hurdle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("days", "rate"),
    [(0, 0.225), (1, 0.225), (180, 0.225), (181, 0.20), (360, 0.20), (361, 0.175), (720, 0.175), (721, 0.15), (5000, 0.15)],
)
def test_invariant_regressive_ir_boundaries(days, rate):
    """INV-TAX-01: the four Brazilian IR tiers switch exactly at 180/360/720 days."""
    assert tax_hurdle.regressive_ir_rate(days) == pytest.approx(rate)
    assert tax_hurdle.regressive_ir_rate(-10) == pytest.approx(0.225)


def test_invariant_regressive_ir_is_monotone_and_matches_the_labels():
    """INV-TAX-01: rate non-increasing; the label bucket changes exactly when the rate does."""
    previous_rate = 0.225
    previous_bucket = tax_hurdle._regressive_bucket(0)
    for days in range(1, 1500):
        rate = tax_hurdle.regressive_ir_rate(days)
        bucket = tax_hurdle._regressive_bucket(days)
        assert rate <= previous_rate
        assert (rate == previous_rate) == (bucket == previous_bucket)
        previous_rate, previous_bucket = rate, bucket


def test_invariant_tax_rules_by_asset_class():
    """INV-TAX-02: exempt 0%, equity 15%, FII 20%, ETF 15%, offshore 15%, US 24/15%."""
    holding = 400
    cases = {
        "LCI-95CDI": 0.0,
        "LCA-95CDI": 0.0,
        "CRI-CDI+2": 0.0,
        "CRA-CDI+2": 0.0,
        "POUPANCA": 0.0,
        "PETR4": 0.15,
        "HGLG11": 0.20,
        "BOVA11": 0.15,
        "AAPL": 0.15,
    }
    for ticker, expected in cases.items():
        asset = tax_hurdle.classify_asset(ticker)
        rule = tax_hurdle.tax_rule(asset, "BR_PF", holding)
        assert rule.rate == pytest.approx(expected), ticker
    assert tax_hurdle.tax_rule(tax_hurdle.classify_asset("AAPL"), "US_TAXABLE", 365).rate == pytest.approx(0.24)
    assert tax_hurdle.tax_rule(tax_hurdle.classify_asset("AAPL"), "US_TAXABLE", 366).rate == pytest.approx(0.15)
    assert tax_hurdle.tax_rule(tax_hurdle.classify_asset("PETR4"), "NONE", 10).rate == 0.0
    assert tax_hurdle.tax_rule(tax_hurdle.classify_asset("PETR4"), "BR_PF", 10, small_sale_exempt=True).rate == 0.0
    with pytest.raises(ValueError):
        tax_hurdle.tax_rule(tax_hurdle.classify_asset("PETR4"), "UNKNOWN", 10)
    # Fixed income uses the same regressive table in both code paths.
    for days in (0, 180, 181, 360, 361, 720, 721):
        asset = tax_hurdle.classify_asset("CDB-100CDI")
        assert tax_hurdle.tax_rule(asset, "BR_PF", days).rate == pytest.approx(tax_hurdle.regressive_ir_rate(days))


@requires_hypothesis
@settings(max_examples=60, deadline=None)
@given(
    gain=st.floats(-0.99, 5.0, allow_nan=False),
    days=st.integers(0, 2000),
    profile=st.sampled_from(["BR_PF", "US_TAXABLE", "NONE"]),
)
def test_invariant_portfolio_tax_never_exceeds_the_gain(gain, days, profile):
    """INV-TAX-03: net <= gross; losses pay nothing; net wealth stays above -100%."""
    result = tax_hurdle.portfolio_tax_analysis({"PETR4": 1.0}, {"PETR4": gain}, tax_profile=profile, holding_days=days)
    assert result.tax_amount >= 0
    assert result.fx_drag >= 0
    assert result.total_drag == pytest.approx(result.tax_amount + result.fx_drag)
    assert result.net_return <= result.gross_return
    assert result.net_return > -1
    if gain <= 0:
        assert result.tax_amount == 0
        assert result.net_return == pytest.approx(gain)
    if profile == "NONE":
        assert result.total_drag == 0
        assert result.net_return == pytest.approx(gain)


def test_invariant_tax_analysis_weight_scale_and_zero_weight():
    """INV-TAX-04: scaling weights is a no-op; zero weight is a no-op plus a warning."""
    index = pd.bdate_range("2024-01-01", periods=30)
    returns = pd.DataFrame({"PETR4.SA": np.linspace(-0.01, 0.02, 30), "VALE3.SA": np.linspace(0.02, -0.01, 30)}, index=index)
    base = tax_hurdle.portfolio_tax_analysis({"PETR4": 0.6, "VALE3": 0.4}, {"PETR4": 0.1, "VALE3": 0.05}, holding_days=400)
    scaled = tax_hurdle.portfolio_tax_analysis({"PETR4": 6.0, "VALE3": 4.0}, {"PETR4": 0.1, "VALE3": 0.05}, holding_days=400)
    assert scaled.gross_return == pytest.approx(base.gross_return)
    assert scaled.tax_amount == pytest.approx(base.tax_amount)
    assert scaled.net_return == pytest.approx(base.net_return)
    combined = tax_hurdle.portfolio_tax_analysis(
        {"PETR4": 0.6, "VALE3": 0.4, "ITUB4": 0.0},
        {"PETR4": 0.1, "VALE3": 0.05, "ITUB4": 0.9},
        holding_days=400,
    )
    assert combined.gross_return == pytest.approx(base.gross_return)
    assert [row["ticker"] for row in combined.breakdown] == ["PETR4", "VALE3"]
    # analyze_hurdle drops the zero-weight column but explains it.
    frame = returns.assign(ITUB4_SA=0.5).rename(columns={"ITUB4_SA": "ITUB4.SA"})
    cdi = pd.Series(0.0005, index=frame.index)
    base_hurdle = tax_hurdle.analyze_hurdle(frame[["PETR4.SA", "VALE3.SA"]], {"PETR4": 0.6, "VALE3": 0.4}, cdi_rates=cdi, holding_days=400)
    zero_hurdle = tax_hurdle.analyze_hurdle(frame, {"PETR4": 0.6, "VALE3": 0.4, "ITUB4": 0.0}, cdi_rates=cdi, holding_days=400)
    assert zero_hurdle["metrics"]["total_return"]["value"] == pytest.approx(base_hurdle["metrics"]["total_return"]["value"])
    assert any("ITUB4" in warning for warning in zero_hurdle["warnings"])


def test_invariant_effective_tax_rate_is_bounded_when_gains_are_positive():
    """INV-TAX-05: with only positive contributions, effective rate <= the highest rule."""
    result = tax_hurdle.portfolio_tax_analysis(
        {"PETR4": 0.4, "HGLG11": 0.3, "CDB-100CDI": 0.3},
        {"PETR4": 0.20, "HGLG11": 0.10, "CDB-100CDI": 0.05},
        holding_days=100,
    )
    assert 0 <= result.effective_tax_rate <= 0.225
    assert result.effective_tax_rate == pytest.approx(result.tax_amount / result.gross_return)


@requires_z3
def test_z3_counterexample_effective_tax_rate_exceeds_one_with_mixed_signs():
    """INV-TAX-05 witness: Z3 finds the mixed-sign case where tax/gain > 1 (sat, not unsat)."""
    weight_a, weight_b, gain_a, gain_b = z3.Reals("weight_a weight_b gain_a gain_b")
    rate = 0.15
    portfolio_gain = weight_a * gain_a + weight_b * gain_b
    tax = weight_a * z3.If(gain_a > 0, gain_a, 0) * rate + weight_b * z3.If(gain_b > 0, gain_b, 0) * rate
    solver = z3.Solver()
    solver.add(
        weight_a == 0.5,
        weight_b == 0.5,
        weight_a + weight_b == 1,
        gain_a > 0,
        gain_b < 0,
        portfolio_gain > 0,
        tax / portfolio_gain > 1,
    )
    assert solver.check() == z3.sat
    model = solver.model()
    result = tax_hurdle.portfolio_tax_analysis(
        {"PETR4": model[weight_a].as_decimal(10), "VALE3": model[weight_b].as_decimal(10)},
        {"PETR4": model[gain_a].as_decimal(12), "VALE3": model[gain_b].as_decimal(12)},
        holding_days=30,
    )
    assert result.effective_tax_rate > 1
    assert result.gross_return > 0 and result.tax_amount > result.gross_return


def test_counterexample_effective_tax_rate_can_exceed_one_hundred_percent():
    """INV-TAX-05 (mixed signs): per-asset taxation makes tax exceed the net gain.

    This is a documented consequence of taxing each positive gain without offsetting
    losses (utils/tax_hurdle.py:227-229), not a separate defect; the UI should cap or
    explain the ratio when it exceeds 100%.
    """
    result = tax_hurdle.portfolio_tax_analysis({"PETR4": 0.5, "VALE3": 0.5}, {"PETR4": 0.50, "VALE3": -0.45}, holding_days=30)
    assert result.gross_return == pytest.approx(0.025)
    assert result.tax_amount == pytest.approx(0.0375)
    assert result.effective_tax_rate == pytest.approx(1.5)


def test_invariant_fisher_deflation_and_cumulative_consistency():
    """INV-TAX-06: exact Fisher relation, cumulative deflation and the None guards."""
    nominal, inflation = 0.10, 0.04
    assert tax_hurdle.deflate_return(nominal, inflation) == pytest.approx(1.10 / 1.04 - 1)
    assert tax_hurdle.deflate_return(None, 0.04) is None
    assert tax_hurdle.deflate_return(0.1, None) is None
    assert tax_hurdle.deflate_return(0.1, -1.0) is None
    assert tax_hurdle.deflate_return(0.1, float("nan")) is None
    index = pd.bdate_range("2026-01-01", periods=4)
    nominal_series = pd.Series([0.01, -0.02, 0.03, 0.0], index=index)
    inflation_series = pd.Series([0.001, 0.0015, 0.002, 0.001], index=index)
    daily_real = tax_hurdle.deflate_series(nominal_series, inflation_series)
    assert tax_hurdle.cumulative_return(daily_real) == pytest.approx(
        tax_hurdle.deflate_return(
            tax_hurdle.cumulative_return(nominal_series),
            tax_hurdle.cumulative_return(inflation_series),
        )
    )
    assert tax_hurdle.cumulative_return(pd.Series(dtype=float)) == 0.0
    assert tax_hurdle.cumulative_return(pd.Series([0.0, 0.0])) == 0.0


def test_invariant_monthly_inflation_compounds_back_exactly():
    """INV-TAX-07: monthly_to_daily spreads the rate over every calendar day."""
    monthly = pd.Series(
        [0.005, -0.003, 0.01],
        index=pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-31"]),
    )
    daily = tax_hurdle.monthly_to_daily(monthly)
    assert daily is not None and not daily.empty
    for stamp, rate in monthly.items():
        period = pd.Period(stamp, freq="M")
        window = daily.loc[str(period.start_time.date()) : str(period.end_time.date())]
        assert len(window) == period.days_in_month
        assert (1 + window).prod() - 1 == pytest.approx(rate, rel=1e-12)
    assert tax_hurdle.monthly_to_daily(None) is None
    assert tax_hurdle.monthly_to_daily(pd.Series(dtype=float)) is None


def test_invariant_inflation_series_never_fabricates_missing_dates():
    """INV-TAX-08: a gap in the inflation series yields None plus an explicit warning."""
    monthly = pd.Series([0.004, 0.003], index=pd.to_datetime(["2024-01-31", "2024-02-29"]))
    covered = tax_hurdle.inflation_daily_series(pd.bdate_range("2024-01-01", periods=10), monthly=monthly)
    assert covered is not None
    assert len(covered) == 10 and not covered.isna().any()
    uncovered_index = pd.bdate_range("2024-01-01", periods=70)
    warnings: list[str] = []
    assert tax_hurdle.inflation_daily_series(uncovered_index, monthly=monthly, warnings=warnings) is None
    assert warnings and "não cobre" in warnings[0]
    assert tax_hurdle.inflation_daily_series(pd.DatetimeIndex([]), monthly=monthly) is None


def test_invariant_build_hurdle_series_units_and_identities(monkeypatch):
    """INV-TAX-09: real vs nominal hurdles keep their documented units and identities."""
    index = pd.bdate_range("2024-01-01", periods=252)
    inflation = pd.Series(0.0002, index=index)
    cdi = pd.Series(0.0005, index=index)
    real, source = tax_hurdle.build_hurdle_series("IPCA_PLUS_6", index, real_return=True, annualization=252)
    assert source.startswith("BCB SGS 433")
    assert (1 + real).prod() ** (252 / len(index)) - 1 == pytest.approx(0.06, rel=1e-9)
    nominal, _ = tax_hurdle.build_hurdle_series(
        "IPCA_PLUS_6", index, inflation_daily=inflation, annualization=252
    )
    pd.testing.assert_series_equal(nominal, (1 + real) * (1 + inflation) - 1, check_names=False, rtol=1e-12)
    cdi_real, _ = tax_hurdle.build_hurdle_series("CDI", index, real_return=True, cdi_rates=cdi, inflation_daily=inflation)
    pd.testing.assert_series_equal(cdi_real, (1 + cdi) / (1 + inflation) - 1, check_names=False, rtol=1e-12)
    zero, _ = tax_hurdle.build_hurdle_series("US_CPI", index, real_return=True, us_cpi_daily=inflation)
    assert (zero == 0).all()
    assert tax_hurdle.build_hurdle_series("CDI", pd.DatetimeIndex([]), cdi_rates=cdi) == (None, "BCB SGS 12 (CDI diário)")
    with pytest.raises(ValueError):
        tax_hurdle.build_hurdle_series("UNKNOWN", index)
    warnings: list[str] = []
    monkeypatch.setattr(
        "utils.portfolio_data.get_cdi_daily_rates",
        lambda start: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    missing, _ = tax_hurdle.build_hurdle_series("CDI", index, cdi_rates=None, warnings=warnings)
    assert missing is None
    assert warnings and "CDI diário indisponível" in warnings[0]


def test_invariant_analyze_hurdle_return_identities():
    """INV-TAX-10: total == compounded series, excess == total - hurdle, vol scales by tax factor."""
    frame = _daily_frame(120, ("PETR4.SA", "VALE3.SA"), seed=61)
    weights = {"PETR4": 0.6, "VALE3": 0.4}
    cdi = pd.Series(0.0005, index=frame.index)
    normalized = np.array([0.6, 0.4])
    daily_gross = frame.to_numpy() @ normalized
    gross_total = float(np.prod(1 + daily_gross) - 1)
    for net_of_tax in (False, True):
        result = tax_hurdle.analyze_hurdle(
            frame, weights, hurdle="CDI", cdi_rates=cdi, holding_days=400, net_of_tax=net_of_tax
        )
        metrics = {key: value["value"] for key, value in result["metrics"].items()}
        assert metrics["total_return"] == pytest.approx(gross_total if not net_of_tax else gross_total - result["tax"]["total_drag"], rel=1e-10)
        assert result["hurdle"]["total_return_gross"] == pytest.approx(np.prod(1 + cdi.to_numpy()) - 1, rel=1e-12)
        assert metrics["excess_return"] == pytest.approx(metrics["total_return"] - result["hurdle"]["total_return_net"], rel=1e-12)
        assert metrics["excess_cagr"] == pytest.approx(
            metrics["cagr"] - metrics["hurdle_cagr"], rel=1e-12
        )
        assert metrics["volatility"] >= 0
        expected_volatility = math.sqrt(252) * float(np.std(daily_gross, ddof=1))
        if net_of_tax and result["tax"]["total_drag"]:
            factor = (1 + metrics["total_return"]) / (1 + gross_total)
            expected_volatility *= abs(factor)
        assert metrics["volatility"] == pytest.approx(expected_volatility, rel=1e-6)
        if metrics["excess_cagr"] is not None and metrics["volatility"]:
            assert metrics["excess_sharpe"] == pytest.approx(metrics["excess_cagr"] / metrics["volatility"], rel=1e-9)
        assert result["sample"]["observations"] == len(frame)
        assert result["regime"]["observations"] == len(frame)
        assert result["regime"]["holding_days"] == 400
        if net_of_tax:
            assert result["hurdle"]["total_return_net"] <= result["hurdle"]["total_return_gross"] + 1e-15
    # Without an explicit horizon, holding_days is the calendar span of the sample.
    default_horizon = tax_hurdle.analyze_hurdle(frame, weights, hurdle="CDI", cdi_rates=cdi)
    assert default_horizon["regime"]["holding_days"] == max((frame.index[-1] - frame.index[0]).days, 1)
    # Real returns are the exact Fisher deflation of the accumulated nominal return.
    inflation = pd.Series(0.0002, index=frame.index)
    real = tax_hurdle.analyze_hurdle(
        frame,
        weights,
        hurdle="CDI",
        cdi_rates=cdi,
        inflation_daily=inflation,
        holding_days=400,
        real_return=True,
        net_of_tax=False,
    )
    assert real["metrics"]["total_return"]["value"] == pytest.approx(
        tax_hurdle.deflate_return(gross_total, tax_hurdle.cumulative_return(inflation)), rel=1e-10
    )
    assert real["hurdle"]["total_return_gross"] == pytest.approx(
        tax_hurdle.deflate_return(
            tax_hurdle.cumulative_return(cdi), tax_hurdle.cumulative_return(inflation)
        ),
        rel=1e-10,
    )


def test_invariant_analyze_hurdle_undefined_ratios_stay_none():
    """INV-TAX-10: zero or unknown volatility yields None, never inf/NaN."""
    index = pd.bdate_range("2026-01-05", periods=3)
    constant = pd.DataFrame({"PETR4.SA": 0.001, "VALE3.SA": 0.001}, index=index)
    cdi = pd.Series(0.0005, index=index)
    result = tax_hurdle.analyze_hurdle(constant, {"PETR4": 0.5, "VALE3": 0.5}, cdi_rates=cdi, holding_days=400)
    assert result["metrics"]["volatility"]["value"] == 0.0
    assert result["metrics"]["excess_sharpe"]["value"] is None
    assert result["metrics"]["cagr"]["value"] is not None
    single = tax_hurdle.analyze_hurdle(
        constant.iloc[:1], {"PETR4": 0.5, "VALE3": 0.5}, cdi_rates=cdi.iloc[:1], holding_days=400, net_of_tax=False
    )
    assert single["metrics"]["volatility"]["value"] is None
    assert single["metrics"]["excess_sharpe"]["value"] is None
    assert single["metrics"]["total_return"]["value"] == pytest.approx(0.001)


def test_invariant_analyze_hurdle_is_scale_invariant_in_the_weights():
    """INV-TAX-04: multiplying every weight by a constant changes nothing."""
    frame = _daily_frame(90, ("PETR4.SA", "VALE3.SA"), seed=71)
    cdi = pd.Series(0.0005, index=frame.index)
    base = tax_hurdle.analyze_hurdle(frame, {"PETR4": 0.6, "VALE3": 0.4}, cdi_rates=cdi, holding_days=400)
    scaled = tax_hurdle.analyze_hurdle(frame, {"PETR4": 6.0, "VALE3": 4.0}, cdi_rates=cdi, holding_days=400)
    for key in ("total_return", "cagr", "volatility", "excess_return"):
        assert scaled["metrics"][key]["value"] == pytest.approx(base["metrics"][key]["value"], rel=1e-12)


def test_invariant_analyze_hurdle_sofr_and_us_cpi_are_not_taxed():
    """INV-TAX-09/10: foreign reference hurdles carry no Brazilian IR and keep their units."""
    frame = _daily_frame(60, ("PETR4.SA",), seed=73)
    weights = {"PETR4": 1.0}
    sofr = pd.Series(0.0002, index=frame.index)
    us_cpi = pd.Series(0.0001, index=frame.index)
    sofr_result = tax_hurdle.analyze_hurdle(frame, weights, hurdle="SOFR", sofr_daily=sofr, net_of_tax=True)
    assert sofr_result["hurdle"]["tax_applied"] is False
    assert sofr_result["hurdle"]["total_return_gross"] == pytest.approx(tax_hurdle.cumulative_return(sofr), rel=1e-12)
    assert sofr_result["hurdle"]["total_return_net"] == pytest.approx(sofr_result["hurdle"]["total_return_gross"])
    cpi_result = tax_hurdle.analyze_hurdle(frame, weights, hurdle="US_CPI", us_cpi_daily=us_cpi, net_of_tax=True)
    assert cpi_result["hurdle"]["tax_applied"] is False
    assert cpi_result["hurdle"]["total_return_gross"] == pytest.approx(tax_hurdle.cumulative_return(us_cpi), rel=1e-12)
    real_sofr = tax_hurdle.analyze_hurdle(
        frame, weights, hurdle="SOFR", sofr_daily=sofr, us_cpi_daily=us_cpi, real_return=True
    )
    assert real_sofr["hurdle"]["total_return_gross"] == pytest.approx(
        tax_hurdle.deflate_return(tax_hurdle.cumulative_return(sofr), tax_hurdle.cumulative_return(us_cpi)),
        rel=1e-12,
    )


def test_invariant_self_comparison_has_zero_nominal_excess():
    """INV-TAX-12: a portfolio equal to the CDI hurdle has exactly zero nominal excess."""
    index = pd.bdate_range("2025-01-01", periods=252)
    cdi = pd.Series(0.0005, index=index)
    frame = pd.DataFrame({"CDI": cdi}, index=index)
    result = tax_hurdle.analyze_hurdle(frame, {"CDI": 1.0}, hurdle="CDI", cdi_rates=cdi, holding_days=400, net_of_tax=True)
    assert result["metrics"]["total_return"]["value"] == pytest.approx(result["hurdle"]["total_return_net"], rel=1e-12)
    assert result["metrics"]["excess_return"]["value"] == pytest.approx(0.0, abs=1e-12)


def test_counterexample_real_hurdle_is_taxed_after_deflation():
    """INV-TAX-12 (fixed): real+net hurdle taxes nominal gain first, then deflates."""
    index = pd.bdate_range("2025-01-01", periods=252)
    cdi = pd.Series(0.0005, index=index)
    inflation = pd.Series(0.0002, index=index)
    frame = pd.DataFrame({"CDI": cdi}, index=index)
    result = tax_hurdle.analyze_hurdle(
        frame,
        {"CDI": 1.0},
        hurdle="CDI",
        cdi_rates=cdi,
        inflation_daily=inflation,
        holding_days=400,
        net_of_tax=True,
        real_return=True,
    )
    assert result["metrics"]["total_return"]["value"] == pytest.approx(0.0561640175733622, rel=1e-12)
    assert result["hurdle"]["total_return_net"] == pytest.approx(0.0561640175733622, rel=1e-12)
    assert result["metrics"]["excess_return"]["value"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "INV-TAX-11 COUNTEREXAMPLE: utils/tax_hurdle.py:296-336 taxes each positive asset gain while "
        "utils/tax_hurdle.py:731-732 compounds the daily-rebalanced portfolio. On this 6-day "
        "history the portfolio loses 2.116% but R$ 5.77 of IR is charged on a +13.82% arithmetic "
        "tax base: metrics.total_return = -7.89% and tax.net_return = +8.05% (opposite signs), "
        "violating 'IR incide apenas sobre ganho positivo' at portfolio level."
    ),
)
def test_counterexample_tax_is_charged_on_a_losing_portfolio():
    """INV-TAX-11: a portfolio whose wealth fell must not pay income tax."""
    index = pd.bdate_range("2026-01-05", periods=6)
    history = pd.DataFrame(
        {
            "PETR4.SA": [0.12, 0.08, 0.08, 0.12, 0.08, 0.12],
            "VALE3.SA": [-0.12, -0.12, -0.12, -0.12, -0.12, -0.04],
        },
        index=index,
    )
    result = tax_hurdle.analyze_hurdle(
        history,
        {"PETR4": 0.5, "VALE3": 0.5},
        hurdle="CDI",
        cdi_rates=pd.Series(0.0005, index=index),
        holding_days=400,
    )
    # The portfolio itself lost money ...
    assert result["metrics"]["total_return"]["value"] == pytest.approx(-0.0788956695552001, rel=1e-12)
    # ... therefore no IR should be due.
    assert result["tax"]["tax_amount"] == pytest.approx(0.0)


def test_counterexample_tax_analysis_underweights_assets_without_returns():
    """INV-TAX-13 (fixed): applied weights renormalize to one when an asset has no return."""
    result = tax_hurdle.portfolio_tax_analysis({"PETR4": 0.5, "VALE3": 0.5}, {"PETR4": 0.10}, holding_days=400)
    assert result.gross_return == pytest.approx(0.10)
    assert sum(row["weight"] for row in result.breakdown) == pytest.approx(1)


# ---------------------------------------------------------------------------
# Rebalance
# ---------------------------------------------------------------------------


@requires_hypothesis
@settings(max_examples=60, deadline=None)
@given(
    targets=st.lists(st.floats(1e-6, 1.0, allow_nan=False), min_size=1, max_size=4),
    holdings=st.lists(st.floats(0.0, 1000.0, allow_nan=False), min_size=1, max_size=4),
    prices=st.lists(st.floats(0.5, 500.0, allow_nan=False), min_size=1, max_size=4),
    contribution=st.floats(1.0, 100_000.0, allow_nan=False),
    fractional=st.booleans(),
)
def test_invariant_rebalance_conserves_cash_and_values(targets, holdings, prices, contribution, fractional):
    """INV-REB-01: allocated + leftover == contribution and values reconcile."""
    size = min(len(targets), len(holdings), len(prices))
    tickers = [f"T{i}" for i in range(size)]
    weights = {ticker: value for ticker, value in zip(tickers, targets)}
    quantities = {ticker: value for ticker, value in zip(tickers, holdings)}
    quotes = {ticker: value for ticker, value in zip(tickers, prices)}
    result = plan_buy_only_rebalance(weights, quantities, quotes, contribution, fractional)
    summary = result["summary"]
    assert summary["zero_sell_guaranteed"] is True
    assert summary["allocated_cash"] + summary["leftover_cash"] == pytest.approx(contribution, rel=1e-12)
    assert summary["allocated_cash"] >= 0
    assert summary["leftover_cash"] >= 0
    assert summary["total_value_after"] == pytest.approx(summary["total_value_before"] + contribution, rel=1e-12)
    assert sum(row["buy_value"] for row in result["rows"]) == pytest.approx(summary["allocated_cash"], rel=1e-12)
    # Leftover cash is inside the denominator, so post weights sum to 1 - leftover/total.
    assert sum(row["post_weight"] for row in result["rows"]) == pytest.approx(
        1 - summary["leftover_cash"] / summary["total_value_after"], rel=1e-9
    )
    assert summary["l2_drift_before"] >= 0 and summary["l2_drift_after"] >= 0


@requires_hypothesis
@settings(max_examples=60, deadline=None)
@given(
    targets=st.lists(st.floats(1e-6, 1.0, allow_nan=False), min_size=1, max_size=4),
    prices=st.lists(st.floats(0.5, 500.0, allow_nan=False), min_size=1, max_size=4),
    contribution=st.floats(1.0, 100_000.0, allow_nan=False),
    fractional=st.booleans(),
)
def test_invariant_rebalance_never_sells_and_rounds_to_lots(targets, prices, contribution, fractional):
    """INV-REB-02: buys are nonnegative, whole share steps, and row values reconcile."""
    size = min(len(targets), len(prices))
    tickers = [f"T{i}" for i in range(size)]
    weights = {ticker: value for ticker, value in zip(tickers, targets)}
    quotes = {ticker: value for ticker, value in zip(tickers, prices)}
    result = plan_buy_only_rebalance(weights, {}, quotes, contribution, fractional)
    for row in result["rows"]:
        assert row["buy_qty"] >= 0
        assert row["buy_value"] >= 0
        step = row["share_step"]
        if step is not None and step > 0:
            units = row["buy_qty"] / step
            assert math.isclose(units, round(units), rel_tol=1e-12, abs_tol=1e-9)
        if row["unit_price"] is not None:
            assert row["buy_value"] == pytest.approx(row["buy_qty"] * row["unit_price"], rel=1e-9, abs=1e-9)
        assert row["post_qty"] == pytest.approx(row["current_qty"] + row["buy_qty"], rel=1e-12)
        assert row["post_value"] == pytest.approx(row["current_value"] + row["buy_value"], rel=1e-9, abs=1e-9)
        assert row["post_qty"] >= row["current_qty"]


def test_invariant_waterfill_allocates_exactly_the_budget():
    """INV-REB-03: sum(x) == min(budget, sum(deficits)) and 0 <= x_i <= deficit_i."""
    from decimal import Decimal

    cases = [
        (Decimal("100"), {"A": Decimal("60"), "B": Decimal("60")}),
        (Decimal("100"), {"A": Decimal("10"), "B": Decimal("20")}),
        (Decimal("100"), {"A": Decimal("100")}),
        (Decimal("0"), {"A": Decimal("10")}),
        (Decimal("50"), {}),
        (Decimal("10"), {"A": Decimal("0"), "B": Decimal("10")}),
    ]
    for budget, deficits in cases:
        allocation = _waterfill(budget, deficits)
        total = sum(deficits.values(), Decimal("0"))
        assert sum(allocation.values(), Decimal("0")) == pytest.approx(float(min(budget, total)), rel=0, abs=1e-20)
        for ticker, value in allocation.items():
            assert value >= 0
            assert value <= deficits[ticker]


def test_invariant_full_allocation_reduces_l2_drift():
    """INV-REB-04: when every real is invested, the greedy never increases drift."""
    rng = np.random.default_rng(79)
    for _ in range(200):
        size = int(rng.integers(1, 5))
        tickers = [f"T{i}" for i in range(size)]
        targets = dict(zip(tickers, rng.dirichlet(np.ones(size))))
        holdings = {ticker: float(rng.integers(0, 100)) for ticker in tickers if rng.random() < 0.6}
        prices = {ticker: float(rng.uniform(0.5, 50)) for ticker in tickers}
        contribution = float(rng.uniform(10, 10_000))
        result = plan_buy_only_rebalance(targets, holdings, prices, contribution)
        summary = result["summary"]
        if summary["leftover_cash"] == 0:
            assert summary["l2_drift_after"] <= summary["l2_drift_before"] + 1e-12


@pytest.mark.xfail(
    strict=True,
    reason=(
        "COUNTEREXAMPLE: utils/rebalance.py:1-7 documents a planner 'while reducing squared L2 "
        "weight drift', but utils/rebalance.py:143-146/221-227 include uninvested cash in the "
        "denominator. With targets 0.9/0.1, one share of each at R$ 101 and a R$ 100 contribution "
        "no lot fits, so weights are diluted from 0.5/0.5 to 0.334/0.334 and L2 drift rises from "
        "0.32 to 0.3748."
    ),
)
def test_counterexample_rebalance_drift_can_increase():
    result = plan_buy_only_rebalance({"A": 0.9, "B": 0.1}, {"A": 1, "B": 1}, {"A": 101.0, "B": 101.0}, 100.0)
    summary = result["summary"]
    assert summary["allocated_cash"] == 0
    assert summary["l2_drift_after"] == pytest.approx(0.3748221569229421, rel=1e-12)
    assert summary["l2_drift_after"] <= summary["l2_drift_before"]


def test_invariant_rebalance_target_normalization_and_validation():
    """INV-REB-01: target weights are normalized; invalid inputs fail loudly."""
    base = plan_buy_only_rebalance({"A": 0.5, "B": 0.5}, {}, {"A": 10.0, "B": 20.0}, 1000.0)
    scaled = plan_buy_only_rebalance({"A": 5.0, "B": 5.0}, {}, {"A": 10.0, "B": 20.0}, 1000.0)
    assert [row["buy_qty"] for row in scaled["rows"]] == [row["buy_qty"] for row in base["rows"]]
    assert scaled["summary"] == base["summary"]
    for bad in ({"A": -1.0}, {"A": float("nan")}, {}):
        with pytest.raises(ValueError):
            plan_buy_only_rebalance(bad, {}, {"A": 10.0}, 100.0)
    with pytest.raises(ValueError):
        plan_buy_only_rebalance({"A": 1.0}, {}, {"A": 10.0}, 0.0)
    with pytest.raises(ValueError):
        plan_buy_only_rebalance({"A": 1.0}, {"A": -1.0}, {"A": 10.0}, 100.0)


# ---------------------------------------------------------------------------
# Income
# ---------------------------------------------------------------------------


@pytest.fixture()
def income_market(monkeypatch):
    """Deterministic dividend/price/Selic sources for the income engine."""
    histories = {
        "PETR4": [("2025-08-15", 1.0), ("2025-12-15", 2.0), ("2026-01-15", 0.5)],
        "HGLG11": [("2025-07-15", 0.7), ("2026-02-15", 0.8)],
        "AAPL": [("2025-09-15", 0.25), ("2026-03-15", 0.25)],
    }

    def history(ticker, start_date):
        pairs = histories.get(ticker, [])
        return {
            "ticker": ticker,
            "symbol": ticker,
            "currency": "USD" if ticker == "AAPL" else "BRL",
            "status": "ok" if pairs else "no_distributions",
            "income_mode": "dividends",
            "dividends_brl": pd.Series({pd.Timestamp(day): value for day, value in pairs}, dtype=float),
            "source": "Yahoo Finance",
            "note": None,
        }

    prices = {"PETR4": 40.0, "HGLG11": 160.0, "AAPL": 200.0, "VALE3": 60.0}

    def price(ticker):
        return {
            "ticker": ticker,
            "status": "ok",
            "price_brl": prices.get(ticker, 100.0),
            "price_date": "2026-06-15",
            "currency": "BRL",
            "source": "Yahoo Finance",
            "note": None,
        }

    for cached in (income_engine.get_asset_dividend_history, income_engine.get_asset_price_brl, income_engine.get_fx_brl_history):
        cached.clear()
    monkeypatch.setattr(income_engine, "get_asset_dividend_history", history)
    monkeypatch.setattr(income_engine, "get_asset_price_brl", price)
    monkeypatch.setattr(income_engine, "get_selic_rate", lambda: (1 + 0.1375) ** (1 / 252) - 1)
    return histories


def test_invariant_income_gross_net_and_calendar_sums(income_market):
    """INV-INC-02: calendar sums == annual totals; yields reconcile with the positions."""
    result = build_income_calendar(
        ["PETR4", "HGLG11", "AAPL"],
        {"PETR4": 0.5, "HGLG11": 0.3, "AAPL": 0.2},
        100_000,
        today=dt.date(2026, 6, 15),
    )
    assert len(result["calendar"]) == 12
    assert len(result["trailing_calendar"]) == 12
    assert sum(item["gross_brl"] for item in result["calendar"]) == pytest.approx(result["annual_gross_brl"], rel=1e-12)
    assert sum(item["net_brl"] for item in result["calendar"]) == pytest.approx(result["annual_net_brl"], rel=1e-12)
    assert sum(item["gross_brl"] for item in result["trailing_calendar"]) == pytest.approx(result["annual_gross_brl"], rel=1e-12)
    assert sum(asset["annual_gross_brl"] for asset in result["assets"]) == pytest.approx(result["annual_gross_brl"], rel=1e-12)
    assert result["monthly_average_net_brl"] == pytest.approx(result["annual_net_brl"] / 12)
    assert result["portfolio_yield_gross"] == pytest.approx(result["annual_gross_brl"] / 100_000)
    assert result["portfolio_yield_net"] == pytest.approx(result["annual_net_brl"] / 100_000)
    assert sum(asset["position_value_brl"] for asset in result["assets"]) == pytest.approx(100_000)
    for asset in result["assets"]:
        assert asset["annual_net_brl"] <= asset["annual_gross_brl"] + 1e-12
        assert 0 <= asset["tax_rate"] <= 0.30
        if asset["status"] == "ok" and asset["price_brl"]:
            assert asset["yield_gross"] == pytest.approx(asset["dividend_per_share_brl"] / asset["price_brl"])
            assert asset["yield_net"] == pytest.approx(asset["yield_gross"] * (1 - asset["tax_rate"]))
    # Withholding: FII and BR dividends are exempt, US dividends lose 30%.
    rates = {asset["ticker"]: asset["tax_rate"] for asset in result["assets"]}
    assert rates["PETR4"] == 0.0
    assert rates["HGLG11"] == 0.0
    assert rates["AAPL"] == pytest.approx(0.30)


def test_invariant_income_zero_weight_ticker_is_inert(income_market):
    """INV-INC-03: a zero-weight ticker never contributes income or a missing warning."""
    base = build_income_calendar(["PETR4"], {"PETR4": 1.0}, 10_000, today=dt.date(2026, 6, 15))
    with_zero = build_income_calendar(
        ["PETR4", "VALE3"], {"PETR4": 1.0, "VALE3": 0.0}, 10_000, today=dt.date(2026, 6, 15)
    )
    assert with_zero["annual_gross_brl"] == pytest.approx(base["annual_gross_brl"])
    assert with_zero["annual_net_brl"] == pytest.approx(base["annual_net_brl"])
    assert [asset["ticker"] for asset in with_zero["assets"]] == ["PETR4"]
    assert with_zero["missing_tickers"] == base["missing_tickers"]


def test_counterexample_income_does_not_normalize_the_weights(income_market):
    """INV-INC-04 (latent): non-normalized weights understate every portfolio total.

    Every sibling engine (simulation, tax hurdle, macro shock, rebalance) normalizes
    the weights; ``build_income_calendar`` does not (utils/income.py:465-471), so a
    caller passing weights that sum to 0.5 gets half of the invested capital counted
    as positions while the yield is still divided by the full capital.
    """
    result = build_income_calendar(["PETR4"], {"PETR4": 0.5}, 100_000, today=dt.date(2026, 6, 15))
    asset = result["assets"][0]
    assert asset["position_value_brl"] == 50_000
    assert asset["yield_gross"] == pytest.approx(0.0875)
    # The portfolio yield is 1.25%, not the asset's 8.75% on its own position.
    assert result["annual_gross_brl"] == pytest.approx(4375.0)
    assert result["portfolio_yield_gross"] == pytest.approx(0.04375)
    assert sum(row["position_value_brl"] for row in result["assets"]) == pytest.approx(50_000)


def test_invariant_income_modeled_flow_uses_normalized_monthly_weights(income_market):
    """INV-INC-02: a modeled flow is spread with weights that sum to one and taxes clamp."""
    result = build_income_calendar(
        [],
        {"VALE3": 1.0},
        100_000,
        today=dt.date(2026, 6, 15),
        modeled_income={
            "VALE3": {
                "annual_gross_brl": 1200.0,
                "monthly_weights": [3, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
                "tax_rate": 0.15,
            }
        },
    )
    asset = result["assets"][0]
    assert asset["status"] == "modeled"
    assert sum(asset["monthly_gross_brl"]) == pytest.approx(1200.0)
    assert sum(asset["monthly_net_brl"]) == pytest.approx(1020.0)
    assert sum(item["gross_brl"] for item in result["calendar"]) == pytest.approx(1200.0)
    assert sum(item["net_brl"] for item in result["calendar"]) == pytest.approx(1020.0)
    assert asset["tax_rate"] == pytest.approx(0.15)
    # Out-of-range tax rates are clamped into [0, 1].
    clamped = build_income_calendar(
        [],
        {"VALE3": 1.0},
        100_000,
        today=dt.date(2026, 6, 15),
        modeled_income={"VALE3": {"annual_gross_brl": 100.0, "tax_rate": 1.7}},
    )
    assert clamped["assets"][0]["tax_rate"] == 1.0


@pytest.mark.parametrize(
    ("asset_class", "currency", "jcp_share", "expected"),
    [
        ("fii", "BRL", 0.0, 0.0),
        ("acao_br", "BRL", 0.0, 0.0),
        ("acao_br", "BRL", 0.5, 0.075),
        ("acao_br", "BRL", 1.0, 0.15),
        ("acao_us", "USD", 0.0, 0.30),
        ("reit", "USD", 0.0, 0.30),
        ("etf", "BRL", 0.0, 0.0),
        ("outros", "JPY", 0.0, 0.0),
    ],
)
def test_invariant_income_withholding_rates(asset_class, currency, jcp_share, expected):
    """INV-INC-01: withholding is 0%, 15% x JCP share, or 30% for US assets."""
    rate, note = income_tax_rate(asset_class, currency, jcp_share)
    assert rate == pytest.approx(expected)
    assert 0 <= rate <= 0.30
    assert isinstance(note, str) and note


def test_invariant_income_missing_sources_are_explicit(income_market, monkeypatch):
    """INV-INC-03: a failed source is listed, never replaced by an estimate."""

    def failing(ticker, start_date):
        raise RuntimeError("offline")

    monkeypatch.setattr(income_engine, "get_asset_dividend_history", failing)
    result = build_income_calendar(["PETR4"], {"PETR4": 1.0}, 10_000, today=dt.date(2026, 6, 15))
    assert result["annual_gross_brl"] == 0.0
    assert result["missing_tickers"] == ["PETR4"]
    assert result["assets"][0]["status"] == "missing"
    assert result["assets"][0]["note"]


# ---------------------------------------------------------------------------
# Macro shock
# ---------------------------------------------------------------------------


def _macro_inputs(periods=180, seed=7):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2025-01-01", periods=periods)
    moves = pd.DataFrame(
        {
            "ibov": rng.normal(0, 0.011, periods),
            "usdbrl": rng.normal(0, 0.008, periods),
            "sp500": rng.normal(0, 0.009, periods),
            "us10y": rng.normal(0, 0.04, periods),
            "dxy": rng.normal(0, 0.005, periods),
        },
        index=index,
    )
    levels = pd.DataFrame(index=index)
    for key in ("ibov", "usdbrl", "sp500", "dxy"):
        levels[key] = 100 * np.cumprod(1 + moves[key])
    levels["us10y"] = 4.0 + np.cumsum(moves["us10y"])
    asset = pd.DataFrame(
        {
            "PETR4.SA": 1.5 * moves["sp500"] + rng.normal(0, 0.001, periods),
            "AAPL": 1.2 * moves["sp500"] + rng.normal(0, 0.001, periods),
        },
        index=index,
    )
    asset.iloc[0] = np.nan
    return levels, asset


def test_invariant_macro_zero_shock_is_an_exact_identity():
    """INV-MAC-01: the empty shock leaves every impact at exactly zero."""
    levels, returns = _macro_inputs()
    weights = {"PETR4": 0.5, "AAPL": 0.3, "TD-IPCA-2040": 0.2}
    result = simulate_macro_shock(
        returns, weights, 100_000, MacroShockInput(), as_of=dt.date(2026, 1, 1), factor_series=levels
    )
    assert result["portfolio_impact_pct"] == 0.0
    assert result["portfolio_impact_brl"] == 0.0
    assert result["post_shock_capital_brl"] == 100_000.0
    assert all(row["impact_pct"] == 0.0 and row["impact_brl"] == 0.0 for row in result["asset_impacts"])
    assert all(contribution["impact_brl"] == 0.0 for contribution in result["factor_contributions"].values())


def test_invariant_macro_portfolio_shock_is_the_weighted_sum():
    """INV-MAC-02: impact_brl == capital * sum(w_i * impact_i), factor parts reconcile."""
    levels, returns = _macro_inputs()
    weights = {"PETR4": 0.5, "AAPL": 0.3, "TD-IPCA-2040": 0.2}
    result = simulate_macro_shock(
        returns,
        weights,
        100_000,
        MacroShockInput(selic_bps=200, ipca_bps=50, sp500_pct=-10, usd_brl_pct=8),
        as_of=dt.date(2026, 1, 1),
        factor_series=levels,
    )
    weighted = sum(row["weight"] * row["impact_pct"] for row in result["asset_impacts"])
    assert result["portfolio_impact_pct"] == pytest.approx(weighted, rel=1e-12)
    assert result["portfolio_impact_brl"] == pytest.approx(100_000 * weighted, rel=1e-12)
    assert result["post_shock_capital_brl"] == pytest.approx(100_000 + result["portfolio_impact_brl"], rel=1e-12)
    assert sum(row["weight"] for row in result["asset_impacts"]) == pytest.approx(1)
    factor_total = sum(item["impact_brl"] for item in result["factor_contributions"].values())
    assert factor_total == pytest.approx(result["portfolio_impact_brl"], rel=1e-9, abs=1e-9)
    assert set(result["factor_contributions"]) == set(SHOCK_FIELDS)


def test_invariant_macro_treasury_is_a_function_of_the_real_rate():
    """INV-MAC-03: IPCA+ depends on (Selic - IPCA); Selic/Prefixado depend only on Selic."""
    levels, _ = _macro_inputs()
    empty = pd.DataFrame(index=levels.index)

    def impact(shock, ticker="TD-IPCA-2040"):
        result = simulate_macro_shock(
            empty, {ticker: 1.0}, 100_000, shock, as_of=dt.date(2026, 1, 1), factor_series=levels
        )
        return result["asset_impacts"][0]["impact_pct"]

    assert impact(MacroShockInput(selic_bps=200, ipca_bps=200)) == 0.0
    assert impact(MacroShockInput(selic_bps=200, ipca_bps=100)) == pytest.approx(
        impact(MacroShockInput(selic_bps=100, ipca_bps=0)), rel=1e-12
    )
    for ticker in ("TD-SELIC-2029", "TD-PREFIXADO-2032"):
        assert impact(MacroShockInput(selic_bps=150, ipca_bps=0), ticker) == pytest.approx(
            impact(MacroShockInput(selic_bps=150, ipca_bps=500), ticker), rel=1e-12
        )
    # A Selic hike lowers the price of a fixed-rate title monotonically.
    series = [impact(MacroShockInput(selic_bps=bps)) for bps in (0, 100, 200, 400, 600)]
    assert series == sorted(series, reverse=True)
    # A higher IPCA with fixed Selic lowers the real rate, raising the IPCA+ price.
    series = [impact(MacroShockInput(selic_bps=200, ipca_bps=bps)) for bps in (0, 100, 200)]
    assert series == sorted(series)


def test_invariant_macro_impacts_are_bounded_sorted_and_belong_to_known_methods():
    """INV-MAC-02: impacts stay in [-95%, 300%] and the sorted table keeps its extremes."""
    levels, returns = _macro_inputs()
    weights = {"PETR4": 0.5, "AAPL": 0.3, "TD-IPCA-2040": 0.2}
    result = simulate_macro_shock(
        returns, weights, 100_000, MacroShockInput(selic_bps=600, sp500_pct=-50), as_of=dt.date(2026, 1, 1), factor_series=levels
    )
    impacts = [row["impact_pct"] for row in result["asset_impacts"]]
    assert all(-0.95 - 1e-12 <= value <= 3.0 + 1e-12 for value in impacts)
    assert [row["impact_brl"] for row in result["asset_impacts"]] == sorted(row["impact_brl"] for row in result["asset_impacts"])
    assert result["worst_asset"]["impact_pct"] == min(impacts)
    assert result["best_asset"]["impact_pct"] == max(impacts)
    assert {row["method"] for row in result["asset_impacts"]} <= {"analytical_duration", "factor_regression", "fx_direct", "insufficient_history"}


def test_invariant_macro_weight_normalization():
    """INV-MAC-02: weights are normalized over positive entries, so scaling is inert."""
    levels, returns = _macro_inputs()
    shock = MacroShockInput(selic_bps=100, sp500_pct=-5)
    base = simulate_macro_shock(returns, {"PETR4": 0.6, "AAPL": 0.4}, 100_000, shock, as_of=dt.date(2026, 1, 1), factor_series=levels)
    scaled = simulate_macro_shock(returns, {"PETR4": 6.0, "AAPL": 4.0}, 100_000, shock, as_of=dt.date(2026, 1, 1), factor_series=levels)
    assert scaled["portfolio_impact_pct"] == pytest.approx(base["portfolio_impact_pct"], rel=1e-12)
    assert [row["weight"] for row in scaled["asset_impacts"]] == [0.6, 0.4]


def test_invariant_macro_without_history_never_fabricates_an_impact():
    """INV-MAC-05: a BRL asset without betas gets zero; a USD asset keeps only direct FX."""
    levels, _ = _macro_inputs()
    empty = pd.DataFrame(index=levels.index)
    result = simulate_macro_shock(
        empty, {"PETR4": 0.5, "AAPL": 0.5}, 100_000, MacroShockInput(usd_brl_pct=20), as_of=dt.date(2026, 1, 1), factor_series=levels
    )
    rows = {row["ticker"]: row for row in result["asset_impacts"]}
    assert rows["PETR4"]["method"] == "insufficient_history"
    assert rows["PETR4"]["impact_pct"] == 0.0
    assert rows["AAPL"]["method"] == "fx_direct"
    assert rows["AAPL"]["impact_pct"] == pytest.approx(0.20)
    # Direct FX is monotone and keeps its sign inside the documented range.
    for value, expected in ((-40, -0.40), (-10, -0.10), (0, 0.0), (15, 0.15), (60, 0.60)):
        result = simulate_macro_shock(
            empty, {"AAPL": 1.0}, 100_000, MacroShockInput(usd_brl_pct=value), as_of=dt.date(2026, 1, 1), factor_series=levels
        )
        assert result["asset_impacts"][0]["impact_pct"] == pytest.approx(expected)


def test_invariant_macro_shock_inputs_are_clamped_and_presets_are_valid():
    """INV-MAC-04: the dataclass clamps to SHOCK_LIMITS; every preset round-trips unchanged."""
    for field, (low, high) in SHOCK_LIMITS.items():
        assert MacroShockInput(**{field: low - 1e6}).as_dict()[field] == low
        assert MacroShockInput(**{field: high + 1e6}).as_dict()[field] == high
        assert MacroShockInput(**{field: low}).as_dict()[field] == low
    with pytest.raises(ValueError):
        MacroShockInput(selic_bps=float("nan"))
    for preset in presets():
        assert set(preset) == {"key", "label", "shock"}
        for field, value in preset["shock"].items():
            low, high = SHOCK_LIMITS[field]
            assert low <= value <= high
        assert MacroShockInput(**preset["shock"]).as_dict() == preset["shock"]
    assert presets() == [dict(preset) for preset in MACRO_PRESETS]


def test_invariant_ridge_betas_returns_a_bounded_r_squared():
    """INV-MAC-05: ridge with an unpenalized intercept has 0 <= R^2 <= 1."""
    rng = np.random.default_rng(83)
    for _ in range(50):
        sample = 60
        design = rng.normal(size=(sample, 3))
        target = rng.normal(size=sample)
        betas, intercept, r_squared, observations = _ridge_betas(target, design)
        assert observations == sample
        assert np.isfinite(betas).all() and math.isfinite(intercept)
        assert r_squared is not None and -1e-12 <= r_squared <= 1 + 1e-12
    # A constant target has no explained variance.
    _, _, r_squared, _ = _ridge_betas(np.full(40, 3.0), rng.normal(size=(40, 2)))
    assert r_squared is None


# ---------------------------------------------------------------------------
# Treasury, regime and equity history
# ---------------------------------------------------------------------------


def test_invariant_treasury_ticker_resolution():
    """INV-TRS-01: resolution respects the maturity, the requested year and the family."""
    today = dt.date(2026, 6, 15)
    assert resolve_treasury_ticker("TESOURO-SELIC", today) == "TD-SELIC-2029"
    assert resolve_treasury_ticker("TESOURO-SELIC-2031", today) == "TD-SELIC-2031"
    assert resolve_treasury_ticker("TESOURO-IPCA", today) == "TD-IPCA-2035"
    assert resolve_treasury_ticker("TESOURO-IPCA-2041", today) is None
    assert resolve_treasury_ticker("TD-IPCA-2035", today) == "TD-IPCA-2035"
    assert resolve_treasury_ticker("TD-IPCA-2030", today) is None
    assert resolve_treasury_ticker("TD-SELIC-2029", dt.date(2030, 1, 1)) is None
    assert resolve_treasury_ticker("XPTO", today) is None
    for ticker in TREASURY_TITLES:
        resolved = resolve_treasury_ticker(ticker, today)
        if resolved is not None:
            assert TREASURY_TITLES[resolved][1] >= today


def test_invariant_treasury_session_move():
    """INV-TRS-01: the change is fractional, above -100%, and None across a hole."""
    same_day = pd.Series([100.0, 101.0], index=pd.bdate_range("2026-01-05", periods=2))
    price, change, as_of = _session_move(same_day)
    assert price == 101.0 and change == pytest.approx(0.01) and as_of == "2026-01-06"
    holed = pd.Series([100.0, np.nan, 102.0], index=pd.bdate_range("2026-01-05", periods=3))
    assert _session_move(holed) == (102.0, None, "2026-01-07")
    nonpositive = pd.Series([100.0, -1.0, 0.0, np.nan], index=pd.bdate_range("2026-01-05", periods=4))
    assert _session_move(nonpositive) == (100.0, None, "2026-01-05")
    assert _session_move(pd.Series(dtype=float)) is None


def test_invariant_treasury_prices_filter_nonpositive_and_start_date(monkeypatch):
    """INV-TRS-01: treasury_prices keeps only positive prices at or after the start date."""
    frame = pd.DataFrame(
        {
            "Tipo Titulo": ["Tesouro Selic", "Tesouro Selic", "Tesouro Selic"],
            "Data Vencimento": ["01/03/2029"] * 3,
            "Data Base": ["01/01/2026", "02/01/2026", "03/01/2026"],
            "ticker": ["TD-SELIC-2029"] * 3,
            "PU Base Manha": [100.0, 0.0, -5.0],
            "PU Compra Manha": [101.0, 102.0, 103.0],
        }
    )
    frame["Data Base"] = pd.to_datetime(frame["Data Base"], format="%d/%m/%Y")
    monkeypatch.setattr(treasury_data, "get_treasury_history", lambda: frame)
    adjusted = treasury_prices(("TD-SELIC-2029",), pd.Timestamp("2026-01-01"), adjusted=True)
    assert adjusted.shape == (3, 1)
    assert adjusted.iloc[0, 0] == 100.0
    assert adjusted.iloc[1:].isna().all().all()
    purchases = treasury_prices(("TD-SELIC-2029",), pd.Timestamp("2026-01-02"), adjusted=False)
    assert purchases.index.min() == pd.Timestamp("2026-01-02")
    assert (purchases.dropna() > 0).all().all()


@pytest.mark.parametrize("hurdle", ["CDI", "IPCA_PLUS_6", "SOFR", "US_CPI"])
def test_invariant_regime_metadata_is_complete(hurdle):
    """INV-REG-01: every supported hurdle carries label, kind, currency and source."""
    metadata = HURDLE_METADATA[hurdle]
    assert {"label", "long_label", "unit", "currency", "kind", "source"} <= set(metadata)
    assert metadata["unit"] == "fraction"
    assert metadata["kind"] in {"nominal", "real", "inflation"}
    assert metadata["currency"] in CURRENCY_METADATA
    assert default_hurdle_label(hurdle) == metadata["label"]
    config = RegimeConfig(hurdle=hurdle)
    described = config.describe()
    assert described["hurdle"] == hurdle
    assert described["hurdle_kind"] == metadata["kind"]
    assert described["currency"] == CURRENCY_METADATA["BRL"]


def test_invariant_regime_rejects_unknown_values():
    """INV-REG-01: unknown hurdles/currencies/profiles fail loudly."""
    with pytest.raises(ValueError):
        RegimeConfig(hurdle="SELIC")
    with pytest.raises(ValueError):
        RegimeConfig(base_currency="GBP")
    with pytest.raises(ValueError):
        RegimeConfig(tax_profile="BR_PJ")
    assert set(TAX_PROFILE_METADATA) == {"BR_PF", "US_TAXABLE", "NONE"}


class _EquityHandle:
    def __init__(self, dividends=None, income=None, cash=None, balance=None):
        self.dividends = dividends if dividends is not None else pd.Series(dtype=float)
        self.income_stmt = income if income is not None else pd.DataFrame()
        self.cashflow = cash if cash is not None else pd.DataFrame()
        self.balance_sheet = balance if balance is not None else pd.DataFrame()


def test_invariant_equity_dividend_window_and_calendar():
    """INV-EQ-01: 12-month total matches the window; annual buckets add up."""
    today = dt.date.today()
    recent = today - dt.timedelta(days=100)
    old = today - dt.timedelta(days=600)
    handle = _EquityHandle(
        dividends=pd.Series({pd.Timestamp(recent): 1.0, pd.Timestamp(recent - dt.timedelta(days=30)): 2.0, pd.Timestamp(old): 3.0})
    )
    block = _dividends(handle)
    assert block is not None
    assert block["total_12m"] == pytest.approx(3.0)
    assert block["payments_12m"] == 2
    assert block["last_payment"] == recent.isoformat()
    assert sum(item["total"] for item in block["annual"]) == pytest.approx(6.0)
    assert len(block["annual"]) <= 5
    assert [item["year"] for item in block["annual"]] == sorted(item["year"] for item in block["annual"])
    assert _dividends(_EquityHandle()) is None


def test_invariant_equity_statements_are_bounded_and_ordered():
    """INV-EQ-02: at most five periods, newest first, rows without data dropped."""
    income = pd.DataFrame(
        {"2025-12-31": [100.0], "2024-12-31": [80.0]},
        index=["Total Revenue"],
    )
    cash = pd.DataFrame({"2025-12-31": [50.0]}, index=["Operating Cash Flow"])
    balance = pd.DataFrame({"2023-12-31": [400.0]}, index=["Total Assets"])
    rows = _statements(_EquityHandle(income=income, cash=cash, balance=balance))
    assert [row["period_end"] for row in rows] == ["2025-12-31", "2024-12-31", "2023-12-31"]
    assert len(rows) <= 5
    assert rows[0]["revenue"] == 100.0 and rows[0]["operating_cash_flow"] == 50.0
    assert rows[1]["revenue"] == 80.0 and rows[2]["total_assets"] == 400.0
    assert rows[1]["net_income"] is None
    assert _statements(_EquityHandle()) == []


def test_invariant_equity_history_available_flag_and_units(monkeypatch):
    """INV-EQ-01: ``available`` implies data, growth is a percentage, notes only on failure."""
    from utils import equity_history

    equity_history.get_equity_history.clear()

    def fake_ticker(symbol):
        return _EquityHandle(dividends=pd.Series({pd.Timestamp(dt.date.today() - dt.timedelta(days=20)): 0.5}))

    monkeypatch.setattr(equity_history, "_ticker", fake_ticker)
    monkeypatch.setattr(
        equity_history,
        "get_yahoo_info",
        lambda symbol: {"currency": "brl", "revenueGrowth": 0.12, "earningsGrowth": -0.03, "lastFiscalYearEnd": 1_700_000_000},
    )
    block = get_equity_history("petr4", "PETR4.SA")
    assert block["available"] is True
    assert block["note"] is None
    assert block["currency"] == "BRL"
    assert block["revenue_growth"] == pytest.approx(12.0)
    assert block["earnings_growth"] == pytest.approx(-3.0)
    assert block["fiscal_year_end"] is not None
    assert block["dividends"]["total_12m"] == pytest.approx(0.5)

    equity_history.get_equity_history.clear()
    monkeypatch.setattr(equity_history, "_ticker", lambda symbol: _EquityHandle())
    monkeypatch.setattr(equity_history, "get_yahoo_info", lambda symbol: {})
    missing = get_equity_history("petr4", "PETR4.SA")
    assert missing["available"] is False
    assert missing["note"]
    assert missing["statements"] == [] and missing["dividends"] is None


# ---------------------------------------------------------------------------
# API contracts that keep the financial engine inside its invariants
# ---------------------------------------------------------------------------


def test_invariant_stress_request_bounds_match_the_engine_limits():
    """INV-MAC-04: the HTTP layer accepts exactly the documented shock ranges."""
    from pydantic import ValidationError

    from backend.stress import MacroShockRequest

    for field, (low, high) in SHOCK_LIMITS.items():
        payload = {"revision": 0, "portfolio_id": "p", field: low}
        assert getattr(MacroShockRequest(**payload), field) == low
        payload[field] = high
        assert getattr(MacroShockRequest(**payload), field) == high
        for invalid in (low - 1, high + 1):
            with pytest.raises(ValidationError):
                MacroShockRequest(**{"revision": 0, "portfolio_id": "p", field: invalid})


def test_invariant_hurdle_request_literals_match_the_metadata():
    """INV-REG-01: the API literal set equals the engine metadata."""
    from backend.hurdle import HurdleRequest

    request = HurdleRequest(revision=0, portfolio_id="p")
    assert request.hurdle in HURDLE_METADATA
    assert request.tax_profile in TAX_PROFILE_METADATA
    for hurdle in HURDLE_METADATA:
        assert HurdleRequest(revision=0, portfolio_id="p", hurdle=hurdle).hurdle == hurdle


def test_invariant_simulation_and_rebalance_request_contracts():
    """INV-SIM-08/INV-REB-01: request bounds keep the engines in their valid domain."""
    from pydantic import ValidationError

    from backend.rebalance import PlanRequest

    assert SimulationRequest(revision=0, portfolio_id="p").simulations == 2000
    with pytest.raises(ValidationError):
        SimulationRequest(revision=0, portfolio_id="p", simulations=9)
    with pytest.raises(ValidationError):
        SimulationRequest(revision=0, portfolio_id="p", simulations=3001)
    with pytest.raises(ValidationError):
        SimulationRequest(revision=0, portfolio_id="p", years=11)
    assert PlanRequest(revision=0, portfolio_id="p", contribution=1).contribution == 1
    with pytest.raises(ValidationError):
        PlanRequest(revision=0, portfolio_id="p", contribution=0)
    assert PlanRequest(revision=0, portfolio_id="p", contribution=1, current_quantities={"PETR4": 0.0}).current_quantities == {"PETR4": 0.0}
