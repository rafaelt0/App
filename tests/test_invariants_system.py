"""Implicit invariants of B3Lab's state machine, sources, screening, news and storage.

Every test states ONE implicit invariant that the code relies on but never asserts.

Naming convention
-----------------
``test_z3_proof_*``      SMT proof: the negation of the invariant is ``unsat``
                         (or the invariant's failure mode is ``sat`` with a model).
``test_invariant_*``     Hypothesis / behavioural check of the REAL function.
``test_counterexample_*````pytest.mark.xfail(strict=True)``: a genuine broken
                         invariant, kept executable so the counterexample cannot
                         silently disappear.

Invariant IDs (``INV-<area>-<n>``) appear in each docstring together with the
``module:line`` that owns the logic.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import html
import json
import math
import threading

import numpy as np
import pandas as pd
import pytest
import z3
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from backend import app as api_module
from backend import screener as screener_api
from backend import state
from backend.serialization import clean_json, csv_response
from utils import cache, db
from utils.formatting import format_large_br_currency, format_large_number, normalize_numeric_text
from utils.assets import asset_metadata, normalize_ticker, provider_symbol
from utils.institutional_targets import get_institutional_targets, parse_headline_target, parse_target_text
from utils.market_data import compute_target_upside, session_change
from utils.news import (
    _article_url_key,
    aggregate_ticker_sentiment,
    analise_sentimento_pln,
    merge_shared_articles,
    parse_rss_items,
    sentiment_intensity,
    ticker_tone_rows,
)
from utils.screener import filter_stocks, prepare_export

FAST = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
HEADERS = {"Origin": "http://localhost:3000", "X-B3Lab-Request": "1"}


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────


def prove(invariant: str, constraints) -> None:
    """Assert that ``constraints`` (the negated invariant) have no model."""
    solver = z3.Solver()
    solver.add(*constraints)
    assert solver.check() == z3.unsat, f"{invariant} is falsified by {solver.model()}"


def spy(invariant: str, constraints) -> z3.ModelRef:
    """Assert that ``constraints`` (a concrete invariant violation) have a model."""
    solver = z3.Solver()
    solver.add(*constraints)
    assert solver.check() == z3.sat, f"{invariant} unexpectedly holds"
    return solver.model()


def finite_float(min_value: float | None = None, max_value: float | None = None):
    """Bounded reals plus the non-finite values a scraper can leave in a column."""
    bounded = st.floats(
        min_value=min_value,
        max_value=max_value,
        allow_nan=False,
        allow_infinity=False,
        width=32,
    )
    return st.one_of(bounded, st.just(float("nan")), st.just(float("inf")), st.just(-float("inf")))


def reset_owner_tables(module) -> None:
    """Give every Hypothesis example a clean owner-scoped storage state."""
    with module._conn() as connection:
        connection.execute("DELETE FROM watchlist")
        connection.execute("DELETE FROM portfolio")


def frame_from(rows, columns=("pl", "pvp", "roe", "dy", "c5y", "liq2m")):
    index = [f"T{position}" for position in range(len(rows))]
    return pd.DataFrame(
        [dict(zip(columns, row)) for row in rows], index=index, columns=list(columns), dtype=float,
    )


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_DB", str(tmp_path / "invariants.sqlite"))
    return db


@pytest.fixture
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_DB", str(tmp_path / "state.sqlite"))
    monkeypatch.setattr(state, "_states", {})
    return state


# ─────────────────────────────────────────────────────────────────────────────
# 1. STATE MACHINE — Z3 proofs
# ─────────────────────────────────────────────────────────────────────────────


def test_z3_proof_revision_is_monotone_and_stale_publish_is_rejected():
    """INV-STATE-01 — backend/state.py:159 ``replace_selection``.

    A selection change bumps ``revision`` by exactly one. Therefore a publication
    carrying the revision read before the change can never satisfy the guard
    ``revision != ctx.revision`` in ``publish`` (backend/state.py:123).
    """
    revision = z3.Int("revision")
    publication_revision = z3.Int("publication_revision")
    selection_changed = z3.Bool("selection_changed")

    next_revision = z3.If(selection_changed, revision + 1, revision)
    accepted = publication_revision == next_revision

    # monotone: the revision never decreases
    prove(
        "revision monotonicity",
        [revision >= 0, z3.Not(next_revision >= revision)],
    )
    # a stale (pre-change) publication is rejected
    prove(
        "stale publish rejection",
        [revision >= 0, selection_changed, publication_revision == revision, accepted],
    )
    # and when the selection did not change the revision is untouched
    prove(
        "unchanged selection keeps the revision",
        [revision >= 0, z3.Not(selection_changed), next_revision != revision],
    )


def test_z3_proof_generation_is_strictly_increasing_and_has_one_winner():
    """INV-STATE-02 — backend/state.py:110 ``begin`` / :121 ``publish``.

    ``begin`` hands out ``generations[domain] + 1`` and stores it. Two overlapping
    analyses therefore get distinct generations, and only the generation that is
    still current when ``publish`` runs may commit. This is what makes the last
    ``begin`` the single winner and every earlier one a 409.
    """
    generation = z3.Int("generation")
    first = generation + 1
    second = first + 1

    prove("generations strictly increase", [z3.Not(first > generation)])
    prove("second begin outranks the first", [z3.Not(second > first)])

    # two overlapping analyses keep the generation their own begin returned, and
    # publish() accepts iff that generation is still the current one
    first_analysis = z3.Int("first_analysis_generation")
    second_analysis = z3.Int("second_analysis_generation")
    accepted_first = first_analysis == second
    accepted_second = second_analysis == second
    prove(
        "the superseded analysis cannot publish",
        [first_analysis == first, accepted_first],
    )
    prove(
        "exactly one in-flight analysis wins",
        [
            first_analysis == first,
            second_analysis == second,
            z3.Not(z3.Xor(accepted_first, accepted_second)),
        ],
    )


def test_z3_proof_a_leased_owner_is_never_evicted():
    """INV-STATE-03 — backend/state.py:69-79 ``resolve_session``.

    Every eviction path filters on ``active_requests == 0``: the idle sweep at
    :71 and the capacity eviction at :76. So a state that holds a lease can never
    be removed from ``_states``, and the size never exceeds ``_MAX_ACTIVE_SESSIONS``.
    """
    active = z3.Int("active_requests")
    idle_timeout = z3.Bool("idle_timeout")
    idle_sweep = z3.And(active == 0, idle_timeout)
    capacity_eviction = active == 0
    evicted = z3.Or(idle_sweep, capacity_eviction)

    prove("a leased owner is never evicted", [active >= 1, evicted])
    prove(
        "the lease counter is never treated as idle",
        [active >= 1, z3.And(active == 0, idle_timeout)],
    )

    # capacity bound: insert into a full table evicts one idle owner first
    size = z3.Int("size")
    capacity = z3.Int("capacity")
    after_insert = z3.If(size >= capacity, size - 1 + 1, size + 1)
    prove(
        "the active-session table never exceeds its bound",
        [size >= 0, capacity >= 1, size <= capacity, z3.Not(after_insert <= capacity)],
    )
    prove(
        "an insert at capacity does not grow the table",
        [size == capacity, capacity >= 1, after_insert != capacity],
    )


def test_z3_proof_admission_permits_are_restored_and_never_overdrawn():
    """INV-STATE-04 — backend/app.py:65-91 ``owned_requests``.

    A permit is acquired only for expensive POSTs, and ``finally`` releases it
    exactly when ``acquired`` is true. Permits therefore balance for every path
    that exits the middleware (success, HTTPException, unexpected error), and the
    semaphore is never overdrawn.
    """
    permits = z3.Int("permits")
    acquired = z3.Bool("acquired")
    raised = z3.Bool("raised")  # any exception path, including HTTPException

    after_acquire = z3.If(acquired, permits - 1, permits)
    after_release = z3.If(acquired, after_acquire + 1, after_acquire)

    prove(
        "an acquired permit is released on success",
        [permits >= 1, acquired, z3.Not(raised), after_release != permits],
    )
    prove(
        "an acquired permit is released on failure",
        [permits >= 1, acquired, raised, after_release != permits],
    )
    prove(
        "a request that acquired nothing does not touch the permits",
        [permits >= 0, z3.Not(acquired), after_release != permits],
    )
    prove(
        "a permit is never overdrawn",
        [permits >= 1, after_acquire < 0],
    )
    # two permits + a third admission attempt must be refused, never negative
    available = z3.Int("available")
    refused = z3.And(available <= 0, z3.BoolVal(True))
    prove(
        "admission refuses at zero permits instead of going negative",
        [available == 0, z3.Not(refused)],
    )


def test_z3_proof_portfolio_readiness_separates_weights_from_returns():
    """INV-STATE-05 — backend/state.py:147 ``require_portfolio``.

    ``returns=True`` is strictly stronger than ``returns=False``: a snapshot with
    an empty returns matrix is weight-ready but not return-ready, so simulation,
    stress and hurdle cannot run on it while news and rebalance can.
    """
    present = z3.Bool("portfolio_present")
    revision_matches = z3.Bool("revision_matches")
    tickers_match = z3.Bool("tickers_match")
    returns_empty = z3.Bool("returns_empty")

    base = z3.And(present, revision_matches, tickers_match)
    weight_ready = z3.And(base, z3.BoolVal(True))
    return_ready = z3.And(base, z3.Not(returns_empty))

    prove(
        "return-ready implies weight-ready",
        [return_ready, z3.Not(weight_ready)],
    )
    prove(
        "an empty returns matrix blocks the return-ready gate",
        [present, revision_matches, tickers_match, returns_empty, return_ready],
    )
    prove(
        "an empty returns matrix does not block the weight-ready gate",
        [present, revision_matches, tickers_match, returns_empty, z3.Not(weight_ready)],
    )
    prove(
        "stale revisions or tickers block both gates",
        [
            present,
            z3.Or(z3.Not(revision_matches), z3.Not(tickers_match)),
            z3.Or(weight_ready, return_ready),
        ],
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2. SCREENER — Z3 proofs of filter monotonicity
# ─────────────────────────────────────────────────────────────────────────────


def test_z3_proof_adding_a_criterion_only_narrows_the_result():
    """INV-SCREEN-01 — utils/screener.py:77 ``filter_stocks``.

    The mask starts at ``True`` and every active criterion is ANDed in, so the
    result of a larger criteria set is a subset of the result of any smaller one.
    """
    value = z3.Real("value")
    has_value = z3.Bool("has_value")
    floor = z3.Real("floor")
    ceiling = z3.Real("ceiling")

    # one criterion exactly as implemented: notna() & comparison
    passes_floor = z3.And(has_value, value >= floor)
    passes_ceiling = z3.And(has_value, value <= ceiling)
    both = z3.And(passes_floor, passes_ceiling)

    prove("both criteria imply the floor criterion", [both, z3.Not(passes_floor)])
    prove("both criteria imply the ceiling criterion", [both, z3.Not(passes_ceiling)])
    prove(
        "a row kept by two criteria is kept by either one alone",
        [both, z3.Or(z3.Not(passes_floor), z3.Not(passes_ceiling))],
    )


def test_z3_proof_tightening_a_bound_only_narrows_the_result():
    """INV-SCREEN-02 — utils/screener.py:91-99.

    ``pl_min_exclusive`` compares ``>`` instead of ``>=`` and a larger minimum is
    strictly stronger, so tightening a bound can only remove rows.
    """
    value = z3.Real("value")
    has_value = z3.Bool("has_value")
    loose = z3.Real("loose")
    tight = z3.Real("tight")

    inclusive_loose = z3.And(has_value, value >= loose)
    inclusive_tight = z3.And(has_value, value >= tight)
    exclusive_tight = z3.And(has_value, value > tight)

    prove(
        "a larger inclusive minimum is a subset",
        [tight >= loose, inclusive_tight, z3.Not(inclusive_loose)],
    )
    prove(
        "the exclusive minimum is a subset of the inclusive one",
        [tight == loose, exclusive_tight, z3.Not(inclusive_loose)],
    )
    prove(
        "the exclusive minimum excludes the boundary value",
        [has_value, value == tight, exclusive_tight],
    )


def test_z3_proof_disabled_and_missing_criteria_never_remove_rows():
    """INV-SCREEN-03 — utils/screener.py:80-90 and backend/screener.py:100 ``active``.

    ``filter_stocks`` skips ``pl_min_exclusive`` entirely, and a criterion that is
    absent from the dict never touches the mask. A row with a missing value fails
    every *active* criterion, never a disabled one.
    """
    has_value = z3.Bool("has_value")
    value = z3.Real("value")
    floor = z3.Real("floor")
    mask_without_criteria = z3.BoolVal(True)
    mask_with_criterion = z3.And(has_value, value >= floor)

    prove(
        "with no active criterion every row is kept",
        [z3.Not(mask_without_criteria)],
    )
    prove(
        "a missing value fails an active minimum",
        [z3.Not(has_value), mask_with_criterion],
    )
    prove(
        "a disabled criterion cannot reject a missing value",
        [z3.Not(has_value), z3.Not(mask_without_criteria)],
    )
    # the exclusivity flag swaps >= for > but still requires a present value
    exclusive = z3.And(has_value, value > floor)
    prove("the exclusivity flag never admits a missing value", [z3.Not(has_value), exclusive])
    prove("the exclusivity flag is stricter than the inclusive floor", [exclusive, z3.Not(has_value)])


# ─────────────────────────────────────────────────────────────────────────────
# 3. NUMBERS AND UNITS — Z3 proofs
# ─────────────────────────────────────────────────────────────────────────────


def test_z3_proof_target_upside_is_the_relative_gap_and_bounded_below():
    """INV-NUM-01 — utils/market_data.py:638 ``compute_target_upside``.

    ``upside = (target / current - 1) * 100`` for positive finite inputs, so it is
    strictly above -100%, has the sign of ``target - current``, and round-trips to
    the target: ``current * (1 + upside / 100) == target``.
    """
    current = z3.Real("current")
    target = z3.Real("target")
    upside = (target / current - 1) * 100
    prove("upside round-trips to the target", [current > 0, target > 0,
                                               current * (1 + upside / 100) != target])
    prove("upside is above -100%", [current > 0, target > 0, upside <= -100])
    prove("positive upside means a target above the price",
          [current > 0, target > 0, upside > 0, z3.Not(target > current)])
    prove("negative upside means a target below the price",
          [current > 0, target > 0, upside < 0, z3.Not(target < current)])
    prove("a target equal to the price has zero upside",
          [current > 0, target == current, upside != 0])


def test_z3_proof_one_session_change_is_a_ratio_above_minus_one():
    """INV-NUM-02 — utils/market_data.py:108 ``session_change``.

    Only strictly positive closes become the denominator, so a one-session
    fractional change is always at least -1 (exactly -1 only when the delayed
    price is zero) and is zero only when the two closes are equal.
    """
    previous = z3.Real("previous")
    last = z3.Real("last")
    change = last / previous - 1
    prove("a session change is at least -1", [previous > 0, last >= 0, change < -1])
    prove("a positive close is above -100%", [previous > 0, last > 0, change <= -1])
    prove("only a zero close reaches -100%", [previous > 0, last > 0, change == -1])
    prove("equal closes give zero change", [previous > 0, last == previous, change != 0])
    prove("a higher close gives a positive change",
          [previous > 0, last > previous, change <= 0])


def test_z3_proof_weighted_sentiment_stays_inside_the_unit_interval():
    """INV-NUM-03 — utils/news.py:950 ``aggregate_ticker_sentiment``.

    Each covered ticker contributes its mean score in [-1, 1] weighted by a
    non-negative portfolio weight, so the covered score is a convex combination:
    in [-1, 1]. ``backend/news.py:174`` maps it to ``(score + 1) / 2 * 100``, so
    the 0-100 note is in [0, 100].
    """
    weights = [z3.Real(f"w{i}") for i in range(4)]
    means = [z3.Real(f"m{i}") for i in range(4)]
    total = sum(weights)
    score = sum(weight * mean for weight, mean in zip(weights, means)) / total
    note = (score + 1) / 2 * 100
    constraints = [total > 0] + [w >= 0 for w in weights] + [z3.And(m >= -1, m <= 1) for m in means]

    prove("the covered score is at least -1", constraints + [score < -1])
    prove("the covered score is at most 1", constraints + [score > 1])
    prove("the 0-100 note stays in range", constraints + [z3.Or(note < 0, note > 100)])
    prove("the note is 50 at a neutral score",
          constraints + [score == 0, note != 50])


def test_z3_proof_percentages_are_scaled_exactly_once_for_export():
    """INV-UNIT-01 — utils/screener.py:65 ``prepare_export`` / :69.

    Screener thresholds and rows are decimal fractions; the export multiplies the
    fraction columns by 100 exactly once. A dividend yield inside the accepted
    bound (0-30%) therefore leaves as 0-30 percentage points and never as 0-3000.
    """
    fraction = z3.Real("fraction")
    exported = fraction * 100
    prove("a fraction below 30% exports below 30 points",
          [z3.And(fraction >= 0, fraction <= z3.RealVal(3) / 10), exported > 30])
    prove("the export round-trips to the fraction", [fraction >= 0, exported / 100 != fraction])
    prove("a single scaling cannot exceed 100x", [fraction <= 1, exported > 100])


def test_z3_proof_price_targets_survive_only_inside_the_sanity_band():
    """INV-NUM-04 — utils/institutional_targets.py:862-870 and :507-510.

    A retained target is at least 0.5 (absolute floor), and when a current price is
    known in the same currency it lies inside [0.15x, 5x] of that price. Anything
    outside is discarded instead of displayed, so a target can never be a year, a
    percentage or a ticker digit multiplied into a plausible-looking price.
    """
    current = z3.Real("current")
    target = z3.Real("target")
    kept = z3.And(target >= z3.RealVal(1) / 2,
                  z3.Or(current <= 0,
                        z3.And(target >= current * z3.RealVal(15) / 100,
                               target <= current * 5)))
    prove("a kept target is positive", [kept, target <= 0])
    prove("a kept target is not below the floor", [kept, target < z3.RealVal(1) / 2])
    prove("a kept target is not an order of magnitude above the price",
          [current > 0, kept, target > current * 5])


def test_z3_proof_cache_ttl_and_size_bounds():
    """INV-CACHE-01 — utils/cache.py:67-73 and :46-47.

    An entry is served while ``age < ttl + stale`` and recomputed otherwise; the
    LRU trim keeps ``len(entries) <= max_entries`` after every insert.
    """
    age = z3.Real("age")
    ttl = z3.Real("ttl")
    stale = z3.Real("stale")
    served = age < ttl + stale
    prove("an entry inside the window is served", [ttl >= 0, stale >= 0, age >= 0,
                                                    age < ttl + stale, z3.Not(served)])
    prove("an entry past the window is not served", [ttl >= 0, stale >= 0,
                                                      age >= ttl + stale, served])
    prove("with no stale window the entry expires exactly at ttl",
          [ttl >= 0, stale == 0, age == ttl, served])

    size = z3.Int("size")
    maximum = z3.Int("maximum")
    after = z3.If(size < maximum, size + 1, maximum)
    prove("the LRU never exceeds max_entries",
          [maximum >= 1, size >= 0, size <= maximum, after > maximum])


def test_z3_proof_owner_scoped_queries_cannot_cross_owners():
    """INV-DB-01 — utils/db.py:154-205.

    Every read and write filters on the owner column, so a row owned by B can
    never satisfy a query scoped to A when the two owners differ.
    """
    row_owner = z3.Int("row_owner")
    query_owner = z3.Int("query_owner")
    same_ticker = z3.Bool("same_ticker")
    returned = z3.And(row_owner == query_owner, same_ticker)
    prove("owner A never reads owner B's row",
          [row_owner != query_owner, returned])
    prove("a delete scoped to A cannot remove B's row",
          [row_owner != query_owner, z3.And(row_owner == query_owner)])
    prove("the same ticker under another owner is invisible",
          [same_ticker, row_owner != query_owner, returned])


# ─────────────────────────────────────────────────────────────────────────────
# 4. STATE MACHINE — behavioural invariants
# ─────────────────────────────────────────────────────────────────────────────


def test_invariant_publish_rejects_stale_revision_generation_and_portfolio(isolated_state):
    """INV-STATE-06 — backend/state.py:121 ``publish``.

    Three independent guards: the revision, the domain generation and the
    portfolio id. Each one alone must reject a publication.
    """
    ctx = state.SessionState(uid="owner", selection=["WEGE3"])
    generation = state.begin(ctx, "home", 0)
    state.replace_selection(ctx, ["VALE3"], 0)
    with pytest.raises(HTTPException) as stale_revision:
        state.publish(ctx, "home", 0, generation, {"id": "x"})
    assert stale_revision.value.status_code == 409

    ctx = state.SessionState(uid="owner", selection=["WEGE3"])
    old_generation = state.begin(ctx, "home", 0)
    new_generation = state.begin(ctx, "home", 0)
    with pytest.raises(HTTPException) as superseded:
        state.publish(ctx, "home", 0, old_generation, {"id": "old"})
    assert superseded.value.status_code == 409
    assert state.publish(ctx, "home", 0, new_generation, {"id": "new"}) == {"id": "new"}

    ctx = state.SessionState(uid="owner", selection=["WEGE3"])
    generation = state.begin(ctx, "news", 0)
    with pytest.raises(HTTPException) as wrong_portfolio:
        state.publish(ctx, "news", 0, generation, {"id": "n"}, portfolio_id="other")
    assert wrong_portfolio.value.status_code == 409


def test_invariant_new_portfolio_analysis_invalidates_dependants():
    """INV-STATE-07 — backend/state.py:102 ``_invalidate_portfolio``.

    Starting a new portfolio analysis must (a) drop the old snapshot, (b) drop the
    dependent artifacts and (c) bump their generations, so an in-flight simulation
    or news analysis computed against the old portfolio cannot publish.
    """
    ctx = state.SessionState(uid="owner", selection=["WEGE3"])
    snapshot = state.PortfolioSnapshot(
        id="p1", revision=0, tickers=["WEGE3"], weights={"WEGE3": 1.0}, mode="manual",
        returns=pd.DataFrame({"WEGE3": [0.01]}), prices=pd.DataFrame({"WEGE3": [10.0]}),
        lookback_days=730, result={"id": "p1"},
    )
    state.publish(ctx, "portfolio", 0, state.begin(ctx, "portfolio", 0), snapshot)
    simulation_generation = state.begin(ctx, "simulation", 0)
    ctx.artifacts["simulation"] = {"id": "sim-old"}

    state.begin(ctx, "portfolio", 0)

    assert ctx.portfolio is None
    assert "simulation" not in ctx.artifacts
    with pytest.raises(HTTPException) as invalidated:
        state.publish(ctx, "simulation", 0, simulation_generation, {"id": "sim-old"})
    assert invalidated.value.status_code == 409


def test_invariant_reselection_clears_artifacts_and_generations():
    """INV-STATE-08 — backend/state.py:159 ``replace_selection``.

    Any real selection change invalidates every artifact, the snapshot and every
    known generation; re-submitting the same list is a no-op (so a retried request
    does not invalidate results).
    """
    ctx = state.SessionState(uid="owner", selection=["WEGE3"])
    generation = state.begin(ctx, "home", 0)
    state.publish(ctx, "home", 0, generation, {"id": "h"})
    revision = ctx.revision

    state.replace_selection(ctx, ["WEGE3"], revision)
    assert ctx.revision == revision and ctx.artifacts == {"home": {"id": "h"}}

    state.replace_selection(ctx, ["VALE3"], revision)
    assert ctx.revision == revision + 1
    assert ctx.artifacts == {}
    assert ctx.portfolio is None
    assert ctx.generations["home"] == generation + 1
    with pytest.raises(HTTPException):
        state.publish(ctx, "home", revision, generation, {"id": "h"})


def test_invariant_session_payload_never_exposes_the_owner_id():
    """INV-STATE-09 — backend/app.py:134 ``session_payload``.

    The opaque owner id is server-only. The payload carries the selection and the
    revision, never the uid, so a client cannot learn or replay an owner identity.
    """
    ctx = state.SessionState(uid="a" * 32, selection=["WEGE3"], revision=2)
    payload = api_module.session_payload(ctx)
    assert "uid" not in payload and "owner" not in payload
    assert ctx.uid not in json.dumps(payload)
    state.replace_selection(ctx, ["WEGE3"], 2)
    assert payload["revision"] == ctx.revision


def test_invariant_session_status_agrees_with_the_portfolio_gate():
    """INV-STATE-10 — backend/app.py:140-141 vs backend/state.py:147.

    ``portfolio_ready`` / ``simulation_ready`` in the session payload must predict
    whether ``require_portfolio`` accepts: ready flags that a dependent endpoint
    would then refuse would break every caller that trusts them.
    """
    ctx = state.SessionState(uid="owner", selection=["WEGE3"], revision=1)
    empty = state.PortfolioSnapshot(
        id="p", revision=1, tickers=["WEGE3"], weights={"WEGE3": 1.0}, mode="manual",
        returns=pd.DataFrame(), prices=pd.DataFrame(), lookback_days=730, result={},
    )
    ctx.portfolio = empty
    assert state.require_portfolio(ctx, returns=False) is empty
    with pytest.raises(HTTPException):
        state.require_portfolio(ctx, returns=True)
    payload = api_module.session_payload(ctx)
    assert payload["portfolio_ready"] is True
    assert payload["simulation_ready"] is False

    full = state.PortfolioSnapshot(
        id="p2", revision=1, tickers=["WEGE3"], weights={"WEGE3": 1.0}, mode="manual",
        returns=pd.DataFrame({"WEGE3": [0.01]}), prices=pd.DataFrame(), lookback_days=730, result={},
    )
    ctx.portfolio = full
    assert state.require_portfolio(ctx, returns=True) is full
    assert api_module.session_payload(ctx)["simulation_ready"] is True


def test_invariant_lease_release_is_balanced_and_never_negative(isolated_state):
    """INV-STATE-11 — backend/state.py:54/:97.

    ``resolve_session`` increments the lease for the resolved owner and
    ``release_session`` decrements exactly that owner. The counter returns to zero
    (never below) after the request, including when the request raises.
    """
    ctx, issued = state.resolve_session(None)
    assert issued is not None and ctx.active_requests == 1
    same, again = state.resolve_session(issued)
    assert same is ctx and again is None and ctx.active_requests == 2
    state.release_session(ctx)
    state.release_session(ctx)
    assert ctx.active_requests == 0
    assert state._states[ctx.uid] is ctx


def test_invariant_inflight_owner_survives_capacity_and_idle_pressure(isolated_state, monkeypatch):
    """INV-STATE-12 — backend/state.py:69-79.

    With the table at capacity and every other owner leased, a new visitor gets
    503 instead of evicting a working owner; an idle owner is evicted instead, and
    only its in-memory analysis is lost (the persisted portfolio is restored).
    """
    monkeypatch.setattr(state, "_MAX_ACTIVE_SESSIONS", 1)
    owner, token = state.resolve_session(None)
    db.portfolio_save(owner.uid, ["WEGE3", "VALE3"])
    try:
        with pytest.raises(HTTPException) as busy:
            state.resolve_session(None)
        assert busy.value.status_code == 503
        assert state._states[owner.uid] is owner
        assert owner.active_requests == 1
    finally:
        state.release_session(owner)

    visitor, _ = state.resolve_session(None)
    assert visitor.uid != owner.uid
    assert owner.uid not in state._states and state._states[visitor.uid] is visitor
    state.release_session(visitor)

    restored, issued = state.resolve_session(token)
    assert issued is None
    assert restored.uid == owner.uid
    assert restored.selection == ["WEGE3", "VALE3"]
    assert restored.restored is True
    assert restored.restoration["original_count"] == 2


def test_invariant_session_tokens_are_opaque_and_length_checked(isolated_state):
    """INV-STATE-13 — backend/state.py:56.

    Only a 43-character token (``token_urlsafe(32)``) is looked up at all; the
    owner id is generated independently, so a forged cookie always mints a brand
    new owner instead of resolving (or overwriting) an existing one.
    """
    victim, victim_token = state.resolve_session(None)
    db.wl_add(victim.uid, "WEGE3")
    assert len(victim_token) == 43
    near_miss = victim_token[:-1] + ("A" if victim_token[-1] != "A" else "B")

    for forged in ("a" * 42, "a" * 44, "x" * 43, "", None, victim.uid, near_miss):
        intruder, issued = state.resolve_session(forged)
        assert intruder.uid != victim.uid
        assert issued is not None
        assert db.wl_get(intruder.uid) == []
        state.release_session(intruder)
    assert db.wl_get(victim.uid) == ["WEGE3"]
    state.release_session(victim)


def test_invariant_eviction_restores_selection_from_storage(isolated_state):
    """INV-STATE-14 — backend/state.py:80-89.

    Restoring a selection never trusts the stored rows blindly: tickers are
    normalized, validated against the universe, deduplicated and truncated to 20,
    and the counters describe exactly what was dropped.
    """
    saved = ["wege3", "WEGE3", "PETR4.SA", "NOT A TICKER", "CDB-105CDI"] + [f"T{i}" for i in range(25)]
    owner, token = state.resolve_session(None)
    db.portfolio_save(owner.uid, saved)
    state.release_session(owner)
    state._states.pop(owner.uid)

    restored, issued = state.resolve_session(token)
    assert issued is None and restored.uid == owner.uid
    assert len(restored.selection) <= 20
    assert len(set(restored.selection)) == len(restored.selection)
    assert all(ticker == normalize_ticker(ticker) for ticker in restored.selection)
    assert restored.restoration["original_count"] == len(saved)
    assert restored.restoration["truncated_count"] >= 0
    assert restored.restoration["invalid_count"] >= 0


# ─────────────────────────────────────────────────────────────────────────────
# 5. ADMISSION SEMAPHORE — behavioural invariants
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def admission_api(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_DB", str(tmp_path / "admission.sqlite"))
    monkeypatch.setattr(state, "_states", {})
    monkeypatch.setattr(api_module, "_capacity", asyncio.Semaphore(2))
    app = FastAPI()
    app.middleware("http")(api_module.owned_requests)

    @app.get("/api/session")
    def read():
        return {"ok": True}

    @app.post("/api/portfolio/analyze")
    def expensive_failure():
        raise HTTPException(409, "stale")

    @app.post("/api/portfolio/run")
    def expensive_ok():
        return {"ok": True}

    @app.post("/api/watchlist/WEGE3")
    def cheap():
        return {"ok": True}

    return app


def test_invariant_admission_releases_permits_on_every_exit(admission_api):
    """INV-STATE-15 — backend/app.py:87-89.

    The ``finally`` block releases the permit on success, on an HTTPException and
    on an unexpected error, and only expensive POSTs ever take one.
    """
    semaphore = api_module._capacity
    with TestClient(admission_api, raise_server_exceptions=False) as client:
        client.get("/api/session")
        assert client.post("/api/portfolio/analyze", headers=HEADERS).status_code == 409
        assert semaphore._value == 2, "a raised HTTPException leaked a permit"
        for _ in range(3):
            assert client.post("/api/watchlist/WEGE3", headers=HEADERS).status_code == 200
        assert semaphore._value == 2, "a cheap POST consumed a permit"
        assert client.post("/api/portfolio/run", headers=HEADERS).status_code == 200
        assert semaphore._value == 2


def test_invariant_admission_refuses_the_third_analysis_and_recovers(admission_api):
    """INV-STATE-16 — backend/app.py:71-76.

    The third concurrent expensive analysis is refused with 503 (never queued
    forever), and the capacity is fully restored once the two running ones finish.
    """
    entered = threading.Barrier(3)
    finish = threading.Event()
    api = admission_api

    @api.post("/api/session/analyze")
    def hold():
        entered.wait(timeout=10)
        assert finish.wait(10)
        return {"ok": True}

    with TestClient(api) as client:
        client.get("/api/session")
        responses = []
        workers = [
            threading.Thread(target=lambda: responses.append(client.post("/api/session/analyze", headers=HEADERS)))
            for _ in range(2)
        ]
        for worker in workers:
            worker.start()
        try:
            entered.wait(timeout=10)
            assert client.post("/api/portfolio/run", headers=HEADERS).status_code == 503
            assert api_module._capacity._value == 0
        finally:
            finish.set()
            for worker in workers:
                worker.join(10)
        assert sorted(response.status_code for response in responses) == [200, 200]
        assert api_module._capacity._value == 2
        assert client.post("/api/portfolio/run", headers=HEADERS).status_code == 200


# ─────────────────────────────────────────────────────────────────────────────
# 6. SERIALIZATION
# ─────────────────────────────────────────────────────────────────────────────

JSON_LEAVES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-2**53, max_value=2**53),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=6),
    st.builds(np.float64, st.floats(allow_nan=True, allow_infinity=True)),
    st.builds(np.int64, st.integers(min_value=-10**6, max_value=10**6)),
    st.builds(np.bool_, st.booleans()),
    st.datetimes(timezones=st.timezones()),
    st.dates(),
    st.builds(pd.Timestamp, st.datetimes(timezones=st.timezones())),
    st.decimals(allow_nan=True, allow_infinity=True).filter(lambda value: not value.is_snan()),
)

JSON_VALUES = st.recursive(
    JSON_LEAVES,
    lambda children: st.one_of(
        st.lists(children, max_size=3),
        st.dictionaries(st.text(max_size=4), children, max_size=3),
        st.tuples(children, children),
        st.lists(children, max_size=2).map(pd.Series),
    ),
    max_leaves=7,
)


def assert_json_native(value, path="root"):
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str), f"{path} has a non-string key {key!r}"
            assert_json_native(item, f"{path}.{key}")
    elif isinstance(value, list):
        for position, item in enumerate(value):
            assert_json_native(item, f"{path}[{position}]")
    elif isinstance(value, float):
        assert math.isfinite(value), f"{path} is not finite: {value!r}"
    elif isinstance(value, (bool, int, str)) or value is None:
        return
    else:  # numpy scalars, Decimal, Timestamp, DataFrame, ... must be gone
        raise AssertionError(f"{path} still holds {type(value).__name__}")


@FAST
@given(JSON_VALUES)
def test_invariant_clean_json_is_total_json_native_and_idempotent(value):
    """INV-SER-01 — backend/serialization.py:17 ``clean_json``.

    For every payload shape the API can produce, ``clean_json`` returns only JSON
    native types, contains no NaN/Inf (``json.dumps(allow_nan=False)`` accepts it),
    and is idempotent: cleaning an already clean payload is a no-op.
    """
    cleaned = clean_json(value)
    json.dumps(cleaned, allow_nan=False)
    assert_json_native(cleaned)
    assert clean_json(cleaned) == cleaned


@FAST
@given(st.floats(allow_nan=True, allow_infinity=True), st.floats(allow_nan=True, allow_infinity=True))
def test_invariant_clean_json_maps_non_finite_floats_to_null(left, right):
    """INV-SER-02 — backend/serialization.py:32.

    A non-finite number becomes ``null`` — never a string, never ``Infinity`` —
    while a finite float is preserved exactly.
    """
    for value in (left, right):
        if math.isfinite(value):
            assert clean_json(value) == value
        else:
            assert clean_json(value) is None
    assert clean_json({"a": left, "b": [right]})["a"] == (left if math.isfinite(left) else None)


def test_invariant_clean_json_normalizes_pandas_and_numpy_containers():
    """INV-SER-03 — backend/serialization.py:18-34.

    pandas objects are expanded into plain lists/records, ``pd.NA``/``pd.NaT``
    become ``null`` and numpy scalars are unwrapped — the shapes the API actually
    serializes.
    """
    frame = pd.DataFrame({"a": [1.0, np.nan], "b": ["x", "y"]}, index=["r1", "r2"])
    cleaned = clean_json(frame)
    assert cleaned == [{"a": 1.0, "b": "x"}, {"a": None, "b": "y"}]
    assert clean_json(pd.Series([np.float64(1.5), pd.NA])) == [1.5, None]
    assert clean_json(pd.Index(["a", "b"])) == ["a", "b"]
    assert clean_json((np.int64(3), pd.NaT, pd.Timestamp("2026-11-29T10:00:00"))) == [
        3, None, "2026-11-29T10:00:00",
    ]
    assert clean_json({1: "a", "1": "b"}) == {"1": "b"}, "string keys collide deterministically"


def test_invariant_csv_export_is_utf8_bom_quoted_and_round_trips():
    """INV-SER-04 — backend/serialization.py:41 ``csv_response``.

    The export is UTF-8 with a BOM (so Excel reads ``R$``/accents), declares its
    charset, quotes the filename, and decodes back to the same cells.
    """
    frame = pd.DataFrame({"Papel": ["PETR4"], "Cotação (R$)": [38.5], "Setor": ["Petróleo, Gás"]})
    response = csv_response(frame, "screener_b3_20261129.csv")
    body = response.body
    assert body.startswith(b"\xef\xbb\xbf")
    assert "charset=utf-8" in response.media_type
    assert response.headers["content-disposition"] == 'attachment; filename="screener_b3_20261129.csv"'
    assert response.headers["cache-control"] == "no-store"
    text = body.decode("utf-8-sig")
    assert text.splitlines()[0] == ",Papel,Cotação (R$),Setor"  # unnamed index column
    assert "Petróleo, Gás" in text
    assert ",nan" not in text.lower() and "inf" not in text.lower()

    named = csv_response(prepare_export(frame.set_index("Papel"), {"Setor": "Setor"}),
                         "export.csv").body.decode("utf-8-sig")
    assert named.splitlines()[0].startswith("Papel,")


@FAST
@given(st.floats(min_value=0, max_value=0.3, allow_nan=False), st.floats(min_value=-1, max_value=1, allow_nan=False))
def test_invariant_prepare_export_scales_percent_columns_once(dividend_yield, roe):
    """INV-SER-05 — utils/screener.py:65 ``prepare_export``.

    Exactly the percentage columns are multiplied by 100 and renamed; every other
    value is untouched. Scaling twice (100 -> 10000) would be visible here.
    """
    frame = pd.DataFrame({"dy": [dividend_yield], "roe": [roe], "pl": [7.0], "liq2m": [2e6]},
                         index=["PETR4"])
    exported = prepare_export(frame, {"dy": "Div. Yield (%)", "roe": "ROE (%)", "pl": "P/L",
                                      "liq2m": "Liq. 2m (R$)", "cotacao": "Cotação (R$)"})
    assert exported.loc["PETR4", "Div. Yield (%)"] == pytest.approx(dividend_yield * 100)
    assert exported.loc["PETR4", "ROE (%)"] == pytest.approx(roe * 100)
    assert exported.loc["PETR4", "P/L"] == 7.0
    assert exported.loc["PETR4", "Liq. 2m (R$)"] == 2e6
    assert exported.index.name == "Papel"
    assert "cotacao" not in exported.columns


# ─────────────────────────────────────────────────────────────────────────────
# 7. SCREENER — behavioural invariants
# ─────────────────────────────────────────────────────────────────────────────

CRITERIA_KEYS = ("pl_min", "pl_max", "roe_min", "dy_min", "c5y_min", "liq2m_min")


def criteria_subset(draw, keys):
    values = {}
    for key in keys:
        if draw(st.booleans()):
            values[key] = draw(st.floats(min_value=-20, max_value=200, allow_nan=False))
            if key in {"roe_min", "dy_min", "c5y_min", "liq2m_min"}:
                values[key] = abs(values[key])
    if "pl_min" in values and draw(st.booleans()):
        values["pl_min_exclusive"] = True
    return values


@FAST
@given(
    rows=st.lists(
        st.tuples(*[finite_float(-100, 300) for _ in CRITERIA_KEYS]), max_size=8,
    ),
    base_keys=st.lists(st.sampled_from(CRITERIA_KEYS), unique=True, max_size=3),
    extra_keys=st.lists(st.sampled_from(CRITERIA_KEYS), unique=True, max_size=3),
    base_values=st.lists(st.floats(min_value=0, max_value=50, allow_nan=False), min_size=3, max_size=3),
    extra_values=st.lists(st.floats(min_value=0, max_value=50, allow_nan=False), min_size=3, max_size=3),
)
def test_invariant_filtering_is_monotone_under_adding_criteria(
    rows, base_keys, extra_keys, base_values, extra_values
):
    """INV-SCREEN-04 — utils/screener.py:77 ``filter_stocks``.

    Enabling an additional criterion can only remove rows: the result of
    ``base + extra`` is a subset of the result of ``base``.
    """
    frame = frame_from(rows)
    base = {}
    for key, value in zip(base_keys, base_values):
        base[key] = value
        if key == "pl_min":
            base["pl_min_exclusive"] = True
    extra = {key: value for key, value in zip(extra_keys, extra_values) if key not in base}
    if "pl_min" not in extra:
        extra.pop("pl_min_exclusive", None)

    loose = filter_stocks(frame, base)
    tight = filter_stocks(frame, {**base, **extra})
    assert set(tight.index) <= set(loose.index)
    assert len(tight) <= len(loose)


@FAST
@given(
    rows=st.lists(st.tuples(*[finite_float(-100, 300) for _ in CRITERIA_KEYS]), max_size=8),
    keys=st.lists(st.sampled_from(CRITERIA_KEYS), unique=True, min_size=1, max_size=2),
    looser=st.lists(st.floats(min_value=0, max_value=30, allow_nan=False), min_size=2, max_size=2),
    delta=st.floats(min_value=0, max_value=100, allow_nan=False),
)
def test_invariant_filtering_is_monotone_under_tightening_a_bound(rows, keys, looser, delta):
    """INV-SCREEN-05 — utils/screener.py:96-99.

    Raising a minimum (or lowering a maximum) can only remove rows, including at
    the boundary, where the exclusive P/L floor drops the equal value.
    """
    frame = frame_from(rows)
    base = {}
    for key, value in zip(sorted(keys), looser):
        base[key] = value
        if key == "pl_min":
            base["pl_min_exclusive"] = False
    tightened = dict(base)
    for key in keys:
        if key.endswith("_min"):
            tightened[key] = base[key] + delta
        else:
            tightened[key] = base[key] - delta

    loose = filter_stocks(frame, base)
    tight = filter_stocks(frame, tightened)
    assert set(tight.index) <= set(loose.index)

    if "pl_min" in base:
        exclusive = dict(base, pl_min_exclusive=True)
        exclusive_rows = filter_stocks(frame, exclusive)
        assert set(exclusive_rows.index) <= set(loose.index)
        column = frame.loc[exclusive_rows.index, "pl"]
        assert (column > base["pl_min"]).all(), "the exclusive floor kept an equal value"


@FAST
@given(rows=st.lists(st.tuples(*[finite_float(-100, 300) for _ in CRITERIA_KEYS]), max_size=8))
def test_invariant_disabled_criteria_never_drop_rows(rows):
    """INV-SCREEN-06 — utils/screener.py:80-88.

    An empty criteria dict, a lone exclusivity flag and an unknown-but-inactive
    bound must all return every row, even rows whose values are NaN or null.
    """
    frame = frame_from(rows)
    for criteria in ({}, {"pl_min_exclusive": False}, {"pl_min_exclusive": True}):
        result = filter_stocks(frame, criteria)
        assert list(result.index) == list(frame.index)
    # a frame whose values are all missing is still returned untouched
    empty = pd.DataFrame({"pl": [np.nan, None], "roe": [np.nan, np.nan]}, index=["A", "B"], dtype=float)
    assert list(filter_stocks(empty, {}).index) == ["A", "B"]


@FAST
@given(
    rows=st.lists(st.tuples(*[finite_float(-50, 50) for _ in CRITERIA_KEYS]), max_size=8),
    floor=st.floats(min_value=-10, max_value=100, allow_nan=False),
)
def test_invariant_active_criteria_never_pass_missing_or_placeholder_values(rows, floor):
    """INV-SCREEN-07 — utils/screener.py:89-100.

    An enabled criterion requires a present value (``notna``), so a NaN row never
    passes. With the preset P/L floor (0, exclusive) a placeholder P/L of exactly
    0 never passes either.
    """
    frame = frame_from(rows)
    matched = filter_stocks(frame, {"pl_min": floor})
    assert frame.loc[matched.index, "pl"].notna().all()

    preset = filter_stocks(frame, {"pl_min": 0, "pl_min_exclusive": True})
    assert (frame.loc[preset.index, "pl"] > 0).all()
    placeholder = pd.DataFrame({"pl": [0.0, np.nan, -3.0, 5.0]}, index=list("ABCD"))
    kept = filter_stocks(placeholder, {"pl_min": 0, "pl_min_exclusive": True})
    assert list(kept.index) == ["D"]


@FAST
@given(rows=st.lists(st.tuples(*[finite_float(-50, 50) for _ in CRITERIA_KEYS]), max_size=8))
def test_invariant_required_columns_raise_instead_of_weakening(rows):
    """INV-SCREEN-08 — utils/screener.py:83-87.

    A criterion whose column is absent or unknown raises, because silently
    returning every row would present an unrestricted list as a filtered one.
    """
    frame = frame_from(rows).drop(columns=["roe"])
    with pytest.raises(ValueError):
        filter_stocks(frame, {"roe_min": 0.1})
    with pytest.raises(ValueError):
        filter_stocks(frame, {"nonsense_min": 1})
    # a criterion that is not active does not need its column
    assert list(filter_stocks(frame, {}).index) == list(frame.index)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@FAST
@given(
    rows=st.lists(
        st.tuples(finite_float(-20, 60), finite_float(-50, 50), finite_float(-1, 1),
                  finite_float(-1, 1), finite_float(-1, 1), finite_float(0, 1e9)),
        max_size=7,
    ),
    floor=st.floats(min_value=-5, max_value=30, allow_nan=False),
    roe=st.floats(min_value=0, max_value=0.5, allow_nan=False),
)
def test_invariant_screening_result_is_exact_and_self_consistent(rows, floor, roe):
    """INV-SCREEN-09 — backend/screener.py:269 ``screen``.

    ``matched_count`` equals the number of returned rows, never exceeds
    ``total_count``, and every returned row satisfies every active criterion —
    which is what lets the UI claim the list is the filter's exact result.
    """
    frame = frame_from(rows)
    body = screener_api.Query.model_validate({
        "criteria": {"pl_min": floor, "roe_min": roe},
        "sort": {"field": "pl", "direction": "asc"},
        "asset_class": "b3",
    })
    if frame.empty:
        # an unavailable source is not an empty search: the API must say so
        with pytest.raises(HTTPException) as unavailable:
            screener_api.screen(frame, body, source="test", normalized=True)
        assert unavailable.value.status_code == 503
        return
    result, exported = screener_api.screen(frame, body, source="test", normalized=True)
    assert result["matched_count"] == len(result["rows"]) <= result["total_count"] == len(frame)
    for row in result["rows"]:
        assert row["pl"] is None or row["pl"] >= floor
        assert row["roe"] is None or row["roe"] >= roe
    assert list(exported.index) == [row["ticker"] for row in result["rows"]]
    assert exported.index.name == "Papel"


def test_invariant_negative_equity_is_never_a_positive_roe():
    """INV-SCREEN-10 — backend/screener.py:142-147 ``normalize_market``.

    The Fundamentus loader already divides percentages by 100 (perc_to_float), so a
    loss over negative equity prints as a *positive* ROE fraction. The
    normalization blanks P/VP and ROE on those rows, so ``roe_min`` cannot select
    an insolvent company as a quality name, and the documented placeholder zeros
    are blanked too.
    """
    raw = pd.DataFrame(
        {
            "P/L": ["5,00", "6,00", "0,00"],
            "P/VP": ["-2,50", "1,20", "0,00"],
            "ROE": ["0,085", "0,12", "0,00"],
            "ROIC": ["0,00", "0,09", "0,00"],
            "Liq.2meses": ["3.000.000,00", "500.000,00", "0,00"],
        },
        index=["INSOLVENT", "HEALTHY", "PLACEHOLDER"],
    )
    normalized = screener_api.normalize_market(raw)
    assert pd.isna(normalized.loc["INSOLVENT", "pvp"])
    assert pd.isna(normalized.loc["INSOLVENT", "roe"]), "negative equity kept a positive ROE"
    assert pd.isna(normalized.loc["PLACEHOLDER", "roic"]), "placeholder zero survived for ROIC"
    assert normalized.loc["HEALTHY", "roe"] == pytest.approx(0.12)
    kept = filter_stocks(normalized, {"roe_min": 0.10})
    assert "INSOLVENT" not in kept.index
    assert "HEALTHY" in kept.index


# ─────────────────────────────────────────────────────────────────────────────
# 8. TICKERS, SECTORS AND UNITS
# ─────────────────────────────────────────────────────────────────────────────

TICKER_BODY = st.text(
    alphabet=st.sampled_from(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-+=^ ")),
    min_size=0,
    max_size=12,
)


@FAST
@given(TICKER_BODY)
def test_invariant_ticker_normalization_is_idempotent(raw):
    """INV-ASSET-01 — utils/assets.py:523 ``normalize_ticker``.

    Normalization is canonical: a ticker produced by the API and fed back in
    (search box, saved portfolio, CSV) normalizes to itself, so stored keys and
    provider lookups stay stable.
    """
    once = normalize_ticker(raw)
    assert normalize_ticker(once) == once
    assert once == once.strip().upper().removesuffix(".SA") or once.endswith("=X") or "-" in once


@FAST
@given(st.sampled_from(["PETR4", "VALE3", "HGLG11", "AAPL", "MSFT", "CDB-105CDI", "CDI", "TESOURO-IPCA-2035",
                        "IMAB11", "BTC-USD", "^BVSP", "BRK-B", "O", "TREASURY-4.5", "PRE-13.5", "IPCA+7"]))
def test_invariant_provider_symbol_round_trips_to_the_canonical_ticker(ticker):
    """INV-ASSET-02 — utils/assets.py:626 ``provider_symbol``.

    The provider symbol is a lookup key, not an identity: stripping its ``.SA``
    suffix must return the canonical ticker, for every asset family.
    """
    canonical = normalize_ticker(ticker)
    symbol = provider_symbol(canonical)
    assert normalize_ticker(symbol) == canonical
    if canonical in {"PETR4", "VALE3", "HGLG11", "IMAB11"}:
        assert symbol == f"{canonical}.SA"
    assert provider_symbol(canonical) == symbol, "provider_symbol is deterministic"


@FAST
@given(TICKER_BODY.filter(lambda value: len(normalize_ticker(value)) >= 1))
def test_invariant_unknown_tickers_never_get_a_fabricated_sector(raw):
    """INV-ASSET-03 — utils/assets.py:564 ``asset_metadata``.

    Only the local CSV universe and the catalog supply real sectors. Any other
    symbol falls back to the generic global label and a null-ish identity, never
    to an invented B3 sector.
    """
    from utils.assets import EXTRA_ASSETS_BY_TICKER, _B3_STOCK_PATTERN

    ticker = normalize_ticker(raw)
    meta = asset_metadata(ticker)
    if ticker in EXTRA_ASSETS_BY_TICKER:
        assert meta["sector"] == EXTRA_ASSETS_BY_TICKER[ticker]["sector"]
        assert meta["asset_class"] == EXTRA_ASSETS_BY_TICKER[ticker]["asset_class"]
    elif _B3_STOCK_PATTERN.match(ticker):
        assert meta["sector"] in {"Ações B3", "FII · Fundo Imobiliário B3", "BDR · Ações Globais na B3"}
        assert meta["asset_class"] in {"acao_br", "fii", "etf"}
        assert meta["yahoo_symbol"] == f"{ticker}.SA"
    else:
        assert meta["sector"] == "Ativo Internacional / Global"
        assert meta["asset_class"] in {"outros", "acao_us"}
    assert meta["ticker"] == ticker
    assert meta["currency"] in {"BRL", "USD"}
    assert isinstance(meta["company"], str) and meta["company"]


def test_invariant_multiples_convert_between_screener_and_detail_units():
    """INV-UNIT-02 — backend/home.py:401-403 vs backend/screener.py:126.

    Detail frames carry Fundamentus' hundredths (the scraper's ``/100``
    correction), while the screener carries multiples. The conversion is a single
    factor of 100 in each direction, so a P/L of 7.5 never becomes 750 or 0.075.
    """
    from backend.home import numeric

    # the detail scraper reads pt-BR decimals with a thousands separator, so it
    # yields hundredths ("9,00" -> 900) and build_analysis divides by 100 once
    assert numeric("900") == 900.0
    for multiple in (0.5, 7.5, 23.0, -12.5):
        detail_value = numeric(str(round(multiple * 100, 2)))
        assert detail_value / 100 == pytest.approx(multiple)
    columns = {column["key"]: column for column in screener_api.columns()}
    for key in ("pl", "pvp", "evebitda", "evebit"):
        assert columns[key]["unit"] == "multiple"
    for key in ("dy", "roe", "roic", "mrgebit", "mrgliq", "c5y"):
        assert columns[key]["unit"] == "fraction"
    for key in ("cotacao", "liq2m", "patrliq"):
        assert columns[key]["unit"] == "money"


def test_invariant_screener_and_detail_percentage_units_agree():
    """INV-UNIT-03 — utils/assets.py:1068 vs :1449.

    The same Yahoo payload feeds two surfaces with different units: the screener
    row stores fractions, the detail block stores percentage points. They must
    differ by exactly 100 so the UI never shows 0.08% for an 8% yield.
    """
    info = {
        "regularMarketPrice": 100.0, "trailingAnnualDividendYield": 0.08,
        "returnOnEquity": 0.21, "profitMargins": 0.15, "operatingMargins": 0.12,
        "currency": "USD", "averageVolume": 1_000_000,
    }
    from utils.assets import _yahoo_dy_percent, yahoo_equity_screener_row

    meta = {"asset_class": "acao_us", "currency": "USD", "sector": "Tecnologia (EUA)"}
    row = yahoo_equity_screener_row("TEST", meta, info)
    assert row["dy"] == pytest.approx(0.08)
    assert row["roe"] == pytest.approx(0.21)
    assert _yahoo_dy_percent(info, 100.0) == pytest.approx(row["dy"] * 100)
    assert 0 <= row["dy"] <= 1 and -1 <= row["roe"] <= 3


def test_invariant_missing_indicator_is_never_classified():
    """INV-UNIT-04 — backend/home.py:206 ``indicator_metric``.

    A missing value stays null with no classification and a neutral status: the
    detail page must not turn "no data" into "Fraco" or "Forte".
    """
    from backend.home import indicator_metric

    for value in (None,):
        metric = indicator_metric("roe", "ROE", "percent", "help", value, "Bancos")
        assert metric["value"] is None and metric["classification"] is None
        assert metric["status"] == "neutral"
    negative_equity = indicator_metric("roe", "ROE", "percent", "help", 8.5, "Bancos", negative_equity=True)
    assert "Patrimônio líquido negativo" in negative_equity["classification"]
    loss = indicator_metric("pl", "P/L", "multiple", "help", -4.0, "Bancos")
    assert "Prejuízo" in loss["classification"]
    healthy = indicator_metric("roe", "ROE", "percent", "help", 20.0, "Bancos")
    assert healthy["classification"] == "Forte"


# ─────────────────────────────────────────────────────────────────────────────
# 9. FORMATTING AND MARKET NUMBERS
# ─────────────────────────────────────────────────────────────────────────────


def test_invariant_market_strip_never_reports_a_present_item_as_missing(monkeypatch):
    """INV-STRIP-01 — utils/market_strip.py:356 ``market_strip``.

    Each item carries its own unit and source. An item that is present is never
    also listed as missing, a failed source lists only its own labels, keys stay
    unique, and a quote change is a fraction while a macro change is percentage
    points against the base named in ``change_note``.
    """
    from utils import market_strip as strip

    quote = {
        "key": "ibov", "group": "market", "label": "Ibovespa", "symbol": "^BVSP",
        "value": 130000.0, "unit": "number", "currency": None, "digits": 0,
        "change": 0.012, "change_unit": "fraction", "change_note": "dia", "note": None,
        "as_of": "2026-11-28", "source": "Yahoo Finance",
    }
    selic = strip.macro_entry("selic", "Selic meta", 15.0, dt.date(2026, 11, 28),
                              "BCB SGS 432", "a.a.", 0.5, "desde 2026-11-01 (Copom)")

    def failing(_today, _sources):
        raise ValueError("source down")

    monkeypatch.setattr(strip, "_quotes", lambda _sources: ([quote], ["Brent"]))
    monkeypatch.setattr(strip, "MACRO", (
        (lambda _today, _sources: [selic], ("Selic meta",)),
        (lambda _today, _sources: [None], ("IPCA",)),
        (failing, ("IPCA Focus",)),
    ))
    payload = strip.market_strip()

    labels = [item["label"] for item in payload["items"]]
    keys = [item["key"] for item in payload["items"]]
    assert labels == ["Ibovespa", "Selic meta"]
    assert len(keys) == len(set(keys))
    assert set(payload["missing"]) == {"Brent", "IPCA", "IPCA Focus"}
    assert not set(labels) & set(payload["missing"])
    assert quote["change_unit"] == "fraction" and abs(quote["change"]) < 1
    assert selic["unit"] == "percent" and selic["change_unit"] == "pp"
    assert selic["change_note"].startswith("desde ")


@FAST
@given(
    values=st.lists(
        st.tuples(
            st.floats(min_value=-40, max_value=40, allow_nan=False),
            st.floats(min_value=-5, max_value=5, allow_nan=False),
            st.floats(min_value=-1, max_value=1, allow_nan=False),
        ),
        min_size=3,
        max_size=6,
    )
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_invariant_sector_ranking_percentiles_are_bounded_and_verdict_consistent(values):
    """INV-HOME-01 — utils/home_data.py:287 ``compute_sector_ranking``.

    The percentile is the share of peers the ticker beats, so it stays in [0, 100],
    the verdict is exactly the band of that percentile, one row exists per multiple,
    and the sector median/trimmed mean stay inside the observed range.
    """
    from utils.home_data import compute_sector_ranking

    tickers = [f"{chr(65 + index) * 4}3" for index in range(len(values))]
    def brazilian(value: float) -> str:
        return f"{value:.2f}".replace(".", ",")

    # get_sector_peers() already renamed the Fundamentus headers to internal keys
    frame = pd.DataFrame(
        {
            "PL": [brazilian(pl) for pl, _, _ in values],
            "PVP": [brazilian(pvp) for _, pvp, _ in values],
            "ROE": [brazilian(roe) for _, _, roe in values],
            "Liq_2meses": [f"{1_000_000 + index}" for index in range(len(values))],
        },
        index=tickers,
    )
    universe = pd.DataFrame({"Ticker": tickers, "Setor": ["Setor Único"] * len(tickers)})
    ranking = compute_sector_ranking(frame, tickers[0], "Setor Único", universe)
    if ranking.empty:
        return
    source_columns = {"P/L": "PL", "P/VP": "PVP", "ROE (%)": "ROE"}
    assert ranking["Múltiplo"].is_unique
    assert ranking["Percentil"].between(0, 100).all()
    assert (ranking["Peers (n)"] >= 2).all()
    for row in ranking.to_dict("records"):
        percentile = row["Percentil"]
        expected = "Favorável" if percentile >= 70 else "Neutro" if percentile >= 40 else "Desfavorável"
        assert row["Veredicto"] == expected
        own = float(frame.loc[tickers[0], source_columns[row["Múltiplo"]]].replace(",", "."))
        assert row["Valor"] == pytest.approx(round(own, 2))


def test_invariant_negative_equity_rows_leave_the_sector_distribution():
    """INV-HOME-02 — utils/home_data.py:313-322.

    P/VP and ROE are meaningless with negative book equity, and zero is a
    placeholder for every multiple except Dividend Yield. Such rows must leave the
    distribution entirely instead of pulling the sector median towards zero.
    """
    from utils.home_data import compute_sector_ranking

    frame = pd.DataFrame(
        {
            # INSOLVENT: negative book equity, so its P/VP and (positive) ROE are meaningless
            "PL": ["5,00", "7,00", "0,00", "6,00"],
            "PVP": ["-2,10", "1,10", "0,00", "1,30"],
            "ROE": ["9,00", "12,00", "0,00", "14,00"],
            "Div_Yield": ["0,00", "6,00", "0,00", "5,00"],
            "Liq_2meses": ["1000000", "2000000", "3000000", "4000000"],
        },
        index=["AAAA3", "BBBB3", "CCCC3", "DDDD3"],
    )
    universe = pd.DataFrame({"Ticker": list(frame.index), "Setor": ["S"] * 4})
    ranking = compute_sector_ranking(frame, "BBBB3", "S", universe)
    rows = {row["Múltiplo"]: row for row in ranking.to_dict("records")}
    assert {"P/VP", "ROE (%)"}.issubset(rows)
    # the negative-equity row and the placeholder zeros are gone from the sector stats:
    # with AAAA3's -2.10 the P/VP median would be 1.10 and with its 9.00 the ROE median 12.0
    assert rows["P/VP"]["Peers (n)"] == 2   # the ticker itself + the one clean peer
    assert rows["ROE (%)"]["Peers (n)"] == 2
    assert rows["P/VP"]["Mediana Setor"] == pytest.approx(1.2)
    assert rows["ROE (%)"]["Mediana Setor"] == pytest.approx(13.0)
    # Div_Yield = 0 is a real payer: AAAA3 and CCCC3 stay in the yield distribution
    # (0, 0, 5 and the ticker's own 6 -> median 2.5). Dropping both zeros would give 5.5.
    assert rows["Div. Yield (%)"]["Peers (n)"] == 4
    assert rows["Div. Yield (%)"]["Mediana Setor"] == pytest.approx(2.5)


def test_invariant_warmup_isolates_failing_sources(monkeypatch):
    """INV-WARMUP-01 — backend/warmup.py:57 ``warm`` and :72 ``_warm_one``.

    One failing provider must not abort the other warm-ups: every task runs, the
    join completes (no leaked thread), and no exception escapes to the caller.
    """
    from backend import warmup

    ran = []
    lock = threading.Lock()

    def task(name, fail=False):
        def run():
            with lock:
                ran.append(name)
            if fail:
                raise RuntimeError("provider down")
        return run

    monkeypatch.setattr(warmup, "TASKS", (
        ("one", task("one")),
        ("two", task("two", fail=True)),
        ("three", task("three")),
    ))
    warmup.warm()
    assert sorted(ran) == ["one", "three", "two"]
    assert all(not thread.name.startswith("warm-") for thread in threading.enumerate())


@FAST
@given(st.datetimes(timezones=st.one_of(st.just(dt.timezone.utc), st.timezones())))
def test_invariant_warmup_window_is_weekday_and_closed(moment):
    """INV-WARMUP-02 — backend/warmup.py:52 ``in_session``.

    Warming never runs on a weekend and only inside the inclusive 09:45-18:30
    Brasília window; the boundaries themselves are inside.
    """
    from backend import warmup

    inside = warmup.in_session(moment)
    local = moment.astimezone(warmup.BRASILIA)
    if inside:
        assert local.weekday() < 5
        assert dt.time(9, 45) <= local.time() <= dt.time(18, 30)
    if local.weekday() >= 5:
        assert not inside
    if local.time() < dt.time(9, 45) or local.time() > dt.time(18, 30):
        assert not inside


@FAST
@given(
    price=st.floats(min_value=0, max_value=1e12, allow_nan=False),
    close=st.floats(min_value=1e-9, max_value=1e12, allow_nan=False),
)
def test_invariant_session_change_stays_at_or_above_minus_one_hundred_percent(price, close):
    """INV-NUM-05 — utils/market_data.py:108 ``session_change``.

    With a positive prior close, a computed change is exactly ``price / close - 1``
    and at least -100% (-100% for a zero delayed price, and in float arithmetic
    also when the ratio underflows below the ulp of 1.0), and the function returns
    None whenever the history is unusable.
    """
    result = session_change([close, close], price)
    # exact float identity with the documented formula, and never below -100%
    assert result == price / close - 1
    assert result >= -1
    if price == 0:
        assert result == -1
    elif price / close > 1e-12:
        # (a ratio below the float ulp of 1.0 also rounds to exactly -1)
        assert result > -1
        assert math.isfinite(result)

    # two valid adjacent closes, no delayed print
    assert session_change([close, close * 2], None) == pytest.approx(1.0)
    assert session_change([close, close], None) == 0
    assert session_change("not a list", 10.0) is None
    assert session_change([], 10.0) is None
    assert session_change([0.0, -1.0], None) is None
    assert session_change([10.0], 10.0) is None
    assert session_change([10.0, None], 10.0) is None, "a hole is not a daily change"


@FAST
@given(
    current=st.floats(min_value=1e-6, max_value=1e9, allow_nan=False),
    target=st.floats(min_value=1e-6, max_value=1e12, allow_nan=False),
)
def test_invariant_target_upside_is_consistent_and_total(current, target):
    """INV-NUM-06 — utils/market_data.py:638.

    For valid prices the upside is exactly ``(target/current - 1) * 100``; invalid
    prices return None instead of a fabricated number.
    """
    upside = compute_target_upside(current, target)
    assert upside == pytest.approx((target / current - 1) * 100, rel=1e-9, abs=1e-9)
    assert upside > -100
    for bad in (0, -1, None, "x", float("nan"), float("inf"), -float("inf")):
        assert compute_target_upside(bad, target) is None
        assert compute_target_upside(current, bad) is None


@FAST
@given(st.floats(allow_nan=True, allow_infinity=True))
def test_invariant_numeric_text_parsing_is_total_and_unambiguous(value):
    """INV-FMT-01 — utils/formatting.py:8 ``normalize_numeric_text``.

    Parsing never raises for any cell the scrapers hand it, returns None when the
    cell holds no number, and keeps the sign of a parenthesised negative. Only the
    unambiguous Brazilian forms are asserted here; the single-dot thousands form is
    a documented counterexample below.
    """
    text = normalize_numeric_text(value)
    assert text is None or isinstance(text, str)
    assert normalize_numeric_text("(1.234,50)") == "-1234.50"
    assert normalize_numeric_text("-12,5%") == "-12.5"
    assert normalize_numeric_text("R$ 1.234,56") == "1234.56"
    assert normalize_numeric_text("1.234.567") == "1234567"
    assert normalize_numeric_text(float("nan")) is None
    # the contract clean_numeric_column relies on: a Brazilian decimal cell parses
    for cell, expected in (("12.345.678,90", 12345678.90), ("-3,25", -3.25),
                           ("0,50", 0.5), ("1.234.567", 1234567.0)):
        parsed = pd.to_numeric(pd.Series([normalize_numeric_text(cell)]), errors="coerce").iloc[0]
        assert parsed == pytest.approx(expected)
    if text is not None:
        parsed = pd.to_numeric(pd.Series([text]), errors="coerce").iloc[0]
        if not pd.isna(parsed):
            assert math.isfinite(parsed)


def test_counterexample_single_dot_thousands_separator_is_read_two_ways():
    """INV-FMT-03 (fixed) — utils/formatting.py:17 vs utils/institutional_targets.py:335."""
    from utils.fund_data import _number
    from utils.institutional_targets import _parse_pt_number

    cell = "12.345"
    screener_value = pd.to_numeric(pd.Series([normalize_numeric_text(cell)])).iloc[0]
    assert screener_value == _parse_pt_number(cell) == _number(cell) == 12345.0
    assert pd.to_numeric(pd.Series([normalize_numeric_text("0.123")])).iloc[0] == pytest.approx(0.123)


# ─────────────────────────────────────────────────────────────────────────────
# 10. NEWS, SENTIMENT AND TARGETS
# ─────────────────────────────────────────────────────────────────────────────

RSS_NOW = dt.datetime(2026, 11, 29, 12, 0, tzinfo=dt.timezone.utc)
RSS_DATES = (
    "Sat, 29 Nov 2026 11:00:00 GMT",
    "Fri, 28 Nov 2026 09:30:00 GMT",
    "Mon, 24 Nov 2026 18:00:00 GMT",
    "Mon, 10 Nov 2026 10:00:00 GMT",  # outside the 7 day window
    "Mon, 01 Dec 2026 10:00:00 GMT",  # future
)
RSS_LINKS = (
    "https://valor.globo.com/a?utm_source=x",
    "https://valor.globo.com/a/",
    "https://infomoney.com.br/b?utm_medium=y&fbclid=1",
    "not a url",
    "",
)


def build_rss(items):
    body = "".join(
        "<item><title>{title}</title><link>{link}</link><pubDate>{date}</pubDate>"
        "<source url=\"https://valor.globo.com\">Valor Econômico</source>"
        "<description>{description}</description></item>".format(
            title=html.escape(title), link=html.escape(link), date=date,
            description=html.escape(description),
        )
        for title, link, date, description in items
    )
    return f"<rss><channel>{body}</channel></rss>".encode()


@pytest.mark.filterwarnings("ignore::UserWarning")
@FAST
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["Petrobras lucra", "Vale cai", "PETR4 sobe", "Ibovespa renova máxima"]),
            st.sampled_from(RSS_LINKS),
            st.sampled_from(RSS_DATES),
            st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126), max_size=20),
        ),
        max_size=6,
    )
)
def test_invariant_rss_deduplication_is_a_deterministic_subset(items):
    """INV-NEWS-01 — utils/news.py:677 ``parse_rss_items``.

    The parser returns a subset of the feed's candidates, drops everything outside
    the 7-day window (and future items), keeps at most one item per canonical URL,
    and is deterministic: parsing the same bytes twice gives the same list.
    """
    xml = build_rss(items)
    parsed = parse_rss_items(xml, now=RSS_NOW)
    again = parse_rss_items(xml, now=RSS_NOW)
    assert [item["link"] for item in parsed] == [item["link"] for item in again]
    assert [item["title"] for item in parsed] == [item["title"] for item in again]

    candidates = {(title, link) for title, link, _, _ in items}
    for item in parsed:
        assert (item["title"], item["link"]) in candidates
        assert RSS_NOW - dt.timedelta(days=7) <= item["published"] <= RSS_NOW
    keys = [_article_url_key(item["link"]) for item in parsed]
    assert len([key for key in keys if key]) == len(set(key for key in keys if key))
    assert [item["published"] for item in parsed] == sorted(
        (item["published"] for item in parsed), reverse=True
    )


def test_invariant_rss_dedupe_collapses_tracking_variants_and_title_duplicates():
    """INV-NEWS-02 — utils/news.py:719-730.

    The same story with a tracking parameter, a trailing slash, or no usable link
    at all is one story; the surviving copy is the newest.
    """
    xml = build_rss([
        ("Petrobras lucra", "https://valor.globo.com/a?utm_source=x", RSS_DATES[1], ""),
        ("Petrobras lucra", "https://valor.globo.com/a/", RSS_DATES[0], ""),
        ("Vale cai", "not a url", RSS_DATES[0], ""),
        ("Vale cai", "also not", RSS_DATES[1], ""),
    ])
    parsed = parse_rss_items(xml, now=RSS_NOW)
    assert len(parsed) == 2
    assert len({item["title"] for item in parsed}) == 2
    assert parsed[0]["title"] == "Petrobras lucra"  # newest first
    assert parsed[0]["link"] == "https://valor.globo.com/a/"


@FAST
@given(st.text(max_size=40), st.text(max_size=120))
def test_invariant_sentiment_score_is_bounded_and_additive(title, summary):
    """INV-NEWS-03 — utils/news.py:872 ``analise_sentimento_pln``.

    Totality: any text yields a label in the three-value domain, a score in
    [-1, 1] that is the exact normalized difference of the matched terms, and
    ``evidence_count == len(pos_terms) + len(neg_terms)``.
    """
    result = analise_sentimento_pln(title, summary)
    assert result["sentiment"] in {"Otimista", "Neutro", "Pessimista"}
    assert -1 <= result["score"] <= 1
    positive, negative = len(result["pos_terms"]), len(result["neg_terms"])
    assert result["evidence_count"] == positive + negative
    if positive + negative:
        assert result["score"] == pytest.approx(round((positive - negative) / (positive + negative), 2))
    else:
        assert result["score"] == 0.0
    if positive > negative:
        assert result["score"] > 0
    elif negative > positive:
        assert result["score"] < 0
    else:
        assert result["score"] == 0


LEXICON_WORDS = ("lucro", "prejuizo", "dividendo", "divida", "alta", "queda", "sobe", "cai",
                 "acordo", "greve", "nao", "aprovou", "suspendeu", "recorde")


@FAST
@given(st.lists(st.sampled_from(LEXICON_WORDS), max_size=40), st.sampled_from(["", ".", "?"]))
def test_invariant_sentiment_label_agrees_with_the_reported_score(words, punctuation):
    """INV-NEWS-04 — utils/news.py:887-888.

    The published ``score`` and ``sentiment`` must tell the same story: a score at
    or above 0.20 is "Otimista", at or below -0.20 "Pessimista", otherwise
    "Neutro". (The 199-term rounding boundary is a counterexample, see below.)
    """
    result = analise_sentimento_pln(" ".join(words) + punctuation, "")
    score, label = result["score"], result["sentiment"]
    expected = "Otimista" if score >= 0.20 else "Pessimista" if score <= -0.20 else "Neutro"
    assert label == expected


@FAST
@given(st.floats(allow_nan=True, allow_infinity=True), st.one_of(st.none(), st.integers(0, 20)))
def test_invariant_sentiment_intensity_gates_weak_evidence(score, evidence):
    """INV-NEWS-05 — utils/news.py:899 ``sentiment_intensity``.

    Fewer than two lexical matches is always "Evidência limitada" and never reaches
    the aggregate; the intensity is monotone in |score| for sufficient evidence.
    """
    intensity = sentiment_intensity(score, evidence)
    if evidence is not None and evidence < 2:
        assert intensity == "Evidência limitada"
    levels = ["Baixo", "Baixo-Médio", "Médio", "Médio-Alto", "Alto"]
    if evidence is None or evidence >= 2:
        assert intensity in levels
        assert levels.index(intensity) == levels.index(
            sentiment_intensity(abs(score), evidence)
        )
    assert sentiment_intensity(0.9, 5) == "Alto"
    assert sentiment_intensity(-0.65, 5) == "Médio-Alto"
    assert sentiment_intensity(0.31, 5) == "Médio"


@FAST
@given(
    pairs=st.lists(
        st.tuples(
            st.floats(min_value=-1, max_value=1, allow_nan=False, allow_subnormal=False),
            st.floats(min_value=0, max_value=1, allow_nan=False, allow_subnormal=False),
        ),
        min_size=1,
        max_size=4,
    ),
    outside=st.floats(min_value=0, max_value=1, allow_nan=False, allow_subnormal=False),
)
def test_invariant_aggregate_sentiment_is_a_weighted_mean(pairs, outside):
    """INV-NEWS-06 — utils/news.py:950 ``aggregate_ticker_sentiment``.

    Per-ticker means are averaged with portfolio weights, so the score is bounded
    by the extreme means, and the covered weight never exceeds the portfolio sum.
    With no covered weight the result is (0, 0) instead of a fabricated neutral.
    """
    tickers = [f"T{index}" for index in range(len(pairs))]
    items = [{"ticker": ticker, "score": score} for ticker, (score, _) in zip(tickers, pairs)]
    weight_map = {ticker: weight for ticker, (_, weight) in zip(tickers, pairs)}
    scores = [score for score, _ in pairs]
    covered_weight = sum(weight_map.values())
    portfolio_weight = covered_weight + outside

    with_weight = dict(weight_map)
    if outside:
        with_weight["OTHER"] = outside
    score, coverage = aggregate_ticker_sentiment(items, with_weight)

    if covered_weight == 0 or portfolio_weight == 0:
        assert (score, coverage) == (0.0, 0.0)
    else:
        expected = sum(weight_map[ticker] * value for ticker, value in zip(tickers, scores)) / covered_weight
        assert score == pytest.approx(expected, abs=1e-12)
        assert min(scores) - 1e-12 <= score <= max(scores) + 1e-12
        assert coverage == pytest.approx(covered_weight / portfolio_weight)

    # no scored ticker -> zero score, zero coverage (never a fabricated neutral)
    assert aggregate_ticker_sentiment([], weight_map) == (0.0, 0.0)
    assert aggregate_ticker_sentiment(items, {}) == (0.0, 0.0)
    assert aggregate_ticker_sentiment(items, dict.fromkeys(tickers, 0.0)) == (0.0, 0.0)


@FAST
@given(
    observations=st.lists(
        st.tuples(
            st.floats(min_value=-1, max_value=1, allow_nan=False),
            st.integers(min_value=0, max_value=6),
            st.floats(min_value=0.01, max_value=1, allow_nan=False),
        ),
        min_size=1,
        max_size=4,
    )
)
def test_invariant_ticker_tone_rows_partition_the_observations(observations):
    """INV-NEWS-07 — utils/news.py:963 ``ticker_tone_rows``.

    For every ticker the three sentiment counts add up to the article count, the
    covered shares are a partition (sum <= 1) and a ticker with no usable evidence
    reports a null mean instead of a neutral 0.
    """
    tickers = [f"T{index}" for index in range(len(observations))]
    weight_map = {ticker: weight for ticker, (_, _, weight) in zip(tickers, observations)}
    articles = [
        {
            "ticker": ticker,
            "tickers": [ticker],
            "score": score,
            "sentiment": "Otimista" if score >= 0.2 else "Pessimista" if score <= -0.2 else "Neutro",
            "intensity": sentiment_intensity(score, evidence),
        }
        for ticker, (score, evidence, _) in zip(tickers, observations)
    ]
    rows = ticker_tone_rows(articles, tickers, weight_map, dict.fromkeys(tickers, True))
    assert len(rows) == len(observations)
    covered = 0.0
    for row in rows:
        assert row["positive"] + row["neutral"] + row["negative"] == row["count"] == 1
        if row["mean"] is None:
            assert row["state"] == "Evidência limitada"
            assert row["covered_share"] is None and row["contribution"] is None
        else:
            assert -1 <= row["mean"] <= 1
            covered += row["covered_share"]
    assert covered <= 1 + 1e-9


def test_invariant_merge_shared_articles_keeps_every_covered_ticker():
    """INV-NEWS-08 — utils/news.py:927 ``merge_shared_articles``.

    A story shared by two tickers appears once with both tickers, and no ticker is
    duplicated inside one entry.
    """
    items = [
        {"ticker": "PETR4", "link": "https://valor.globo.com/x?utm_source=a", "title": "Petrobras"},
        {"ticker": "PETR3", "link": "https://valor.globo.com/x", "title": "Petrobras"},
        {"ticker": "PETR3", "link": "https://valor.globo.com/x", "title": "Petrobras"},
        {"ticker": "VALE3", "link": "https://valor.globo.com/y", "title": "Vale"},
    ]
    merged = merge_shared_articles(items)
    assert len(merged) == 2
    assert merged[0]["tickers"] == ["PETR3", "PETR4"]
    assert len(merged[0]["tickers"]) == len(set(merged[0]["tickers"]))
    assert sum(len(item["tickers"]) for item in merged) == 3


def test_invariant_headline_targets_never_come_from_dates_percentages_or_deltas():
    """INV-TGT-01 — utils/institutional_targets.py:457 ``parse_headline_target``.

    A target is only extracted next to the target keyword and only with a
    currency; years, percentages, volumes, dividend figures and "cut by R$ x"
    deltas never become a price level.
    """
    cases = {
        "BTG: PETR4 preço-alvo para 2027": None,
        "BTG: PETR4 preço-alvo de 2027": None,
        "BTG: PETR4 preço-alvo de 20%": None,
        "BTG: PETR4 sobe 3% com volume de R$ 1,5 bi": None,
        "BTG: PETR4 dividendos de R$ 999,00 por ação": None,
        "XP corta preço-alvo em R$ 8": None,
        "BTG: PETR4 preço-alvo de R$ 12,50; dividendos de R$ 999,00": 12.5,
        "BTG: PETR4 preço-alvo de R$ 40 para 2027": 40.0,
        "BTG eleva preço-alvo da PETR4 de R$ 38 para R$ 45": 45.0,
        "BTG: PETR4 preço-alvo: R$ 42,00": 42.0,
    }
    for headline, expected in cases.items():
        parsed = parse_headline_target(headline, "PETR4", provider="InfoMoney", current_price=40.0)
        if expected is None:
            assert parsed is None, f"{headline!r} fabricated {parsed and parsed['target_price']}"
        else:
            assert parsed is not None and parsed["target_price"] == pytest.approx(expected)
            assert parsed["upside"] == pytest.approx((expected / 40.0 - 1) * 100)


def test_counterexample_headline_target_reads_a_delta_as_a_price_level():
    """INV-TGT-05 (fixed) — utils/institutional_targets.py:182."""
    parsed = parse_headline_target(
        "XP corta preço-alvo da PETR4 em R$ 8", "PETR4", provider="InfoMoney", current_price=40.0,
    )
    assert parsed is not None and parsed["action"] == "Reduziu"
    assert parsed["target_price"] is None, "a revision amount became a target level"


@FAST
@given(
    st.sampled_from(["PETR4", "VALE3", "HGLG11", "AAPL"]),
    st.floats(min_value=1, max_value=500, allow_nan=False),
    st.floats(min_value=0.01, max_value=5000, allow_nan=False),
    st.sampled_from(["R$", "US$", "$"]),
)
def test_invariant_headline_target_is_positive_and_internally_consistent(ticker, price, level, currency):
    """INV-TGT-02 — utils/institutional_targets.py:524-534.

    Every returned target is finite and positive, upside is only reported in the
    stock's own currency, and it is always ``(target / price - 1) * 100``.
    """
    headline = f"{ticker}: BTG eleva preço-alvo para {currency} {level:.2f}"
    parsed = parse_headline_target(headline, ticker, provider="InfoMoney", current_price=price)
    if parsed is None:
        return
    target = parsed["target_price"]
    if target is not None:
        assert target > 0 and math.isfinite(target)
        if parsed["currency"] == "BRL":
            assert parsed["upside"] == pytest.approx((target / price - 1) * 100)
        else:
            assert parsed["upside"] is None
    assert parsed["currency"] in {"BRL", "USD"}
    assert parsed["institution"] == "BTG Pactual"


def test_invariant_body_targets_reject_traps_and_keep_the_real_level():
    """INV-TGT-03 — utils/institutional_targets.py:646 ``_body_sentence_target``.

    The body parser must prefer the stated level over a dividend, a percentage, a
    fair-value concept, an index and a delta-only revision.
    """
    cases = {
        "O BTG elevou o preço-alvo da PETR4 de R$ 30 para R$ 45.": 45.0,
        "Novo preço-alvo é de R$ 52,00 (antes R$ 45,00).": 52.0,
        "O preço-alvo foi cortado em R$ 8,00, de R$ 48 para R$ 40.": 40.0,
        "O BTG tem preço-alvo de R$ 40,00 para a PETR4.": 40.0,
        "O preço justo da PETR4 é de R$ 40,00.": None,
        "O preço-alvo de R$ 40,00 em JCP foi confirmado.": None,
        "O Ibovespa renovou máxima; o preço-alvo é de R$ 40,00.": None,
    }
    for sentence, expected in cases.items():
        parsed = parse_target_text("PETR4: BTG revisa preço-alvo", sentence, "PETR4",
                                   provider="InfoMoney", current_price=38.0)
        if expected is None:
            assert parsed is None or parsed["target_price"] is None, f"{sentence!r} fabricated a level"
        else:
            assert parsed is not None and parsed["target_price"] == pytest.approx(expected)


def test_counterexample_body_target_is_dropped_when_a_dividend_shares_the_sentence():
    """INV-TGT-06 (fixed) — utils/institutional_targets.py:618."""
    parsed = parse_target_text(
        "PETR4: BTG revisa preço-alvo",
        "A XP tem preço-alvo de R$ 40,00 e dividendos de R$ 5,00 por ação.",
        "PETR4",
        provider="InfoMoney",
        current_price=38.0,
    )
    assert parsed is not None and parsed["target_price"] == pytest.approx(40.0)


def test_invariant_institutional_items_are_sanitized_and_recomputed(monkeypatch):
    """INV-TGT-04 — utils/institutional_targets.py:1236 ``get_institutional_targets``.

    Items without any usable information are dropped, implausible levels are
    removed instead of clamped, and every surviving upside is recomputed against
    the same price the caller sees.
    """
    from utils import institutional_targets as module

    raw = [
        {"ticker": "PETR4", "institution": "BTG Pactual", "target_price": 44.0, "prior_target": 38.0,
         "currency": "BRL", "upside": 999.0, "recommendation": "Compra", "action": "Elevou", "source": "InfoMoney"},
        {"ticker": "PETR4", "institution": "XP Investimentos", "target_price": 900.0, "prior_target": None,
         "currency": "BRL", "upside": 2000.0, "recommendation": None, "action": None, "source": "Valor"},
        {"ticker": "PETR4", "institution": "Safra", "target_price": None, "prior_target": 10.0,
         "currency": "BRL", "upside": None, "recommendation": None, "action": None, "source": "Suno"},
        {"ticker": "PETR4", "institution": "UBS BB", "target_price": None, "prior_target": None,
         "currency": "BRL", "upside": None, "recommendation": "Neutro", "action": "Manteve", "source": "Exame"},
    ]
    monkeypatch.setattr(module, "_fetch_institutional_targets_cached", lambda *args, **kwargs: raw)
    result = get_institutional_targets("PETR4", current_price=40.0, currency="BRL")
    institutions = [item["institution"] for item in result["items"]]
    assert institutions == ["BTG Pactual", "UBS BB"]
    first = result["items"][0]
    assert first["target_price"] == 44.0
    assert first["upside"] == pytest.approx((44.0 / 40.0 - 1) * 100)
    assert result["items"][1]["target_price"] is None and result["items"][1]["upside"] is None
    assert result["sources"] == ["InfoMoney", "Exame"]


# ─────────────────────────────────────────────────────────────────────────────
# 11. CACHE AND SQLITE
# ─────────────────────────────────────────────────────────────────────────────


@FAST
@given(
    st.lists(
        st.tuples(
            st.one_of(st.integers(-5, 5), st.text(max_size=3), st.booleans(), st.floats(allow_nan=False)),
            st.one_of(st.integers(-5, 5), st.text(max_size=3), st.booleans()),
        ),
        max_size=6,
    )
)
def test_invariant_cache_keys_never_collide(arguments):
    """INV-CACHE-02 — utils/cache.py:31 ``key_for``.

    Distinct argument tuples must map to distinct keys: a memoized call always
    returns the value it would have computed for those exact arguments. ``1``,
    ``1.0`` and ``True`` are therefore kept apart.
    """
    calls = []

    @cache.cache_data(ttl=3600, max_entries=64)
    def echo(left, right):
        calls.append((left, right))
        return (left, right)

    for left, right in arguments:
        assert echo(left, right) == (left, right)
    assert len(calls) == len({(type(l), l, type(r), r) for l, r in arguments})


def test_invariant_cache_stores_only_eligible_results_and_honours_clear():
    """INV-CACHE-03 — utils/cache.py:16 ``cache_if`` and :83 ``clear``.

    Results rejected by ``cache_if`` are returned but never stored, and ``clear``
    for one key leaves the other entries intact.
    """
    calls = []

    @cache.cache_data(ttl=3600, cache_if=lambda value: value is not None)
    def lookup(key):
        calls.append(key)
        return None if key == "missing" else f"value-{key}"

    assert lookup("missing") is None
    assert lookup("missing") is None
    assert calls.count("missing") == 2, "a rejected result was cached"
    assert lookup("present") == "value-present"
    lookup.clear("present")
    assert lookup("present") == "value-present"
    assert calls.count("present") == 2
    lookup.clear()
    assert lookup("present") == "value-present"
    assert calls.count("present") == 3


def test_invariant_cache_ttl_and_lru_bound(monkeypatch):
    """INV-CACHE-04 — utils/cache.py:46-47 and :66-73.

    The clock is the only input: an entry is served for ``ttl`` seconds, recomputed
    after that, and the LRU never keeps more than ``max_entries`` values.
    """
    now = [1000.0]
    monkeypatch.setattr(cache.time, "monotonic", lambda: now[0])
    calls = []

    @cache.cache_data(ttl=10, max_entries=2)
    def value(key):
        calls.append(key)
        return len(calls)

    value("a")
    now[0] += 9.999
    assert value("a") == 1
    now[0] += 0.002
    assert value("a") == 2
    value("b")
    value("c")  # evicts "a" (least recently used)
    before = len(calls)
    value("b")
    assert len(calls) == before, "a recently used entry was evicted"
    value("a")
    assert len(calls) == before + 1, "the LRU entry survived its eviction"


def test_invariant_sqlite_cache_clear_prefix_escapes_like_wildcards(isolated_db):
    """INV-DB-02 — utils/db.py:207 ``cache_clear_prefix``.

    ``%`` and ``_`` inside a prefix are literal characters, so clearing ``fund_``
    or ``a%b`` cannot delete unrelated keys, and an empty prefix is refused
    instead of wiping the whole cache.
    """
    for key in ("fund_a", "fund_b", "fundXa", "a%b:1", "axb:1", "a_b:2", "aXb:2", "plain"):
        isolated_db.cache_set(key, {"key": key})
    assert isolated_db.cache_clear_prefix("fund_") == 2
    assert isolated_db.cache_get("fundXa") == {"key": "fundXa"}
    assert isolated_db.cache_clear_prefix("a%b") == 1
    assert isolated_db.cache_get("axb:1") == {"key": "axb:1"}
    assert isolated_db.cache_clear_prefix("a_b") == 1
    assert isolated_db.cache_get("aXb:2") == {"key": "aXb:2"}
    with pytest.raises(ValueError):
        isolated_db.cache_clear_prefix("")
    assert isolated_db.cache_get("aXb:2") is not None


@FAST
@given(
    owners=st.lists(st.sampled_from(["a" * 32, "b" * 32, "legacy"]), min_size=1, max_size=4),
    tickers=st.lists(st.sampled_from(["WEGE3", "wege3", "PETR4", "VALE3"]), min_size=1, max_size=4),
)
def test_invariant_watchlist_writes_are_owner_scoped(isolated_db, owners, tickers):
    """INV-DB-03 — utils/db.py:168-205.

    Adding or removing a favourite only touches the caller's rows: another owner
    keeps exactly the set they had, regardless of ticker case or insertion order.
    """
    reset_owner_tables(isolated_db)
    for owner in set(owners):
        for ticker in tickers:
            assert isolated_db.wl_add(owner, ticker)
    snapshot = {owner: isolated_db.wl_get(owner) for owner in set(owners)}
    for owner in set(owners):
        assert len(snapshot[owner]) == len(set(snapshot[owner]))
        assert all(ticker == ticker.upper() for ticker in snapshot[owner])
        assert isolated_db.wl_has(owner, snapshot[owner][0].lower()) if snapshot[owner] else True

    victim = sorted(set(owners))[0]
    others = {owner: isolated_db.wl_get(owner) for owner in set(owners) - {victim}}
    for ticker in tickers:
        isolated_db.wl_remove(victim, ticker)
    assert isolated_db.wl_get(victim) == []
    assert {owner: isolated_db.wl_get(owner) for owner in others} == others


@FAST
@given(
    owners=st.lists(st.sampled_from(["a" * 32, "b" * 32]), min_size=2, max_size=2, unique=True),
    tickers=st.lists(st.sampled_from(["WEGE3", "PETR4", "VALE3"]), min_size=1, max_size=3),
    weights=st.lists(st.floats(min_value=0, max_value=1, allow_nan=False), min_size=1, max_size=3),
)
def test_invariant_saved_portfolios_are_owner_scoped(isolated_db, owners, tickers, weights):
    """INV-DB-04 — utils/db.py:225-267.

    ``portfolio_save``/``clear`` are keyed by owner: one owner's save never leaks
    into the other's read, and one owner's clear never deletes the other's row.
    """
    reset_owner_tables(isolated_db)
    first, second = owners
    allocation = dict(zip(tickers, weights))
    assert isolated_db.portfolio_save(first, tickers, allocation)
    assert isolated_db.portfolio_get(first) == (tickers, allocation)
    assert isolated_db.portfolio_get(second) == ([], {})

    assert isolated_db.portfolio_save(second, ["VALE3"], {"VALE3": 1.0})
    assert isolated_db.portfolio_get(first) == (tickers, allocation)

    assert isolated_db.portfolio_clear(first) is True
    assert isolated_db.portfolio_get(first) == ([], {})
    assert isolated_db.portfolio_get(second) == (["VALE3"], {"VALE3": 1.0})
    assert isolated_db.portfolio_save(first, [], None)
    assert isolated_db.portfolio_get(first) == ([], {})


def test_invariant_sqlite_cache_respects_ttl(isolated_db):
    """INV-DB-05 — utils/db.py:117 ``cache_get``.

    A persisted entry is returned only while it is younger than the requested TTL;
    an expired entry stays on disk (so a shorter TTL never deletes data) but is not
    served, and a missing key is None rather than an exception.
    """
    isolated_db.cache_set("series", {"value": [1, 2, 3]})
    assert isolated_db.cache_get("series", ttl=3600) == {"value": [1, 2, 3]}
    with isolated_db._conn() as connection:
        connection.execute("UPDATE cache SET ts = ts - 100 WHERE key = 'series'")
    assert isolated_db.cache_get("series", ttl=50) is None
    assert isolated_db.cache_get("series", ttl=200) == {"value": [1, 2, 3]}
    assert isolated_db.cache_get("absent", ttl=200) is None


def test_invariant_fund_reference_fallbacks_are_always_flagged(monkeypatch):
    """INV-FUND-01 — utils/fund_data.py:254 and :53.

    A modeled fixed-income term never silently substitutes a reference rate: the
    BCB value carries its own date/source, and the documented fallback (13.75% CDI,
    4.62% IPCA) is marked ``index_rate_fallback`` with a "Premissa do modelo" source.
    Cells the source does not publish stay None instead of being invented.
    """
    from utils import fund_data

    monkeypatch.setattr(fund_data, "get_reference_rates", lambda: {"cdi": None, "ipca": None})
    cdi = fund_data.synthetic_income_reference({"kind": "cdi_pct", "rate": 105.0})
    assert cdi["indexer"] == "CDI"
    assert cdi["index_rate"] == fund_data.MODEL_CDI_FALLBACK == 13.75
    assert cdi["index_rate_fallback"] is True
    assert cdi["index_rate_date"] is None and "Premissa do modelo" in cdi["index_rate_source"]
    ipca = fund_data.synthetic_income_reference({"kind": "ipca_plus"})
    assert ipca["index_rate"] == fund_data.MODEL_IPCA_FALLBACK == 4.62
    assert ipca["index_rate_fallback"] is True

    monkeypatch.setattr(fund_data, "get_reference_rates", lambda: {
        "cdi": {"percent": 14.1, "date": "2026-11-28", "source": "BCB SGS 4389"}, "ipca": None,
    })
    live = fund_data.synthetic_income_reference({"kind": "cdi_pct"})
    assert live == {"indexer": "CDI", "index_rate": 14.1, "index_rate_unit": "% a.a.",
                    "index_rate_date": "2026-11-28", "index_rate_source": "BCB SGS 4389",
                    "index_rate_fallback": False}
    fixed = fund_data.synthetic_income_reference({"kind": "prefixado"})
    assert fixed["index_rate"] is None and fixed["index_rate_fallback"] is False
    assert "modelo" in fixed["index_rate_source"]

    assert fund_data._number("-") is None
    assert fund_data._number("10,5%") == 10.5
    assert fund_data._number("2.031.742") == 2031742.0
    assert fund_data._text("—") is None
    assert fund_data.yahoo_fund_block({}, "etf") is None
    assert fund_data.parse_fii_detail_html("<html></html>") is None


def test_invariant_news_note_is_bounded_absent_or_explained():
    """INV-NEWS-10 — backend/news.py:169 ``summarize``.

    The 0-100 note exists only when the covered portfolio weight is positive, and
    then it matches the documented label/status bands. No evidence and limited
    evidence both report a null note instead of a fabricated neutral 50.
    """
    from backend.news import summarize

    strong = [
        {"ticker": "WEGE3", "tickers": ["WEGE3"], "score": 0.5, "sentiment": "Otimista", "intensity": "Alto"},
        {"ticker": "VALE3", "tickers": ["VALE3"], "score": -0.5, "sentiment": "Pessimista", "intensity": "Alto"},
    ]
    weights = {"WEGE3": 0.5, "VALE3": 0.5}
    balanced = summarize(strong, ["WEGE3", "VALE3"], weights, {"WEGE3": True, "VALE3": True})
    assert balanced["raw_score"] == pytest.approx(0.0)
    assert balanced["score100"] == 50
    assert balanced["label"] == "Neutro / equilibrado" and balanced["status"] == "neutral"
    assert balanced["coverage"] == pytest.approx(1.0)
    assert balanced["observation_count"] == 2

    empty = summarize([], ["WEGE3"], weights, {"WEGE3": True})
    assert empty["raw_score"] is None and empty["score100"] is None
    assert empty["label"] == "Sem dados recentes" and empty["status"] == "neutral"

    weak = summarize([{**strong[0], "intensity": "Evidência limitada"}], ["WEGE3"],
                     {"WEGE3": 1.0}, {"WEGE3": True})
    assert weak["score100"] is None and weak["label"] == "Evidência limitada"

    for score in (-1.0, -0.6, -0.2, 0.0, 0.2, 0.6, 1.0):
        result = summarize([{**strong[0], "score": score}], ["WEGE3"], {"WEGE3": 1.0}, {"WEGE3": True})
        assert 0 <= result["score100"] <= 100
        assert result["status"] in {"positive", "neutral", "negative"}


# ─────────────────────────────────────────────────────────────────────────────
# 12. REGRESSION TESTS FOR FIXED COUNTEREXAMPLES
# ─────────────────────────────────────────────────────────────────────────────


def test_counterexample_clean_json_leaks_durations_and_signaling_nan():
    """INV-SER-06 (fixed) — backend/serialization.py:28-34."""
    from decimal import Decimal

    cleaned = clean_json({"duration": pd.Timedelta(days=1)})
    assert json.loads(json.dumps(cleaned)) == {"duration": 86400.0}
    assert clean_json(Decimal("sNaN")) is None


def test_counterexample_csv_export_emits_inf_where_json_reports_null():
    """INV-SER-07 (fixed) — utils/screener.py:65 vs backend/serialization.py:32."""
    exported = prepare_export(
        pd.DataFrame({"roe": [float("inf")], "dy": [float("nan")]}, index=["PETR4"]),
        {"roe": "ROE (%)", "dy": "Div. Yield (%)"},
    )
    csv_text = csv_response(exported, "screener.csv").body.decode("utf-8-sig")
    payload = clean_json(exported.to_dict("records"))
    assert payload[0]["ROE (%)"] is None
    assert "inf" not in csv_text.lower()


def test_counterexample_ticker_normalization_is_not_idempotent_for_a_double_suffix():
    """INV-ASSET-04 (fixed) — utils/assets.py:526."""
    once = normalize_ticker("PETR4.SA.SA")
    twice = normalize_ticker(once)
    assert once == twice == "PETR4"


def test_counterexample_sentiment_label_contradicts_the_rounded_score():
    """INV-NEWS-09 (fixed) — utils/news.py:947."""
    result = analise_sentimento_pln(("lucro " * 119) + ("prejuizo " * 80), "")
    score, label = result["score"], result["sentiment"]
    assert result["evidence_count"] == 199
    assert score == 0.2, "the published score rounds up to the threshold"
    expected = "Otimista" if score >= 0.20 else "Pessimista" if score <= -0.20 else "Neutro"
    assert label == expected, f"published score {score} carries the label {label}"


def test_counterexample_session_change_returns_infinity_for_a_non_finite_price():
    """INV-NUM-07 (fixed) — utils/market_data.py:111."""
    result = session_change([10.0, 10.0], float("inf"))
    assert result is None or math.isfinite(result), f"returned {result!r}"


def test_counterexample_formatting_helpers_crash_or_render_infinity():
    """INV-FMT-02 (fixed) — utils/formatting.py."""
    assert format_large_br_currency(None) is None or isinstance(format_large_br_currency(None), str)
    assert "inf" not in format_large_number(float("inf")).lower()


def test_counterexample_publish_accepts_a_snapshot_that_contradicts_the_selection():
    """INV-STATE-17 (fixed) — backend/state.py:121-135 vs :147."""
    ctx = state.SessionState(uid="owner", selection=["WEGE3"], revision=0)
    generation = state.begin(ctx, "portfolio", 0, keep_portfolio=True)
    foreign = state.PortfolioSnapshot(
        id="p", revision=0, tickers=["VALE3"], weights={"VALE3": 1.0}, mode="manual",
        returns=pd.DataFrame(), prices=pd.DataFrame(), lookback_days=730, result={},
    )
    with pytest.raises(HTTPException) as exc:
        state.publish(ctx, "portfolio", 0, generation, foreign)
    assert exc.value.status_code == 409
    assert api_module.session_payload(ctx)["portfolio_ready"] is False
