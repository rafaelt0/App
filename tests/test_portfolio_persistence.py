"""Regressions for durable owner-scoped saved portfolios and persistent anonymous cookies."""
import asyncio
from datetime import date
import time

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from backend import app as api_module, portfolio as portfolio_module, state
from utils import db


HEADERS = {"Origin": "http://localhost:3000", "X-B3Lab-Request": "1"}


@pytest.fixture
def durable_app(tmp_path, monkeypatch):
    db_path = str(tmp_path / "durable.sqlite")
    monkeypatch.setattr(db, "_DB", db_path)
    monkeypatch.setattr(db, "_ready_key", None)
    monkeypatch.setattr(state, "_states", {})
    monkeypatch.setattr(api_module, "_capacity", asyncio.Semaphore(2))

    dates = pd.bdate_range(end=pd.Timestamp(date.today()) - pd.Timedelta(days=1), periods=181)
    x = np.arange(180)
    daily = pd.DataFrame(
        {
            "AAA3.SA": 0.0009 + 0.002 * np.sin(x * 0.31),
            "BBB4.SA": 0.0005 + 0.018 * np.cos(x * 0.23),
            "CCC3.SA": 0.0007 + 0.009 * np.sin(x * 0.17),
        },
        index=dates[1:],
    )
    prices = pd.concat(
        [
            pd.DataFrame([[100.0, 80.0, 50.0]], columns=daily.columns, index=dates[:1]),
            (1 + daily).cumprod().mul([100.0, 80.0, 50.0]),
        ]
    )
    benchmark_returns = pd.Series(0.0006 + 0.006 * np.sin(x * 0.19), index=dates[1:])
    benchmark = pd.concat([pd.Series([1000.0], index=dates[:1]), (1 + benchmark_returns).cumprod() * 1000])
    raw_quotes = pd.DataFrame({"AAA3.SA": [37.0], "BBB4.SA": [23.0], "CCC3.SA": [19.0]}, index=dates[-1:])
    listed = pd.DataFrame({"Ticker": ["AAA3", "BBB4", "CCC3"]})

    monkeypatch.setattr(api_module, "get_listed_stocks", lambda: listed)
    monkeypatch.setattr(portfolio_module, "get_listed_stocks", lambda: listed)
    monkeypatch.setattr("utils.market_data.get_listed_stocks", lambda: listed)
    monkeypatch.setattr(portfolio_module, "get_portfolio_prices", lambda tickers, start: prices.loc[:, list(tickers)])
    monkeypatch.setattr(portfolio_module, "get_portfolio_trade_prices", lambda tickers: raw_quotes.loc[:, list(tickers)])
    monkeypatch.setattr(portfolio_module, "get_benchmark_prices", lambda start: benchmark)
    monkeypatch.setattr(portfolio_module, "get_selic_rate", lambda: 0.0001)
    monkeypatch.setattr(portfolio_module, "get_cdi_daily_rates", lambda start: pd.Series(0.0001, index=prices.index))

    return {"app": api_module.app, "db_path": db_path, "prices": prices, "quotes": raw_quotes}


def _select_and_analyze(client: TestClient, tickers: list[str], *, save: bool | None = None, headers=HEADERS):
    session = client.get("/api/session").json()
    selected = client.put(
        "/api/session/selection",
        headers=headers,
        json={"tickers": tickers, "revision": session["revision"]},
    )
    assert selected.status_code == 200
    body = {"tickers": tickers, "revision": selected.json()["revision"]}
    if save is not None:
        body["save"] = save
    return client.post("/api/portfolio/analyze", headers=headers, json=body)


def test_persistent_cookie_attributes_lifetime_and_production_secure(durable_app, monkeypatch):
    with TestClient(durable_app["app"]) as client:
        first = client.get("/api/session")
        assert first.status_code == 200
        cookie = first.headers["set-cookie"]
        assert "b3lab_session=" in cookie
        assert "HttpOnly" in cookie
        assert "SameSite=lax" in cookie
        assert "Path=/" in cookie
        assert f"Max-Age={state.SESSION_LIFETIME}" in cookie
        assert "Secure" not in cookie

        token = client.cookies.get(state.SESSION_COOKIE)
        assert token and len(token) == 43

        # Subsequent authenticated request refreshes the same token with a sliding Max-Age.
        second = client.get("/api/session")
        assert second.status_code == 200
        refreshed = second.headers["set-cookie"]
        assert f"{state.SESSION_COOKIE}={token}" in refreshed
        assert f"Max-Age={state.SESSION_LIFETIME}" in refreshed

    monkeypatch.setenv("B3LAB_ENV", "production")
    monkeypatch.setenv("B3LAB_ORIGIN", "https://b3lab.example")
    with TestClient(durable_app["app"]) as prod_client:
        prod_response = prod_client.get("/api/session")
        prod_cookie = prod_response.headers["set-cookie"]
        assert "Secure" in prod_cookie
        assert "HttpOnly" in prod_cookie
        assert "SameSite=lax" in prod_cookie
        assert f"Max-Age={state.SESSION_LIFETIME}" in prod_cookie


def test_saved_portfolio_survives_process_restart_and_restores_selection_and_weights(durable_app):
    with TestClient(durable_app["app"]) as browser:
        analyzed = _select_and_analyze(browser, ["AAA3", "BBB4"])
        assert analyzed.status_code == 200
        result = analyzed.json()
        assert result["saved"] is True
        assert result["save_requested"] is True
        expected_weights = {row["ticker"]: row["weight"] for row in result["weights"]}
        cookie_token = browser.cookies.get(state.SESSION_COOKIE)
        assert cookie_token

        session_before = browser.get("/api/session").json()
        assert session_before["has_saved_portfolio"] is True
        assert session_before["portfolio_ready"] is True

    # Simulate an app process/state restart keeping only the same SQLite disk file and browser cookie.
    state._states.clear()

    with TestClient(durable_app["app"]) as restarted_browser:
        restarted_browser.cookies.set(state.SESSION_COOKIE, cookie_token)
        restored_session = restarted_browser.get("/api/session").json()
        assert restored_session["selection"] == ["AAA3", "BBB4"]
        assert restored_session["restored"] is True
        assert restored_session["has_saved_portfolio"] is True
        # Transient analysis artifacts are not persisted across restarts.
        assert restored_session["portfolio_ready"] is False
        assert restored_session["simulation_ready"] is False
        assert restarted_browser.get("/api/portfolio/current").json() is None

        portfolio_meta = restarted_browser.get("/api/portfolio").json()
        assert portfolio_meta["saved"]["tickers"] == ["AAA3", "BBB4"]
        saved_weights = portfolio_module.saved_weights(portfolio_meta["saved"]["weights"])
        assert saved_weights["AAA3"] == pytest.approx(expected_weights["AAA3"])
        assert saved_weights["BBB4"] == pytest.approx(expected_weights["BBB4"])

        restored_sim = restarted_browser.post(
            "/api/portfolio/restore",
            headers=HEADERS,
            json={"target": "simulation", "revision": restored_session["revision"]},
        )
        assert restored_sim.status_code == 200
        restored_weights = {row["ticker"]: row["weight"] for row in restored_sim.json()["weights"]}
        assert restored_weights["AAA3"] == pytest.approx(expected_weights["AAA3"])
        assert restored_weights["BBB4"] == pytest.approx(expected_weights["BBB4"])


def test_separate_owners_and_unauthenticated_fresh_browser_are_isolated(durable_app):
    with (
        TestClient(durable_app["app"]) as owner_a,
        TestClient(durable_app["app"]) as owner_b,
        TestClient(durable_app["app"]) as fresh_browser,
    ):
        res_a = _select_and_analyze(owner_a, ["AAA3", "BBB4"])
        res_b = _select_and_analyze(owner_b, ["BBB4", "CCC3"])
        assert res_a.status_code == 200 and res_a.json()["saved"] is True
        assert res_b.status_code == 200 and res_b.json()["saved"] is True

        fresh_session = fresh_browser.get("/api/session?uid=owner_a").json()
        assert fresh_session["selection"] == []
        assert fresh_session["restored"] is False
        assert fresh_session["has_saved_portfolio"] is False
        assert fresh_browser.get("/api/portfolio").json()["saved"] == {"tickers": [], "weights": {}}

        token_a = owner_a.cookies.get(state.SESSION_COOKIE)
        token_b = owner_b.cookies.get(state.SESSION_COOKIE)
        token_fresh = fresh_browser.cookies.get(state.SESSION_COOKIE)
        assert len({token_a, token_b, token_fresh}) == 3

    state._states.clear()

    with TestClient(durable_app["app"]) as verify_a, TestClient(durable_app["app"]) as verify_b:
        verify_a.cookies.set(state.SESSION_COOKIE, token_a)
        verify_b.cookies.set(state.SESSION_COOKIE, token_b)
        assert verify_a.get("/api/session").json()["selection"] == ["AAA3", "BBB4"]
        assert verify_b.get("/api/session").json()["selection"] == ["BBB4", "CCC3"]


def test_explicit_opt_out_and_unsaved_home_selection_preserve_saved_portfolio(durable_app):
    with TestClient(durable_app["app"]) as browser:
        initial = _select_and_analyze(browser, ["AAA3", "BBB4"])
        assert initial.status_code == 200 and initial.json()["saved"] is True
        initial_weights = {row["ticker"]: row["weight"] for row in initial.json()["weights"]}
        token = browser.cookies.get(state.SESSION_COOKIE)

        # Explicit opt-out (save=False) calculates in-session without overwriting SQLite.
        temporary = _select_and_analyze(browser, ["BBB4", "CCC3"], save=False)
        assert temporary.status_code == 200
        temp_body = temporary.json()
        assert temp_body["saved"] is False
        assert temp_body["save_requested"] is False
        assert not any("salvar" in warning for warning in temp_body["warnings"])

        # Non-boolean save values are rejected at validation boundary.
        rev = browser.get("/api/session").json()["revision"]
        invalid_save = browser.post(
            "/api/portfolio/analyze",
            headers=HEADERS,
            json={"tickers": ["BBB4", "CCC3"], "revision": rev, "save": "yes"},
        )
        assert invalid_save.status_code == 422

        # Unsaved Home selection edit does not touch the saved portfolio either.
        home_edit = browser.put(
            "/api/session/selection",
            headers=HEADERS,
            json={"tickers": ["CCC3"], "revision": rev},
        )
        assert home_edit.status_code == 200

    state._states.clear()

    with TestClient(durable_app["app"]) as restarted:
        restarted.cookies.set(state.SESSION_COOKIE, token)
        session = restarted.get("/api/session").json()
        assert session["selection"] == ["AAA3", "BBB4"]
        assert session["restored"] is True
        saved = restarted.get("/api/portfolio").json()["saved"]
        assert saved["tickers"] == ["AAA3", "BBB4"]
        assert portfolio_module.saved_weights(saved["weights"]) == pytest.approx(initial_weights)


def test_failed_analysis_and_db_error_do_not_silently_overwrite_saved_portfolio(durable_app, monkeypatch):
    with TestClient(durable_app["app"]) as browser:
        initial = _select_and_analyze(browser, ["AAA3", "BBB4"])
        assert initial.status_code == 200 and initial.json()["saved"] is True
        token = browser.cookies.get(state.SESSION_COOKIE)

        # Market data failure on a new selection must not overwrite the previously saved portfolio.
        monkeypatch.setattr(portfolio_module, "get_portfolio_prices", lambda *args: pd.DataFrame())
        failed = _select_and_analyze(browser, ["BBB4", "CCC3"])
        assert failed.status_code == 422

        # Restore working market data, but simulate SQLite write failure on save.
        monkeypatch.setattr(
            portfolio_module,
            "get_portfolio_prices",
            lambda tickers, start: durable_app["prices"].loc[:, list(tickers)],
        )
        monkeypatch.setattr(portfolio_module.db, "portfolio_save", lambda *args: False)
        rev = browser.get("/api/session").json()["revision"]
        save_failed = browser.post(
            "/api/portfolio/analyze",
            headers=HEADERS,
            json={"tickers": ["BBB4", "CCC3"], "revision": rev, "save": True},
        )
        assert save_failed.status_code == 200
        body = save_failed.json()
        assert body["saved"] is False
        assert body["save_requested"] is True
        assert any("salvar" in warning for warning in body["warnings"])

    state._states.clear()

    with TestClient(durable_app["app"]) as restarted:
        restarted.cookies.set(state.SESSION_COOKIE, token)
        assert restarted.get("/api/session").json()["selection"] == ["AAA3", "BBB4"]


def test_clear_portfolio_deletes_only_current_owners_saved_data(durable_app):
    with TestClient(durable_app["app"]) as owner_a, TestClient(durable_app["app"]) as owner_b:
        assert _select_and_analyze(owner_a, ["AAA3", "BBB4"]).status_code == 200
        assert _select_and_analyze(owner_b, ["BBB4", "CCC3"]).status_code == 200
        token_a = owner_a.cookies.get(state.SESSION_COOKIE)
        token_b = owner_b.cookies.get(state.SESSION_COOKIE)

        # CSRF is still enforced on DELETE /api/portfolio.
        assert owner_a.delete("/api/portfolio").status_code == 403

        cleared = owner_a.delete("/api/portfolio", headers=HEADERS)
        assert cleared.status_code == 200
        cleared_body = cleared.json()
        assert cleared_body["selection"] == []
        assert cleared_body["has_saved_portfolio"] is False
        assert cleared_body["restored"] is False
        assert cleared_body["portfolio_ready"] is False

    state._states.clear()

    with TestClient(durable_app["app"]) as check_a, TestClient(durable_app["app"]) as check_b:
        check_a.cookies.set(state.SESSION_COOKIE, token_a)
        check_b.cookies.set(state.SESSION_COOKIE, token_b)
        assert check_a.get("/api/session").json()["selection"] == []
        assert check_a.get("/api/session").json()["has_saved_portfolio"] is False
        assert check_b.get("/api/session").json()["selection"] == ["BBB4", "CCC3"]
        assert check_b.get("/api/session").json()["has_saved_portfolio"] is True


def test_expired_session_token_mints_new_owner_without_leaking_old_portfolio(durable_app):
    with TestClient(durable_app["app"]) as browser:
        assert _select_and_analyze(browser, ["AAA3", "BBB4"]).status_code == 200
        old_token = browser.cookies.get(state.SESSION_COOKIE)

    # Expire all browser sessions in SQLite and clear in-memory state.
    with db._conn() as conn:
        conn.execute("UPDATE browser_sessions SET expires_at = ?", (time.time() - 10,))
    state._states.clear()

    with TestClient(durable_app["app"]) as returning:
        returning.cookies.set(state.SESSION_COOKIE, old_token)
        session = returning.get("/api/session")
        assert session.status_code == 200
        body = session.json()
        assert body["selection"] == []
        assert body["has_saved_portfolio"] is False
        new_token = session.cookies.get(state.SESSION_COOKIE)
        assert new_token and new_token != old_token
