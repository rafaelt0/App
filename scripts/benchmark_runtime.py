"""Deterministic runtime benchmarks for portfolio, simulation, news, income and screener.

Runs entirely against local synthetic data (no live providers). Each scenario
reports median/min/max over repeated samples and accepts a subset of scenario
names on the command line:

    PYTHONPATH=. python scripts/benchmark_runtime.py [sim] [portfolio] [income] [news] [screener]
"""
import datetime as dt
import json
import statistics
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

RESULTS = {}


def timed(fn, warmups=1, samples=3):
    for _ in range(warmups):
        fn()
    values = []
    for _ in range(samples):
        started = time.perf_counter()
        fn()
        values.append((time.perf_counter() - started) * 1000)
    return {"median_ms": round(statistics.median(values), 1),
            "min_ms": round(min(values), 1), "max_ms": round(max(values), 1),
            "samples_ms": [round(value, 1) for value in values]}


def bench_simulation():
    from backend.simulation import SimulationRequest, compute_simulation
    from backend.state import PortfolioSnapshot

    n, days = 8, 730
    x = np.arange(days)
    tickers = [f"A{i:03d}.SA" for i in range(n)]
    returns = pd.DataFrame(
        {t: .0005 + .01 * np.sin(x / 3 + i) for i, t in enumerate(tickers)},
        index=pd.bdate_range(end=dt.date.today() - dt.timedelta(days=1), periods=days),
    )
    snap = PortfolioSnapshot(
        id="p", revision=0, tickers=[f"A{i:03d}" for i in range(n)],
        weights={f"A{i:03d}": 1 / n for i in range(n)}, mode="x",
        returns=returns, prices=pd.DataFrame(), lookback_days=730, result={},
    )
    params = SimulationRequest(revision=0, portfolio_id="p", simulations=3000, years=10)
    calculated = compute_simulation(snap, params, today=dt.date(2026, 1, 1))
    stats = timed(lambda: compute_simulation(snap, params, today=dt.date(2026, 1, 1)), warmups=1, samples=5)
    stats["payload_bytes"] = len(json.dumps(calculated.result, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    RESULTS["simulation"] = stats


def make_market(n=20, days=730):
    dates = pd.bdate_range(end=pd.Timestamp(dt.date.today()) - pd.Timedelta(days=1), periods=days + 1)
    x = np.arange(days)
    tickers = [f"A{i:03d}.SA" for i in range(n)]
    daily = pd.DataFrame(
        {t: .0005 + .0002 * j + .015 * np.sin(x * (.13 + .01 * j) + j) for j, t in enumerate(tickers)},
        index=dates[1:],
    )
    prices = pd.concat([
        pd.DataFrame([[100.0] * n], columns=tickers, index=dates[:1]),
        (1 + daily).cumprod() * 100,
    ])
    xb = np.arange(days)
    br = pd.Series(.0006 + .006 * np.sin(xb * .19), index=dates[1:])
    benchmark = pd.concat([pd.Series([1000.], index=dates[:1]), (1 + br).cumprod() * 1000])
    raw_quotes = pd.DataFrame({t: [37.0 + j] for j, t in enumerate(tickers)}, index=dates[-1:])
    return tickers, prices, benchmark, raw_quotes


def bench_portfolio():
    from backend import portfolio as api
    from backend.state import SessionState

    tickers, prices, benchmark, raw_quotes = make_market(20, 730)
    listed = pd.DataFrame({"Ticker": [t[:-3] for t in tickers]})
    originals = {}
    def patch(name, value):
        originals[name] = getattr(api, name)
        setattr(api, name, value)
    patch("get_listed_stocks", lambda: listed)
    patch("get_portfolio_prices", lambda tk, start: prices.loc[:, list(tk)])
    patch("get_portfolio_trade_prices", lambda tk: raw_quotes.loc[:, list(tk)])
    patch("get_benchmark_prices", lambda start: benchmark)
    patch("get_selic_rate", lambda: .0001)
    patch("get_cdi_daily_rates", lambda start: pd.Series(.0001, index=prices.index))
    original_save = api.db.portfolio_save
    api.db.portfolio_save = lambda uid, tickers, weights: True
    try:
        for strategy in ("min_volatility", "markowitz", "hrp", "manual"):
            def run(strategy=strategy):
                ctx = SessionState(uid=f"owner-{strategy}", selection=[t[:-3] for t in tickers])
                payload_kwargs = {"tickers": [t[:-3] for t in tickers], "revision": 0, "strategy": strategy}
                if strategy == "manual":
                    payload_kwargs["manual_shares"] = {t[:-3]: 10 for t in tickers}
                payload = api.AnalyzeRequest(**payload_kwargs)
                req = SimpleNamespace(state=SimpleNamespace(session=ctx))
                return api.analyze(payload, req)
            RESULTS[f"portfolio_{strategy}"] = timed(run, warmups=1, samples=5)
        from utils import portfolio_charts
        times = []
        for _ in range(3):
            portfolio_charts._compute_frontier_data.clear()
            started = time.perf_counter()
            ctx = SessionState(uid="cold", selection=[t[:-3] for t in tickers])
            payload = api.AnalyzeRequest(tickers=[t[:-3] for t in tickers], revision=0, strategy="markowitz")
            req = SimpleNamespace(state=SimpleNamespace(session=ctx))
            api.analyze(payload, req)
            times.append((time.perf_counter() - started) * 1000)
        RESULTS["portfolio_markowitz_cold_frontier"] = {
            "median_ms": round(statistics.median(times), 1),
            "min_ms": round(min(times), 1), "max_ms": round(max(times), 1),
            "samples_ms": [round(value, 1) for value in times],
        }
    finally:
        for name, value in originals.items():
            setattr(api, name, value)
        api.db.portfolio_save = original_save


def bench_income():
    from utils import income as engine

    tickers = [f"A{i:03d}" for i in range(20)]
    originals = {}
    def patch(name, value):
        originals[name] = getattr(engine, name)
        setattr(engine, name, value)
    def history(ticker, start_date):
        time.sleep(.05)
        return {
            "ticker": ticker, "symbol": ticker, "currency": "BRL", "status": "ok",
            "income_mode": "dividends",
            "dividends_brl": pd.Series([1.0], index=[pd.Timestamp("2025-09-15")], dtype=float),
            "source": "stub", "note": None,
        }
    def price(ticker):
        time.sleep(.05)
        return {"ticker": ticker, "status": "ok", "price_brl": 100.0, "price_date": "2026-06-12",
                "currency": "BRL", "source": "stub", "note": None}
    patch("get_asset_dividend_history", history)
    patch("get_asset_price_brl", price)
    patch("get_selic_rate", lambda: (1 + .1375) ** (1 / 252) - 1)
    try:
        weights = {ticker: 1 / len(tickers) for ticker in tickers}
        run = lambda: engine.build_income_calendar(tickers, weights, 100_000, today=dt.date(2026, 6, 15))
        RESULTS["income_20_assets"] = timed(run, warmups=0, samples=3)
    finally:
        for name, value in originals.items():
            setattr(engine, name, value)


def bench_news():
    from utils import news

    now = dt.datetime(2026, 12, 15, tzinfo=dt.timezone.utc)
    tickers = ["PETR4", "VALE3", "ITUB4", "BBDC4", "ABEV3", "WEGE3", "B3SA3", "RENT3", "SUZB3", "ELET3",
               "BBAS3", "PRIO3", "GGBR4", "LREN3", "RADL3", "RAIZ4", "BPAC11", "EGIE3", "CSAN3", "VIVT3"]
    def run(rep):
        items_by = {
            t: [
                {"title": f"{t} eleva preço-alvo após resultado {rep}-{i}",
                 "link": f"https://news.google.com/rss/articles/{t}_{rep}_{i}",
                 "provider": "InfoMoney", "published": now - dt.timedelta(hours=i),
                 "date": now - dt.timedelta(hours=i), "summary": f"Resumo sobre {t} {i}.", "tickers": [t]}
                for i in range(100)
            ]
            for t in tickers
        }
        for fn in (getattr(news, "_cached_event_evidence", None), getattr(news, "_article_url_key_cached", None),
                   getattr(news, "_article_title_key_cached", None), getattr(news, "_fold_text_cached", None)):
            if fn is not None and hasattr(fn, "cache_clear"):
                fn.cache_clear()
        return news.sample_portfolio_news(items_by, now)
    values = []
    result = None
    for rep in range(5):
        started = time.perf_counter()
        result = run(rep)
        values.append((time.perf_counter() - started) * 1000)
    RESULTS["news_sample_2000_cold"] = {
        "median_ms": round(statistics.median(values), 1),
        "min_ms": round(min(values), 1), "max_ms": round(max(values), 1),
        "samples_ms": [round(value, 1) for value in values],
    }
    RESULTS["news_sample_articles"] = len(result.articles)


def bench_screener():
    from backend.screener import Query, screen

    n = 900
    rng = np.random.default_rng(0)
    idx = [f"T{i:04d}3" for i in range(n)]
    raw = pd.DataFrame({
        "Cotação": rng.uniform(1, 100, n), "P/L": rng.normal(15, 20, n), "P/VP": rng.uniform(.2, 10, n),
        "PSR": rng.uniform(.1, 20, n), "Div.Yield": rng.uniform(0, .2, n), "P/Ativo": rng.uniform(0, 5, n),
        "P/Cap.Giro": rng.uniform(0, 20, n), "P/EBIT": rng.uniform(0, 30, n), "P/Ativ Circ.Liq": rng.uniform(-5, 20, n),
        "EV/EBIT": rng.uniform(0, 40, n), "EV/EBITDA": rng.uniform(0, 30, n), "Mrg Ebit": rng.uniform(0, .5, n),
        "Mrg. Líq.": rng.uniform(-.2, .4, n), "ROIC": rng.uniform(0, .4, n), "ROE": rng.uniform(-.2, .5, n),
        "Liq. Corr.": rng.uniform(.2, 5, n), "Liq.2meses": rng.uniform(0, 1e9, n),
        "Patrim. Líq": rng.uniform(1e8, 1e11, n), "Dív.Líq/ Patrim.": rng.uniform(-1, 5, n),
        "Cresc. Rec.5a": rng.uniform(-.2, .5, n), "Setor": rng.choice(list("ABCDE"), n),
    }, index=idx)
    body = Query(criteria={"pl_min": 0, "pl_min_exclusive": True, "pl_max": 15, "roe_min": .12, "liq2m_min": 1e6},
                 sort={"field": "liq2m", "direction": "desc"}, asset_class="b3")
    RESULTS["screener_900_raw"] = timed(lambda: screen(raw, body), warmups=1, samples=5)


if __name__ == "__main__":
    for name, fn in (("sim", bench_simulation), ("portfolio", bench_portfolio), ("income", bench_income),
                     ("news", bench_news), ("screener", bench_screener)):
        if len(sys.argv) == 1 or name in sys.argv[1:]:
            fn()
    print(json.dumps(RESULTS, indent=2, ensure_ascii=False))
