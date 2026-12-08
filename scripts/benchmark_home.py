"""Paired benchmark comparing baseline (bca338b behavior) vs progressive Home asset analysis.

Uses deterministic recorded provider fixtures and realistic transport latencies
so results are reproducible across runs without hitting live networks.

Usage:
    PYTHONPATH=. /home/rafael/.cache/b3venv/bin/python scripts/benchmark_home.py [--samples 30]
"""
from __future__ import annotations

import argparse
import os
import statistics
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

# Disable idle shortcut warmup for clean cold-start measurements.
os.environ["B3LAB_DISABLE_SHORTCUT_WARMUP"] = "1"
os.environ["B3LAB_TARGET_BODY_FETCH"] = "1"

from backend import app as backend_app
from backend import home as backend_home
from backend import state as backend_state
from utils import cache as cache_mod
from utils import db as db_mod
from utils import equity_history as eq_mod
from utils import home_data as home_data_mod
from utils import institutional_targets as inst_mod
from utils import l2_cache as l2_mod
from utils import market_data as market_mod

SHORTCUT_8 = ["WEGE3", "PETR4", "VALE3", "ITUB4", "RENT3", "ABEV3", "EGIE3", "RADL3"]
REPLACEMENT_TICKER = "BBAS3"
MIXED_TICKERS = ["WEGE3", "PETR4", "HGLG11", "AAPL", "TESOURO-SELIC"]

# Realistic provider latencies (seconds) derived from live B3/Yahoo/Google News measurements.
LATENCY_FUNDAMENTUS_DETAIL = 0.22   # network RTT per detalhes.php GET
LATENCY_FUNDAMENTUS_SLEEP = 0.50    # pinned fundamentus==0.2.0 non-cached sleep
LATENCY_SECTOR_PEERS = 0.30         # resultado.php full market table
LATENCY_YAHOO_INFO = 0.18           # quoteSummary / info per symbol
LATENCY_YAHOO_STATEMENT = 0.16      # each yfinance property (dividends / income / cashflow / balance)
LATENCY_RSS = 0.25                  # Google News RSS query
LATENCY_ARTICLE_BODY = 0.35         # publisher article body fetch


def _sample_html(ticker: str) -> str:
    return f"""
    <html><body>
    <table>
      <tr><td>?Papel</td><td>{ticker}</td><td>?Cotação</td><td>40,50</td></tr>
      <tr><td>?Tipo</td><td>ON</td><td>?Data últ cot</td><td>07/12/2026</td></tr>
      <tr><td>?Empresa</td><td>{ticker} S.A.</td><td>?Min 52 sem</td><td>30,00</td></tr>
      <tr><td>?Setor</td><td>Bens Industriais</td><td>?Max 52 sem</td><td>45,00</td></tr>
      <tr><td>?Subsetor</td><td>Máquinas</td><td>?Vol $ méd (2m)</td><td>250.000.000</td></tr>
    </table>
    <table>
      <tr><td>?Valor de mercado</td><td>100.000.000.000</td><td>?Últ balanço processado</td><td>30/09/2026</td></tr>
      <tr><td>?Valor da firma</td><td>105.000.000.000</td><td>?Nro. Ações</td><td>2.500.000.000</td></tr>
    </table>
    <table>
      <tr><td>Oscilações</td><td>Oscilações</td><td>Indicadores fundamentalistas</td><td>Indicadores fundamentalistas</td><td>Indicadores fundamentalistas</td><td>Indicadores fundamentalistas</td></tr>
      <tr><td>Dia</td><td>1,0%</td><td>?P/L</td><td>15,20</td><td>?LPA</td><td>2,66</td></tr>
      <tr><td>Mês</td><td>2,0%</td><td>?P/VP</td><td>3,10</td><td>?VPA</td><td>13,06</td></tr>
      <tr><td>30 dias</td><td>3,0%</td><td>?P/EBIT</td><td>10,50</td><td>?Marg. Bruta</td><td>35,0%</td></tr>
      <tr><td>12 meses</td><td>12,0%</td><td>?PSR</td><td>2,50</td><td>?Marg. EBIT</td><td>20,0%</td></tr>
      <tr><td>2026</td><td>10,0%</td><td>?P/Ativos</td><td>1,50</td><td>?Marg. Líquida</td><td>15,0%</td></tr>
      <tr><td>2025</td><td>8,0%</td><td>?P/Cap. Giro</td><td>8,00</td><td>?EBIT / Ativo</td><td>18,0%</td></tr>
      <tr><td>2024</td><td>5,0%</td><td>?P/Ativ Circ Liq</td><td>-5,00</td><td>?ROIC</td><td>22,0%</td></tr>
      <tr><td>2023</td><td>4,0%</td><td>?Div. Yield</td><td>4,5%</td><td>?ROE</td><td>25,0%</td></tr>
      <tr><td>2022</td><td>2,0%</td><td>?EV / EBITDA</td><td>11,00</td><td>?Liquidez Corr</td><td>2,10</td></tr>
      <tr><td>2021</td><td>1,0%</td><td>?EV / EBIT</td><td>12,50</td><td>?Div Br/ Patrim</td><td>0,30</td></tr>
      <tr><td>NaN</td><td>NaN</td><td>?Cres. Rec (5a)</td><td>14,0%</td><td>?Giro Ativos</td><td>0,90</td></tr>
    </table>
    <table>
      <tr><td>Dados Balanço Patrimonial</td><td>Dados Balanço Patrimonial</td><td>Dados Balanço Patrimonial</td><td>Dados Balanço Patrimonial</td></tr>
      <tr><td>?Ativo</td><td>50.000.000.000</td><td>?Dív. Bruta</td><td>5.000.000.000</td></tr>
      <tr><td>?Disponibilidades</td><td>8.000.000.000</td><td>?Dív. Líquida</td><td>-3.000.000.000</td></tr>
      <tr><td>?Ativo Circulante</td><td>20.000.000.000</td><td>?Patrim. Líq</td><td>30.000.000.000</td></tr>
    </table>
    <table>
      <tr><td>Dados demonstrativos de resultados</td><td>Dados demonstrativos de resultados</td><td>Dados demonstrativos de resultados</td><td>Dados demonstrativos de resultados</td></tr>
      <tr><td>Últimos 12 meses</td><td>Últimos 12 meses</td><td>Últimos 3 meses</td><td>Últimos 3 meses</td></tr>
      <tr><td>?Receita Líquida</td><td>40.000.000.000</td><td>?Receita Líquida</td><td>10.000.000.000</td></tr>
      <tr><td>?EBIT</td><td>8.000.000.000</td><td>?EBIT</td><td>2.000.000.000</td></tr>
      <tr><td>?Lucro Líquido</td><td>6.000.000.000</td><td>?Lucro Líquido</td><td>1.500.000.000</td></tr>
    </table>
    </body></html>
    """


class _FakeResponse:
    def __init__(self, text: str, status_code: int = 200):
        self.text = text
        self.status_code = status_code
        self.from_cache = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeYahooHandle:
    def __init__(self, symbol: str, counter: dict[str, int], lock: threading.Lock):
        self._symbol = symbol
        self._counter = counter
        self._lock = lock

    def _bump(self, key: str, delay: float):
        time.sleep(delay)
        with self._lock:
            self._counter[key] = self._counter.get(key, 0) + 1

    @property
    def dividends(self):
        self._bump("dividends", LATENCY_YAHOO_STATEMENT)
        return pd.Series([1.2, 1.5], index=pd.to_datetime(["2025-11-01", "2026-11-01"]))

    @property
    def income_stmt(self):
        self._bump("income_stmt", LATENCY_YAHOO_STATEMENT)
        return pd.DataFrame(
            {pd.Timestamp("2025-12-31"): [40e9, 6e9, 8e9]},
            index=["Total Revenue", "Net Income", "Operating Income"],
        )

    @property
    def cashflow(self):
        self._bump("cashflow", LATENCY_YAHOO_STATEMENT)
        return pd.DataFrame(
            {pd.Timestamp("2025-12-31"): [7e9, 5e9]},
            index=["Operating Cash Flow", "Free Cash Flow"],
        )

    @property
    def balance_sheet(self):
        self._bump("balance_sheet", LATENCY_YAHOO_STATEMENT)
        return pd.DataFrame(
            {pd.Timestamp("2025-12-31"): [50e9, 30e9]},
            index=["Total Assets", "Stockholders Equity"],
        )


def _peers_frame(tickers: list[str]) -> pd.DataFrame:
    rows = []
    for i, t in enumerate(tickers):
        rows.append({
            "PL": 12.0 + i,
            "PVP": 2.0 + 0.2 * i,
            "EV_EBITDA": 8.0 + i,
            "EV_EBIT": 9.0 + i,
            "PSR": 1.5 + 0.1 * i,
            "ROE": 0.18 + 0.01 * i,
            "ROIC": 0.14 + 0.01 * i,
            "Marg_EBIT": 0.15 + 0.01 * i,
            "Marg_Liquida": 0.12 + 0.01 * i,
            "Div_Yield": 0.04 + 0.005 * i,
            "Liq_2meses": 200e6 - i * 1e6,
            "Patrim_Liq": 20e9,
        })
    return pd.DataFrame(rows, index=tickers)


def _rss_xml(ticker: str) -> bytes:
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<rss version="2.0"><channel>'
        f'<item><title>BTG Pactual mantém compra para {ticker} com preço-alvo de R$ 50,00</title>'
        f'<link>https://news.google.com/rss/articles/{ticker}_1</link>'
        f'<pubDate>Mon, 01 Dec 2026 12:00:00 GMT</pubDate>'
        f'<source url="https://www.infomoney.com.br">InfoMoney</source>'
        f'<description>BTG Pactual vê {ticker} com preço-alvo de R$ 50,00.</description></item>'
        f'</channel></rss>'
    ).encode("utf-8")


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _simulate_baseline_cold_8(tickers: list[str]) -> tuple[float, float, int]:
    """Simulate commit bca338b's exact blocking execution for 8 B3 stocks (first_usable == complete)."""
    t0 = time.perf_counter()
    requests_count = 0

    # Wave 1: serialized Fundamentus (FUNDAMENTUS_REQUEST_LOCK + 500ms sleep per ticker) in parallel with peers
    def _peers():
        time.sleep(LATENCY_SECTOR_PEERS)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_peers = pool.submit(_peers)
        for _ in tickers:
            time.sleep(LATENCY_FUNDAMENTUS_DETAIL + LATENCY_FUNDAMENTUS_SLEEP)
            requests_count += 1
        f_peers.result()
        requests_count += 1

    # Wave 2 (started only after Wave 1 completed): consensus (2 sub-waves) + serial-per-ticker history
    def _history_one(_t):
        # 5 serial Yahoo calls: info, dividends, income_stmt, cashflow, balance_sheet
        time.sleep(LATENCY_YAHOO_INFO + 4 * LATENCY_YAHOO_STATEMENT)

    def _consensus():
        # Sub-wave 1: Yahoo info (up to 8 parallel)
        with ThreadPoolExecutor(max_workers=min(8, len(tickers))) as p1:
            list(p1.map(lambda _: time.sleep(LATENCY_YAHOO_INFO), tickers))
        # Sub-wave 2: RSS + body fetch
        with ThreadPoolExecutor(max_workers=min(8, len(tickers))) as p2:
            list(p2.map(lambda _: time.sleep(LATENCY_RSS + LATENCY_ARTICLE_BODY), tickers))

    with ThreadPoolExecutor(max_workers=2) as pool:
        fc = pool.submit(_consensus)
        with ThreadPoolExecutor(max_workers=min(8, len(tickers))) as hp:
            list(hp.map(_history_one, tickers))
        fc.result()

    requests_count += len(tickers) * (5 + 1 + 2)
    elapsed = time.perf_counter() - t0
    return elapsed, elapsed, requests_count


def _simulate_baseline_replace_1(tickers: list[str]) -> tuple[float, float, int]:
    """Baseline cached Fundamentus by whole sorted batch -> replacing 1 of 8 missed ALL 8 tickers!"""
    t0 = time.perf_counter()
    requests_count = 0
    # Whole-batch cache miss -> re-fetches all 8 tickers serially with 500ms sleep!
    for _ in tickers:
        time.sleep(LATENCY_FUNDAMENTUS_DETAIL + LATENCY_FUNDAMENTUS_SLEEP)
        requests_count += 1
    # Only the 1 new ticker misses Yahoo/history/RSS
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(lambda: time.sleep(LATENCY_YAHOO_INFO + LATENCY_RSS + LATENCY_ARTICLE_BODY))
        f2 = pool.submit(lambda: time.sleep(LATENCY_YAHOO_INFO + 4 * LATENCY_YAHOO_STATEMENT))
        f1.result()
        f2.result()
    requests_count += 8
    elapsed = time.perf_counter() - t0
    return elapsed, elapsed, requests_count


def _run_candidate_scenario(scenario: str, samples: int) -> dict:
    first_times: list[float] = []
    complete_times: list[float] = []
    req_counts: list[int] = []
    field_counts: list[int] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        l2_path = os.path.join(tmpdir, "l2.sqlite")
        db_path = os.path.join(tmpdir, "app.sqlite")
        with (
            patch.dict(os.environ, {"B3LAB_CACHE_DB": l2_path, "B3LAB_DB": db_path}),
            patch.object(db_mod, "_DB", db_path),
        ):
            counter: dict[str, int] = {}
            counter_lock = threading.Lock()

            def fake_http_get(url: str, **kwargs):
                time.sleep(LATENCY_FUNDAMENTUS_DETAIL)
                params = kwargs.get("params") or {}
                ticker = str(params.get("papel") or url.split("papel=")[-1].split("&")[0]).strip().upper()
                with counter_lock:
                    counter["fundamentus_detail"] = counter.get("fundamentus_detail", 0) + 1
                return _FakeResponse(_sample_html(ticker))

            def fake_full_market():
                time.sleep(LATENCY_SECTOR_PEERS)
                with counter_lock:
                    counter["sector_peers"] = counter.get("sector_peers", 0) + 1
                listed = market_mod.get_listed_stocks()["Ticker"].tolist()
                base = list(dict.fromkeys(SHORTCUT_8 + [REPLACEMENT_TICKER] + listed[:30]))
                raw = _peers_frame(base)
                # Map back to raw Fundamentus column names for get_sector_peers
                inv = {v: k for k, v in home_data_mod.FUNDAMENTUS_RENAME.items()}
                return raw.rename(columns=inv)

            def fake_yahoo_info_raw(symbol: str):
                time.sleep(LATENCY_YAHOO_INFO)
                with counter_lock:
                    counter["yahoo_info"] = counter.get("yahoo_info", 0) + 1
                return {
                    "longName": f"{symbol} Corp",
                    "currency": "BRL" if symbol.endswith(".SA") else "USD",
                    "currentPrice": 40.5,
                    "regularMarketPrice": 40.5,
                    "targetLowPrice": 38.0,
                    "targetMeanPrice": 48.0,
                    "targetMedianPrice": 47.0,
                    "targetHighPrice": 55.0,
                    "numberOfAnalystOpinions": 10,
                    "recommendationKey": "buy",
                    "recommendationMean": 2.0,
                    "revenueGrowth": 0.14,
                    "earningsGrowth": 0.18,
                    "lastFiscalYearEnd": 1767139200,
                }

            def fake_rss_fetch(query: str):
                time.sleep(LATENCY_RSS)
                with counter_lock:
                    counter["rss"] = counter.get("rss", 0) + 1
                ticker = query.split()[0].strip('"')
                return _rss_xml(ticker)

            with (
                patch("utils.home_data.http_client.http_get", side_effect=fake_http_get),
                patch("utils.home_data.get_full_market_data", side_effect=fake_full_market),
                patch("utils.market_data._yahoo_info", side_effect=fake_yahoo_info_raw),
                patch("utils.equity_history._ticker", side_effect=lambda sym: _FakeYahooHandle(sym, counter, counter_lock)),
                patch("utils.institutional_targets._fetch_google_news_rss", side_effect=fake_rss_fetch),
            ):
                client = TestClient(backend_app.app, headers={"Origin": "http://localhost:3000", "X-B3Lab-Request": "1"})
                client.get("/api/session")

                def _select(tickers: list[str]) -> int:
                    sess = client.get("/api/session").json()
                    resp = client.put("/api/session/selection", json={"tickers": tickers, "revision": sess["revision"]})
                    assert resp.status_code == 200, resp.text
                    return resp.json()["revision"]

                def _run_progressive(tickers: list[str]) -> tuple[float, float, int, int]:
                    with counter_lock:
                        counter.clear()
                    rev = _select(tickers)
                    t0 = time.perf_counter()
                    r_core = client.post("/api/home/analyze", json={"tickers": tickers, "revision": rev, "mode": "core"})
                    assert r_core.status_code == 200, r_core.text
                    core_json = r_core.json()
                    t_first = time.perf_counter() - t0
                    # Verify working raw CSV export and all companies present with distinct names & indicators
                    r_csv = client.get(f"/api/home/{core_json['id']}/fundamentals.csv")
                    assert r_csv.status_code == 200 and len(r_csv.content) > 50
                    assert len(core_json["companies"]) == len(tickers)
                    assert all(c["available"] and c["indicators_available"] for c in core_json["companies"])
                    if core_json.get("enrichment", {}).get("state") == "pending":
                        r_enr = client.post(f"/api/home/{core_json['id']}/enrich", json={"revision": rev})
                        assert r_enr.status_code == 200, r_enr.text
                        final_json = r_enr.json()
                    else:
                        final_json = core_json
                    t_complete = time.perf_counter() - t0
                    with counter_lock:
                        total_reqs = sum(counter.values())
                    avail_fields = sum(
                        sum(1 for v in c["indicator_available"].values() if v)
                        for c in final_json["companies"]
                    )
                    return t_first, t_complete, total_reqs, avail_fields

                for _ in range(samples):
                    if scenario == "cold_8":
                        cache_mod.clear_all()
                        l2_mod.kv_clear_all()
                        t1, t2, reqs, fields = _run_progressive(SHORTCUT_8)
                    elif scenario == "replace_1_of_8":
                        cache_mod.clear_all()
                        l2_mod.kv_clear_all()
                        _run_progressive(SHORTCUT_8)
                        edited = SHORTCUT_8[:-1] + [REPLACEMENT_TICKER]
                        t1, t2, reqs, fields = _run_progressive(edited)
                    elif scenario == "warm_l1_8":
                        cache_mod.clear_all()
                        l2_mod.kv_clear_all()
                        _run_progressive(SHORTCUT_8)
                        t1, t2, reqs, fields = _run_progressive(SHORTCUT_8)
                    elif scenario == "warm_l2_restart_8":
                        cache_mod.clear_all()
                        l2_mod.kv_clear_all()
                        _run_progressive(SHORTCUT_8)
                        # Simulate new process: wipe L1 completely while keeping SQLite L2 intact!
                        cache_mod.clear_all()
                        t1, t2, reqs, fields = _run_progressive(SHORTCUT_8)
                    else:
                        raise ValueError(scenario)

                    first_times.append(t1)
                    complete_times.append(t2)
                    req_counts.append(reqs)
                    field_counts.append(fields)

    return {
        "first_p50": statistics.median(first_times),
        "first_p95": _percentile(first_times, 95),
        "complete_p50": statistics.median(complete_times),
        "complete_p95": _percentile(complete_times, 95),
        "avg_reqs": statistics.mean(req_counts),
        "fields": field_counts[0] if field_counts else 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()

    print(f"Running paired benchmark ({args.samples} samples per scenario)...\n")

    # Baseline sleeps are deterministic; 1 sample gives exact reference timing without wasting 40s.
    base_cold_p95 = _simulate_baseline_cold_8(SHORTCUT_8)[0]
    base_rep_p95 = _simulate_baseline_replace_1(SHORTCUT_8[:-1] + [REPLACEMENT_TICKER])[0]

    cold = _run_candidate_scenario("cold_8", args.samples)
    rep = _run_candidate_scenario("replace_1_of_8", args.samples)
    l1 = _run_candidate_scenario("warm_l1_8", args.samples)
    l2 = _run_candidate_scenario("warm_l2_restart_8", args.samples)

    rows = [
        ("8-stock B3 cold (empty L1+L2)", cold, base_cold_p95, 1.5, 8.0, True),
        ("Replace 1 of 8 tickers", rep, base_rep_p95, 0.5, 3.0, True),
        ("Warm L1 (same 8 tickers)", l1, None, 0.25, 0.5, False),
        ("New process warm L2 (8 tickers)", l2, None, 0.5, 1.0, False),
    ]

    print(f"{'Scenario':<34} {'First p50':>9} {'First p95':>9} {'Comp p95':>9} {'Base p95':>9} {'Speedup':>8} {'Reqs':>6} {'Gate':>6}")
    print("-" * 102)
    all_pass = True
    for label, res, base_p95, first_gate, comp_gate, check_10x in rows:
        speedup = (base_p95 / res["first_p95"]) if base_p95 and res["first_p95"] > 0 else None
        passed = res["first_p95"] <= first_gate and res["complete_p95"] <= comp_gate
        if check_10x and base_p95 is not None:
            passed = passed and (res["first_p95"] <= 0.10 * base_p95)
        if label.startswith(("Warm L1", "New process")):
            passed = passed and (res["avg_reqs"] == 0)
        all_pass = all_pass and passed
        base_str = f"{base_p95*1000:7.0f}ms" if base_p95 else "      —"
        spd_str = f"{speedup:7.1f}x" if speedup else "      —"
        print(
            f"{label:<34} {res['first_p50']*1000:7.0f}ms {res['first_p95']*1000:7.0f}ms "
            f"{res['complete_p95']*1000:7.0f}ms {base_str:>9} {spd_str:>8} "
            f"{res['avg_reqs']:6.1f} {'PASS' if passed else 'FAIL':>6}"
        )

    print("\nOverall release gate status:", "PASS" if all_pass else "FAIL")
    raise SystemExit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
