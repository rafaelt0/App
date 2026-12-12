import contextlib
import threading
import time
from types import SimpleNamespace

import pandas as pd
import pytest

from utils import market_data
from utils.market_data import (
    _normalize_listed_stocks,
    clean_numeric_column,
    compute_target_upside,
    get_listed_stocks,
)


def test_listed_stock_universe_has_required_schema_and_unique_tickers():
    frame = get_listed_stocks()

    assert {"Ticker", "Setor", "Empresa", "RazaoSocial"}.issubset(frame.columns)
    assert len(frame) == 332
    assert frame["Empresa"].str.strip().ne("").sum() == 332
    assert frame["RazaoSocial"].str.strip().ne("").sum() == 332
    assert frame["Ticker"].is_unique
    assert frame["Ticker"].notna().all()
    assert (frame["Ticker"] == frame["Ticker"].str.upper()).all()


def test_normalize_listed_stocks_rejects_missing_schema():
    try:
        _normalize_listed_stocks(pd.DataFrame({"Ticker": ["PETR4"]}))
    except ValueError as exc:
        assert "Setor" in str(exc)
    else:
        raise AssertionError("missing Setor column should raise ValueError")


def test_normalize_listed_stocks_rejects_empty_frame():
    try:
        _normalize_listed_stocks(pd.DataFrame(columns=["Ticker", "Setor"]))
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("empty stock universe should raise ValueError")


def test_normalize_listed_stocks_rejects_invalid_tickers():
    frame = pd.DataFrame({"Ticker": ["", "nan"], "Setor": ["A", "B"]})
    try:
        _normalize_listed_stocks(frame)
    except ValueError as exc:
        assert "valid tickers" in str(exc)
    else:
        raise AssertionError("invalid tickers should raise ValueError")


def test_clean_numeric_column_parses_brazilian_decimals():
    values = clean_numeric_column(pd.Series(["1,25%", "-3,5", "—"]))

    assert values.iloc[0] == 1.25
    assert values.iloc[1] == -3.5
    assert pd.isna(values.iloc[2])


def test_compute_target_upside_returns_percentage_gain_or_loss():
    assert compute_target_upside(100, 125) == 25
    assert round(compute_target_upside(100, 80), 8) == -20


def test_compute_target_upside_rejects_invalid_prices():
    assert compute_target_upside(0, 125) is None
    assert compute_target_upside(100, float("nan")) is None
    assert compute_target_upside(None, 125) is None


def test_yahoo_bulk_quotes_keep_correct_symbols_and_native_units(monkeypatch):
    def row(symbol, currency, stamp, price, provider_symbol=None):
        return {"symbol": symbol, "response": [{"meta": {"symbol": provider_symbol or symbol, "currency": currency,
                "regularMarketTime": stamp, "regularMarketPrice": price, "exchangeTimezoneName": "America/Sao_Paulo"}}]}

    def fetch(url, *, params, **kwargs):
        assert params["symbols"] == "BRL=X,BTC-USD,INVALID,STALE"
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"spark": {"result": [
            row("BTC-USD", "USD", 1795120200, 100_000),
            row("BRL=X", "BRL", 1795120200, 5.5),
            row("INVALID", "USD", 1795120200, 42, provider_symbol="WRONG"),
            row("STALE", "USD", None, 20),
            row("UNREQUESTED", "BRL", 1795120200, 12),
        ]}})

    monkeypatch.setattr(market_data, "_fetch_public_market_data", fetch)
    quotes = market_data.get_yahoo_quotes.__wrapped__(("BTC-USD", "BRL=X", "STALE", "INVALID"))
    assert set(quotes) == {"BTC-USD", "BRL=X"}
    assert quotes["BRL=X"]["currency"] == "BRL" and quotes["BRL=X"]["price"] == 5.5
    assert quotes["BTC-USD"]["last_quote_date"] == "2026-11-19"


def test_yahoo_chart_liquidity_uses_recent_daily_volume(monkeypatch):
    day = 86_400
    latest = 1_795_127_400
    volumes = [90_000, 100, None, 300]
    dividends = {
        "old": {"amount": 2.0, "date": latest - 400 * day},
        "recent": {"amount": 0.25, "date": latest - 20 * day},
        "also": {"amount": 0.75, "date": latest - 200 * day},
    }

    def fetch(url, *, params):
        assert url.endswith("/v8/finance/chart/BRK-B")
        assert params == {"range": "1y", "interval": "1d", "events": "div"}
        return SimpleNamespace(json=lambda: {"chart": {"result": [{
            "meta": {"symbol": "BRK-B", "regularMarketVolume": 900_000},
            "timestamp": [latest - 75 * day, latest - 58 * day, latest - day, latest],
            "indicators": {"quote": [{"volume": volumes}]},
            "events": {"dividends": dividends},
        }]}})

    monkeypatch.setattr(market_data, "_fetch_public_market_data", fetch)
    assert market_data._fetch_public_chart_stats("BRK-B") == ("BRK-B", {"volume": 200, "dividend_rate": 1.0})

    volumes[1] = None
    assert market_data._fetch_public_chart_stats("BRK-B") == ("BRK-B", {"volume": None, "dividend_rate": 1.0})

    dividends.clear()
    assert market_data._fetch_public_chart_stats("BRK-B")[1]["dividend_rate"] == 0.0


def test_fundamentus_fii_feed_keeps_yield_points_and_brl_turnover(monkeypatch):
    content = """<table id="tabelaResultado"><tr><th>Papel</th><th>Segmento</th><th>Cotação</th><th>P/VP</th>
      <th>Dividend Yield</th><th>Liquidez</th></tr><tr><td>HGLG11</td><td>Logística</td><td>140,50</td>
      <td>0,89</td><td>9,90%</td><td>715.027</td></tr></table>""".encode("iso-8859-1")
    monkeypatch.setattr(market_data, "_fetch_public_market_data", lambda *args, **kwargs: SimpleNamespace(
        raise_for_status=lambda: None, content=content))
    table = market_data.get_fii_market_data.__wrapped__()
    assert table.loc["HGLG11"].to_dict() == {"setor": "Logística", "price": 140.5, "pvp": .89, "dy": 9.9, "liq2m": 715_027}
    assert table.attrs["fetched_at"].endswith("+00:00")


def test_full_market_fetch_records_successful_fetch_time(monkeypatch):
    import fundamentus.resultado as resultado
    import utils.market_data as market_data

    raw = pd.DataFrame({"P/L": [10]}, index=["TEST3"])
    monkeypatch.setattr(market_data, "_clear_fundamentus_http_cache", lambda: None)
    monkeypatch.setattr(resultado, "get_resultado_raw", lambda: raw.copy())
    market_data.get_full_market_data.clear()

    fetched = market_data.get_full_market_data()

    assert fetched.attrs["fetched_at"].endswith("+00:00")
    market_data.get_full_market_data.clear()


def test_http_cache_clear_evicts_fundamentus_non_expiring_result(monkeypatch):
    import sys
    import types
    from types import SimpleNamespace

    from utils.market_data import _clear_fundamentus_http_cache

    deleted = []
    response = SimpleNamespace(url="http://www.fundamentus.com.br/resultado.php")
    cache = SimpleNamespace(
        responses={"stale-response": response},
        delete=deleted.append,
    )

    class Session:
        def __enter__(self):
            return SimpleNamespace(cache=cache)

        def __exit__(self, *args):
            return False

    monkeypatch.setitem(
        sys.modules,
        "requests_cache",
        types.SimpleNamespace(CachedSession=lambda name: Session()),
    )

    _clear_fundamentus_http_cache()

    assert deleted == ["stale-response"]


def test_yahoo_downloads_never_run_at_the_same_time(monkeypatch):
    """The cache warm-up and a visitor can ask Yahoo together; yfinance shares one
    process-wide state and corrupts itself when two downloads overlap."""
    in_flight, overlaps = [], []

    def fake_download(symbols, **kwargs):
        in_flight.append(1)
        overlaps.append(len(in_flight))
        time.sleep(0.05)
        in_flight.remove(1)
        return pd.DataFrame()

    def run(ticker):
        with contextlib.suppress(ValueError):
            market_data.get_universe_changes((ticker,))

    market_data.get_universe_changes.clear()
    monkeypatch.setattr(market_data.yf, "download", fake_download)
    workers = [threading.Thread(target=run, args=(f"AAA{index}",)) for index in range(3)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(5)

    assert overlaps == [1, 1, 1]


def test_yahoo_info_does_not_block_behind_download_lock(monkeypatch):
    """Bulk yf.download warmups must never stall single-ticker Yahoo info lookups."""
    market_data.get_yahoo_info.clear()
    monkeypatch.setattr(market_data.yf, "Ticker", lambda symbol: SimpleNamespace(info={"regularMarketPrice": 225.0}))
    done = threading.Event()
    result = {}

    def fetch():
        result["info"] = market_data.get_yahoo_info("AAPL")
        done.set()

    with market_data.YFINANCE_REQUEST_LOCK:
        worker = threading.Thread(target=fetch)
        worker.start()
        assert done.wait(timeout=2.0)
        worker.join(2.0)
    market_data.get_yahoo_info.clear()
    assert result["info"] == {"regularMarketPrice": 225.0}


def test_session_change_uses_the_adjacent_close_and_skips_gaps():
    closes = [142.99, 142.65, 141.8, 140.69, 141.68]
    assert market_data.session_change(closes, 141.68) == pytest.approx(141.68 / 140.69 - 1)
    assert market_data.session_change(closes, 141.70) == pytest.approx(141.70 / 141.68 - 1)
    assert market_data.session_change([10.0, None, 12.0], 12.0) is None
    assert market_data.session_change([10.0, None], 11.0) is None
    assert market_data.session_change([10.0], 10.0) is None
    assert market_data.session_change(None, 10.0) is None


def test_yahoo_info_sets_an_explicit_timeout_without_wrapping_singleton_repeatedly(monkeypatch):
    record = []

    class SharedData:
        def get_raw_json(self, url, params=None, timeout=30):
            record.append(timeout)
            return {"symbol": "AAPL"}

    shared = SharedData()

    class Ticker:
        def __init__(self, symbol):
            self._data = shared

        @property
        def info(self):
            return self._data.get_raw_json("https://query2.finance.yahoo.com/v10/finance/quoteSummary/AAPL", timeout=30)

    monkeypatch.setattr(market_data.yf, "Ticker", Ticker)
    for _ in range(50):
        assert market_data._yahoo_info("AAPL") == {"symbol": "AAPL"}
    assert len(record) == 50 and max(record) <= market_data._YF_INFO_TIMEOUT_SECONDS
    # Unrelated callers sharing the same YfData singleton keep their own timeout.
    shared.get_raw_json("https://query2.finance.yahoo.com/other", timeout=30)
    assert record[-1] == 30


def test_fundamentus_fetch_sets_an_explicit_timeout(monkeypatch):
    import fundamentus.resultado as resultado

    calls = []
    monkeypatch.setattr(resultado, "get_resultado_raw", lambda: resultado.requests.get("http://example.test/resultado.php"))
    monkeypatch.setattr(market_data.requests, "get", lambda url, **kwargs: calls.append(kwargs) or "html")

    assert market_data._resultado_raw() == "html"
    assert calls == [{"timeout": market_data._FUNDAMENTUS_TIMEOUT_SECONDS}]
    assert resultado.requests is market_data.requests, "the scraper module must be restored after the fetch"


def test_spark_batches_use_one_session_per_worker_and_stay_deterministic(monkeypatch):
    symbols = tuple(f"SYM{index}" for index in range(45))
    sessions = []
    barrier = threading.Barrier(3, timeout=5)
    lock = threading.Lock()

    def fetch(url, *, params, session, **kwargs):
        with lock:
            sessions.append(id(session))
        names = params["symbols"].split(",")
        barrier.wait()
        rows = [{"symbol": name, "response": [{"meta": {"symbol": name}}]} for name in names]
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"spark": {"result": rows}})

    monkeypatch.setattr(market_data, "_fetch_public_market_data", fetch)
    batches = list(market_data._spark_batches(symbols, "quotes"))

    assert len(sessions) == 3 and len(set(sessions)) == 3, "each worker owns its own HTTP session"
    assert not barrier.broken, "batches must reach the barrier concurrently"
    expected = [name for offset in range(0, len(symbols), market_data.SPARK_BATCH_SIZE)
                for name in sorted(symbols[offset:offset + market_data.SPARK_BATCH_SIZE])]
    assert [symbol for symbol, _ in batches] == expected, "output order stays deterministic"


def test_yahoo_moves_quote_the_last_session_and_drop_invalid_rows(monkeypatch):
    def row(symbol, price, closes, currency="BRL", hint=2, stamp=1795120200):
        return {"symbol": symbol, "response": [{"meta": {
            "symbol": symbol, "currency": currency, "regularMarketTime": stamp, "regularMarketPrice": price,
            "chartPreviousClose": 1.0, "priceHint": hint, "exchangeTimezoneName": "America/Sao_Paulo",
        }, "indicators": {"quote": [{"close": closes}]}}]}

    def fetch(url, *, params, **kwargs):
        assert params["range"] == "5d" and params["interval"] == "1d"
        assert params["symbols"] == "HGLG11.SA,INVALID"
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"spark": {"result": [
            row("HGLG11.SA", 141.68, [142.99, 140.69, 141.68]),
            row("INVALID", 42, [40, 42], currency="US"),
            row("UNREQUESTED", 9, [8, 9]),
        ]}})

    monkeypatch.setattr(market_data, "_fetch_public_market_data", fetch)
    moves = market_data.get_yahoo_moves.__wrapped__(("HGLG11.SA", "INVALID"))
    assert set(moves) == {"HGLG11.SA"}
    assert moves["HGLG11.SA"]["price"] == 141.68
    assert moves["HGLG11.SA"]["currency"] == "BRL"
    assert moves["HGLG11.SA"]["digits"] == 2
    assert moves["HGLG11.SA"]["change"] == pytest.approx(141.68 / 140.69 - 1)
    assert moves["HGLG11.SA"]["as_of"] == "2026-11-19"


def test_monitor_quotes_keep_market_prices_and_fill_treasury_and_rates(monkeypatch):
    def moves(symbols):
        assert "HGLG11.SA" in symbols and "AAPL" in symbols and "BRL=X" in symbols and "BTC-USD" in symbols
        assert "CDI" not in symbols and "CDB-110CDI" not in symbols and "IPCA+6" not in symbols
        assert "TESOURO-SELIC" not in symbols and "TD-SELIC-2029" not in symbols
        return {
            "HGLG11.SA": {"price": 141.68, "change": 0.007, "currency": "BRL", "digits": 2, "as_of": "2026-11-24", "source": "Yahoo Finance"},
            "AAPL": {"price": 351.03, "change": -0.002, "currency": "USD", "digits": 2, "as_of": "2026-11-24", "source": "Yahoo Finance"},
            "BTC-USD": {"price": 59716.1, "change": 0.01, "currency": "USD", "digits": 2, "as_of": "2026-11-24", "source": "Yahoo Finance"},
        }

    def treasury(tickers):
        assert "TD-SELIC-2029" in tickers and "TD-IPCA-2035" in tickers and "TD-PREFIXADO-2029" in tickers
        return {
            "TD-SELIC-2029": {"price": 20320.65, "change": 20320.65 / 20310.33 - 1, "currency": "BRL", "digits": 2, "as_of": "2026-11-19", "unit": "money", "change_unit": "fraction", "source": "Tesouro Transparente · PU Compra Manhã · Tesouro Selic 01/03/2029"},
            "TD-IPCA-2035": {"price": 2526.53, "change": None, "currency": "BRL", "digits": 2, "as_of": "2026-11-19", "unit": "money", "change_unit": None, "source": "Tesouro Transparente · PU Compra Manhã · Tesouro IPCA+ 15/05/2035"},
            "TD-PREFIXADO-2029": {"price": 746.01, "change": 746.01 / 746.96 - 1, "currency": "BRL", "digits": 2, "as_of": "2026-11-19", "unit": "money", "change_unit": "fraction", "source": "Tesouro Transparente · PU Compra Manhã · Tesouro Prefixado 01/01/2029"},
        }

    monkeypatch.setattr(market_data, "get_yahoo_moves", moves)
    monkeypatch.setattr("utils.treasury_data.treasury_moves", treasury)
    monkeypatch.setattr("utils.fund_data.get_cdi_annual_move", lambda: {
        "price": 14.15, "change": 0.02, "currency": None, "digits": 2, "as_of": "2026-11-19",
        "unit": "percent", "change_unit": "pp", "note": "a.a.",
        "source": "BCB SGS 4389 · taxa ao ano, não é preço de mercado",
    })
    result = market_data.monitor_quotes((
        "HGLG11", "AAPL", "BTC-USD", "USDBRL=X", "CDI", "CDB-110CDI", "IPCA+6",
        "TESOURO-SELIC", "TESOURO-IPCA-2035", "TESOURO-PRE", "NOTREAL",
    ))
    assert result["quotes"]["HGLG11"]["price"] == 141.68
    assert result["quotes"]["HGLG11"]["symbol"] == "HGLG11.SA"
    assert result["quotes"]["AAPL"]["currency"] == "USD"
    assert result["quotes"]["BTC-USD"]["price"] == 59716.1
    assert result["quotes"]["TESOURO-SELIC"]["price"] == 20320.65
    assert result["quotes"]["TESOURO-SELIC"]["price"] != 15850
    assert result["quotes"]["TESOURO-IPCA-2035"]["price"] == 2526.53
    assert result["quotes"]["TESOURO-IPCA-2035"]["change"] is None
    assert result["quotes"]["TESOURO-PRE"]["price"] == 746.01
    assert result["quotes"]["CDI"]["price"] == 14.15
    assert result["quotes"]["CDI"]["change"] == 0.02
    assert result["quotes"]["CDI"]["unit"] == "percent"
    assert "não é preço de mercado" in result["quotes"]["CDI"]["source"]
    assert result["quotes"]["CDB-110CDI"] == {
        "price": 110.0, "change": None, "currency": None, "digits": 0, "as_of": None,
        "unit": "percent", "change_unit": None, "note": "do CDI",
        "source": "Taxa contratada do título · percentual contratado do CDI, não é preço de mercado",
    }
    assert result["quotes"]["IPCA+6"]["price"] == 6
    assert result["quotes"]["IPCA+6"]["note"] == "a.a."
    assert result["quotes"]["IPCA+6"]["change"] is None
    assert result["unquoted"] == []
    assert result["missing"] == ["USDBRL=X", "NOTREAL"]
    placeholders = {15850, 2515, 780, 100, 13.75}
    assert placeholders.isdisjoint(quote["price"] for quote in result["quotes"].values())


def test_yahoo_info_hydrates_from_l2_with_its_real_fetch_time(monkeypatch, tmp_path):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    market_data.get_yahoo_info.clear(include_l2=True)
    calls = []

    def live(symbol):
        calls.append(symbol)
        return {"regularMarketPrice": 225.0}

    monkeypatch.setattr(market_data, "_yahoo_info", live)
    first = market_data.get_yahoo_info("L2INFO")
    fetched_at = market_data.get_yahoo_info.freshness("L2INFO")["fetched_at"]
    market_data.get_yahoo_info.clear()  # L1 only: a new process' empty memory

    def unexpected(symbol):
        raise AssertionError(f"upstream called for {symbol}")

    monkeypatch.setattr(market_data, "_yahoo_info", unexpected)
    second = market_data.get_yahoo_info("L2INFO")

    assert second == first == {"regularMarketPrice": 225.0}
    assert calls == ["L2INFO"]
    assert market_data.get_yahoo_info.freshness("L2INFO")["fetched_at"] == fetched_at
    market_data.get_yahoo_info.clear(include_l2=True)


def test_market_target_hydrates_from_l2_with_its_real_fetch_time(monkeypatch, tmp_path):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    market_data.get_market_target_data.clear(include_l2=True)
    info = {
        "longName": "Petrobras",
        "currency": "BRL",
        "currentPrice": 30.0,
        "targetMeanPrice": 40.0,
        "numberOfAnalystOpinions": 9,
    }
    calls = []
    monkeypatch.setattr(
        market_data,
        "get_yahoo_info",
        lambda symbol: (calls.append(symbol), info.copy())[1],
    )
    first = market_data.get_market_target_data("PETR4")
    fetched_at = market_data.get_market_target_data.freshness("PETR4")["fetched_at"]
    market_data.get_market_target_data.clear()  # L1 only: a new process' empty memory

    def unexpected(symbol):
        raise AssertionError(f"upstream called for {symbol}")

    monkeypatch.setattr(market_data, "get_yahoo_info", unexpected)
    second = market_data.get_market_target_data("PETR4")

    assert second == first
    assert calls == ["PETR4.SA"]
    assert market_data.get_market_target_data.freshness("PETR4")["fetched_at"] == fetched_at
    market_data.get_market_target_data.clear(include_l2=True)


def test_market_target_error_is_not_persisted(monkeypatch, tmp_path):
    monkeypatch.setenv("B3LAB_CACHE_DB", str(tmp_path / "cache.db"))
    market_data.get_market_target_data.clear(include_l2=True)

    def failing(symbol):
        raise RuntimeError("Yahoo offline")

    monkeypatch.setattr(market_data, "get_yahoo_info", failing)

    result = market_data.get_market_target_data("VALE3")

    assert "_error" in result
    assert market_data.get_market_target_data.peek("VALE3") is None
    market_data.get_market_target_data.clear(include_l2=True)


def test_monitor_quotes_leave_a_failed_provider_blank(monkeypatch):
    monkeypatch.setattr(market_data, "get_yahoo_moves", lambda symbols: {
        "IMAB11.SA": {"price": 98.4, "change": 0.001, "currency": "BRL", "digits": 2, "as_of": "2026-11-19", "source": "Yahoo Finance"},
    })
    monkeypatch.setattr("utils.treasury_data.treasury_moves", lambda tickers: (_ for _ in ()).throw(ValueError("Tesouro offline")))
    monkeypatch.setattr("utils.fund_data.get_cdi_annual_move", lambda: None)
    result = market_data.monitor_quotes(("IMAB11", "CDI", "CDB-110CDI", "IPCA+6", "TESOURO-SELIC", "TESOURO-IPCA-2035", "TESOURO-PRE"))
    assert result["quotes"]["IMAB11"]["price"] == 98.4
    assert result["quotes"]["CDB-110CDI"]["price"] == 110
    assert result["quotes"]["IPCA+6"]["price"] == 6
    assert result["missing"] == ["CDI", "TESOURO-SELIC", "TESOURO-IPCA-2035", "TESOURO-PRE"]
    assert {15850, 2515, 780, 100, 13.75}.isdisjoint(quote["price"] for quote in result["quotes"].values())


def spark_item(symbol, closes, price, stamps=None, quote_time=1772640000, zone="America/Sao_Paulo"):
    item = {"meta": {"symbol": symbol, "regularMarketPrice": price, "currency": "USD", "regularMarketTime": quote_time,
                     "exchangeTimezoneName": zone},
            "indicators": {"quote": [{"close": closes}]}}
    if stamps is not None:
        item["timestamp"] = stamps
    return item


def test_a_price_just_under_a_real_prior_bar_is_not_mistaken_for_that_bar():
    # COST: 1100 close, price 1099.99 is a new session, not the same bar (no 1e-5 blanket tolerance).
    move = market_data._spark_move("COST", spark_item("COST", [1050.0, 1100.0], 1099.99)["meta"], [1050.0, 1100.0])
    assert move["change"] == pytest.approx(1099.99 / 1100.0 - 1)


def test_rounded_index_bar_without_timestamps_uses_the_prior_close():
    meta = spark_item("^BVSP", [], 165174.38)["meta"]
    move = market_data._spark_move("^BVSP", meta, [165570.0, 165174.0])
    assert move["change"] == pytest.approx(165174.38 / 165570.0 - 1)


def test_last_bar_dated_on_the_quote_day_is_the_current_session():
    # 1772640000 is 2026-03-04 in Sao Paulo; the last bar is stamped the same day.
    stamps = [1772553600, 1772640000]
    item = spark_item("PETR4.SA", [10.0, 11.0], 11.004, stamps)
    move = market_data._spark_move("PETR4.SA", item["meta"], [10.0, 11.0], stamps)
    assert move["change"] == pytest.approx(11.004 / 10.0 - 1)  # the shown price against the prior close
    older = [1772467200, 1772553600]  # last bar is the previous day: price is measured against it
    move = market_data._spark_move("PETR4.SA", item["meta"], [10.0, 11.0], older)
    assert move["change"] == pytest.approx(11.004 / 11.0 - 1)


def test_current_session_bar_measures_the_live_price_against_the_prior_close():
    """FX bars can lag the quote (BRL=X bar 5.7755, live 5.7445): the shown price and its change must agree."""
    change = market_data.session_change([5.677, 5.7755], 5.7445, bar_is_current=True)
    assert change == pytest.approx(5.7445 / 5.677 - 1)


def test_a_last_bar_dated_before_the_quote_day_is_measured_even_when_the_price_equals_it():
    # Bars Mar 2 and Mar 3, quote on Mar 4 at the same 110: the session is flat, not +10%.
    stamps = [1772409600, 1772496000]
    item = spark_item("PETR4.SA", [100.0, 110.0], 110.0, stamps)
    move = market_data._spark_move("PETR4.SA", item["meta"], [100.0, 110.0], stamps)
    assert move["change"] == pytest.approx(0.0)
