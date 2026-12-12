"""Heatmap asset-class changes: volume parsing, traded value and class payloads (network mocked)."""

from __future__ import annotations

import pandas as pd
import pytest

from tests.test_yahoo_http import chart_payload, install_http, payload_handler, FakeResponse
from utils import yahoo_http

DATES = [(2026, 3, 2), (2026, 3, 3), (2026, 3, 4)]


def _payload(symbol, volumes=None, closes=(10.0, 11.0, 12.0)):
    payload = chart_payload(symbol, DATES, closes=list(closes), adjusted=list(closes))
    if volumes is not None:
        payload["chart"]["result"][0]["indicators"]["quote"][0]["volume"] = list(volumes)
    return payload


def test_parse_chart_payload_reads_aligned_volume():
    series = yahoo_http._parse_chart_payload(_payload("AAA", [100, None, 300]), "AAA", "1d")
    assert series.volume is not None
    assert list(series.volume.index) == list(series.close.index)
    assert series.volume.iloc[0] == 100 and pd.isna(series.volume.iloc[1]) and series.volume.iloc[2] == 300


def test_parse_chart_payload_malformed_volume_keeps_prices():
    """Volume only sizes the heatmap; a bad volume block must not fail the price history every page uses."""
    series = yahoo_http._parse_chart_payload(_payload("AAA", [[1, 2], [3, 4], [5, 6]]), "AAA", "1d")
    assert list(series.close) == [10.0, 11.0, 12.0]
    assert series.volume is None


def test_parse_chart_payload_without_volume_is_none():
    series = yahoo_http._parse_chart_payload(_payload("AAA"), "AAA", "1d")
    assert series.volume is None


def test_download_daily_bars_returns_three_frames_with_nan_for_failed_symbol(monkeypatch):
    payloads = {"AAA": _payload("AAA", [100, 200, 300])}
    install_http(monkeypatch, lambda url, params: payload_handler(payloads)(url, params)
                 if "AAA" in url else FakeResponse(status_code=404))
    def no_data(symbols, **_):
        raise yahoo_http.YahooChartError("fallback empty")
    adj, close, volume = yahoo_http.download_daily_bars(["AAA", "BBB"], period="3mo", fallback_fn=no_data)
    assert list(adj.columns) == list(close.columns) == list(volume.columns) == ["AAA", "BBB"]
    assert volume["AAA"].tolist() == [100, 200, 300]
    assert close["BBB"].isna().all() and volume["BBB"].isna().all()


def test_download_daily_bars_recovers_throttled_symbols_through_fallback(monkeypatch):
    """Production regression: Yahoo throttles the direct chart client (429 + cooldown) while
    yfinance still answers, so every class failed. Failed symbols must go through the fallback."""
    payloads = {"AAA": _payload("AAA", [100, 200, 300])}
    install_http(monkeypatch, lambda url, params: payload_handler(payloads)(url, params)
                 if "AAA" in url else FakeResponse(status_code=429))
    index = pd.to_datetime([f"{y}-{m:02d}-{d:02d}" for y, m, d in DATES])
    asked = []

    def fallback(symbols, *, period, timeout):
        asked.append((list(symbols), period))
        columns = pd.MultiIndex.from_product([["Close", "Adj Close", "Volume"], ["BBB"]])
        return pd.DataFrame([[20.0, 19.0, 5.0], [21.0, 20.0, 6.0], [22.0, 21.0, 7.0]], index=index, columns=columns)

    adj, close, volume = yahoo_http.download_daily_bars(["AAA", "BBB"], period="3mo", fallback_fn=fallback)
    assert asked == [(["BBB"], "3mo")]
    assert close["BBB"].tolist() == [20.0, 21.0, 22.0]
    assert adj["BBB"].tolist() == [19.0, 20.0, 21.0]
    assert volume["BBB"].tolist() == [5.0, 6.0, 7.0]
    assert volume["AAA"].tolist() == [100, 200, 300]


# ---------------------------------------------------------------------------
# market_data: symbol_changes, traded_value, get_class_changes
# ---------------------------------------------------------------------------

from utils import assets, market_data  # noqa: E402


def _frame(columns: dict, sessions: int = 8):
    index = pd.bdate_range("2026-03-02", periods=sessions)
    return pd.DataFrame({k: v for k, v in columns.items()}, index=index)


def test_universe_changes_matches_symbol_changes_for_b3_suffix():
    adjusted = _frame({"AAA.SA": [1.0, 1, 1, 1, 1, 1, 1, 2.0], "BBB.SA": [2.0] * 8})
    legacy = market_data.universe_changes(adjusted, ("AAA", "BBB"))
    direct = market_data.symbol_changes(adjusted, {"AAA": "AAA.SA", "BBB": "BBB.SA"})
    assert legacy == direct
    assert legacy["changes"]["AAA"]["day"] == pytest.approx(1.0)
    assert legacy["changes"]["BBB"] == {"day": 0.0, "week": 0.0}


def test_traded_value_equity_mean_of_close_times_volume():
    close = pd.Series([10.0] * 6)
    volume = pd.Series([100.0, 200.0, 0.0, float("nan"), 100.0, 100.0, ])
    # valid sessions: 4 (<5) -> None
    assert market_data.traded_value(close, volume, "AAA.SA") is None
    volume = pd.Series([100.0, 200.0, 300.0, 400.0, 500.0, 0.0])
    assert market_data.traded_value(close, volume, "AAA.SA") == pytest.approx(3000.0)


def test_traded_value_crypto_uses_volume_and_derivatives_are_none():
    close = pd.Series([2.0] * 6)
    volume = pd.Series([100.0] * 6)
    assert market_data.traded_value(close, volume, "BTC-USD") == pytest.approx(100.0)
    for symbol in ("^BVSP", "BRL=X", "GC=F"):
        assert market_data.traded_value(close, volume, symbol) is None


def test_traded_value_needs_five_sessions():
    assert market_data.traded_value(pd.Series([1.0] * 4), pd.Series([1.0] * 4), "AAA") is None


@pytest.fixture
def catalog(monkeypatch):
    entries = {
        "FIIA11": dict(ticker="FIIA11", asset_class="fii", sector="Papel", currency="BRL", yahoo_symbol="FIIA11.SA"),
        "FIIB11": dict(ticker="FIIB11", asset_class="fii", sector="Tijolo", currency="BRL", yahoo_symbol="FIIB11.SA"),
        "ACAO": dict(ticker="ACAO", asset_class="acao_us", sector="Tech", currency="USD", yahoo_symbol="ACAO"),
        "TD1": dict(ticker="TD1", asset_class="titulo", sector="Tesouro", currency="BRL", yahoo_symbol=None),
        "TD2": dict(ticker="TD2", asset_class="titulo", sector="Tesouro", currency="BRL", yahoo_symbol=None),
        "IMAB11": dict(ticker="IMAB11", asset_class="titulo", sector="Renda fixa", currency="BRL", yahoo_symbol="IMAB11.SA"),
    }
    monkeypatch.setattr(assets, "EXTRA_ASSETS_BY_TICKER", entries)
    monkeypatch.setitem(assets._DYNAMIC_ASSETS, "DYN", dict(ticker="DYN", asset_class="fii", yahoo_symbol="DYN.SA"))
    requested = []

    def fake_bars(symbols, *, period, max_workers, timeout):
        requested.append(list(symbols))
        index = pd.bdate_range("2026-03-02", periods=8)
        adj = pd.DataFrame({s: [1.0] * 7 + [1.1] for s in symbols}, index=index)
        close = adj.copy()
        volume = pd.DataFrame({s: [100.0 * (i + 1)] * 8 for i, s in enumerate(symbols)}, index=index)
        return adj, close, volume

    monkeypatch.setattr(market_data.yahoo_http, "download_daily_bars", fake_bars)
    return requested


def _fresh(asset_class):
    return market_data.get_class_changes.__wrapped__(asset_class)


def test_class_changes_requests_only_class_symbols_and_excludes_dynamic(catalog):
    result = _fresh("fii")
    assert catalog == [["FIIA11.SA", "FIIB11.SA"]]
    assert set(result["changes"]) == {"FIIA11", "FIIB11"}
    assert result["changes"]["FIIA11"]["day"] == pytest.approx(0.1)
    assert result["liquidity"] == {"FIIA11": pytest.approx(101.25), "FIIB11": pytest.approx(202.5)}
    assert result["currency"] == {"FIIA11": "BRL", "FIIB11": "BRL"}
    assert result["excluded_synthetic"] == 0
    assert "DYN" not in result["changes"]


def test_class_changes_titulo_skips_synthetic_and_counts_them(catalog):
    result = _fresh("titulo")
    assert catalog == [["IMAB11.SA"]]
    assert set(result["changes"]) == {"IMAB11"}
    assert result["excluded_synthetic"] == 2


def test_class_changes_failed_symbol_is_null_not_invented(catalog, monkeypatch):
    def fake_bars(symbols, *, period, max_workers, timeout):
        index = pd.bdate_range("2026-03-02", periods=8)
        good = pd.DataFrame({"FIIA11.SA": [1.0] * 7 + [1.1], "FIIB11.SA": float("nan")}, index=index)
        vol = pd.DataFrame({"FIIA11.SA": [100.0] * 8, "FIIB11.SA": float("nan")}, index=index)
        return good, good.copy(), vol

    monkeypatch.setattr(market_data.yahoo_http, "download_daily_bars", fake_bars)
    result = _fresh("fii")
    assert result["changes"]["FIIB11"] == {"day": None, "week": None}
    assert result["liquidity"]["FIIB11"] is None
    assert result["liquidity"]["FIIA11"] == pytest.approx(101.25)
