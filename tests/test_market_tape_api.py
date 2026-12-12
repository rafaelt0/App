import asyncio

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from backend import app as api_module, market, state
from utils import db, market_data, market_tape

HEADERS = {"Origin": "http://localhost:3000", "X-B3Lab-Request": "1"}


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_DB", str(tmp_path / "tape.sqlite"))
    monkeypatch.setattr(state, "_states", {})
    monkeypatch.setattr(api_module, "_capacity", asyncio.Semaphore(2))
    calls = []

    def spark(symbols, label, failed=None):
        calls.append(tuple(symbols))
        for symbol in symbols:
            if symbol == "MISS3.SA":
                continue
            yield symbol, {
                "meta": {"symbol": symbol, "regularMarketPrice": 10.0, "currency": "USD",
                         "regularMarketTime": 1772640000, "exchangeTimezoneName": "America/New_York"},
                "indicators": {"quote": [{"close": [9.0, 10.0]}]},
            }

    monkeypatch.setattr(market_data, "_spark_batches", spark)
    market_tape.reset_cache()
    app = FastAPI()
    app.middleware("http")(api_module.owned_requests)
    app.include_router(market.router)
    app.calls = calls
    yield app
    market_tape.reset_cache()


def test_new_visitor_gets_the_default_twenty(api):
    with TestClient(api) as client:
        body = client.get("/api/market/tape/config").json()
    assert body["is_default"] is True and body["max"] == 30
    assert [item["id"] for item in body["items"]] == market_tape.DEFAULT_ITEMS
    assert len(body["items"]) == 20
    assert body["default"] == market_tape.DEFAULT_ITEMS
    assert {"ibov", "usd", "spx", "brent", "btc"} <= {entry["id"] for entry in body["catalog"]}


def test_saved_list_round_trips_in_order_and_is_per_cookie(api):
    with TestClient(api) as owner, TestClient(api) as other:
        saved = owner.put("/api/market/tape/config", headers=HEADERS, json={"items": ["aapl", "MXRF11", "usd"]})
        assert saved.status_code == 200
        assert [item["id"] for item in saved.json()["items"]] == ["AAPL", "MXRF11", "usd"]
        assert saved.json()["is_default"] is False
        assert [item["id"] for item in owner.get("/api/market/tape/config").json()["items"]] == ["AAPL", "MXRF11", "usd"]
        assert [item["id"] for item in other.get("/api/market/tape/config").json()["items"]] == market_tape.DEFAULT_ITEMS


def test_restoring_the_default_list_counts_as_default(api):
    with TestClient(api) as client:
        client.put("/api/market/tape/config", headers=HEADERS, json={"items": ["AAPL"]})
        restored = client.put("/api/market/tape/config", headers=HEADERS, json={"items": market_tape.DEFAULT_ITEMS})
        assert restored.json()["is_default"] is True


def test_invalid_saves_are_rejected_and_keep_the_previous_list(api):
    with TestClient(api) as client:
        client.put("/api/market/tape/config", headers=HEADERS, json={"items": ["AAPL"]})
        thirty_one = [f"A{n}" for n in range(31)]
        for items in (thirty_one, ["PETR4", "petr4"], ["not a ticker!"], ["TREASURY-5"]):
            response = client.put("/api/market/tape/config", headers=HEADERS, json={"items": items})
            assert response.status_code == 422, items
        assert client.put("/api/market/tape/config", headers=HEADERS, json={"items": "AAPL"}).status_code == 422
        assert client.put("/api/market/tape/config", headers=HEADERS, json={"items": ["AAPL"], "uid": "x"}).status_code == 422
        assert [item["id"] for item in client.get("/api/market/tape/config").json()["items"]] == ["AAPL"]


def test_thirty_items_are_accepted_and_empty_is_a_valid_strip(api):
    with TestClient(api) as client:
        thirty = [f"A{n}" for n in range(30)]
        assert client.put("/api/market/tape/config", headers=HEADERS, json={"items": thirty}).status_code == 200
        assert client.put("/api/market/tape/config", headers=HEADERS, json={"items": []}).status_code == 200
        assert client.get("/api/market/tape/config").json()["items"] == []
        assert client.get("/api/market/tape").json()["items"] == []


def test_saving_requires_the_csrf_headers(api):
    with TestClient(api) as client:
        assert client.put("/api/market/tape/config", json={"items": ["AAPL"]}).status_code == 403


def test_save_failure_is_a_503(api, monkeypatch):
    monkeypatch.setattr(db, "strip_set", lambda uid, items: False)
    with TestClient(api) as client:
        assert client.put("/api/market/tape/config", headers=HEADERS, json={"items": ["AAPL"]}).status_code == 503


def test_tape_returns_the_owners_order_with_live_fields(api):
    with TestClient(api) as client:
        client.put("/api/market/tape/config", headers=HEADERS, json={"items": ["AAPL", "MISS3", "usd"]})
        response = client.get("/api/market/tape")
        body = response.json()
    assert response.headers["cache-control"] == "no-store"
    assert [item["key"] for item in body["items"]] == ["AAPL", "MISS3", "usd"]
    assert body["items"][0]["value"] == 10.0 and body["items"][0]["available"] is True
    assert body["items"][1]["available"] is False and body["items"][1]["value"] is None
    assert body["missing"] == ["MISS3"]
    assert body["refresh_seconds"] in (30, 300) and isinstance(body["live"], bool)


def test_default_tape_for_new_visitor_uses_the_default_symbols(api):
    with TestClient(api) as client:
        body = client.get("/api/market/tape").json()
    assert [item["key"] for item in body["items"]] == market_tape.DEFAULT_ITEMS
    assert len(api.calls) >= 1


def test_read_failure_is_a_503_and_never_shows_defaults_as_saved(api, monkeypatch):
    def broken(uid):
        raise RuntimeError("disk I/O error")

    monkeypatch.setattr(db, "strip_get", broken)
    with TestClient(api) as client:
        assert client.get("/api/market/tape/config").status_code == 503
        assert client.get("/api/market/tape").status_code == 503
