"""HTTP caching headers for public/session routes and capacity retry semantics."""

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from backend import app as api_module, state
from utils import db

HEADERS = {"Origin": "http://localhost:3000", "X-B3Lab-Request": "1"}
SHORT_CACHE = "public, max-age=30, stale-while-revalidate=120"
LONG_CACHE = "public, max-age=300, stale-while-revalidate=600"


@pytest.fixture
def cached_api(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_DB", str(tmp_path / "cache-headers.sqlite"))
    monkeypatch.setattr(state, "_states", {})
    monkeypatch.setattr(api_module, "_capacity", asyncio.Semaphore(2))
    monkeypatch.setattr(api_module, "PUBLIC_ROUTES", api_module.PUBLIC_ROUTES | {("GET", "/api/public-failure")})
    app = FastAPI()
    app.middleware("http")(api_module.owned_requests)
    app.add_api_route("/api/universe", lambda: {"stocks": []}, methods=["GET"])
    app.add_api_route("/api/universe/search", lambda: {"stocks": []}, methods=["GET"])
    app.add_api_route("/api/screener/config", lambda: {"presets": []}, methods=["GET"])
    app.add_api_route("/api/market/strip", lambda: {"items": []}, methods=["GET"])
    app.add_api_route("/api/news/market", lambda: {"items": []}, methods=["POST"])
    app.add_api_route("/api/public-failure", lambda: JSONResponse({"detail": "indisponível"}, status_code=503), methods=["GET"])
    app.add_api_route("/api/session", api_module.read_session, methods=["GET"])
    app.add_api_route("/api/portfolio/analyze", lambda: {"ok": True}, methods=["POST"])
    return app


def test_public_routes_are_shared_cacheable_for_a_short_window(cached_api):
    with TestClient(cached_api) as client:
        short = client.get("/api/universe/search")
        strip = client.get("/api/market/strip")
        long = client.get("/api/universe")
        config = client.get("/api/screener/config")

    for response in (short, strip):
        assert response.status_code == 200
        assert response.headers["cache-control"] == SHORT_CACHE
        assert "set-cookie" not in response.headers
    for response in (long, config):
        assert response.status_code == 200
        assert response.headers["cache-control"] == LONG_CACHE
        assert "set-cookie" not in response.headers


def test_non_200_public_and_every_owned_route_stay_no_store(cached_api):
    with TestClient(cached_api) as client:
        failed = client.get("/api/public-failure")
        public_post = client.post("/api/news/market", headers=HEADERS)
        owned = client.get("/api/session")

    assert failed.status_code == 503 and failed.headers["cache-control"] == "no-store"
    assert public_post.status_code == 200 and public_post.headers["cache-control"] == "no-store"
    assert owned.status_code == 200 and owned.headers["cache-control"] == "no-store"
    assert "set-cookie" in owned.headers


def test_capacity_rejection_tells_the_client_when_to_retry(cached_api, monkeypatch):
    class Busy:
        async def acquire(self):
            raise TimeoutError

        def release(self):
            raise AssertionError("an unacquired lease must never be released")

    monkeypatch.setattr(api_module, "_capacity", Busy())
    with TestClient(cached_api) as client:
        client.get("/api/session")
        response = client.post("/api/portfolio/analyze", headers=HEADERS)

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert response.headers["cache-control"] == "no-store"
