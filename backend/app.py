import asyncio
import logging
from contextlib import asynccontextmanager
import os
import sqlite3
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field, field_validator

from backend.serialization import StrictModel, clean_json
from backend.state import SESSION_COOKIE, SESSION_LIFETIME, release_session, replace_selection, resolve_session, session
from utils import db
from utils.assets import is_valid_asset_ticker, normalize_ticker
from utils.market_data import get_listed_stocks


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app):
    # run.py opts in; tests and ad-hoc imports never reach the network on startup.
    stopping = None
    if os.environ.get("B3LAB_WARM_CACHES") == "1":
        from backend import warmup
        stopping = warmup.start()
    yield
    if stopping is not None:
        stopping.set()


app = FastAPI(title="B3Lab", version="1.0.0", lifespan=lifespan)
_capacity = asyncio.Semaphore(2)
# Shared market data with no owner state: answering them never needs a session,
# so a first visit's parallel requests do not each mint their own cookie.
PUBLIC_ROUTES = {("GET", "/api/universe"), ("GET", "/api/universe/search"), ("GET", "/api/universe/liquidity"),
                 ("GET", "/api/universe/changes"), ("GET", "/api/market/strip"), ("GET", "/api/market/quotes"),
                 ("GET", "/api/stress/presets"), ("GET", "/api/screener/config"), ("POST", "/api/news/market")}
PUBLIC_SHORT_CACHE = "public, max-age=30, stale-while-revalidate=120"
PUBLIC_LONG_CACHE = "public, max-age=300, stale-while-revalidate=600"
_PUBLIC_LONG_CACHE_PATHS = {"/api/universe", "/api/screener/config"}
_CAPACITY_RETRY_AFTER = "5"


def public_cache_control(path: str) -> str:
    """Short shared caching for public reads; owned routes never reach this."""
    return PUBLIC_LONG_CACHE if path in _PUBLIC_LONG_CACHE_PATHS else PUBLIC_SHORT_CACHE


def allowed_origin(origin: str | None) -> bool:
    configured = os.environ.get("B3LAB_ORIGIN", "http://localhost:3000").rstrip("/")
    if origin == configured:
        return True
    if os.environ.get("B3LAB_ENV") != "production" and origin:
        parsed = urlsplit(origin)
        return parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1"} and parsed.port == 3000
    return False


@app.middleware("http")
async def owned_requests(request: Request, call_next):
    if not request.url.path.startswith("/api/"):
        return await call_next(request)
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        if request.headers.get("x-b3lab-request") != "1" or not allowed_origin(request.headers.get("origin")):
            return JSONResponse({"detail": "Origem da solicitação não autorizada."}, status_code=403,
                                headers={"Cache-Control": "no-store"})
    if (request.method, request.url.path) in PUBLIC_ROUTES:
        response = await call_next(request)
        # Only a successful shared read may leave the browser's private cache.
        if request.method == "GET" and response.status_code == 200:
            response.headers["Cache-Control"] = public_cache_control(request.url.path)
        else:
            response.headers["Cache-Control"] = "no-store"
        return response
    acquired = False
    ctx = None
    try:
        token = request.cookies.get(SESSION_COOKIE)
        ctx, issued = await asyncio.to_thread(resolve_session, token)
        request.state.session = ctx
        expensive = request.url.path.endswith(("/analyze", "/run", "/restore", "/stress")) or request.url.path == "/api/news/refresh"
        if request.method == "POST" and expensive:
            try:
                await asyncio.wait_for(_capacity.acquire(), timeout=1)
                acquired = True
            except TimeoutError:
                return JSONResponse({"detail": "Duas análises já estão em execução. Tente novamente após a conclusão."},
                                    status_code=503, headers={"Retry-After": _CAPACITY_RETRY_AFTER,
                                                              "Cache-Control": "no-store"})
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        cookie_token = issued or token
        if cookie_token:
            response.set_cookie(
                SESSION_COOKIE,
                cookie_token,
                max_age=SESSION_LIFETIME,
                httponly=True,
                samesite="lax",
                secure=os.environ.get("B3LAB_ENV") == "production",
                path="/",
            )
        return response
    except sqlite3.Error:
        logger.exception("Session persistence failed")
        return JSONResponse({"detail": "Não foi possível acessar os dados desta sessão."}, status_code=503,
                            headers={"Cache-Control": "no-store"})
    except HTTPException as exc:
        headers = {**(exc.headers or {}), "Cache-Control": "no-store"}
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=headers)
    finally:
        if acquired:
            _capacity.release()
        if ctx is not None:
            release_session(ctx)


VALIDATION_MESSAGES = {
    "missing": "Campo obrigatório ausente.",
    "too_long": "A lista excede o limite de itens permitido.",
    "string_too_long": "Texto longo demais.",
    "string_too_short": "Texto curto demais.",
    "greater_than_equal": "O valor informado está abaixo do mínimo permitido.",
    "int_parsing": "Informe um número inteiro válido.",
    "int_type": "Informe um número inteiro válido.",
    "list_type": "Envie uma lista de ativos.",
    "json_invalid": "Corpo da solicitação inválido.",
}


def portuguese_validation_message(error: dict) -> str:
    context = error.get("ctx") or {}
    if error.get("type") == "value_error":
        return str(context.get("error", "Confira os dados informados."))
    return VALIDATION_MESSAGES.get(error.get("type"), "Confira os dados informados.")


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    messages = dict.fromkeys(portuguese_validation_message(error) for error in exc.errors())
    return JSONResponse({"detail": " ".join(messages)}, status_code=422, headers={"Cache-Control": "no-store"})


@app.get("/health")
def health():
    if not db.ready():
        return JSONResponse({"status": "degraded", "database": "unavailable"}, status_code=503)
    return {"status": "ok", "database": "ok"}


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    # Keeps an unexpected failure in the app's own error shape instead of a bare 500 page.
    logger.error("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse({"detail": "Falha interna ao processar a solicitação. Tente novamente."}, status_code=500,
                        headers={"Cache-Control": "no-store"})


def session_payload(ctx):
    portfolio = ctx.portfolio
    saved_tickers, _ = db.portfolio_get(ctx.uid)
    return {
        "selection": ctx.selection,
        "revision": ctx.revision,
        "watchlist": db.wl_get(ctx.uid),
        "portfolio_ready": portfolio is not None and portfolio.revision == ctx.revision,
        "simulation_ready": portfolio is not None and portfolio.revision == ctx.revision and not portfolio.returns.empty,
        "portfolio_id": portfolio.id if portfolio else None,
        "restored": ctx.restored,
        "restoration": ctx.restoration if ctx.restored else None,
        "has_saved_portfolio": bool(saved_tickers),
    }


@app.get("/api/session")
def read_session(request: Request):
    ctx = session(request)
    with ctx.lock:
        return session_payload(ctx)


class SelectionRequest(StrictModel):
    tickers: list[str] = Field(max_length=20)
    revision: int = Field(ge=0)

    @field_validator("tickers")
    @classmethod
    def normalized_tickers(cls, values):
        normalized = [normalize_ticker(value) for value in values]
        if len(set(normalized)) != len(normalized):
            raise ValueError("Selecione cada ativo apenas uma vez.")
        return normalized


@app.put("/api/session/selection")
def select_stocks(body: SelectionRequest, request: Request):
    universe = set(get_listed_stocks()["Ticker"])
    if any(not is_valid_asset_ticker(ticker, universe) for ticker in body.tickers):
        raise HTTPException(422, "A seleção contém códigos de ativos inválidos.")
    ctx = session(request)
    replace_selection(ctx, body.tickers, body.revision)
    with ctx.lock:
        return session_payload(ctx)


@app.get("/api/watchlist")
def read_watchlist(request: Request):
    return {"watchlist": db.wl_get(session(request).uid)}


@app.put("/api/watchlist/{ticker}")
def add_favorite(ticker: str, request: Request):
    ticker = normalize_ticker(ticker)
    universe = set(get_listed_stocks()["Ticker"])
    if not is_valid_asset_ticker(ticker, universe):
        raise HTTPException(422, "Ativo indisponível ou código inválido.")
    ctx = session(request)
    if not db.wl_add(ctx.uid, ticker):
        raise HTTPException(503, "Não foi possível salvar o favorito.")
    return {"watchlist": db.wl_get(ctx.uid)}


@app.delete("/api/watchlist/{ticker}")
def remove_favorite(ticker: str, request: Request):
    ctx = session(request)
    if not db.wl_remove(ctx.uid, normalize_ticker(ticker)):
        raise HTTPException(503, "Não foi possível remover o favorito.")
    return {"watchlist": db.wl_get(ctx.uid)}


@app.get("/api/portfolio")
def read_portfolio(request: Request):
    ctx = session(request)
    with ctx.lock:
        saved_tickers, saved_weights = db.portfolio_get(ctx.uid)
        portfolio = ctx.portfolio
        return clean_json({
            "id": portfolio.id if portfolio else None,
            "tickers": portfolio.tickers if portfolio else ctx.selection,
            "weights": portfolio.weights if portfolio else {},
            "mode": portfolio.mode if portfolio else None,
            "revision": ctx.revision,
            "saved": {"tickers": saved_tickers, "weights": saved_weights},
            "portfolio_ready": portfolio is not None,
            "simulation_ready": portfolio is not None and not portfolio.returns.empty,
        })


@app.delete("/api/portfolio")
def clear_portfolio(request: Request):
    ctx = session(request)
    with ctx.lock:
        if not db.portfolio_clear(ctx.uid):
            raise HTTPException(503, "Não foi possível limpar o portfólio salvo.")
        replace_selection(ctx, [], ctx.revision)
        ctx.portfolio = None
        ctx.artifacts.clear()
        ctx.restored = False
        return session_payload(ctx)


from backend import home, hurdle, income, market, news, portfolio, rebalance, screener, simulation, stress

app.include_router(home.router)
app.include_router(home.catalog_router)
app.include_router(screener.router)
app.include_router(portfolio.router)
app.include_router(hurdle.router)
app.include_router(rebalance.router)
app.include_router(income.router)
app.include_router(stress.router)
app.include_router(simulation.router)
app.include_router(news.router)
app.include_router(market.router)
