import asyncio
import inspect
import logging
import math
from contextlib import asynccontextmanager
import os
import sqlite3
import threading
import time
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

def snapshot_hydration_timeout() -> float:
    """Single wall-clock budget for boot hydration (default 5.0s)."""
    from backend import snapshot

    try:
        configured = float(os.environ.get("B3LAB_SNAPSHOT_TIMEOUT", ""))
    except (TypeError, ValueError):
        configured = snapshot.DEFAULT_SNAPSHOT_TIMEOUT
    if not math.isfinite(configured) or configured <= 0:
        configured = snapshot.DEFAULT_SNAPSHOT_TIMEOUT
    return configured


class _HydrationCancellation:
    """Serializes timeout cancellation with cache commits so a timed-out worker cannot publish late."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cancelled = False

    def set(self) -> None:
        with self._lock:
            self._cancelled = True

    def is_set(self) -> bool:
        with self._lock:
            return self._cancelled

    def commit(self, action):
        with self._lock:
            if self._cancelled:
                return False
            return action()


async def hydrate_shared_caches() -> None:
    """Seed the shared caches from the published snapshot before /health turns ok."""
    from backend import snapshot

    started = time.monotonic()
    timeout = snapshot_hydration_timeout()
    cancel = _HydrationCancellation()

    def _run_hydration():
        fn = snapshot.hydrate_configured
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = {}
        if "cancel" in params:
            return fn(cancel=cancel)
        return fn()

    try:
        summary = await asyncio.wait_for(asyncio.to_thread(_run_hydration), timeout=timeout)
        hydrated = summary.get("hydrated")
        error = summary.get("error")
    except TimeoutError:
        cancel.set()
        logger.warning("Snapshot hydration exceeded %.1fs; boot continues with live data", timeout)
        return
    except Exception:
        cancel.set()
        logger.warning("Snapshot hydration failed; boot continues with live data", exc_info=True)
        return
    elapsed_ms = (time.monotonic() - started) * 1000
    if hydrated:
        logger.info("Snapshot hydrated %d shared cache entries in %.0f ms", hydrated, elapsed_ms)
    else:
        logger.info("Snapshot hydration seeded nothing in %.0f ms (%s)", elapsed_ms,
                    error or "no usable entries")


@asynccontextmanager
async def lifespan(_app):
    # run.py opts in; tests and ad-hoc imports never reach the network on startup.
    stopping = None
    if os.environ.get("B3LAB_WARM_CACHES") == "1":
        from backend import warmup

        await hydrate_shared_caches()
        stopping = warmup.start()
    yield
    if stopping is not None:
        stopping.set()


app = FastAPI(title="B3Lab", version="1.0.0", lifespan=lifespan)
# Admission gate for expensive analyses only. Read routes — public or owned,
# live or L1/L2-cached — never acquire it, so a hydration hit can never queue
# behind a running analysis. Two is deliberate: these POSTs are CPU/IO-bound
# and more concurrent copies only add contention.
_capacity = asyncio.Semaphore(2)


def analysis_capacity_path(path: str) -> bool:
    """Whether a POST path runs an expensive analysis and must take a capacity slot."""
    return path.endswith(("/analyze", "/run", "/restore", "/stress", "/enrich")) or path == "/api/news/refresh"


# Shared market data with no owner state: answering them never needs a session,
# so a first visit's parallel requests do not each mint their own cookie.
PUBLIC_ROUTES = {("GET", "/api/universe"), ("GET", "/api/universe/search"), ("GET", "/api/universe/liquidity"),
                 ("GET", "/api/universe/changes"), ("GET", "/api/market/strip"), ("GET", "/api/market/quotes"),
                 ("GET", "/api/stress/presets"), ("GET", "/api/screener/config"), ("POST", "/api/news/market"),
                 ("POST", "/api/prefetch/prices"), ("POST", "/api/market/strip/refresh")}
_live_requests_lock = threading.Lock()
_live_requests_active = 0


def live_request_active() -> bool:
    """True while any live user API request is executing (background seeders yield)."""
    return _live_requests_active > 0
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
    global _live_requests_active
    if not request.url.path.startswith("/api/"):
        return await call_next(request)
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        if request.headers.get("x-b3lab-request") != "1" or not allowed_origin(request.headers.get("origin")):
            return JSONResponse({"detail": "Origem da solicitação não autorizada."}, status_code=403,
                                headers={"Cache-Control": "no-store"})
    if (request.method, request.url.path) in PUBLIC_ROUTES:
        with _live_requests_lock:
            _live_requests_active += 1
        try:
            response = await call_next(request)
        finally:
            with _live_requests_lock:
                _live_requests_active = max(0, _live_requests_active - 1)
        # Only a successful shared read (or 304 validation) may leave the browser's private cache.
        if request.method == "GET" and response.status_code in {200, 304}:
            if response.headers.get("Cache-Control") != "no-store":
                response.headers["Cache-Control"] = public_cache_control(request.url.path)
        else:
            response.headers["Cache-Control"] = "no-store"
        return response
    with _live_requests_lock:
        _live_requests_active += 1
    acquired = False
    ctx = None
    try:
        token = request.cookies.get(SESSION_COOKIE)
        ctx, issued = await asyncio.to_thread(resolve_session, token)
        request.state.session = ctx
        expensive = analysis_capacity_path(request.url.path)
        # Fast reads never reach this branch: only the analysis/refresh POSTs
        # above take a permit, so L1/L2 hits cannot stall behind them.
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
        with _live_requests_lock:
            _live_requests_active = max(0, _live_requests_active - 1)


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
app.include_router(market.prefetch_router)
