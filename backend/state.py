import hashlib
import secrets
import threading
import time
from dataclasses import dataclass, field

import pandas as pd
from fastapi import HTTPException, Request

from utils import db


@dataclass
class PortfolioSnapshot:
    id: str
    revision: int
    tickers: list[str]
    weights: dict[str, float]
    mode: str
    returns: pd.DataFrame
    prices: pd.DataFrame
    lookback_days: int
    result: dict


@dataclass
class SessionState:
    uid: str
    selection: list[str] = field(default_factory=list)
    revision: int = 0
    restored: bool = False
    restoration: dict[str, int] = field(default_factory=dict)
    lock: object = field(default_factory=threading.RLock)
    generations: dict[str, int] = field(default_factory=dict)
    artifacts: dict[str, object] = field(default_factory=dict)
    # One coalesced progressive-enrichment run per published Home artifact id.
    enrichment_runs: dict[str, object] = field(default_factory=dict)
    portfolio: PortfolioSnapshot | None = None
    model_retry_at: float = 0.0
    last_seen: float = field(default_factory=time.time)
    active_requests: int = 0


_states: dict[str, SessionState] = {}
_states_lock = threading.RLock()
_creating: dict[str, threading.Event] = {}
SESSION_COOKIE = "b3lab_session"
SESSION_LIFETIME = 30 * 86400
_SESSION_LIFETIME = SESSION_LIFETIME
_ANALYSIS_IDLE = 2 * 3600
_MAX_ACTIVE_SESSIONS = 32
# Sliding expiry and expired-row pruning are throttled so read-only requests
# do not take a SQLite write lock on every visit.
_SESSION_TOUCH_SECONDS = 3600
_SESSION_CLEANUP_SECONDS = 600
_session_schema_lock = threading.Lock()
_session_schema: dict[str, tuple | None] = {}
_session_cleanup_at: dict[str, float] = {}


def session(request: Request) -> SessionState:
    return request.state.session


def _create_session_table(connection):
    connection.execute("CREATE TABLE IF NOT EXISTS browser_sessions (token_hash TEXT PRIMARY KEY, uid TEXT NOT NULL, expires_at REAL NOT NULL)")


def _ensure_session_table(connection):
    path, signature = db.database_identity()
    with _session_schema_lock:
        if signature is not None and _session_schema.get(path) == signature:
            return
        _create_session_table(connection)
        _session_schema[path] = db.database_identity()[1]


def _prune_expired_sessions(connection, path, now):
    with _session_schema_lock:
        last = _session_cleanup_at.get(path)
        if last is not None and now - last < _SESSION_CLEANUP_SECONDS:
            return
        _session_cleanup_at[path] = now
    connection.execute("DELETE FROM browser_sessions WHERE expires_at <= ?", (now,))


def _evict_idle_states(now):
    for owner in list(_states):
        if _states[owner].active_requests == 0 and now - _states[owner].last_seen > _ANALYSIS_IDLE:
            del _states[owner]


def _reserve_state(uid):
    """Make room for a new owner and claim its hydration, so parallel first requests agree."""
    if len(_states) + len(_creating) >= _MAX_ACTIVE_SESSIONS:
        idle = [key for key, value in _states.items() if value.active_requests == 0]
        if not idle:
            raise HTTPException(
                503,
                "Todas as sessões estão ocupadas. Tente novamente após a conclusão das análises.",
                headers={"Retry-After": "5"},
            )
        del _states[min(idle, key=lambda key: _states[key].last_seen)]
    return _creating.setdefault(uid, threading.Event())


def _restored_selection(uid):
    """Hydrate a restored selection from storage; the caller must not hold the registry lock."""
    tickers, _ = db.portfolio_get(uid)
    from utils.assets import is_valid_asset_ticker, normalize_ticker
    from utils.market_data import get_listed_stocks
    universe = set(get_listed_stocks()["Ticker"])
    candidates = list(dict.fromkeys(normalize_ticker(t) for t in tickers))
    valid = [ticker for ticker in candidates if is_valid_asset_ticker(ticker, universe)]
    selection = valid[:20]
    return selection, bool(selection), {
        "original_count": len(tickers),
        "invalid_count": len(candidates) - len(valid),
        "truncated_count": max(0, len(valid) - 20),
    }


def resolve_session(token: str | None) -> tuple[SessionState, str | None]:
    now = time.time()
    digest = hashlib.sha256(token.encode()).hexdigest() if token and len(token) == 43 else None
    issued = None
    path, _ = db.database_identity()
    with db._conn() as connection:
        _ensure_session_table(connection)
        row = connection.execute("SELECT uid, expires_at FROM browser_sessions WHERE token_hash = ? AND expires_at > ?", (digest, now)).fetchone() if digest else None
        if row:
            uid = row[0]
            threshold = now + _SESSION_LIFETIME - _SESSION_TOUCH_SECONDS
            if row[1] <= threshold:
                connection.execute(
                    "UPDATE browser_sessions SET expires_at = ? WHERE token_hash = ? AND expires_at <= ?",
                    (now + _SESSION_LIFETIME, digest, threshold),
                )
        else:
            issued = secrets.token_urlsafe(32)
            uid = secrets.token_hex(16)
            connection.execute("INSERT INTO browser_sessions VALUES (?, ?, ?)", (hashlib.sha256(issued.encode()).hexdigest(), uid, now + _SESSION_LIFETIME))
        _prune_expired_sessions(connection, path, now)

    while True:
        with _states_lock:
            _evict_idle_states(now)
            state = _states.get(uid)
            if state is not None:
                state.last_seen = now
                state.active_requests += 1
                return state, issued
            waiting = _creating.get(uid)
            if waiting is None:
                waiting = _reserve_state(uid)
                break
        waiting.wait()

    try:
        selection, restored, restoration = _restored_selection(uid)
    except BaseException:
        with _states_lock:
            _creating.pop(uid, None)
            waiting.set()
        raise

    with _states_lock:
        state = _states.get(uid)
        if state is None:
            state = SessionState(uid=uid, selection=selection, restored=restored, restoration=restoration)
            _states[uid] = state
        state.last_seen = now
        state.active_requests += 1
        _creating.pop(uid, None)
        waiting.set()
    return state, issued


def release_session(ctx: SessionState):
    with _states_lock:
        ctx.active_requests -= 1


def _invalidate_portfolio(ctx: SessionState):
    ctx.portfolio = None
    for dependent in ("portfolio", "simulation", "news"):
        ctx.artifacts.pop(dependent, None)
        if dependent != "portfolio":
            ctx.generations[dependent] = ctx.generations.get(dependent, 0) + 1


def begin(ctx: SessionState, domain: str, revision: int, *, keep_portfolio: bool = False) -> int:
    with ctx.lock:
        if revision != ctx.revision:
            raise HTTPException(409, "A seleção mudou. Atualize a página e execute a análise novamente.")
        generation = ctx.generations.get(domain, 0) + 1
        ctx.generations[domain] = generation
        if domain == "portfolio" and not keep_portfolio:
            _invalidate_portfolio(ctx)
        return generation


def publish(ctx: SessionState, domain: str, revision: int, generation: int, value: object, portfolio_id: str | None = None):
    with ctx.lock:
        if revision != ctx.revision or generation != ctx.generations.get(domain):
            raise HTTPException(409, "Esta análise ficou desatualizada. Execute novamente para a seleção atual.")
        if portfolio_id is not None and (ctx.portfolio is None or ctx.portfolio.id != portfolio_id):
            raise HTTPException(409, "O portfólio mudou durante a análise. Execute novamente.")
        if domain == "portfolio" or isinstance(value, PortfolioSnapshot):
            if not isinstance(value, PortfolioSnapshot):
                raise TypeError("Portfolio publication requires a PortfolioSnapshot")
            # The snapshot readers assume this contract: same selection, same revision.
            # An unselected session cannot publish one through any route, so the
            # selection check only applies once the session holds a selection.
            if value.revision != revision or (ctx.selection and list(value.tickers) != list(ctx.selection)):
                raise HTTPException(409, "O portfólio publicado não corresponde à seleção atual. Execute a análise novamente.")
        if domain == "portfolio":
            # Selection-only runs can start while the first portfolio is being calculated.
            _invalidate_portfolio(ctx)
            ctx.portfolio = value
            ctx.restored = False
        ctx.artifacts[domain] = value
        return value


def artifact(ctx: SessionState, domain: str, identifier: str):
    with ctx.lock:
        value = ctx.artifacts.get(domain)
        value_id = value.get("id") if isinstance(value, dict) else getattr(value, "id", None)
        if value is None or value_id != identifier:
            raise HTTPException(404, "Resultado indisponível nesta sessão. Execute a análise novamente.")
        return value


def require_portfolio(ctx: SessionState, returns: bool = False) -> PortfolioSnapshot:
    with ctx.lock:
        portfolio = ctx.portfolio
        if portfolio is None:
            raise HTTPException(409, "Carregue o portfólio antes de continuar.")
        if portfolio.revision != ctx.revision or portfolio.tickers != ctx.selection:
            raise HTTPException(409, "A seleção mudou. Atualize o portfólio antes de continuar.")
        if returns and portfolio.returns.empty:
            raise HTTPException(409, "Restaure ou carregue o histórico do portfólio antes de simular.")
        return portfolio


def replace_selection(ctx: SessionState, tickers: list[str], revision: int):
    with ctx.lock:
        if revision != ctx.revision:
            raise HTTPException(409, "A seleção foi alterada em outra página. Atualize antes de continuar.")
        if tickers != ctx.selection:
            ctx.selection = tickers
            ctx.revision += 1
            ctx.restored = False
            ctx.portfolio = None
            ctx.artifacts.clear()
            for domain in list(ctx.generations):
                ctx.generations[domain] += 1
