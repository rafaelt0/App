"""Cached financial sources and portfolio calculation helpers."""

import datetime
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from utils import http_client, l2_cache
from utils.cache import cache_data
from utils.market_data import YFINANCE_REQUEST_LOCK
from utils.treasury_data import TREASURY_TITLES, treasury_prices
import yfinance as yf
from bcb import sgs
from pypfopt import expected_returns, risk_models

logger = logging.getLogger(__name__)
# Captured before anything can monkeypatch them, so tests that replace
# ``yf.download`` or ``requests.get`` keep their deterministic seam.
_DEFAULT_YF_DOWNLOAD = yf.download
_DEFAULT_REQUESTS_GET = requests.get
_YF_DOWNLOAD_ATTEMPTS = 3
_YF_DOWNLOAD_TIMEOUT_SECONDS = 15
_BCB_CDI_DAILY_SERIES = 12
_BCB_TIMEOUT_SECONDS = 15
# The BCB daily SGS endpoint rejects long date ranges, so CDI is requested in chunks.
_BCB_MAX_WINDOW_DAYS = 1825
_BCB_CDI_MAX_WORKERS = 4
_FX_MAX_AGE = datetime.timedelta(days=4)
_PROVIDER_MAX_WORKERS = 4


def _legacy_download_close(tickers_yf, start_date, auto_adjust=True):
    """Download through ``yfinance`` under the process-wide Yahoo lock."""
    with YFINANCE_REQUEST_LOCK:
        downloaded = yf.download(
            tickers_yf,
            start=start_date,
            end=datetime.date.today(),
            progress=False,
            auto_adjust=auto_adjust,
            timeout=_YF_DOWNLOAD_TIMEOUT_SECONDS,
        )
    if "Close" not in downloaded:
        raise ValueError("Yahoo Finance não retornou a coluna Close.")
    close = downloaded["Close"]
    if close.empty:
        raise ValueError("Yahoo Finance retornou histórico vazio.")
    return close


def _fast_download_close(tickers_yf, start_date, auto_adjust=True):
    """Fetch closes from the incremental L2 store and direct Yahoo chart client.

    ``yfinance``'s ``end`` is exclusive, so the store is asked through today and
    the current (still forming) session is dropped afterwards. That keeps the
    exact session window of the legacy ``yf.download(end=today)`` call.
    """
    close = l2_cache.get_ohlcv_incremental(
        tickers_yf,
        start_date=start_date,
        end_date=datetime.date.today(),
        auto_adjust=auto_adjust,
    )
    if isinstance(close, (pd.Series, pd.DataFrame)) and not close.empty:
        close = close.loc[close.index < pd.Timestamp(datetime.date.today())]
    if close is None or close.empty:
        raise ValueError("Yahoo Finance retornou histórico vazio.")
    return close


def _download_close(tickers_yf, start_date, auto_adjust=True):
    """Fetch close prices with bounded retries for transient Yahoo failures.

    The direct pooled Yahoo chart client (backed by the incremental OHLCV store)
    runs without ``YFINANCE_REQUEST_LOCK``. When ``yf.download`` has been
    replaced, as tests and callers do, the original lock-protected download is
    used so that seam stays fully deterministic.
    """
    fetch = (
        _legacy_download_close
        if yf.download is not _DEFAULT_YF_DOWNLOAD
        else _fast_download_close
    )
    last_exc = None
    for attempt in range(_YF_DOWNLOAD_ATTEMPTS):
        try:
            return fetch(tickers_yf, start_date, auto_adjust)
        except Exception as exc:
            last_exc = exc
            if attempt < _YF_DOWNLOAD_ATTEMPTS - 1:
                logger.warning(
                    "Yahoo Finance download attempt %d/%d failed: %s",
                    attempt + 1,
                    _YF_DOWNLOAD_ATTEMPTS,
                    exc,
                )
                time.sleep(1)
    raise last_exc


def finite_or_none(value):
    """Return finite scalar metrics as floats; undefined ratios become None."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def evaluate_portfolio_health(
    sharpe_ratio,
    sortino_ratio,
    max_drawdown_pct,
    annual_alpha_pct,
    max_position_pct,
):
    """Return an equal-weighted heuristic score and its data coverage."""
    dimensions = []
    risk_adjusted = [
        1.0 if value > 1.0 else 0.5 if value > 0.5 else 0.0
        for value in (finite_or_none(sharpe_ratio), finite_or_none(sortino_ratio))
        if value is not None
    ]
    if risk_adjusted:
        dimensions.append(sum(risk_adjusted) / len(risk_adjusted))

    drawdown = finite_or_none(max_drawdown_pct)
    if drawdown is not None:
        dimensions.append(1.0 if drawdown > -10 else 0.5 if drawdown > -20 else 0.0)

    alpha = finite_or_none(annual_alpha_pct)
    if alpha is not None:
        dimensions.append(1.0 if alpha > 5 else 0.5 if alpha > 0 else 0.0)

    concentration = finite_or_none(max_position_pct)
    if concentration is not None:
        dimensions.append(
            1.0 if concentration <= 30 else 0.5 if concentration <= 50 else 0.0
        )

    coverage = len(dimensions) * 25
    # ponytail: heuristic 75% coverage gate; validate before decision-grade use.
    if coverage < 75:
        return None, coverage
    return round(sum(dimensions) / len(dimensions) * 100), coverage


def bound_efficient_return(
    target_return: float,
    minimum_return: float,
    maximum_return: float,
    epsilon: float = 1e-6,
):
    """Keep an efficient-return target feasible, or return None if degenerate."""
    if not all(math.isfinite(value) for value in (target_return, minimum_return, maximum_return)):
        return None
    if maximum_return - minimum_return <= 2 * epsilon:
        return None
    return max(min(float(target_return), maximum_return - epsilon), minimum_return + epsilon)



@cache_data(ttl=3600, persist=True)
def get_selic_rate():
    # An explicit HTTP timeout keeps a hung BCB connection from pinning the analysis.
    taxa_selic = sgs.get(432, last=1, timeout=_BCB_TIMEOUT_SECONDS)
    val = float(taxa_selic.iloc[-1, 0]) / 100
    if not (val >= 0 and val < float("inf")):
        raise ValueError(f"BCB returned invalid Selic value: {val!r}")
    daily_val = (1 + val) ** (1 / 252) - 1
    return daily_val


def _http_get(url, **kwargs):
    """GET through the pooled transport, honoring a patched ``requests.get``."""
    if requests.get is not _DEFAULT_REQUESTS_GET:
        return requests.get(url, **kwargs)
    return http_client.http_get(url, **kwargs)


def _fetch_bcb_series(url):
    response = _http_get(url, timeout=_BCB_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()


@cache_data(ttl=3600, persist=True)
def get_cdi_daily_rates(start_date):
    """Return daily CDI as fractions per day, indexed by date, from before start_date."""
    # Margin so forward-filling can supply a rate for the first trading day.
    first = pd.Timestamp(start_date) - pd.Timedelta(days=10)
    last = pd.Timestamp(datetime.date.today())
    windows = []
    window_start = first
    while window_start <= last:
        window_end = min(window_start + pd.Timedelta(days=_BCB_MAX_WINDOW_DAYS - 1), last)
        windows.append((window_start, window_end))
        window_start = window_end + pd.Timedelta(days=1)
    urls = [
        f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{_BCB_CDI_DAILY_SERIES}/dados"
        f"?formato=json&dataInicial={window_start:%d/%m/%Y}&dataFinal={window_end:%d/%m/%Y}"
        for window_start, window_end in windows
    ]
    # Each window is an independent BCB request; pool.map keeps the answer order.
    if len(urls) > 1:
        with ThreadPoolExecutor(max_workers=min(_BCB_CDI_MAX_WORKERS, len(urls))) as pool:
            chunks = list(pool.map(_fetch_bcb_series, urls))
    else:
        chunks = [_fetch_bcb_series(url) for url in urls]
    rows = [row for chunk in chunks for row in chunk]
    if not rows:
        raise ValueError("BCB retornou série CDI vazia.")
    dates = pd.to_datetime([row["data"] for row in rows], format="%d/%m/%Y")
    # SGS 12 is published in percent per day.
    values = np.array([float(row["valor"]) for row in rows], dtype=float) / 100
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("BCB retornou valores de CDI inválidos.")
    rates = pd.Series(values, index=dates).sort_index()
    return rates[~rates.index.duplicated(keep="last")]


def align_daily_rates(rates, index):
    """Forward-fill daily rates onto portfolio dates; fail if any date stays uncovered."""
    aligned = rates.reindex(rates.index.union(index)).sort_index().ffill().reindex(index)
    if aligned.isna().any():
        raise ValueError("A série de CDI não cobre todas as datas da carteira.")
    return aligned


def drawdown_from_returns(returns):
    """Drawdown per date for a wealth curve that starts at 1.0 before the first return."""
    wealth = (1 + returns).cumprod()
    peaks = wealth.cummax().clip(lower=1.0)
    return wealth / peaks - 1


def historical_var_cvar(returns, confidence=0.95):
    """Empirical VaR and expected shortfall of daily returns, as fractions."""
    var = float(returns.quantile(1 - confidence))
    tail = returns[returns <= var]
    return var, float(tail.mean())


# ISO currency -> Yahoo Finance pair quoted in BRL. Only pairs verified on Yahoo are
# listed; a currency absent here is excluded instead of being valued as BRL.
FX_BRL_SYMBOLS = {
    "USD": "BRL=X",
    "EUR": "EURBRL=X",
    "GBP": "GBPBRL=X",
    "JPY": "JPYBRL=X",
    "CHF": "CHFBRL=X",
    "CAD": "CADBRL=X",
    "AUD": "AUDBRL=X",
}


def fx_brl_symbol(currency) -> str | None:
    """Return the Yahoo BRL pair for an ISO currency, or None when it is not supported."""
    return FX_BRL_SYMBOLS.get(str(currency or "").strip().upper())


def foreign_currency_groups(symbols):
    """Group Yahoo columns by native currency, excluding BRL and unsupported currencies."""
    from utils.assets import asset_currency

    groups: dict[str, list[str]] = {}
    unsupported: list[str] = []
    for symbol in symbols:
        currency = asset_currency(symbol)
        if currency == "BRL":
            continue
        if fx_brl_symbol(currency) is None:
            unsupported.append(symbol)
            continue
        groups.setdefault(currency, []).append(symbol)
    return groups, unsupported


def _download_fx_rate(currency, start_date, auto_adjust):
    """Fetch one currency's BRL reference series."""
    fx_start = pd.Timestamp(start_date).date() - _FX_MAX_AGE if auto_adjust else start_date
    fx = _download_close(fx_brl_symbol(currency), fx_start, auto_adjust=auto_adjust)
    if isinstance(fx, pd.DataFrame):
        fx = fx.iloc[:, 0]
    return fx


def _fx_rates(currency_groups, start_date, auto_adjust):
    """Download every needed currency concurrently; a failed pair stays None.

    Each pair keeps the shared Yahoo request lock, so the calls still serialize at
    the provider; the pool only removes any per-pair bookkeeping from the wait.
    """
    def fetch(currency):
        try:
            return _download_fx_rate(currency, start_date, auto_adjust)
        except Exception:
            logger.warning(
                "%s/BRL exchange rate unavailable; its prices cannot be valued in BRL",
                currency,
                exc_info=True,
            )
            return None

    currencies = list(currency_groups)
    if len(currencies) > 1:
        with ThreadPoolExecutor(max_workers=min(_PROVIDER_MAX_WORKERS, len(currencies))) as pool:
            rates = list(pool.map(fetch, currencies))
    else:
        rates = [fetch(currency) for currency in currencies]
    return dict(zip(currencies, rates))


def _convert_foreign_columns_to_brl(
    prices: pd.DataFrame,
    currency_symbols: dict[str, list[str]],
    unsupported_symbols: list[str],
    start_date,
    auto_adjust: bool,
) -> pd.DataFrame:
    """Convert each foreign currency group with its own FX series; unavailable FX never passes off foreign values as BRL."""
    if prices.empty:
        return prices
    result = prices.copy()
    stale = [symbol for symbol in unsupported_symbols if symbol in result.columns]
    if stale:
        logger.warning(
            "No supported BRL exchange rate for %s; these prices cannot be valued in BRL",
            ", ".join(stale),
        )
        result = result.drop(columns=stale)
    groups = {}
    for currency, symbols in currency_symbols.items():
        columns = result.columns.intersection(symbols)
        if columns.empty:
            continue
        if fx_brl_symbol(currency) is None:
            logger.warning("%s has no supported BRL exchange rate; dropping %s", currency, ", ".join(columns))
            result = result.drop(columns=columns)
            continue
        groups[currency] = columns
    rates = _fx_rates(groups, start_date, auto_adjust) if groups else {}
    for currency, columns in groups.items():
        fx = rates.get(currency)
        if fx is None:
            result = result.drop(columns=columns)
            continue
        fx = fx.loc[fx.gt(0) & fx.lt(float("inf"))].sort_index()
        group_prices = prices.loc[:, columns]
        if fx.empty or group_prices.empty:
            result = result.drop(columns=columns)
            continue
        if auto_adjust:
            from utils.assets import is_synthetic_fixed_income

            group_prices = group_prices.ffill().where(group_prices.bfill().notna())
            aligned_fx = fx.reindex(prices.index, method="ffill", tolerance=_FX_MAX_AGE)
            listed = [symbol for symbol in group_prices.columns if not is_synthetic_fixed_income(symbol)]
            gaps = group_prices.loc[aligned_fx.isna(), listed].dropna(how="all")
            if not gaps.empty:
                affected = ", ".join(gaps.columns[gaps.notna().any()])
                dates = ", ".join(f"{day:%d/%m/%Y}" for day in gaps.index[:5])
                raise ValueError(f"Câmbio {currency}/BRL indisponível para {affected} em {dates}")
        else:
            aligned_fx = fx.reindex(prices.index)
        result[columns] = group_prices.mul(aligned_fx, axis=0)
    return result


@cache_data(ttl=3600)
def get_portfolio_prices(tickers_yf, start_date):
    from utils.assets import build_synthetic_fixed_income_prices, is_synthetic_fixed_income, parse_fixed_income_asset

    symbols = tuple(tickers_yf)
    synthetic = [s for s in symbols if is_synthetic_fixed_income(s)]
    treasury = [s for s in symbols if s in TREASURY_TITLES]
    yahoo_syms = [s for s in symbols if s not in synthetic and s not in TREASURY_TITLES]
    currency_groups, unsupported = foreign_currency_groups(symbols)

    if not synthetic and not currency_groups and not unsupported and not treasury:
        return _download_close(tickers_yf, start_date)

    needs_cdi = any(
        (parse_fixed_income_asset(symbol) or {"kind": "cdi_pct"})["kind"] in {"cdi_pct", "cdi_spread", "poupanca"}
        for symbol in synthetic
    )
    # Yahoo, Tesouro Transparente and BCB are independent providers: start them together
    # and join afterwards so the request costs the slowest source instead of their sum.
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="portfolio-source") as pool:
        yahoo_future = pool.submit(_download_close, tuple(yahoo_syms), start_date) if yahoo_syms else None
        treasury_future = pool.submit(treasury_prices, treasury, start_date, adjusted=True) if treasury else None
        cdi_future = pool.submit(get_cdi_daily_rates, start_date) if needs_cdi else None

        y_prices = pd.DataFrame()
        if yahoo_future is not None:
            raw = yahoo_future.result()
            if isinstance(raw, pd.Series):
                raw = raw.to_frame(name=yahoo_syms[0])
            y_prices = raw
        treasury_close = treasury_future.result() if treasury_future is not None else pd.DataFrame()
        cdi_rates = None
        if cdi_future is not None:
            try:
                cdi_rates = cdi_future.result()
            except Exception:
                logger.debug("CDI daily rates unavailable for synthetic prices; using fallback rate", exc_info=True)

    combined = pd.concat([y_prices, treasury_close], axis=1).sort_index()
    if synthetic:
        s_prices = build_synthetic_fixed_income_prices(
            synthetic, start_date, index=combined.index if not combined.empty else None, cdi_rates=cdi_rates
        )
        combined = pd.concat([combined, s_prices], axis=1)

    combined = _convert_foreign_columns_to_brl(combined, currency_groups, unsupported, start_date, auto_adjust=True)
    return combined.loc[:, [s for s in symbols if s in combined.columns]]


@cache_data(ttl=900)
def get_portfolio_trade_prices(tickers_yf):
    """Fetch recent unadjusted purchase references in reais."""
    if not tickers_yf:
        return pd.DataFrame()
    from utils.assets import supports_share_allocation

    symbols = tuple(symbol for symbol in tickers_yf if supports_share_allocation(symbol))
    if not symbols:
        return pd.DataFrame()
    currency_groups, unsupported = foreign_currency_groups(symbols)
    start_date = datetime.date.today() - datetime.timedelta(days=14)

    treasury = [s for s in symbols if s in TREASURY_TITLES]
    listed = tuple(s for s in symbols if s not in TREASURY_TITLES)
    treasury_close = pd.DataFrame()
    prices = None
    if treasury and listed:
        # Tesouro Transparente and Yahoo are independent providers: start both
        # together so the purchase references cost the slowest one, not their sum.
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="trade-price") as pool:
            treasury_future = pool.submit(treasury_prices, treasury, start_date, adjusted=False)
            yahoo_future = pool.submit(_download_close, listed, start_date, auto_adjust=False)
            try:
                treasury_close = treasury_future.result()
            except ValueError:
                logger.warning("Tesouro Transparente purchase prices unavailable", exc_info=True)
            try:
                prices = yahoo_future.result()
            except Exception:
                if treasury_close.empty:
                    raise
                logger.warning("Yahoo Finance purchase prices unavailable", exc_info=True)
                return treasury_close
    elif treasury:
        treasury_close = treasury_prices(treasury, start_date, adjusted=False)
    else:
        prices = _download_close(listed, start_date, auto_adjust=False)
    if not listed:
        return treasury_close
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=listed[0])
    prices = _convert_foreign_columns_to_brl(prices, currency_groups, unsupported, start_date, auto_adjust=False)
    combined = pd.concat([prices, treasury_close], axis=1).sort_index()
    return combined.loc[:, [s for s in symbols if s in combined.columns]]


@cache_data(ttl=3600, persist=True)
def get_benchmark_prices(start_date):
    return _download_close("^BVSP", start_date).squeeze()


def estimate_markowitz_inputs(returns):
    """Estimate both optimizer inputs from the same gap-free return rows."""
    return (
        expected_returns.mean_historical_return(returns, returns_data=True, frequency=252),
        risk_models.sample_cov(returns, returns_data=True, frequency=252),
    )


def _daily_return_frame(prices):
    if (
        prices.empty or len(prices) < 2
        or not all(pd.api.types.is_numeric_dtype(dtype) and dtype != bool for dtype in prices.dtypes)
    ):
        return None
    values = prices.to_numpy(dtype="float64", na_value=np.nan, copy=True)
    n, m = values.shape
    valid = ~np.isnan(values)
    rows = np.arange(n)[:, None]
    cols = np.arange(m)[None, :]
    candidates = np.where(valid, rows, -1)
    last_valid = np.maximum.accumulate(candidates, axis=0)
    last_pos = np.max(candidates, axis=0)
    valid_fill = (last_valid >= 0) & (rows <= last_pos[None, :])
    filled = np.where(valid_fill, values[np.clip(last_valid, 0, None), cols], np.nan)
    gaps = int(np.sum((~valid) & valid_fill))
    if gaps:
        logger.info("Filled %d interior missing price(s) before computing returns.", gaps)
    returns = np.empty_like(filled)
    returns[0] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        returns[1:] = filled[1:] / filled[:-1] - 1
    keep = ~np.isnan(returns).any(axis=1)
    result = pd.DataFrame(returns[keep], index=prices.index[keep], columns=prices.columns)
    result.attrs = dict(prices.attrs)
    return result


def _daily_return_series(prices):
    if prices.empty or len(prices) < 2 or not pd.api.types.is_numeric_dtype(prices.dtype) or prices.dtype == bool:
        return None
    values = prices.to_numpy(dtype="float64", na_value=np.nan, copy=True)
    valid = ~np.isnan(values)
    rows = np.arange(len(values))
    last_valid = np.maximum.accumulate(np.where(valid, rows, -1))
    valid_fill = (last_valid >= 0) & (rows <= last_valid[-1])
    filled = np.where(valid_fill, values[np.where(last_valid >= 0, last_valid, 0)], np.nan)
    gaps = int(np.sum((~valid) & valid_fill))
    if gaps:
        logger.info("Filled %d interior missing price(s) before computing returns.", gaps)
    returns = np.empty_like(filled)
    returns[0] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        returns[1:] = filled[1:] / filled[:-1] - 1
    keep = ~np.isnan(returns)
    result = pd.Series(returns[keep], index=prices.index[keep], name=prices.name)
    result.attrs = dict(prices.attrs)
    return result


def daily_returns(prices):
    """Return simple daily returns without erasing other assets' moves over a missing price.

    Interior gaps are forward-filled per series, so the move across a gap is kept on the
    day the price reappears. Leading and trailing gaps stay missing, and only the rows
    left incomplete by them are dropped.
    """
    if isinstance(prices, pd.DataFrame):
        fast = _daily_return_frame(prices)
        if fast is not None:
            return fast
    elif isinstance(prices, pd.Series):
        fast = _daily_return_series(prices)
        if fast is not None:
            return fast
    filled = prices.ffill().where(prices.bfill().notna())
    gaps = int((prices.isna() & filled.notna()).sum().sum())
    if gaps:
        logger.info("Filled %d interior missing price(s) before computing returns.", gaps)
    return filled.pct_change(fill_method=None).dropna()


def align_weights_to_columns(weights, columns):
    """Return weights in column order, failing when a required ticker is absent."""
    missing = [column for column in columns if column not in weights]
    if missing:
        tickers = ", ".join(map(str, missing))
        raise ValueError(f"Missing portfolio weights for: {tickers}")
    return [weights[column] for column in columns]


_PT_MONTHS = ("", "Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez")


def _format_month_year(stamp) -> str:
    return f"{_PT_MONTHS[stamp.month]}/{stamp.year}"


def calculate_historical_stress(portfolio_prices, benchmark_prices, weights, crises):
    """Calculate fixed-weight portfolio returns for crises with enough shared data."""
    from utils.assets import asset_currency

    if portfolio_prices is None or portfolio_prices.empty:
        return []
    active_columns = [
        column for column in portfolio_prices.columns if weights.get(column, 0) > 0
    ]
    if not active_columns:
        return []
    portfolio_prices = portfolio_prices.loc[:, active_columns]
    mixed_calendar = any(
        column in TREASURY_TITLES or asset_currency(column) != "BRL"
        for column in active_columns
    )

    benchmark_closes = (
        benchmark_prices.dropna()
        if benchmark_prices is not None
        else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    )
    benchmark_returns = daily_returns(benchmark_closes)
    complete_history = not portfolio_prices.isna().any().any()
    all_returns = daily_returns(portfolio_prices) if complete_history else None
    results = []
    for name, (start, end) in crises.items():
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        # Start from the last close before the crisis so the start day's return is included,
        # matching the benchmark returns (which are computed from the full price series).
        prior_closes = portfolio_prices.index[portfolio_prices.index < start]
        window_start = prior_closes[-1] if len(prior_closes) else start
        if all_returns is not None:
            period_returns = all_returns.loc[
                (all_returns.index > window_start) & (all_returns.index <= end)
            ]
        else:
            period_prices = portfolio_prices.loc[
                (portfolio_prices.index >= window_start) & (portfolio_prices.index <= end)
            ]
            period_returns = daily_returns(period_prices)
        if len(period_returns) < 5:
            continue

        aligned_weights = np.asarray(
            align_weights_to_columns(weights, period_returns.columns)
        )
        weight_sum = aligned_weights.sum()
        if weight_sum <= 0:
            continue
        portfolio_return = (
            1 + period_returns.dot(aligned_weights / weight_sum)
        ).prod() - 1
        if mixed_calendar:
            if all_returns is not None:
                base = portfolio_prices.index[portfolio_prices.index < period_returns.index[0]][-1]
            else:
                base = period_prices.index[period_prices.index.get_loc(period_returns.index[0]) - 1]
            last = period_returns.index[-1]
            period_benchmark = benchmark_returns.loc[(benchmark_returns.index > base) & (benchmark_returns.index <= last)]
            benchmark_covers_window = len(period_benchmark) >= 5 and benchmark_closes.index[0] <= base and benchmark_closes.index[-1] >= last
        else:
            period_benchmark = benchmark_returns.loc[(benchmark_returns.index >= start) & (benchmark_returns.index <= end)]
            benchmark_covers_window = len(period_benchmark) >= 5
        results.append(
            {
                "Crise": name,
                "Período": (
                    f"{_format_month_year(period_returns.index.min())} → "
                    f"{_format_month_year(period_returns.index.max())}"
                ),
                "Portfólio": portfolio_return,
                "IBOV": (1 + period_benchmark).prod() - 1
                if benchmark_covers_window
                else None,
            }
        )
    return results


def find_crisis_history_gaps(portfolio_prices, crises, history_start):
    """Flag tickers whose available price history does not span a crisis."""
    if portfolio_prices is None or portfolio_prices.empty:
        return {}

    history_start = pd.Timestamp(history_start)
    history_end = portfolio_prices.index.max()
    index = portfolio_prices.index
    try:
        values = portfolio_prices.to_numpy(dtype="float64", na_value=np.nan, copy=False)
        valid = ~np.isnan(values)
        has_value = valid.any(axis=0)
        first_pos = valid.argmax(axis=0)
        last_pos = len(index) - 1 - valid[::-1].argmax(axis=0)
        first_dates = {
            ticker: (index[first_pos[position]] if has_value[position] else None)
            for position, ticker in enumerate(portfolio_prices.columns)
        }
        last_dates = {
            ticker: (index[last_pos[position]] if has_value[position] else None)
            for position, ticker in enumerate(portfolio_prices.columns)
        }
    except Exception:
        first_dates = {ticker: portfolio_prices[ticker].first_valid_index() for ticker in portfolio_prices.columns}
        last_dates = {ticker: portfolio_prices[ticker].last_valid_index() for ticker in portfolio_prices.columns}
    gaps = {}
    for name, (start, end) in crises.items():
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if history_start > start or history_end < end:
            continue

        missing = {}
        for ticker in portfolio_prices.columns:
            first, last = first_dates[ticker], last_dates[ticker]
            if first is None:
                missing[ticker] = "sem cotações históricas"
            elif first > start:
                missing[ticker] = f"histórico começa em {first:%d/%m/%Y}"
            elif last < end:
                missing[ticker] = f"histórico termina em {last:%d/%m/%Y}"
        if missing:
            gaps[name] = missing
    return gaps


def align_benchmark_returns(portfolio_returns, benchmark_prices):
    """Align portfolio and benchmark returns when comparable data exists."""
    if benchmark_prices is None or benchmark_prices.empty:
        return portfolio_returns, None

    benchmark_returns = benchmark_prices.pct_change(fill_method=None).dropna()
    common_idx = portfolio_returns.index.intersection(benchmark_returns.index)
    if len(common_idx) < 30:
        return portfolio_returns, None

    return portfolio_returns.loc[common_idx], benchmark_returns.loc[common_idx]
