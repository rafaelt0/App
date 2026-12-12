import datetime

from utils.market_hours import is_open

UTC = datetime.timezone.utc


def at(y, m, d, h, mi=0):
    return datetime.datetime(y, m, d, h, mi, tzinfo=UTC)


# 2026-03-04 is a Wednesday, 2026-03-07 a Saturday, 2026-03-08 a Sunday (no DST changes
# in Brazil; the US switched to DST on 2026-03-08, so ET is UTC-5 until then).
WED_BRT_11 = at(2026, 3, 4, 14)
WED_BRT_1730 = at(2026, 3, 4, 20, 30)  # 15:30 ET: B3 closed, Nasdaq/NYSE open
WED_BRT_23 = at(2026, 3, 5, 2)
SATURDAY = at(2026, 3, 7, 15)


def test_weekday_midday_opens_b3_and_us():
    assert is_open("PETR4.SA", None, WED_BRT_11)
    assert is_open("^BVSP", None, WED_BRT_11)
    assert not is_open("AAPL", None, WED_BRT_11)  # 09:00 ET: before the bell
    assert is_open("AAPL", None, at(2026, 3, 4, 15))  # 10:00 ET


def test_us_open_after_b3_closed():
    assert not is_open("PETR4.SA", None, WED_BRT_1730)
    assert is_open("AAPL", None, WED_BRT_1730)


def test_weekday_night_keeps_fx_open_but_not_b3_or_us():
    assert is_open("BRL=X", None, WED_BRT_23)
    assert not is_open("PETR4.SA", None, WED_BRT_23)
    assert not is_open("AAPL", None, WED_BRT_23)


def test_saturday_closes_everything_but_crypto():
    for symbol in ("PETR4.SA", "^BVSP", "AAPL", "^GSPC", "BRL=X", "BZ=F"):
        assert not is_open(symbol, None, SATURDAY), symbol
    assert is_open("BTC-USD", None, SATURDAY)


def test_fx_week_boundaries():
    assert is_open("BRL=X", None, at(2026, 3, 8, 22, 30))  # Sunday 22:30 UTC
    assert not is_open("BRL=X", None, at(2026, 3, 8, 21, 30))
    assert not is_open("BRL=X", None, at(2026, 3, 6, 22, 30))  # Friday 22:30 UTC


def test_brent_daily_break_in_new_york():
    assert not is_open("BZ=F", None, at(2026, 3, 4, 22, 30))  # 17:30 ET
    assert is_open("BZ=F", None, at(2026, 3, 4, 23, 30))  # 18:30 ET
    assert is_open("BZ=F", None, at(2026, 3, 4, 16))  # 11:00 ET


def test_us_session_hours_in_exchange_time():
    assert not is_open("AAPL", None, at(2026, 3, 4, 14, 0))  # 09:00 ET
    assert is_open("AAPL", None, at(2026, 3, 4, 14, 30))  # 09:30 ET
    assert is_open("AAPL", None, at(2026, 3, 4, 20, 59))
    assert not is_open("AAPL", None, at(2026, 3, 4, 21, 0))  # 16:00 ET


def test_b3_hours_in_exchange_time():
    assert not is_open("VALE3.SA", None, at(2026, 3, 4, 12, 59))  # 09:59 BRT
    assert is_open("VALE3.SA", None, at(2026, 3, 4, 13, 0))
    assert not is_open("VALE3.SA", None, at(2026, 3, 4, 20, 0))  # 17:00 BRT


def test_yahoo_trading_period_overrides_schedule():
    start, end = at(2026, 3, 4, 13), at(2026, 3, 4, 23)  # B3 session extended by Yahoo
    meta = {"exchangeTimezoneName": "America/Sao_Paulo",
            "currentTradingPeriod": {"regular": {"start": int(start.timestamp()), "end": int(end.timestamp())}}}
    assert is_open("PETR4.SA", meta, at(2026, 3, 4, 21))
    closed = {"exchangeTimezoneName": "America/Sao_Paulo",
              "currentTradingPeriod": {"regular": {"start": int(at(2026, 3, 4, 13).timestamp()),
                                                   "end": int(at(2026, 3, 4, 14).timestamp())}}}
    assert not is_open("PETR4.SA", closed, at(2026, 3, 4, 18))  # schedule would say open


def test_trading_period_of_another_day_falls_back_to_schedule():
    tomorrow = {"exchangeTimezoneName": "America/Sao_Paulo",
                "currentTradingPeriod": {"regular": {"start": int(at(2026, 3, 5, 13).timestamp()),
                                                     "end": int(at(2026, 3, 5, 20).timestamp())}}}
    assert is_open("PETR4.SA", tomorrow, at(2026, 3, 4, 18))
    assert not is_open("PETR4.SA", tomorrow, SATURDAY)


def test_unknown_suffix_is_closed():
    assert not is_open("XYZ.QQ", None, WED_BRT_11)


def test_other_exchanges_follow_local_hours():
    assert is_open("VOD.L", None, at(2026, 3, 4, 12))
    assert not is_open("VOD.L", None, at(2026, 3, 4, 17))
    assert is_open("7203.T", None, at(2026, 3, 4, 3))
    assert not is_open("7203.T", None, at(2026, 3, 4, 8))


def test_hyphenated_us_tickers_follow_the_us_session_and_only_crypto_is_always_open():
    assert is_open("BRK-B", None, at(2026, 3, 4, 15))
    assert not is_open("BRK-B", None, SATURDAY)
    assert is_open("ETH-USD", None, SATURDAY)
    assert is_open("BTC-BRL", None, SATURDAY)


def test_malformed_trading_period_epochs_fall_back_to_the_schedule():
    meta = {"exchangeTimezoneName": "America/Sao_Paulo",
            "currentTradingPeriod": {"regular": {"start": 1e20, "end": 2e20}}}
    assert is_open("PETR4.SA", meta, WED_BRT_11)
    assert not is_open("PETR4.SA", meta, SATURDAY)


def test_huge_integer_epochs_fall_back_to_the_schedule():
    meta = {"exchangeTimezoneName": "America/Sao_Paulo",
            "currentTradingPeriod": {"regular": {"start": 10**400, "end": 10**401}}}
    assert is_open("PETR4.SA", meta, WED_BRT_11)


def test_other_us_indices_follow_us_hours_and_foreign_indices_their_own():
    for symbol in ("^RUT", "^VIX", "^NDX", "^SOX", "^GSPC"):
        assert is_open(symbol, None, at(2026, 3, 4, 15)), symbol
        assert not is_open(symbol, None, SATURDAY), symbol
    assert not is_open("^RUT", None, at(2026, 3, 4, 22))
    assert is_open("^FTSE", None, at(2026, 3, 4, 12))
    assert not is_open("^FTSE", None, at(2026, 3, 4, 20))
    assert is_open("^N225", None, at(2026, 3, 4, 3))
