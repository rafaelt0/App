from utils import db


def test_cache_clear_prefix_keeps_unrelated_entries(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_DB", str(tmp_path / "cache.sqlite"))

    db.cache_set("fund_PETR4", {"price": 38})
    db.cache_set("fund_VALE3", {"price": 62})
    db.cache_set("other_setting", {"enabled": True})

    removed = db.cache_clear_prefix("fund_")

    assert removed == 2
    assert db.cache_get("fund_PETR4") is None
    assert db.cache_get("fund_VALE3") is None
    assert db.cache_get("other_setting") == {"enabled": True}


def test_cache_clear_prefix_rejects_empty_prefix():
    try:
        db.cache_clear_prefix("")
    except ValueError as exc:
        assert "must not be empty" in str(exc)
    else:
        raise AssertionError("empty cache prefix should raise ValueError")


def test_cache_clear_prefix_treats_like_wildcards_literally(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_DB", str(tmp_path / "cache.sqlite"))

    db.cache_set("fund_%_special", {"value": 1})
    db.cache_set("fund_other", {"value": 2})
    db.cache_clear_prefix("fund_%")

    assert db.cache_get("fund_%_special") is None
    assert db.cache_get("fund_other") == {"value": 2}


def _remove_database(path):
    for suffix in ("", "-wal", "-shm"):
        candidate = path.with_name(path.name + suffix)
        if candidate.exists():
            candidate.unlink()


def test_schema_and_wal_run_once_per_database_file_and_rerun_after_recreation(tmp_path, monkeypatch):
    path = tmp_path / "once.sqlite"
    monkeypatch.setattr(db, "_DB", str(path))
    monkeypatch.setattr(db, "_SCHEMA_SIGNATURES", {})
    calls = []
    original = db._create_schema
    monkeypatch.setattr(db, "_create_schema", lambda connection: (calls.append(1), original(connection))[1])

    assert db.cache_get("missing") is None
    assert db.cache_get("missing") is None
    assert calls == [1], "a warm database must not rerun its DDL on every connection"

    _remove_database(path)
    assert db.cache_get("missing") is None
    assert calls == [1, 1], "a recreated database file must be initialized again"


def test_database_file_uses_wal_and_keeps_the_owner_tables(tmp_path, monkeypatch):
    path = tmp_path / "schema.sqlite"
    monkeypatch.setattr(db, "_DB", str(path))

    with db._conn() as connection:
        mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}

    assert mode == "wal"
    assert {"cache", "watchlist", "portfolio"} <= tables


def test_strip_config_defaults_to_none_and_round_trips_order(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_DB", str(tmp_path / "strip.sqlite"))

    assert db.strip_get("owner-a") is None
    assert db.strip_set("owner-a", ["usd", "AAPL", "ibov"]) is True
    assert db.strip_get("owner-a") == ["usd", "AAPL", "ibov"]
    assert db.strip_set("owner-a", ["MXRF11"]) is True
    assert db.strip_get("owner-a") == ["MXRF11"]


def test_strip_config_keeps_an_empty_list_distinct_from_never_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_DB", str(tmp_path / "strip.sqlite"))

    assert db.strip_set("owner-a", []) is True
    assert db.strip_get("owner-a") == []
    assert db.strip_get("owner-b") is None


def test_strip_config_is_isolated_per_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_DB", str(tmp_path / "strip.sqlite"))

    db.strip_set("owner-a", ["AAPL"])
    db.strip_set("owner-b", ["PETR4"])
    assert db.strip_get("owner-a") == ["AAPL"]
    assert db.strip_get("owner-b") == ["PETR4"]


def test_strip_get_raises_on_a_database_failure_instead_of_looking_unsaved(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(db, "_DB", str(tmp_path / "strip.sqlite"))
    db.strip_set("owner-a", ["AAPL"])

    def broken():
        raise RuntimeError("disk I/O error")

    monkeypatch.setattr(db, "_conn", broken)
    with pytest.raises(RuntimeError):
        db.strip_get("owner-a")
