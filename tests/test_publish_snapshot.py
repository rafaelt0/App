"""Deterministic, offline tests for the snapshot publisher CLI and its workflow."""

import gzip
import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from backend import snapshot
from backend.news import _market_headlines
from utils import cache
from utils.portfolio_data import get_selic_rate


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/publish_snapshot.py"
WORKFLOW = ROOT / ".github/workflows/publish-cache-snapshot.yml"
KEEP_AWAKE = ROOT / ".github/workflows/keep-render-awake.yml"


def load_script():
    spec = importlib.util.spec_from_file_location("publish_snapshot_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def seed_healthy(fetched_at=None):
    fetched = time.time() - 60 if fetched_at is None else fetched_at
    headlines = {
        "ok": True,
        "as_of": "2026-12-04T18:00:00+00:00",
        "window_hours": 48,
        "articles": [],
    }
    assert get_selic_rate.seed(0.000_554, fetched_at=fetched)
    assert _market_headlines.seed(headlines, fetched_at=fetched)
    return fetched


def exported_entries(path):
    return json.loads(gzip.decompress(path.read_bytes()))["entries"]


@pytest.fixture(autouse=True)
def isolated_caches():
    cache.clear_all()
    yield
    cache.clear_all()


@pytest.fixture
def publisher(monkeypatch):
    module = load_script()
    monkeypatch.setattr(module.warmup, "warm", lambda: None)
    return module


def test_cli_exports_a_valid_snapshot_and_exits_zero(publisher, tmp_path, capsys):
    fetched = seed_healthy()
    output = tmp_path / "market-cache.json.gz"

    code = publisher.main(["--output", str(output)])

    assert code == 0
    payload = json.loads(gzip.decompress(output.read_bytes()))
    assert payload["schema_version"] == snapshot.SCHEMA_VERSION
    assert sorted(payload["entries"]) == ["headlines", "selic"]
    assert payload["entries"]["selic"]["fetched_at"] == fetched

    out = capsys.readouterr().out
    assert "2 datasets exportados" in out
    assert f"{len(snapshot.DATASETS) - 2} ausentes" in out
    assert re.search(r"\d+\.\d KB", out)
    assert re.search(r"\d+\.\ds", out)


def test_cli_summary_reports_zero_missing_when_every_cache_is_populated(publisher, tmp_path, monkeypatch, capsys):
    def save_everything(path, *, today=None):
        Path(path).write_bytes(b"snapshot")
        return {"exported": ["selic"], "missing": [], "size_bytes": 8}

    monkeypatch.setattr(publisher.snapshot, "save_snapshot_file", save_everything)

    assert publisher.main(["--output", str(tmp_path / "market-cache.json.gz")]) == 0
    assert "1 datasets exportados, 0 ausentes" in capsys.readouterr().out


def test_cli_default_output_is_market_cache_json_gz(publisher, tmp_path, monkeypatch):
    seed_healthy()
    monkeypatch.chdir(tmp_path)

    assert publisher.main([]) == 0
    assert exported_entries(tmp_path / "market-cache.json.gz")["selic"]["data"] == 0.000_554


def test_cli_exits_one_and_leaves_no_file_when_nothing_was_exported(publisher, tmp_path, capsys):
    output = tmp_path / "market-cache.json.gz"

    code = publisher.main(["--output", str(output)])

    assert code == 1
    assert not output.exists()
    captured = capsys.readouterr()
    assert "0 datasets exportados" in captured.out
    assert "Nenhum dataset" in captured.err


def test_cli_replaces_a_stale_output_when_nothing_was_exported(publisher, tmp_path):
    output = tmp_path / "market-cache.json.gz"
    output.write_bytes(b"old snapshot")

    assert publisher.main(["--output", str(output)]) == 1
    assert not output.exists()


def test_partial_provider_failure_still_publishes_the_healthy_datasets(publisher, tmp_path, monkeypatch, capsys):
    warmed = []

    def warm_only_some():
        warmed.append(True)
        seed_healthy()

    monkeypatch.setattr(publisher.warmup, "warm", warm_only_some)
    output = tmp_path / "market-cache.json.gz"

    code = publisher.main(["--output", str(output)])

    assert code == 0
    assert warmed == [True]
    assert sorted(exported_entries(output)) == ["headlines", "selic"]
    captured = capsys.readouterr()
    assert "2 datasets exportados" in captured.out
    assert f"{len(snapshot.DATASETS) - 2} ausentes" in captured.out
    assert "market_strip.quotes" in captured.err


def test_script_runs_directly_with_the_repository_on_sys_path():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert "--output" in result.stdout


def _yaml_document(text):
    try:
        import yaml
    except ImportError:  # PyYAML is not a runtime dependency; fall back to text checks.
        return None
    return yaml.safe_load(text)


def _workflow_document():
    assert WORKFLOW.is_file(), f"missing workflow: {WORKFLOW}"
    text = WORKFLOW.read_text(encoding="utf-8")
    return text, _yaml_document(text)


def test_publish_workflow_declares_schedule_dispatch_and_least_privilege():
    text, document = _workflow_document()

    if document is None:
        assert "name: Publish Market Cache Snapshot" in text
        assert 'cron: "*/30 12-22 * * 1-5"' in text
        assert "workflow_dispatch:" in text
        assert "group: publish-cache-snapshot" in text
        assert "cancel-in-progress: false" in text
        assert "contents: write" in text
        return

    assert document["name"] == "Publish Market Cache Snapshot"
    # PyYAML reads the unquoted "on" key as the boolean True.
    triggers = document.get("on", document.get(True))
    assert triggers["schedule"] == [{"cron": "*/30 12-22 * * 1-5"}]
    assert "workflow_dispatch" in triggers
    assert document["concurrency"] == {"group": "publish-cache-snapshot", "cancel-in-progress": False}
    assert document["permissions"] == {"contents": "write"}


def test_publish_job_installs_dependencies_runs_the_cli_and_uploads_the_asset():
    text, document = _workflow_document()

    if document is not None:
        job = document["jobs"]["publish"]
        assert job["runs-on"] == "ubuntu-latest"
        assert job["timeout-minutes"] == 15
        steps = job["steps"]
        assert any(step.get("uses") == "actions/checkout@v4" for step in steps)
        setup = next(step for step in steps if step.get("uses") == "actions/setup-python@v5")
        assert setup["with"] == {"python-version": "3.11", "cache": "pip"}
        assert any(step.get("run") == "pip install -r requirements.txt" for step in steps)
        publish = next(step for step in steps
                       if step.get("run") == "PYTHONPATH=. python scripts/publish_snapshot.py --output market-cache.json.gz")
        assert publish["env"] == {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        upload = next(step for step in steps if "gh release upload" in step.get("run", ""))
        assert upload["env"] == {"GH_TOKEN": "${{ secrets.GITHUB_TOKEN }}"}
        assert "gh release view cache-snapshot" in upload["run"]
        assert "gh release create cache-snapshot" in upload["run"]
        assert "--title \"Market Cache Snapshot\"" in upload["run"]
        assert "--latest=false" in upload["run"]
        assert "gh release upload cache-snapshot market-cache.json.gz --clobber" in upload["run"]
        return

    assert "uses: actions/checkout@v4" in text
    assert "uses: actions/setup-python@v5" in text
    assert 'python-version: "3.11"' in text
    assert "cache: pip" in text
    assert "run: pip install -r requirements.txt" in text
    assert "run: PYTHONPATH=. python scripts/publish_snapshot.py --output market-cache.json.gz" in text
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        assert f'{variable}: "1"' in text
    assert "GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}" in text
    assert "gh release view cache-snapshot" in text
    assert "gh release create cache-snapshot" in text
    assert "gh release upload cache-snapshot market-cache.json.gz --clobber" in text


def test_keep_render_awake_workflow_remains_intact():
    text = KEEP_AWAKE.read_text(encoding="utf-8")

    assert "name: Keep Render Awake" in text
    assert 'cron: "*/10 * * * *"' in text
    assert "Ping app" in text


def test_cli_exits_one_when_warmup_only_produces_empty_failure_placeholders(publisher, tmp_path, monkeypatch):
    import pandas as pd
    from utils.home_data import get_sector_peers

    def warm_empty_placeholder():
        get_sector_peers.seed(pd.DataFrame(), fetched_at=time.time() - 10)

    monkeypatch.setattr(publisher.warmup, "warm", warm_empty_placeholder)
    output = tmp_path / "empty-placeholder.json.gz"

    code = publisher.main(["--output", str(output)])

    assert code == 1
    assert not output.exists()
