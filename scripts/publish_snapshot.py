"""Warm the shared market caches and publish them as a gzip JSON snapshot.

Runs in CI on a schedule: each pass refreshes the rolling ``cache-snapshot``
release asset that B3Lab hydrates on cold starts.

    PYTHONPATH=. python scripts/publish_snapshot.py --output market-cache.json.gz
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import snapshot, warmup  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Warm the caches, write the snapshot, and report whether it is publishable."""
    parser = argparse.ArgumentParser(description="Publica um snapshot dos caches de mercado do B3Lab.")
    parser.add_argument("--output", default="market-cache.json.gz")
    args = parser.parse_args(argv)

    started = time.monotonic()
    warmup.warm()
    summary = snapshot.save_snapshot_file(args.output)
    elapsed = time.monotonic() - started

    exported, missing = summary["exported"], summary["missing"]
    size_kb = Path(args.output).stat().st_size / 1024
    print(f"{len(exported)} datasets exportados, {len(missing)} ausentes, "
          f"{size_kb:.1f} KB em {elapsed:.1f}s")

    if missing:
        print("Datasets sem cache após o warm-up: " + ", ".join(missing), file=sys.stderr)
    if not exported:
        print("Nenhum dataset foi exportado; o snapshot não será publicado.", file=sys.stderr)
        Path(args.output).unlink(missing_ok=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
