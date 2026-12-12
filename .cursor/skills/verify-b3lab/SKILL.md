---
name: verify-b3lab
description: Launch an isolated B3Lab instance (Next.js UI + private FastAPI, scratch SQLite) and drive its five Portuguese pages in headless Chromium over CDP, capturing ARIA snapshots, screenshots, CSV downloads, and SQLite rows as proof. Use when you must prove a B3Lab UI/API change works end to end the way a user would exercise it.
---

# Verify B3Lab

The procedure is shared by every agent tool and lives outside this folder:

1. Read [`docs/verify.md`](../../../docs/verify.md) and follow it.
2. Then read the feature index [`docs/verify/README.md`](../../../docs/verify/README.md) and the matching feature file.

Commands run from the repo root through `scripts/verify/b3lab-verify`.
