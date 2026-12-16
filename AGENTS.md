# AGENTS.md

## What this is

ShopSense: a FastAPI + Postgres recommender, built as a learning project. Every
new model is measured on the same offline eval and must beat
`app/services/recommend.py::popular_items`. Phases 0-1 are done; Phase 2
(BPR + implicit) is next. `Project Note.md` (Vietnamese) is the phase log —
status, design decisions, known gaps; read it before calling a red test a bug.

## Commands

First run: `make up` -> `make migrate` -> `make seed` -> `make run`.

```bash
make up        # docker: postgres+pgvector :5433, redis :6380 (health-checked)
make migrate   # alembic upgrade head
make seed      # 300 items / 80 users / 6000 events; no-op if items exist
make reset     # wipe and reseed
make run       # uvicorn --reload :8000, docs at /docs
make test      # pytest
make lint      # ruff check .
make fmt       # ruff format .
make check     # lint + test — run before calling anything done
```

- Single test: `uv run pytest tests/test_api.py::test_health -q`.
- `Failed to spawn: ...` from `uv run pytest`/`alembic` = stale `.venv` shebang;
  use `uv run python -m pytest -q` / `uv run python -m alembic ...` instead.
- Tests need no Docker and no migrations: `tests/conftest.py` builds the schema
  from `Base.metadata` on in-memory SQLite (StaticPool) and overrides `get_db`;
  use the `client` / `db_session` fixtures.
- New migration: `uv run alembic revision --autogenerate -m "..."`, then rename
  its id to the next sequential number (`0001`, `0002`, ...) — no hashes here.
- Dependencies: `uv add` / `uv add --dev`, so `uv.lock` stays current.

## Workflow: tests first (non-negotiable)

- Test **first**, run it, watch it fail for the expected reason — no production
  code without it; never test and implementation in the same step.
- A missing module may be a signature-only stub raising `NotImplementedError`, so
  one unfinished file can't break collection. Contract only: behaviour comes
  after the red test.
- Implement the minimum to pass, re-run the focused test, then `make check`.
- A red test is a finding: fix it only if it encodes the wrong contract, and say
  why. Never weaken a test to go green.

## Environment quirks

- **Non-default ports:** Postgres **5433**, Redis **6380**. `app/config.py`
  (pydantic-settings, `SHOPSENSE_` prefix) defaults match `docker-compose.yml`,
  so `.env` is optional.
- **Python pinned to 3.12 via `uv`** (system `python3` is 3.14). Don't bump
  `requires-python`; ML wheels lag.
- Tests use in-memory SQLite, production Postgres: keep models portable
  (`BigIntPK`), and put Postgres-only features (e.g. `CREATE EXTENSION vector`,
  migration `0001`) in migrations, not ORM models. New tables appear in tests via
  `Base.metadata` but still need an Alembic migration — tests won't catch that.
- Alembic reads the URL from `app/config.py` (`alembic/env.py` injects it);
  `alembic.ini`'s empty `sqlalchemy.url` is intentional.
- `POST /events` appends to `events` only, never `interactions`; with no worker,
  training data must be re-derived (seed/ingest) to see new events.

## Architecture rules

- Layers: `app/api` (routes) -> `app/services` (logic) -> `app/models`; routers
  registered explicitly in `app/main.py`.
- `app/recsys/` is pure Python/numpy/scipy: no FastAPI, `app.db`, or ORM imports;
  `app/api` imports no training libraries (PyTorch etc.). Ranking and eval stay
  testable without a database.
- `app/recsys/eval.py` evaluates `Interaction` rows, not ORM objects; build the
  temporal split from raw `events`.
- `app/services/recommend.py::popular_items` is the baseline to beat — never
  delete it.
- API responses carry a `model` field (`popularity`, `popularity-category`,
  `item-item`) that tests assert; keep it accurate when swapping recommenders.
- Shared request/response types live in `app/schemas.py` (Pydantic).
- `scripts/` are plain CLIs (`uv run python -m scripts.<name>`); `seed.py` and
  `ingest_amazon.py` both hardcode `EVENT_SCORE` — keep them in sync.

## Data gotchas

- Amazon Reviews'23: join on **`parent_asin`, not `asin`**; `rating >= 4` is the
  positive signal (ratings aren't purchases).
- `interactions` holds one `score` + `last_ts` per `(user, item)`, not history:
  rebuild the split from raw `events`.
- Split **temporally, never randomly** — random splits leak the future and
  inflate metrics.
- `events` is the raw append-only log, `interactions` is derived from it; keep
  raw events forever.

## Deliberate omissions (don't "fix" these)

- No Celery/Kafka/queue — batch jobs are plain CLI scripts (`scripts/`).
- No auth: `/me/recommendations` takes `user_id` as a query param for now.
- Ruff ignores `B008` for FastAPI `Depends`/`Query` (pyproject).
- No frontend; `/docs` is the client.
- Redis is provisioned in Docker but unused until Phase 5; don't assume caching.

## graphify

`graphify-out/` holds the knowledge graph (god nodes, communities, cross-file
links). `/graphify` means: use the graphify skill or instructions first.

- Before your first grep/search/source read on a codebase question, if
  `graphify-out/graph.json` exists run `graphify query "<question>"`; put that
  rule in every code-exploring subagent prompt. Read raw files only for lines the
  graph or an earlier read already located.
- `graphify path "<A>" "<B>"` (relationships), `graphify explain "<concept>"`,
  `graphify section "<heading>"` (prints the section, no file open) — all scoped
  subgraphs, far smaller than `GRAPH_REPORT.md` or raw grep.
- `graphify-out/wiki/index.md` is the broad-navigation entry point;
  `GRAPH_REPORT.md` only for broad architecture review or when the above fall
  short.
- Dirty `graphify-out/` files are normal after hooks/incremental updates, never a
  reason to skip; skip only for stale-graph tasks or if the user says so.
- After code changes: `graphify update .` (AST-only, no API cost).
- `graphify-out/graph.json` is rewritten whole each build — a large PR diff is
  expected, not churn; don't suggest skipping the rebuild.
