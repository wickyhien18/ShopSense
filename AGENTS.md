# AGENTS.md

## What this is

ShopSense: a FastAPI + Postgres recommender, used as a learning project.
Phase 0 is complete (API, schema, seed, ingest, popularity baseline). Each later
model must beat the existing popularity baseline in offline eval.

## Commands

`make` targets encode the required order. First run:
`make up` -> `make migrate` -> `make seed` -> `make run`.

```bash
make up        # docker: postgres+pgvector on :5433, redis on :6380 (health-checked)
make migrate   # alembic upgrade head
make seed      # 300 items / 80 users / 6000 events; no-ops if items already exist
make reset     # wipe and reseed
make run       # uvicorn --reload on :8000, docs at /docs
make fmt       # ruff format
make check     # ruff check, then pytest — run before calling anything done
```

- Single test: `uv run pytest tests/test_api.py::test_health -q`.
- Tests need no Docker and no migrations: `tests/conftest.py` builds the schema
  from `Base.metadata` on in-memory SQLite and overrides `get_db`.
- New migration: `uv run alembic revision --autogenerate -m "..."`, then rename
  the revision id to the next sequential number (`0001`, `0002`, ...) — this
  repo uses sequential ids, not Alembic's generated hashes.
- Add dependencies with `uv add` / `uv add --dev` so `uv.lock` stays current.

## Workflow: tests first (non-negotiable)

- Write or update the test **before** any implementation code, then run it and
  watch it fail for the expected reason.
- Never add production code without a failing test that demands it. Do not
  write the test and the implementation in the same step.
- While a module is missing, a signature-only stub that raises
  `NotImplementedError` is acceptable so one unfinished file does not break
  test collection. The stub is contract only — behaviour still comes after the
  red test.
- Implement the minimum to pass, re-run the focused test
  (`uv run pytest tests/test_x.py -q`), then run `make check`.
- A failing test is a finding, not an obstacle: fix the test only if it encodes
  the wrong contract, and say why. Never weaken a test just to go green.

## Environment quirks

- **Ports are non-default:** Postgres host **5433**, Redis host **6380**.
  `app/config.py` (pydantic-settings, `SHOPSENSE_` prefix) has defaults matching
  `docker-compose.yml`, so a `.env` is optional.
- **Python is pinned to 3.12 via `uv`** (system `python3` is 3.14). Don't bump
  `requires-python`; ML wheels lag behind new Python releases.
- Tests run on in-memory SQLite, production on Postgres. Keep models portable
  (`BigIntPK` in `app/models.py`); Postgres-only features (e.g.
  `CREATE EXTENSION vector` in migration `0001`) belong in migrations, not ORM
  models.
- Alembic gets the DB URL from `app/config.py` (`alembic/env.py` injects it);
  `alembic.ini` intentionally has an empty `sqlalchemy.url`.
- `POST /events` appends to `events` only; it never updates `interactions`.
  Training data must be re-derived (seed/ingest scripts) to see new events.

## Architecture rules

- Layering: `app/api` (routes) -> `app/services` (logic) -> `app/models`.
  Routers are registered explicitly in `app/main.py`.
- When adding `app/recsys/`: it must not import FastAPI, and `app/api` must not
  import PyTorch. This keeps models testable and swappable.
- `app/services/recommend.py::popular_items` is the baseline every new model
  must beat in offline eval. Never delete it.
- Shared request/response types live in `app/schemas.py` (Pydantic).
- `scripts/` are plain CLIs (`uv run python -m scripts.<name>`). Both `seed.py`
  and `ingest_amazon.py` hardcode `EVENT_SCORE` weights — keep them in sync.

## Data gotchas

- Amazon Reviews'23: join on **`parent_asin`, not `asin`**. Ratings are not
  purchases; `rating >= 4` is treated as positive signal.
- Interaction data must be **split temporally**, never randomly — random splits
  leak the future and inflate metrics.
- `events` is the raw, append-only log; `interactions` is the training matrix
  derived from it. Keep raw events forever.

## Deliberate omissions (don't "fix" these)

- No Celery/Kafka/queue yet — batch jobs are plain CLI scripts (`scripts/`).
- No auth: `/me/recommendations` takes `user_id` as a query param for now.
- Ruff ignores `B008` for FastAPI `Depends`/`Query` (configured in pyproject).
- No frontend; `/docs` is the client.
