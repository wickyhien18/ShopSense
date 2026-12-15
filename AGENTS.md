# AGENTS.md

## What this is

ShopSense: a FastAPI + Postgres recommender, used as a learning project.
Baseline first: every new model is measured on the same offline eval and must
beat `app/services/recommend.py::popular_items`. Phases 0 and 1 are complete;
Phase 2 (BPR + implicit) is next.

`Project Note.md` (Vietnamese) is the phase log: current status, design
decisions, and known gaps. Check it before assuming a red test is a bug.

## Commands

`make` targets encode the required order. First run:
`make up` -> `make migrate` -> `make seed` -> `make run`.

```bash
make up        # docker: postgres+pgvector on :5433, redis on :6380 (health-checked)
make migrate   # alembic upgrade head
make seed      # 300 items / 80 users / 6000 events; no-ops if items already exist
make reset     # wipe and reseed
make run       # uvicorn --reload on :8000, docs at /docs
make test      # pytest
make lint      # ruff check .
make fmt       # ruff format .
make check     # lint + test — run before calling anything done
```

- Single test: `uv run pytest tests/test_api.py::test_health -q`.
- If `uv run pytest` / `uv run alembic` fails with `Failed to spawn: ...`, this
  checkout's `.venv` has a stale absolute shebang; use `uv run python -m pytest -q`
  / `uv run python -m alembic ...` (and `make lint`) for the same checks.
- Tests need no Docker and no migrations: `tests/conftest.py` builds the schema
  from `Base.metadata` on in-memory SQLite (StaticPool) and overrides `get_db`.
  Use the `client` / `db_session` fixtures.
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
  models. New tables appear in SQLite tests automatically via `Base.metadata`,
  but still need an Alembic migration for Postgres — tests will not catch a
  missing migration.
- Alembic gets the DB URL from `app/config.py` (`alembic/env.py` injects it);
  `alembic.ini` intentionally has an empty `sqlalchemy.url`.
- `POST /events` appends to `events` only; it never updates `interactions`.
  There is no worker, so training data must be re-derived (seed/ingest scripts)
  to see new events.

## Architecture rules

- Layering: `app/api` (routes) -> `app/services` (logic) -> `app/models`.
  Routers are registered explicitly in `app/main.py`.
- `app/recsys/` is pure Python/numpy/scipy: it must not import FastAPI,
  `app.db`, or ORM models. `app/api` must not import training libraries
  (PyTorch etc.). Keep ranking and eval logic testable without a database.
- `app/recsys/eval.py` evaluates `Interaction` rows, not ORM objects; build the
  temporal split from raw `events` (see Data gotchas).
- `app/services/recommend.py::popular_items` is the baseline every new model
  must beat in offline eval. Never delete it.
- API responses carry a `model` field (`popularity`, `popularity-category`,
  `item-item`); tests assert it, so keep it accurate when swapping a recommender.
- Shared request/response types live in `app/schemas.py` (Pydantic).
- `scripts/` are plain CLIs (`uv run python -m scripts.<name>`). Both `seed.py`
  and `ingest_amazon.py` hardcode `EVENT_SCORE` weights — keep them in sync.

## Data gotchas

- Amazon Reviews'23: join on **`parent_asin`, not `asin`**. Ratings are not
  purchases; `rating >= 4` is treated as positive signal.
- `interactions` stores one `score` + `last_ts` per `(user, item)`, not full
  history. Rebuild a temporal split from raw `events`, not from `interactions`.
- Interaction data must be **split temporally**, never randomly — random splits
  leak the future and inflate metrics.
- `events` is the raw, append-only log; `interactions` is the training matrix
  derived from it. Keep raw events forever.

## Deliberate omissions (don't "fix" these)

- No Celery/Kafka/queue yet — batch jobs are plain CLI scripts (`scripts/`).
- No auth: `/me/recommendations` takes `user_id` as a query param for now.
- Ruff ignores `B008` for FastAPI `Depends`/`Query` (configured in pyproject).
- No frontend; `/docs` is the client.
- Redis is provisioned in Docker but unused until Phase 5; don't assume caching
  exists.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. When the answer is under a Markdown heading, `graphify section "<heading>"` prints that section's text, so the .md need not be opened. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
