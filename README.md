# ShopSense

An e-commerce recommender, built to learn backend engineering and ML/DL on one
real codebase. Baseline first, then better models — each one measured against
the one before.

## Quickstart

```bash
cp .env.example .env      # optional; sensible defaults are built in
make up                   # postgres (pgvector) + redis in docker
make migrate              # create schema
make seed                 # 300 items / 80 users / 6000 events
make run                  # http://127.0.0.1:8000/docs
```

Run tests and lint:

```bash
make check                # ruff + pytest
```

## Endpoints

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | DB check + item count |
| GET | `/products?q=&category=&cursor=&limit=` | keyset pagination |
| GET | `/products/{id}` | 404 if missing |
| GET | `/products/{id}/similar` | item-item cosine, fallback popularity-by-category |
| GET | `/me/recommendations?user_id=` | item-item cosine, fallback popularity |
| POST | `/users` | idempotent by email |
| POST | `/events` | `view` / `cart` / `purchase` / `rating` |

Interactive docs: `/docs`.

## Real data

Synthetic seed is for speed. For the real thing, download one category from
[Amazon Reviews'23](https://amazon-reviews-2023.github.io/) and ingest it:

```bash
uv run python -m scripts.ingest_amazon \
  --reviews data/Video_Games.jsonl --meta data/meta_Video_Games.jsonl \
  --limit 500000 --reset
uv run python -m scripts.ingest_stats --reviews data/Video_Games.jsonl
```

`--limit` counts products, so keep it above the meta file's line count. Pick a
dense category: `All_Beauty` averages ~1.1 purchases per user, too sparse to
measure "next purchase" (numbers in `Project_Note.md`).

Eval also runs without Postgres (e.g. Colab): export once, upload the file to
Drive, run `notebooks/eval_colab.ipynb` — see `notebooks/README.md`.

```bash
uv run python -m scripts.export_events --out data/events_Video_Games.npz   # ~47 MB
```

## Roadmap

0. ✅ Skeleton: API, schema, seed, ingest, popularity baseline
1. ✅ Item-item cosine + offline eval harness (Recall@K, NDCG@K, coverage)
2. Tune item-item, speed up eval, then BPR from scratch, then `implicit`
3. Two-tower retrieval + pgvector/FAISS
4. LightGBM ranker
5. Redis-cached serving + A/B assignment
6. SASRec
