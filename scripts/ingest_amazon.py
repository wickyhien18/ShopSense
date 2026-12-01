"""Load real Amazon Reviews'23 data into ShopSense.

Download a category from https://amazon-reviews-2023.github.io/ (small ones first,
e.g. All_Beauty), then:

    uv run python -m scripts.ingest_amazon \
        --reviews data/All_Beauty.jsonl.gz \
        --meta data/meta_All_Beauty.jsonl.gz \
        --limit 50000

Notes:
  * Join reviews to metadata on `parent_asin`, never `asin`.
  * Ratings are not purchases; treat rating >= 4 as a positive signal.
"""

import argparse
import gzip
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.models import Event, Interaction, Item, User

EVENT_SCORE = {"view": 1.0, "cart": 3.0, "purchase": 5.0, "rating": 4.0}


def _lines(path: Path) -> Iterator[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_meta(path: Path, limit: int) -> dict[str, dict]:
    meta: dict[str, dict] = {}
    for row in _lines(path):
        parent = row.get("parent_asin")
        if not parent or parent in meta:
            continue
        meta[parent] = row
        if len(meta) >= limit:
            break
    return meta


def upsert_items(db: Session, meta: dict[str, dict]) -> dict[str, int]:
    existing = {
        asin: item_id for asin, item_id in db.execute(select(Item.parent_asin, Item.id)).all()
    }
    new_items = []
    for asin, row in meta.items():
        if asin in existing:
            continue
        images = row.get("images") or []
        new_items.append(
            Item(
                parent_asin=asin,
                title=(row.get("title") or "Untitled")[:2000],
                description="\n".join(row.get("description") or []) or None,
                category=row.get("main_category"),
                price=row.get("price"),
                image_url=(images[0].get("large") if images else None),
            )
        )
    if new_items:
        db.add_all(new_items)
        db.flush()
    return {asin: item_id for asin, item_id in db.execute(select(Item.parent_asin, Item.id)).all()}


def get_or_create_user(db: Session, amazon_user: str, cache: dict[str, int]) -> int:
    if amazon_user in cache:
        return cache[amazon_user]
    email = f"{amazon_user}@amazon.local"
    user = db.scalar(select(User).where(User.email == email))
    if user is None:
        user = User(email=email)
        db.add(user)
        db.flush()
    cache[amazon_user] = user.id
    return user.id


def ingest(reviews: Path, meta: Path, limit: int, reset: bool) -> None:
    meta_rows = load_meta(meta, limit)
    print(f"loaded metadata for {len(meta_rows)} products")

    with SessionLocal() as db:
        if reset:
            db.execute(delete(Interaction))
            db.execute(delete(Event))
            db.commit()

        item_ids = upsert_items(db, meta_rows)
        db.commit()
        print(f"items in db: {len(item_ids)}")

        user_cache: dict[str, int] = {}
        scores: dict[tuple[int, int], float] = {}
        last_ts: dict[tuple[int, int], datetime] = {}
        loaded = 0

        for row in _lines(reviews):
            parent = row.get("parent_asin")
            item_id = item_ids.get(parent)
            if item_id is None:
                continue

            user_id = get_or_create_user(db, row["user_id"], user_cache)
            ts = datetime.fromtimestamp(row.get("timestamp", 0), tz=UTC)
            rating = float(row.get("rating", 0))

            db.add(
                Event(
                    user_id=user_id,
                    item_id=item_id,
                    type="rating",
                    ts=ts,
                )
            )
            key = (user_id, item_id)
            # rating >= 4 is positive signal; lower ratings are weak/negative.
            scores[key] = scores.get(key, 0.0) + (EVENT_SCORE["rating"] if rating >= 4 else 0.5)
            last_ts[key] = max(last_ts.get(key, ts), ts)

            loaded += 1
            if loaded % 5000 == 0:
                db.commit()
                print(f"  {loaded} reviews ingested")

        db.flush()
        db.add_all(
            Interaction(user_id=u, item_id=i, score=s, last_ts=last_ts[(u, i)])
            for (u, i), s in scores.items()
        )
        db.commit()

        print(f"done: {loaded} reviews, {len(user_cache)} users, {len(scores)} interactions")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Amazon Reviews'23")
    parser.add_argument("--reviews", type=Path, required=True, help="*_reviews jsonl(.gz)")
    parser.add_argument("--meta", type=Path, required=True, help="meta_* jsonl(.gz)")
    parser.add_argument("--limit", type=int, default=50_000, help="max products")
    parser.add_argument("--reset", action="store_true", help="wipe events/interactions first")
    args = parser.parse_args()
    ingest(args.reviews, args.meta, args.limit, args.reset)


if __name__ == "__main__":
    main()
