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

from sqlalchemy import delete, insert, select, text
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


def _number(value: object) -> float | None:
    """Amazon writes a missing price/rating as an em dash or a numeric string."""
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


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
                price=_number(row.get("price")),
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
    # Core INSERT inside no_autoflush: a Session.flush() here would also push the
    # pending events out in tiny batches (3M reviews took 57 min because of it).
    with db.no_autoflush:
        user_id = db.execute(
            insert(User).values(email=f"{amazon_user}@amazon.local").returning(User.id)
        ).scalar_one()
    cache[amazon_user] = user_id
    return user_id


def _event_ts(raw: int) -> datetime:
    """Amazon Reviews'23 ships milliseconds; older dumps ship seconds."""
    seconds = raw / 1000 if raw > 100_000_000_000 else raw
    return datetime.fromtimestamp(seconds, tz=UTC)


def ingest(reviews: Path, meta: Path, limit: int, reset: bool) -> None:
    meta_rows = load_meta(meta, limit)
    print(f"loaded metadata for {len(meta_rows)} products")

    with SessionLocal() as db:
        if reset:
            # Row-by-row DELETE with FK checks took 30+ minutes on 700k rows;
            # TRUNCATE is instant. SQLite (tests) has no TRUNCATE.
            if db.get_bind().dialect.name == "postgresql":
                db.execute(
                    text("TRUNCATE interactions, events, items, users RESTART IDENTITY CASCADE")
                )
            else:
                db.execute(delete(Interaction))
                db.execute(delete(Event))
                db.execute(delete(Item))
                db.execute(delete(User))
            db.commit()

        item_ids = upsert_items(db, meta_rows)
        db.commit()
        print(f"items in db: {len(item_ids)}")

        # Preload the cache: one query instead of one SELECT per review.
        user_cache: dict[str, int] = {
            email.removesuffix("@amazon.local"): user_id
            for email, user_id in db.execute(select(User.email, User.id))
            if email.endswith("@amazon.local")
        }
        scores: dict[tuple[int, int], float] = {}
        last_ts: dict[tuple[int, int], datetime] = {}
        loaded = 0

        for row in _lines(reviews):
            parent = row.get("parent_asin")
            item_id = item_ids.get(parent)
            if item_id is None:
                continue

            user_id = get_or_create_user(db, row["user_id"], user_cache)
            ts = _event_ts(row.get("timestamp", 0))
            rating = _number(row.get("rating")) or 0.0

            # Only verified reviews are purchases; eval counts those as relevant.
            # Everything else is weaker training signal (rating >= 4 = positive).
            if row.get("verified_purchase"):
                event_type, weight = "purchase", EVENT_SCORE["purchase"]
            elif rating >= 4:
                event_type, weight = "rating", EVENT_SCORE["rating"]
            else:
                event_type, weight = "rating", 0.5

            db.add(
                Event(
                    user_id=user_id,
                    item_id=item_id,
                    type=event_type,
                    ts=ts,
                )
            )
            key = (user_id, item_id)
            scores[key] = scores.get(key, 0.0) + weight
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
