"""Deterministic synthetic dataset so the app works without downloading anything.

Usage:
    uv run python -m scripts.seed
    uv run python -m scripts.seed --reset
"""

import argparse
import random
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, func, select

from app.db import SessionLocal
from app.models import Event, Interaction, Item, User

CATEGORIES = ["beauty", "electronics", "books", "home", "sports"]
N_ITEMS = 300
N_USERS = 80
N_EVENTS = 6000

EVENT_WEIGHTS = [("view", 0.70), ("cart", 0.18), ("purchase", 0.08), ("rating", 0.04)]
EVENT_SCORE = {"view": 1.0, "cart": 3.0, "purchase": 5.0, "rating": 4.0}


def _pick_event_type(rng: random.Random) -> str:
    r = rng.random()
    acc = 0.0
    for name, weight in EVENT_WEIGHTS:
        acc += weight
        if r <= acc:
            return name
    return EVENT_WEIGHTS[-1][0]


def seed(reset: bool = False) -> None:
    rng = random.Random(42)

    with SessionLocal() as db:
        if reset:
            db.execute(delete(Interaction))
            db.execute(delete(Event))
            db.execute(delete(Item))
            db.execute(delete(User))
            db.commit()

        existing = db.scalar(select(func.count()).select_from(Item)) or 0
        if existing:
            print(f"already seeded ({existing} items). use --reset to wipe.")
            return

        users = [User(email=f"user{i:03d}@example.com") for i in range(1, N_USERS + 1)]
        db.add_all(users)
        db.flush()

        items = []
        for i in range(1, N_ITEMS + 1):
            category = CATEGORIES[i % len(CATEGORIES)]
            items.append(
                Item(
                    parent_asin=f"B{i:08d}",
                    title=f"{category.title()} Product {i}",
                    description=f"A {category} item numbered {i} for demo purposes.",
                    category=category,
                    price=round(rng.uniform(5, 250), 2),
                )
            )
        db.add_all(items)
        db.flush()

        now = datetime.now(UTC)
        scores: dict[tuple[int, int], float] = {}
        last_ts: dict[tuple[int, int], datetime] = {}

        for _ in range(N_EVENTS):
            user = rng.choice(users)
            # Bias users toward a favourite category so the data has learnable signal.
            fav = CATEGORIES[user.id % len(CATEGORIES)]
            if rng.random() < 0.65:
                candidates = [it for it in items if it.category == fav]
            else:
                candidates = items
            item = rng.choice(candidates)

            etype = _pick_event_type(rng)
            ts = now - timedelta(days=rng.uniform(0, 90), seconds=rng.uniform(0, 86400))
            db.add(
                Event(
                    user_id=user.id,
                    item_id=item.id,
                    type=etype,
                    ts=ts,
                    session_id=f"s{rng.randrange(1, 500)}",
                )
            )

            key = (user.id, item.id)
            scores[key] = scores.get(key, 0.0) + EVENT_SCORE[etype]
            last_ts[key] = max(last_ts.get(key, ts), ts)

        db.flush()
        db.add_all(
            Interaction(user_id=u, item_id=i, score=s, last_ts=last_ts[(u, i)])
            for (u, i), s in scores.items()
        )
        db.commit()

        print(
            f"seeded {len(users)} users, {len(items)} items, "
            f"{N_EVENTS} events, {len(scores)} interactions"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed ShopSense with synthetic data")
    parser.add_argument("--reset", action="store_true", help="wipe existing rows first")
    args = parser.parse_args()
    seed(reset=args.reset)


if __name__ == "__main__":
    main()
