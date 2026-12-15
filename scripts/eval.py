"""Offline evaluation CLI comparing popularity baseline vs item-item cosine.

Usage:
    uv run python -m scripts.eval
    uv run python -m scripts.eval --k 10 --test-fraction 0.2
"""

import argparse
from collections import Counter

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.models import Event, Item
from app.recsys.eval import EvalResult, Interaction, evaluate, temporal_split
from app.recsys.item_item import ItemItemRecommender

EVENT_SCORE = {"view": 1.0, "cart": 3.0, "purchase": 5.0, "rating": 4.0}


def run_eval(db: Session, *, k: int = 10, test_fraction: float = 0.2) -> dict[str, EvalResult]:
    """Build a temporal split from raw events and evaluate popularity vs item-item."""
    events = db.scalars(select(Event)).all()
    n_items = db.scalar(select(func.count()).select_from(Item)) or 0

    interactions = [
        Interaction(
            user_id=e.user_id,
            item_id=e.item_id,
            ts=e.ts,
            score=EVENT_SCORE.get(e.type, 1.0),
        )
        for e in events
    ]
    split = temporal_split(interactions, test_fraction=test_fraction)

    popularity_counts: Counter[int] = Counter()
    for row in split.train:
        popularity_counts[row.item_id] += 1
    ranked_popular = [
        item_id for item_id, _ in sorted(popularity_counts.items(), key=lambda x: (-x[1], x[0]))
    ]

    def recommend_popularity(_user_id: int, top_k: int, seen: set[int]) -> list[int]:
        return [item_id for item_id in ranked_popular if item_id not in seen][:top_k]

    model = ItemItemRecommender.fit((row.user_id, row.item_id, row.score) for row in split.train)

    def recommend_item_item(user_id: int, top_k: int, seen: set[int]) -> list[int]:
        return [item_id for item_id, _ in model.recommend(user_id, top_k, exclude_ids=seen)]

    return {
        "popularity": evaluate(recommend_popularity, split, k=k, n_items=n_items),
        "item-item": evaluate(recommend_item_item, split, k=k, n_items=n_items),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline eval on raw ShopSense events.")
    parser.add_argument("--k", type=int, default=10, help="Cutoff K for Recall@K and NDCG@K.")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Per-user test fraction.")
    args = parser.parse_args()

    with SessionLocal() as db:
        results = run_eval(db, k=args.k, test_fraction=args.test_fraction)

    print(
        f"{'model':<14} {'users':>6} {'recall@' + str(args.k):>10} "
        f"{'ndcg@' + str(args.k):>10} {'coverage':>10}"
    )
    for name, res in results.items():
        print(
            f"{name:<14} {res.n_users:>6} {res.recall:>10.4f} "
            f"{res.ndcg:>10.4f} {res.coverage:>10.4f}"
        )


if __name__ == "__main__":
    main()
