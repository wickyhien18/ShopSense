"""Offline evaluation CLI: popularity vs item-item, both splits, both surfaces.

Official number is the global time split (Project Note appendix J); the per-user
split is reported as a secondary number. Only `purchase` events count as relevant.

Usage:
    uv run python -m scripts.eval
    uv run python -m scripts.eval --k 10 --test-fraction 0.2
    python -m scripts.eval --events-npz data/events.npz   # no Postgres (Colab)

The DB is imported lazily, so the `--events-npz` path needs only numpy + scipy.
"""

import argparse
from collections import Counter, defaultdict
from itertools import islice
from typing import TYPE_CHECKING

from app.recsys.eval import (
    EvalResult,
    Interaction,
    Split,
    bootstrap_diff,
    evaluate,
    evaluate_anchor,
    global_split,
    temporal_split,
)
from app.recsys.item_item import ItemItemRecommender

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

EVENT_SCORE = {"view": 1.0, "cart": 3.0, "purchase": 5.0, "rating": 4.0}


def _is_purchase(event: Interaction) -> bool:
    return event.event_type == "purchase"


def _ranked(train: list[Interaction]) -> list[int]:
    counts = Counter(event.item_id for event in train)
    return [item_id for item_id, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]


def _popularity_fn(split: Split, category_of: dict[int, str | None]):
    """Tuned baseline: popularity inside the user's top category, global fallback."""
    ranked = _ranked(split.train)
    by_category: dict[str | None, list[int]] = defaultdict(list)
    for item_id in ranked:
        by_category[category_of.get(item_id)].append(item_id)

    by_user: dict[int, Counter] = defaultdict(Counter)
    for event in split.train:
        by_user[event.user_id][category_of.get(event.item_id)] += 1

    def pick(candidates: list[int], seen: set[int], k: int) -> list[int]:
        # Lazy: stop at k hits instead of scanning the whole catalogue per user.
        return list(islice((item for item in candidates if item not in seen), k))

    def recommend(user_id: int, k: int, seen: set[int]) -> list[int]:
        categories = by_user.get(user_id)
        if categories:
            top = categories.most_common(1)[0][0]
            picks = pick(by_category[top], seen, k)
            if picks:
                return picks
        return pick(ranked, seen, k)

    return recommend


def _anchor_cases(purchases: list[Interaction], split: Split) -> list[tuple[int, set[int]]]:
    """(anchor item, next purchase) pairs whose next purchase is in the test set."""
    test_pairs = {(e.user_id, e.item_id) for e in split.test if _is_purchase(e)}
    by_user: dict[int, list[Interaction]] = defaultdict(list)
    for event in purchases:
        by_user[event.user_id].append(event)

    cases: list[tuple[int, set[int]]] = []
    for rows in by_user.values():
        rows.sort(key=lambda e: e.ts)
        for anchor, nxt in zip(rows, rows[1:], strict=False):
            if anchor.item_id == nxt.item_id or anchor.ts >= nxt.ts:
                continue  # same-second purchases have no defined order
            if (anchor.user_id, nxt.item_id) in test_pairs:
                cases.append((anchor.item_id, {nxt.item_id}))
    return cases


def test_shape(split: Split, k: int) -> tuple[float, float]:
    """Recall ceiling and share of users with more relevant items than K (warm users only)."""
    train_users = {event.user_id for event in split.train}
    relevant: dict[int, set[int]] = defaultdict(set)
    for event in split.test:
        if _is_purchase(event) and event.user_id in train_users:
            relevant[event.user_id].add(event.item_id)
    if not relevant:
        return 0.0, 0.0
    ceiling = sum(min(k, len(v)) / len(v) for v in relevant.values()) / len(relevant)
    over_k = sum(len(v) > k for v in relevant.values()) / len(relevant)
    return ceiling, over_k


def load_from_db(db: "Session") -> tuple[list[Interaction], int, dict[int, str | None]]:
    from sqlalchemy import func, select

    from app.models import Event, Item

    rows = db.execute(select(Event.user_id, Event.item_id, Event.ts, Event.type)).all()
    n_items = db.scalar(select(func.count()).select_from(Item)) or 0
    interactions = [
        Interaction(user_id, item_id, ts, EVENT_SCORE.get(event_type, 1.0), event_type)
        for user_id, item_id, ts, event_type in rows
    ]
    category_of = dict(db.execute(select(Item.id, Item.category)).all())
    return interactions, n_items, category_of


def _splits(interactions: list[Interaction], test_fraction: float) -> dict[str, Split]:
    return {
        "global": global_split(interactions, test_fraction),
        "per-user": temporal_split(interactions, test_fraction),
    }


def _evaluate_splits(
    splits: dict[str, Split],
    interactions: list[Interaction],
    n_items: int,
    category_of: dict[int, str | None],
    k: int,
) -> dict[str, dict[str, EvalResult]]:
    purchases = [event for event in interactions if _is_purchase(event)]
    results: dict[str, dict[str, EvalResult]] = {}

    for name, split in splits.items():
        print(f"  [{name}] fitting item-item on {len(split.train)} train events", flush=True)
        model = ItemItemRecommender.fit((e.user_id, e.item_id, e.score) for e in split.train)
        popularity = _popularity_fn(split, category_of)
        ranked = _ranked(split.train)
        cases = _anchor_cases(purchases, split)

        def item_item(
            user_id: int, top_k: int, seen: set[int], _model: ItemItemRecommender = model
        ) -> list[int]:
            return [item for item, _ in _model.recommend(user_id, top_k, exclude_ids=seen)]

        def popularity_anchor(
            anchor: int, top_k: int, _seen: set[int], _ranked: list[int] = ranked
        ) -> list[int]:
            return [item for item in _ranked[: top_k + 1] if item != anchor][:top_k]

        def item_item_anchor(
            anchor: int, top_k: int, seen: set[int], _model: ItemItemRecommender = model
        ) -> list[int]:
            return [item for item, _ in _model.similar_items(anchor, top_k, exclude_ids=seen)]

        results[name] = {
            "popularity": evaluate(
                popularity,
                split,
                k=k,
                n_items=n_items,
                is_relevant=_is_purchase,
                skip_cold=True,
            ),
            "item-item": evaluate(
                item_item,
                split,
                k=k,
                n_items=n_items,
                is_relevant=_is_purchase,
                skip_cold=True,
            ),
            "popularity-anchor": evaluate_anchor(popularity_anchor, cases, k=k, n_items=n_items),
            "item-item-anchor": evaluate_anchor(item_item_anchor, cases, k=k, n_items=n_items),
        }
        print(f"  [{name}] done: {len(cases)} anchor cases", flush=True)
    return results


def run_eval(
    db: "Session | None" = None,
    *,
    npz: str | None = None,
    k: int = 10,
    test_fraction: float = 0.2,
) -> dict[str, dict[str, EvalResult]]:
    """Evaluate {split: {model: result}} for the personalised and anchor surfaces.

    Read events from Postgres (`db`) or from an exported .npz (`npz`).
    """
    if npz is not None:
        from app.recsys.dataset import load_events

        interactions, n_items, category_of = load_events(npz)
    elif db is not None:
        interactions, n_items, category_of = load_from_db(db)
    else:
        raise ValueError("run_eval needs a db session or an npz path")
    return _evaluate_splits(
        _splits(interactions, test_fraction), interactions, n_items, category_of, k
    )


def _interval(baseline: EvalResult, candidate: EvalResult) -> str:
    if not baseline.ndcgs or not candidate.ndcgs:
        return "n/a (no queries)"
    low, high = bootstrap_diff(baseline, candidate, metric="ndcg")
    verdict = "win" if low > 0 else "loss" if high < 0 else "no difference"
    return f"ndcg diff 95% CI [{low:+.4f}, {high:+.4f}] -> {verdict}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline eval on raw ShopSense events.")
    parser.add_argument("--k", type=int, default=10, help="Cutoff K for Recall@K and NDCG@K.")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="test fraction.")
    parser.add_argument(
        "--events-npz",
        help="read events from an .npz export instead of Postgres (for Colab)",
    )
    args = parser.parse_args()

    if args.events_npz:
        from app.recsys.dataset import load_events

        interactions, n_items, category_of = load_events(args.events_npz)
    else:
        from app.db import SessionLocal

        with SessionLocal() as db:
            interactions, n_items, category_of = load_from_db(db)

    splits = _splits(interactions, args.test_fraction)
    results = _evaluate_splits(splits, interactions, n_items, category_of, args.k)

    print(f"k={args.k} test_fraction={args.test_fraction} items={n_items}")
    for name, by_model in results.items():
        label = "OFFICIAL" if name == "global" else "secondary"
        ceiling, over_k = test_shape(splits[name], args.k)
        print(f"\n== {name} split ({label}) ==")
        print(f"  recall ceiling={ceiling:.4f}, users with |relevant|>K: {over_k:.2%}")
        for model_name, result in by_model.items():
            print(
                f"  {model_name:<20} queries={result.n_users:>4} recall={result.recall:.4f} "
                f"ndcg={result.ndcg:.4f} coverage={result.coverage:.4f} "
                f"cold_skipped={result.skipped_cold}"
            )
        print(
            f"  popularity vs item-item: {_interval(by_model['popularity'], by_model['item-item'])}"
        )
        print(
            "  popularity-anchor vs item-item-anchor: "
            f"{_interval(by_model['popularity-anchor'], by_model['item-item-anchor'])}"
        )


if __name__ == "__main__":
    main()
