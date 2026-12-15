"""Offline evaluation: temporal split + ranking metrics.

Pure Python only: no FastAPI, no app.db, no ORM imports.
"""

import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from itertools import islice


@dataclass(frozen=True)
class Interaction:
    user_id: int
    item_id: int
    ts: datetime
    score: float = 1.0


@dataclass(frozen=True)
class Split:
    train: list[Interaction]
    test: list[Interaction]


@dataclass(frozen=True)
class EvalResult:
    n_users: int
    recall: float
    ndcg: float
    coverage: float


RecommendFn = Callable[[int, int, set[int]], list[int]]


def temporal_split(interactions: Iterable[Interaction], test_fraction: float = 0.2) -> Split:
    """Hold out each user's most recent interactions, never a random sample."""
    if not 0 < test_fraction < 1:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")

    by_user: dict[int, list[Interaction]] = defaultdict(list)
    for interaction in interactions:
        by_user[interaction.user_id].append(interaction)

    train: list[Interaction] = []
    test: list[Interaction] = []
    for user_id in sorted(by_user):
        user_events = sorted(by_user[user_id], key=lambda e: (e.ts, e.item_id))
        if len(user_events) < 2:
            train.extend(user_events)
            continue
        n_test = min(len(user_events) - 1, max(1, round(len(user_events) * test_fraction)))
        train.extend(user_events[:-n_test])
        test.extend(user_events[-n_test:])

    return Split(train=train, test=test)


def recall_at_k(recommended: Iterable[int], relevant: set[int], k: int) -> float:
    """Share of relevant items that appear in the top-k, over len(relevant)."""
    if not relevant or k <= 0:
        return 0.0
    top_k = dict.fromkeys(islice(recommended, k))
    hits = sum(1 for item_id in top_k if item_id in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: Iterable[int], relevant: set[int], k: int) -> float:
    """Binary-relevance nDCG@k with the usual log2 discount."""
    if not relevant or k <= 0:
        return 0.0
    top_k = list(dict.fromkeys(islice(recommended, k)))
    dcg = sum(
        1.0 / math.log2(rank + 2) for rank, item_id in enumerate(top_k) if item_id in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def coverage(recommended_by_user: dict[int, list[int]], n_items: int) -> float:
    """Distinct recommended items divided by catalogue size."""
    if n_items <= 0:
        return 0.0
    unique_items = {item_id for items in recommended_by_user.values() for item_id in items}
    return len(unique_items) / n_items


def evaluate(recommend_fn: RecommendFn, split: Split, *, k: int, n_items: int) -> EvalResult:
    """Run recommend_fn per test user and average recall/ndcg, then coverage."""
    seen_by_user: dict[int, set[int]] = defaultdict(set)
    for interaction in split.train:
        seen_by_user[interaction.user_id].add(interaction.item_id)

    relevant_by_user: dict[int, set[int]] = defaultdict(set)
    for interaction in split.test:
        relevant_by_user[interaction.user_id].add(interaction.item_id)

    if not relevant_by_user:
        return EvalResult(n_users=0, recall=0.0, ndcg=0.0, coverage=0.0)

    recommended_by_user: dict[int, list[int]] = {}
    total_recall = 0.0
    total_ndcg = 0.0
    for user_id, relevant in relevant_by_user.items():
        recs = list(islice(recommend_fn(user_id, k, seen_by_user.get(user_id, set())), k))
        recommended_by_user[user_id] = recs
        total_recall += recall_at_k(recs, relevant, k)
        total_ndcg += ndcg_at_k(recs, relevant, k)

    n_users = len(relevant_by_user)
    return EvalResult(
        n_users=n_users,
        recall=total_recall / n_users,
        ndcg=total_ndcg / n_users,
        coverage=coverage(recommended_by_user, n_items),
    )
