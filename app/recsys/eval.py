"""Offline evaluation: temporal splits + ranking metrics.

Pure Python only: no FastAPI, no app.db, no ORM imports.

One contract for every recommender, both surfaces:
    fn(query_id, k, seen_item_ids) -> ranked item ids
`query_id` is a user id for the personalised surface or an anchor item id for
the product page. `evaluate` and `evaluate_anchor` share the same metrics.
"""

import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from itertools import islice

import numpy as np


@dataclass(frozen=True)
class Interaction:
    user_id: int
    item_id: int
    ts: datetime
    score: float = 1.0
    event_type: str = "purchase"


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
    # Per-query values in the same order for every model on the same split;
    # bootstrap_diff resamples them jointly (paired, by user).
    recalls: tuple[float, ...] = ()
    ndcgs: tuple[float, ...] = ()
    # Test users with no train event: skipped when the caller asks for warm users.
    skipped_cold: int = 0


RecommendFn = Callable[[int, int, set[int]], list[int]]
SimilarFn = RecommendFn


def _validate_fraction(test_fraction: float) -> None:
    if not 0 < test_fraction < 1:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")


def temporal_split(interactions: Iterable[Interaction], test_fraction: float = 0.2) -> Split:
    """Hold out each user's most recent interactions, never a random sample."""
    _validate_fraction(test_fraction)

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


def global_split(interactions: Iterable[Interaction], test_fraction: float = 0.2) -> Split:
    """Cut once on the wall clock: the official split, no cross-user leakage."""
    _validate_fraction(test_fraction)

    ordered = sorted(interactions, key=lambda e: (e.ts, e.user_id, e.item_id))
    if len(ordered) < 2:
        raise ValueError("need at least two interactions to split")

    split_at = len(ordered) - max(1, round(len(ordered) * test_fraction))
    # Events sharing the boundary timestamp cannot be ordered, so they stay in train.
    while split_at < len(ordered) and ordered[split_at].ts == ordered[split_at - 1].ts:
        split_at += 1
    if split_at >= len(ordered):
        raise ValueError("cannot split: every event has the same timestamp")

    return Split(train=ordered[:split_at], test=ordered[split_at:])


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


def coverage(recommended_by_query: dict[int, list[int]], n_items: int) -> float:
    """Distinct recommended items divided by catalogue size."""
    if n_items <= 0:
        return 0.0
    unique_items = {item_id for items in recommended_by_query.values() for item_id in items}
    return len(unique_items) / n_items


def _score_queries(
    recommend_fn: RecommendFn,
    queries: Iterable[tuple[int, set[int]]],
    seen: dict[int, set[int]],
    *,
    k: int,
    n_items: int,
    skipped_cold: int = 0,
) -> EvalResult:
    cases = list(queries)
    if not cases:
        return EvalResult(n_users=0, recall=0.0, ndcg=0.0, coverage=0.0, skipped_cold=skipped_cold)

    recommended: dict[int, list[int]] = {}
    recalls: list[float] = []
    ndcgs: list[float] = []
    for index, (query_id, relevant) in enumerate(cases):
        recs = list(islice(recommend_fn(query_id, k, seen.get(query_id, set())), k))
        recommended[index] = recs
        recalls.append(recall_at_k(recs, relevant, k))
        ndcgs.append(ndcg_at_k(recs, relevant, k))

    return EvalResult(
        n_users=len(cases),
        recall=sum(recalls) / len(recalls),
        ndcg=sum(ndcgs) / len(ndcgs),
        coverage=coverage(recommended, n_items),
        recalls=tuple(recalls),
        ndcgs=tuple(ndcgs),
        skipped_cold=skipped_cold,
    )


def evaluate(
    recommend_fn: RecommendFn,
    split: Split,
    *,
    k: int,
    n_items: int,
    is_relevant: Callable[[Interaction], bool] | None = None,
    skip_cold: bool = False,
) -> EvalResult:
    """Score recommend_fn per test user; only is_relevant events count as hits.

    With skip_cold, test users who have no training event are dropped and counted
    in `skipped_cold`: a global time split leaves late joiners without history.
    """
    seen_by_user: dict[int, set[int]] = defaultdict(set)
    for interaction in split.train:
        seen_by_user[interaction.user_id].add(interaction.item_id)

    relevant_by_user: dict[int, set[int]] = defaultdict(set)
    for interaction in split.test:
        if is_relevant is None or is_relevant(interaction):
            relevant_by_user[interaction.user_id].add(interaction.item_id)

    if not skip_cold:
        return _score_queries(
            recommend_fn,
            relevant_by_user.items(),
            seen_by_user,
            k=k,
            n_items=n_items,
        )

    warm = [(user, rel) for user, rel in relevant_by_user.items() if user in seen_by_user]
    return _score_queries(
        recommend_fn,
        warm,
        seen_by_user,
        k=k,
        n_items=n_items,
        skipped_cold=len(relevant_by_user) - len(warm),
    )


def evaluate_anchor(
    similar_fn: SimilarFn,
    cases: Iterable[tuple[int, set[int]]],
    *,
    k: int,
    n_items: int,
) -> EvalResult:
    """Product page: for each (anchor item, relevant items) case, rank from the anchor.

    The anchor is known at serving time and the user is not, so no `seen` set
    is passed. With one relevant item per case, recall is the hit rate.
    """
    return _score_queries(similar_fn, cases, {}, k=k, n_items=n_items)


def bootstrap_diff(
    baseline: EvalResult,
    candidate: EvalResult,
    *,
    metric: str = "ndcg",
    resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile interval for mean(candidate - baseline), resampling users jointly."""
    if metric not in {"recall", "ndcg"}:
        raise ValueError(f"metric must be 'recall' or 'ndcg', got {metric!r}")
    a = baseline.recalls if metric == "recall" else baseline.ndcgs
    b = candidate.recalls if metric == "recall" else candidate.ndcgs
    if not a or len(a) != len(b):
        raise ValueError("both results must come from the same split, with users scored")

    rng = np.random.default_rng(seed)
    diffs = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    n = len(diffs)
    means = np.empty(resamples)
    for i in range(resamples):
        means[i] = diffs[rng.integers(0, n, n)].mean()
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)
