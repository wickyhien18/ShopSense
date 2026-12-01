"""Offline evaluation: temporal split + ranking metrics.

Pure Python only: no FastAPI, no app.db, no ORM imports.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime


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
    raise NotImplementedError


def recall_at_k(recommended: Iterable[int], relevant: set[int], k: int) -> float:
    """Share of relevant items that appear in the top-k, over len(relevant)."""
    raise NotImplementedError


def ndcg_at_k(recommended: Iterable[int], relevant: set[int], k: int) -> float:
    """Binary-relevance nDCG@k with the usual log2 discount."""
    raise NotImplementedError


def coverage(recommended_by_user: dict[int, list[int]], n_items: int) -> float:
    """Distinct recommended items divided by catalogue size."""
    raise NotImplementedError


def evaluate(recommend_fn: RecommendFn, split: Split, *, k: int, n_items: int) -> EvalResult:
    """Run recommend_fn per test user and average recall/ndcg, then coverage."""
    raise NotImplementedError
