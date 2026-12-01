"""Item-item cosine recommender over implicit feedback.

Pure Python/numpy/scipy only: no FastAPI, no app.db, no ORM imports.
"""

from collections.abc import Iterable


class ItemItemRecommender:
    @classmethod
    def fit(cls, interactions: Iterable[tuple[int, int, float]]) -> "ItemItemRecommender":
        """Build the user-item matrix and precompute item-item cosine similarity."""
        raise NotImplementedError

    def similar_items(
        self, item_id: int, k: int, *, exclude_ids: set[int] | None = None
    ) -> list[tuple[int, float]]:
        """Top-k items by cosine similarity; only positive scores, ties by item id."""
        raise NotImplementedError

    def recommend(
        self, user_id: int, k: int, *, exclude_ids: set[int] | None = None
    ) -> list[tuple[int, float]]:
        """Score unseen items by summing similarity against the user's profile."""
        raise NotImplementedError
