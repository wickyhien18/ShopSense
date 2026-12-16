"""Item-item cosine recommender over implicit feedback.

Pure Python/numpy/scipy only: no FastAPI, no app.db, no ORM imports.
"""

from collections.abc import Iterable

import numpy as np
from scipy import sparse


class ItemItemRecommender:
    def __init__(
        self,
        user_item: sparse.csr_matrix,
        sim_matrix: sparse.csr_matrix,
        user_to_idx: dict[int, int],
        item_to_idx: dict[int, int],
        idx_to_item: list[int],
    ) -> None:
        self._user_item = user_item
        self._sim = sim_matrix
        self._user_to_idx = user_to_idx
        self._item_to_idx = item_to_idx
        self._idx_to_item = idx_to_item

    @classmethod
    def fit(cls, interactions: Iterable[tuple[int, int, float]]) -> "ItemItemRecommender":
        """Build the user-item matrix and precompute item-item cosine similarity."""
        user_to_idx: dict[int, int] = {}
        item_to_idx: dict[int, int] = {}
        idx_to_item: list[int] = []
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []

        for user_id, item_id, score in interactions:
            if score <= 0:
                continue
            u_idx = user_to_idx.setdefault(user_id, len(user_to_idx))
            if item_id not in item_to_idx:
                item_to_idx[item_id] = len(idx_to_item)
                idx_to_item.append(item_id)
            rows.append(u_idx)
            cols.append(item_to_idx[item_id])
            data.append(float(score))

        n_users = len(user_to_idx)
        n_items = len(idx_to_item)
        if n_users == 0 or n_items == 0:
            empty = sparse.csr_matrix((0, 0), dtype=np.float64)
            return cls(empty, empty, {}, {}, [])

        user_item = sparse.csr_matrix(
            (data, (rows, cols)), shape=(n_users, n_items), dtype=np.float64
        )
        norms = np.sqrt(user_item.power(2).sum(axis=0)).A1
        inv_norms = np.where(norms > 0, 1.0 / norms, 0.0)
        normalized = user_item @ sparse.diags(inv_norms)
        sim_matrix = (normalized.T @ normalized).tocsr()
        sim_matrix.setdiag(0.0)
        sim_matrix.eliminate_zeros()

        return cls(user_item, sim_matrix, user_to_idx, item_to_idx, idx_to_item)

    def similar_items(
        self, item_id: int, k: int, *, exclude_ids: set[int] | None = None
    ) -> list[tuple[int, float]]:
        """Top-k items by cosine similarity; only positive scores, ties by item id."""
        if k <= 0 or item_id not in self._item_to_idx:
            return []
        excluded = (exclude_ids or set()) | {item_id}
        row = self._sim[self._item_to_idx[item_id]]
        candidates = [
            (self._idx_to_item[col], float(val))
            for col, val in zip(row.indices, row.data, strict=True)
            if val > 0 and self._idx_to_item[col] not in excluded
        ]
        candidates.sort(key=lambda pair: (-pair[1], pair[0]))
        return candidates[:k]

    def recommend(
        self, user_id: int, k: int, *, exclude_ids: set[int] | None = None
    ) -> list[tuple[int, float]]:
        """Score unseen items by summing similarity against the user's profile."""
        if k <= 0 or user_id not in self._user_to_idx:
            return []
        user_row = self._user_item[self._user_to_idx[user_id]]
        seen = {self._idx_to_item[col] for col in user_row.indices}
        excluded = seen | (exclude_ids or set())
        scores = (user_row @ self._sim).tocsr()
        candidates = [
            (self._idx_to_item[col], float(val))
            for col, val in zip(scores.indices, scores.data, strict=True)
            if val > 0 and self._idx_to_item[col] not in excluded
        ]
        candidates.sort(key=lambda pair: (-pair[1], pair[0]))
        return candidates[:k]
