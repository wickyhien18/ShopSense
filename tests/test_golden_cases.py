"""Appendix F golden cases, hand-computed by the user in Project_Note.md.

These numbers are the contract. If code disagrees with the table, suspect the
code, never relax the table.
"""

from datetime import UTC, datetime

import pytest

from app.recsys.eval import Interaction, Split, evaluate

T0 = datetime(2026, 1, 1, tzinfo=UTC)
A, B, C, X, Y, Z = 1, 2, 3, 8, 9, 10


def _split(relevant: list[int]) -> Split:
    return Split(
        train=[Interaction(user_id=1, item_id=100, ts=T0)],
        test=[Interaction(user_id=1, item_id=item_id, ts=T0) for item_id in relevant],
    )


def _score(recommended: list[int], relevant: list[int], k: int) -> tuple[float, float]:
    result = evaluate(lambda _u, _k, _seen: recommended, _split(relevant), k=k, n_items=100)
    return result.recall, result.ndcg


# Case 1: relevant {A, B}, K=3, ranked [X, A, B] -> 1.0 / 0.69
def test_golden_case_1():
    recall, ndcg = _score([X, A, B], [A, B], k=3)

    assert recall == pytest.approx(1.0)
    assert ndcg == pytest.approx(0.69, abs=0.005)


# Case 2: relevant {A, B, C}, K=5, ranked [X, A, Y, C, Z] -> 0.667 / 0.50
def test_golden_case_2():
    recall, ndcg = _score([X, A, Y, C, Z], [A, B, C], k=5)

    assert recall == pytest.approx(2 / 3)
    assert ndcg == pytest.approx(0.50, abs=0.005)


# Case 3: relevant {A, B, C}, K=5, ranked [A, B, C, X, Y] -> 1 / 1
def test_golden_case_3():
    recall, ndcg = _score([A, B, C, X, Y], [A, B, C], k=5)

    assert recall == pytest.approx(1.0)
    assert ndcg == pytest.approx(1.0)


# Case 4: 7 relevant, K=5, 5 correct in order -> 0.714 / 1
def test_golden_case_4():
    relevant = [A, B, C, X, Y, Z, 11]
    recall, ndcg = _score(relevant[:5], relevant, k=5)

    assert recall == pytest.approx(5 / 7)
    assert ndcg == pytest.approx(1.0)
    # Recall can never exceed the ceiling min(K, |relevant|) / |relevant|.
    assert recall <= min(5, len(relevant)) / len(relevant)
