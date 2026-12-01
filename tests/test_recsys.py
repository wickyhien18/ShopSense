"""Phase 1 spec (TDD): temporal split, offline metrics, and item-item cosine.

The modules under test do not exist yet — these tests define their contract.
They are expected to fail until Phase 1 ships; do not relax them to go green.

Contract:

    app/recsys/eval.py
        Interaction(user_id, item_id, ts, score=1.0)
        Split(train, test)
        temporal_split(interactions, test_fraction=0.2) -> Split
        recall_at_k(recommended, relevant, k) -> float
        ndcg_at_k(recommended, relevant, k) -> float
        coverage(recommended_by_user, n_items) -> float
        evaluate(recommend_fn, split, *, k, n_items) -> EvalResult
            recommend_fn(user_id, k, seen_item_ids) -> ranked item ids

    app/recsys/item_item.py
        ItemItemRecommender.fit(iterable of (user_id, item_id, score))
        .similar_items(item_id, k, *, exclude_ids=None) -> [(item_id, score)]
        .recommend(user_id, k, *, exclude_ids=None) -> [(item_id, score)]
"""

import math
from datetime import UTC, datetime, timedelta

import pytest

from app.recsys.eval import (
    Interaction,
    Split,
    coverage,
    evaluate,
    ndcg_at_k,
    recall_at_k,
    temporal_split,
)
from app.recsys.item_item import ItemItemRecommender

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _events(user_id: int, item_ids: list[int], *, start_hour: int = 0) -> list[Interaction]:
    return [
        Interaction(user_id=user_id, item_id=item_id, ts=T0 + timedelta(hours=start_hour + offset))
        for offset, item_id in enumerate(item_ids)
    ]


# --- temporal split -------------------------------------------------------


def test_temporal_split_holds_out_the_last_events_per_user():
    split = temporal_split(_events(1, [10, 11, 12, 13, 14]), test_fraction=0.2)

    assert [e.item_id for e in split.test] == [14]
    assert [e.item_id for e in split.train] == [10, 11, 12, 13]


def test_temporal_split_is_per_user_not_global():
    events = _events(1, [10, 11]) + _events(2, [20, 21], start_hour=100)

    split = temporal_split(events, test_fraction=0.5)

    assert {(e.user_id, e.item_id) for e in split.test} == {(1, 11), (2, 21)}


def test_temporal_split_never_leaks_the_future_into_train():
    split = temporal_split(_events(1, list(range(10, 20))), test_fraction=0.3)

    train_max = max(e.ts for e in split.train)
    assert all(e.ts > train_max for e in split.test)


def test_temporal_split_keeps_single_event_users_in_train():
    events = _events(1, [10]) + _events(2, [20, 21])

    split = temporal_split(events, test_fraction=0.5)

    # A user with one interaction cannot be evaluated; it must not vanish.
    assert {(e.user_id, e.item_id) for e in split.test} == {(2, 21)}
    assert (1, 10) in {(e.user_id, e.item_id) for e in split.train}


def test_temporal_split_ignores_input_order():
    events = _events(1, [10, 11, 12, 13])
    shuffled = [events[2], events[0], events[3], events[1]]

    assert temporal_split(events, test_fraction=0.5) == temporal_split(shuffled, test_fraction=0.5)


@pytest.mark.parametrize("fraction", [0, 1, -0.1, 1.1])
def test_temporal_split_rejects_invalid_fractions(fraction):
    with pytest.raises(ValueError):
        temporal_split(_events(1, [10, 11]), test_fraction=fraction)


# --- ranking metrics ------------------------------------------------------


def test_recall_at_k_counts_hits_in_top_k():
    assert recall_at_k([1, 2, 3], {2, 4}, 3) == 0.5


def test_recall_at_k_truncates_to_k():
    assert recall_at_k([5, 1], {1}, 1) == 0.0


def test_recall_at_k_is_zero_without_relevant_items():
    assert recall_at_k([1, 2], set(), 2) == 0.0


def test_ndcg_at_k_is_one_for_a_perfect_ranking():
    assert ndcg_at_k([1, 2], {1, 2}, 2) == pytest.approx(1.0)


def test_ndcg_at_k_discounts_lower_positions():
    # The hit sits at rank 2: DCG = 1 / log2(3), IDCG = 1.
    assert ndcg_at_k([9, 1], {1}, 2) == pytest.approx(1 / math.log2(3))


def test_ndcg_at_k_is_zero_without_relevant_items():
    assert ndcg_at_k([1], set(), 1) == 0.0


def test_coverage_is_distinct_recommended_items_over_catalogue():
    assert coverage({1: [10, 11], 2: [11, 12]}, n_items=6) == 0.5


def test_coverage_is_zero_for_an_empty_catalogue():
    assert coverage({1: [10]}, n_items=0) == 0.0


def test_evaluate_averages_metrics_over_test_users():
    split = Split(
        train=[Interaction(user_id=1, item_id=1, ts=T0)],
        test=[
            Interaction(user_id=1, item_id=1, ts=T0),
            Interaction(user_id=2, item_id=3, ts=T0),
        ],
    )

    def recommend(user_id: int, k: int, seen: set[int]) -> list[int]:
        return [1, 2] if user_id == 1 else [2, 3]

    result = evaluate(recommend, split, k=2, n_items=4)

    assert result.n_users == 2
    assert result.recall == pytest.approx(1.0)
    assert result.ndcg == pytest.approx((1.0 + 1 / math.log2(3)) / 2)
    assert result.coverage == pytest.approx(3 / 4)


# --- item-item cosine -----------------------------------------------------


@pytest.fixture()
def item_item() -> ItemItemRecommender:
    # User-item matrix (rows = users, columns = items):
    #   u1: i1=2, i2=1
    #   u2: i1=1, i3=1
    #   u3: i2=1, i3=3
    return ItemItemRecommender.fit(
        [
            (1, 1, 2.0),
            (1, 2, 1.0),
            (2, 1, 1.0),
            (2, 3, 1.0),
            (3, 2, 1.0),
            (3, 3, 3.0),
        ]
    )


def test_similar_items_ranks_by_cosine_similarity(item_item):
    similar = item_item.similar_items(1, k=2)

    assert [item_id for item_id, _ in similar] == [2, 3]
    assert similar[0][1] == pytest.approx(0.6324555, rel=1e-4)
    assert similar[1][1] == pytest.approx(0.1414214, rel=1e-4)


def test_similar_items_excludes_the_query_item(item_item):
    assert 1 not in [item_id for item_id, _ in item_item.similar_items(1, k=10)]


def test_similar_items_honours_exclude_ids(item_item):
    assert [item_id for item_id, _ in item_item.similar_items(1, k=10, exclude_ids={2})] == [3]


def test_similar_items_returns_empty_for_an_unknown_item(item_item):
    assert item_item.similar_items(999, k=5) == []


def test_similar_items_omits_items_with_zero_co_occurrence():
    model = ItemItemRecommender.fit([(1, 1, 1.0), (2, 2, 1.0)])

    assert model.similar_items(1, k=5) == []


def test_similar_items_breaks_ties_by_item_id():
    model = ItemItemRecommender.fit(
        [(1, 1, 1.0), (1, 2, 1.0), (1, 3, 1.0), (2, 1, 1.0), (2, 2, 1.0), (2, 3, 1.0)]
    )

    assert [item_id for item_id, _ in model.similar_items(1, k=2)] == [2, 3]


def test_recommend_scores_items_from_the_user_profile(item_item):
    recommendations = item_item.recommend(1, k=1)

    # 2 * sim(i1, i3) + 1 * sim(i2, i3) = 2 * 0.1414214 + 0.6708204
    assert [item_id for item_id, _ in recommendations] == [3]
    assert recommendations[0][1] == pytest.approx(0.9536631, rel=1e-4)


def test_recommend_excludes_items_the_user_already_saw(item_item):
    assert [item_id for item_id, _ in item_item.recommend(1, k=10)] == [3]


def test_recommend_honours_extra_exclude_ids(item_item):
    assert [item_id for item_id, _ in item_item.recommend(2, k=10, exclude_ids={3})] == [2]


def test_recommend_returns_empty_for_an_unknown_user(item_item):
    assert item_item.recommend(999, k=5) == []


def test_recommend_truncates_to_k(item_item):
    assert len(item_item.recommend(2, k=1)) == 1
