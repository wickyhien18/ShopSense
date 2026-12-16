"""R1 sanity checks: measure the ruler, not the model.

R1a random is a floor; popularity must beat it when popularity is informative.
R1b oracle reaches the exact recall ceiling with NDCG = 1.
R1c the global split never leaks the future into train.
R1d shuffling timestamps changes the metric, so the split really uses time.

R3 criterion was registered in Project_Note.md appendix J before running:
every anchor must have >= 8 of its top-10 neighbours in the same seeded group.
"""

import dataclasses
import math
import random
from datetime import UTC, datetime, timedelta

import pytest

from app.recsys.eval import (
    Interaction,
    Split,
    bootstrap_diff,
    evaluate,
    evaluate_anchor,
    global_split,
    temporal_split,
)
from app.recsys.item_item import ItemItemRecommender

T0 = datetime(2026, 1, 1, tzinfo=UTC)
K = 5


def _buy(
    user_id: int, item_ids: list[int], *, start_hour: int = 0, event_type: str = "purchase"
) -> list[Interaction]:
    return [
        Interaction(
            user_id=user_id,
            item_id=item_id,
            ts=T0 + timedelta(hours=start_hour + offset),
            event_type=event_type,
        )
        for offset, item_id in enumerate(item_ids)
    ]


def _popular_fixture() -> list[Interaction]:
    """Every user buys 4 of the 5 hot items, then the missing one as their last event."""
    events: list[Interaction] = []
    hot = [1, 2, 3, 4, 5]
    for user in range(1, 31):
        missing = hot[(user - 1) % len(hot)]
        events += _buy(user, [i for i in hot if i != missing] + [100 + user])
        events += _buy(user, [missing], start_hour=10)
    return events


def _popularity(split: Split):
    from collections import Counter

    counts = Counter(e.item_id for e in split.train)
    ranked = [item_id for item_id, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]
    return lambda _user, k, seen: [i for i in ranked if i not in seen][:k]


def _random(seed: int, catalogue: int):
    rng = random.Random(seed)

    def recommend(_user: int, k: int, seen: set[int]) -> list[int]:
        pool = [i for i in range(1, catalogue + 1) if i not in seen]
        rng.shuffle(pool)
        return pool[:k]

    return recommend


def _item_item(split: Split):
    model = ItemItemRecommender.fit((e.user_id, e.item_id, e.score) for e in split.train)
    return lambda user, k, seen: [i for i, _ in model.recommend(user, k, exclude_ids=seen)]


# --- R1a: random is the floor ---------------------------------------------


def test_popularity_and_item_item_beat_random_when_popularity_is_informative():
    split = temporal_split(_popular_fixture(), test_fraction=0.2)
    popularity = evaluate(_popularity(split), split, k=K, n_items=200)
    chance = evaluate(_random(42, 200), split, k=K, n_items=200)
    item_item = evaluate(_item_item(split), split, k=K, n_items=200)

    assert popularity.recall == pytest.approx(1.0)
    assert chance.recall < 0.2
    assert item_item.recall > chance.recall


# --- R1b: oracle is the ceiling -------------------------------------------


def test_oracle_hits_the_recall_ceiling_and_ndcg_one():
    relevant = [1, 2, 3, 4, 5, 6, 7]
    split = Split(train=_buy(1, [100]), test=_buy(1, relevant, start_hour=5))

    result = evaluate(lambda _u, _k, _seen: relevant, split, k=5, n_items=100)

    assert result.recall == pytest.approx(min(5, len(relevant)) / len(relevant))
    assert result.ndcg == pytest.approx(1.0)


# --- R1c: the global split has no leakage ---------------------------------


def test_global_split_puts_every_train_event_before_every_test_event():
    events = _buy(1, [1, 2, 3]) + _buy(2, [4, 5, 6], start_hour=10)

    split = global_split(events, test_fraction=0.5)

    assert max(e.ts for e in split.train) < min(e.ts for e in split.test)
    assert {e.item_id for e in split.test} == {4, 5, 6}
    assert len(split.train) + len(split.test) == len(events)


def test_global_split_refuses_a_single_timestamp():
    with pytest.raises(ValueError):
        global_split([Interaction(1, 1, T0), Interaction(1, 2, T0)], test_fraction=0.5)


# --- R1d: the split really uses timestamps --------------------------------


def test_shuffling_timestamps_changes_the_metric():
    # Early events are one disjoint item group, late events another: popularity
    # fitted before the cutoff can only ever recommend items the user already saw.
    events: list[Interaction] = []
    for user in range(1, 21):
        events += _buy(user, [1, 2, 3, 4, 5])
        events += _buy(user, [6, 7, 8, 9, 10], start_hour=100)

    shuffled_ts = [e.ts for e in events]
    random.Random(7).shuffle(shuffled_ts)
    shuffled = [dataclasses.replace(e, ts=ts) for e, ts in zip(events, shuffled_ts, strict=False)]

    real_split = global_split(events, test_fraction=0.5)
    fake_split = global_split(shuffled, test_fraction=0.5)

    real = evaluate(_popularity(real_split), real_split, k=K, n_items=10)
    fake = evaluate(_popularity(fake_split), fake_split, k=K, n_items=10)

    assert real.ndcg == pytest.approx(0.0)
    assert fake.ndcg > 0.1


# --- R3: item-item recovers the seeded groups -----------------------------


def test_item_item_recovers_seeded_groups():
    rng = random.Random(42)
    rows: list[tuple[int, int, float]] = []
    for user in range(1, 41):
        group = (user - 1) % 5
        own = list(range(group * 20 + 1, group * 20 + 21))
        noise = rng.sample([i for i in range(1, 101) if i not in own], 3)
        rows += [(user, item, 5.0) for item in own + noise]

    model = ItemItemRecommender.fit(rows)

    for anchor in range(1, 101):
        group = (anchor - 1) // 20
        neighbours = [item for item, _ in model.similar_items(anchor, 10)]
        same_group = sum(1 for item in neighbours if (item - 1) // 20 == group)
        assert same_group >= 8, (anchor, neighbours)


# --- semantics: only purchases count as relevant --------------------------


def test_evaluate_can_skip_users_with_no_training_history():
    # User 2 exists only in test: no history, so no recommender can personalise
    # for them. Appendix S keeps the global split but scores warm users only.
    split = Split(
        train=_buy(1, [9]),
        test=_buy(1, [1], start_hour=5) + _buy(2, [2], start_hour=5),
    )

    personalise = lambda _u, _k, _seen: [1]  # noqa: E731

    skipped = evaluate(personalise, split, k=5, n_items=10, skip_cold=True)
    assert skipped.n_users == 1
    assert skipped.skipped_cold == 1
    assert skipped.recall == pytest.approx(1.0)

    everything = evaluate(personalise, split, k=5, n_items=10)
    assert everything.n_users == 2
    assert everything.skipped_cold == 0


def test_evaluate_can_ignore_non_purchase_events():
    split = Split(
        train=_buy(1, [9]),
        test=_buy(1, [1], start_hour=5)
        + _buy(1, [2], start_hour=6, event_type="view")
        + _buy(2, [3], start_hour=6, event_type="view"),
    )

    result = evaluate(
        lambda _u, _k, _seen: [1, 2],
        split,
        k=2,
        n_items=10,
        is_relevant=lambda event: event.event_type == "purchase",
    )

    assert result.n_users == 1
    assert result.recall == pytest.approx(1.0)


# --- product page: anchor -> next purchase --------------------------------


def test_evaluate_anchor_ranks_against_one_relevant_item():
    cases = [(1, {2}), (1, {3}), (2, {4})]

    def similar(anchor: int, _k: int, _seen: set[int]) -> list[int]:
        return {1: [2, 3], 2: [4]}[anchor]

    result = evaluate_anchor(similar, cases, k=3, n_items=10)

    assert result.n_users == 3
    assert result.recall == pytest.approx(1.0)
    assert result.ndcg == pytest.approx((1.0 + 1 / math.log2(3) + 1.0) / 3)
    assert result.coverage == pytest.approx(3 / 10)


# --- bootstrap over users -------------------------------------------------


def test_bootstrap_interval_excludes_zero_for_a_clear_difference():
    split = temporal_split(_popular_fixture(), test_fraction=0.2)
    oracle = evaluate(lambda user, _k, _seen: [1, 2, 3, 4, 5], split, k=K, n_items=200)
    chance = evaluate(_random(42, 200), split, k=K, n_items=200)

    low, high = bootstrap_diff(chance, oracle, metric="ndcg", resamples=200, seed=1)

    assert low > 0.0 and high > low


def test_bootstrap_interval_is_zero_for_identical_results():
    split = temporal_split(_popular_fixture(), test_fraction=0.2)
    model = evaluate(_popularity(split), split, k=K, n_items=200)

    low, high = bootstrap_diff(model, model, metric="ndcg", resamples=50, seed=1)

    assert low == pytest.approx(0.0)
    assert high == pytest.approx(0.0)
