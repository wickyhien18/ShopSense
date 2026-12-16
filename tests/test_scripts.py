"""Tests for CLI scripts (offline eval and Amazon ingest)."""

import json
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

import scripts.ingest_amazon as ingest_amazon
from app.models import Event, Interaction, Item, User
from scripts.eval import run_eval
from scripts.export_events import export_events


def test_run_eval_reports_both_splits_and_both_surfaces(db_session):
    items = [
        Item(parent_asin=f"B0000000{i}", title=f"Item {i}", category="beauty") for i in range(1, 6)
    ]
    users = [User(email=f"eval{i}@example.com") for i in range(1, 5)]
    db_session.add_all(items + users)
    db_session.flush()

    t0 = datetime(2026, 1, 1, tzinfo=UTC)

    def buy(user, item, hour):
        return Event(
            user_id=user.id, item_id=item.id, type="purchase", ts=t0 + timedelta(hours=hour)
        )

    def view(user, item, hour):
        return Event(user_id=user.id, item_id=item.id, type="view", ts=t0 + timedelta(hours=hour))

    db_session.add_all(
        [
            # u1, u2 co-occur on i1, i2, i3; i3 is held out for both.
            view(users[0], items[0], 0),
            buy(users[0], items[0], 1),
            buy(users[0], items[1], 2),
            buy(users[0], items[2], 3),
            view(users[1], items[0], 0),
            buy(users[1], items[0], 1),
            buy(users[1], items[1], 2),
            buy(users[1], items[2], 3),
            # u3, u4 make i4 popular without co-occurring with i1..i3.
            buy(users[2], items[3], 0),
            buy(users[2], items[4], 1),
            buy(users[3], items[3], 0),
            buy(users[3], items[4], 1),
        ]
    )
    db_session.commit()

    results = run_eval(db_session, k=2, test_fraction=0.3)

    assert set(results) == {"global", "per-user"}
    for split_name, by_model in results.items():
        assert set(by_model) == {
            "popularity",
            "item-item",
            "popularity-anchor",
            "item-item-anchor",
        }, split_name
        for result in by_model.values():
            assert 0.0 <= result.recall <= 1.0
            assert 0.0 <= result.ndcg <= 1.0
            assert 0.0 <= result.coverage <= 1.0
    assert results["per-user"]["popularity"].n_users == 4


def test_run_eval_from_npz_matches_run_eval_from_db(db_session, tmp_path):
    items = [
        Item(parent_asin=f"B0000000{i}", title=f"Item {i}", category="games") for i in (1, 2, 3)
    ]
    users = [User(email=f"npz{i}@example.com") for i in (1, 2, 3)]
    db_session.add_all(items + users)
    db_session.flush()

    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    hour = 0
    for user in users:
        for item in items:
            db_session.add(
                Event(
                    user_id=user.id,
                    item_id=item.id,
                    type="purchase",
                    ts=t0 + timedelta(hours=hour),
                )
            )
            hour += 1
    db_session.commit()

    from_db = run_eval(db_session, k=2, test_fraction=0.3)

    path = tmp_path / "events.npz"
    export_events(db_session, path)
    from_npz = run_eval(npz=path, k=2, test_fraction=0.3)

    assert set(from_npz) == set(from_db)
    for split_name, by_model in from_db.items():
        assert set(from_npz[split_name]) == set(by_model)
        for model_name, result in by_model.items():
            loaded = from_npz[split_name][model_name]
            assert loaded.n_users == result.n_users, (split_name, model_name)
            assert loaded.ndcg == pytest.approx(result.ndcg), (split_name, model_name)
            assert loaded.recall == pytest.approx(result.recall), (split_name, model_name)


def test_ingest_amazon_joins_on_parent_asin_and_weights_ratings(tmp_path, db_session, monkeypatch):
    meta_path = tmp_path / "meta.jsonl"
    reviews_path = tmp_path / "reviews.jsonl"

    meta_rows = [
        {"parent_asin": "P1", "title": "Lip Balm", "main_category": "Beauty", "price": 9.99},
        {"parent_asin": "P2", "title": "Face Wash", "main_category": "Beauty", "price": 14.5},
        {"title": "Missing Parent"},
    ]
    reviews_rows = [
        {
            "user_id": "U1",
            "asin": "CHILD1",
            "parent_asin": "P1",
            "rating": 5.0,
            "timestamp": 1_700_000_000,
        },
        {
            "user_id": "U1",
            "asin": "CHILD2",
            "parent_asin": "P2",
            "rating": 2.0,
            "timestamp": 1_700_000_100,
        },
        {
            "user_id": "U2",
            "asin": "CHILD3",
            "parent_asin": "UNKNOWN",
            "rating": 5.0,
            "timestamp": 1_700_000_200,
        },
    ]
    meta_path.write_text("\n".join(json.dumps(r) for r in meta_rows) + "\n", encoding="utf-8")
    reviews_path.write_text("\n".join(json.dumps(r) for r in reviews_rows) + "\n", encoding="utf-8")

    monkeypatch.setattr(ingest_amazon, "SessionLocal", lambda: nullcontext(db_session))
    ingest_amazon.ingest(reviews_path, meta_path, limit=10, reset=False)

    items = {it.parent_asin: it for it in db_session.scalars(select(Item)).all()}
    assert set(items) == {"P1", "P2"}
    assert db_session.scalar(select(User).where(User.email == "U1@amazon.local")) is not None
    assert db_session.scalar(select(User).where(User.email == "U2@amazon.local")) is None

    events = db_session.scalars(select(Event)).all()
    assert len(events) == 2

    interactions = {row.item_id: row.score for row in db_session.scalars(select(Interaction)).all()}
    assert interactions[items["P1"].id] == 4.0
    assert interactions[items["P2"].id] == 0.5


def test_ingest_amazon_ignores_non_numeric_prices_and_ratings(tmp_path, db_session, monkeypatch):
    meta_path = tmp_path / "meta.jsonl"
    reviews_path = tmp_path / "reviews.jsonl"
    meta_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"parent_asin": "P1", "title": "Dash price", "price": "—"},
                {"parent_asin": "P2", "title": "String price", "price": "12.99"},
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    reviews_path.write_text(
        json.dumps(
            {
                "user_id": "U1",
                "parent_asin": "P1",
                "rating": "—",
                "timestamp": 1_700_000_000,
                "verified_purchase": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(ingest_amazon, "SessionLocal", lambda: nullcontext(db_session))
    ingest_amazon.ingest(reviews_path, meta_path, limit=10, reset=False)

    items = {item.parent_asin: item for item in db_session.scalars(select(Item)).all()}
    assert items["P1"].price is None
    assert float(items["P2"].price) == 12.99
    assert db_session.scalars(select(Event)).one().type == "purchase"


def test_interval_verdict_distinguishes_win_loss_and_tie():
    from app.recsys.eval import EvalResult
    from scripts.eval import _interval

    def result(values: list[float]) -> EvalResult:
        return EvalResult(
            n_users=len(values), recall=0.0, ndcg=0.0, coverage=0.0, ndcgs=tuple(values)
        )

    baseline = result([0.5] * 10)
    assert "win" in _interval(baseline, result([0.9] * 10))
    assert "loss" in _interval(baseline, result([0.1] * 10))
    assert "no difference" in _interval(baseline, baseline)


def test_ingest_amazon_marks_verified_purchases(tmp_path, db_session, monkeypatch):
    meta_path = tmp_path / "meta.jsonl"
    reviews_path = tmp_path / "reviews.jsonl"
    meta_path.write_text(
        json.dumps({"parent_asin": "P1", "title": "Lip Balm"}) + "\n", encoding="utf-8"
    )
    reviews_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {
                    "user_id": "U1",
                    "parent_asin": "P1",
                    "rating": 5.0,
                    "timestamp": 1_700_000_000,
                    "verified_purchase": True,
                },
                {
                    "user_id": "U2",
                    "parent_asin": "P1",
                    "rating": 5.0,
                    "timestamp": 1_700_000_100,
                    "verified_purchase": False,
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(ingest_amazon, "SessionLocal", lambda: nullcontext(db_session))
    ingest_amazon.ingest(reviews_path, meta_path, limit=10, reset=False)

    by_email = {user.email: user.id for user in db_session.scalars(select(User)).all()}
    by_user = {event.user_id: event.type for event in db_session.scalars(select(Event)).all()}
    assert by_user == {
        by_email["U1@amazon.local"]: "purchase",
        by_email["U2@amazon.local"]: "rating",
    }


def test_ingest_reset_leaves_only_the_ingested_data(tmp_path, db_session, monkeypatch):
    db_session.add_all(
        [
            User(email="seed@example.com"),
            Item(parent_asin="SEED", title="Synthetic item"),
        ]
    )
    db_session.commit()

    meta_path = tmp_path / "meta.jsonl"
    reviews_path = tmp_path / "reviews.jsonl"
    meta_path.write_text(
        json.dumps({"parent_asin": "P1", "title": "Lip Balm"}) + "\n", encoding="utf-8"
    )
    reviews_path.write_text(
        json.dumps(
            {
                "user_id": "U1",
                "parent_asin": "P1",
                "rating": 5.0,
                "timestamp": 1_700_000_000,
                "verified_purchase": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(ingest_amazon, "SessionLocal", lambda: nullcontext(db_session))
    ingest_amazon.ingest(reviews_path, meta_path, limit=10, reset=True)

    assert {item.parent_asin for item in db_session.scalars(select(Item)).all()} == {"P1"}
    assert {user.email for user in db_session.scalars(select(User)).all()} == {"U1@amazon.local"}


def test_ingest_amazon_reads_millisecond_timestamps(tmp_path, db_session, monkeypatch):
    meta_path = tmp_path / "meta.jsonl"
    reviews_path = tmp_path / "reviews.jsonl"
    meta_path.write_text(
        json.dumps({"parent_asin": "P1", "title": "Lip Balm"}) + "\n", encoding="utf-8"
    )
    reviews_path.write_text(
        json.dumps(
            {
                "user_id": "U1",
                "parent_asin": "P1",
                "rating": 5.0,
                "timestamp": 1_700_000_000_000,
                "verified_purchase": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(ingest_amazon, "SessionLocal", lambda: nullcontext(db_session))
    ingest_amazon.ingest(reviews_path, meta_path, limit=10, reset=False)

    event = db_session.scalars(select(Event)).one()
    # SQLite drops tzinfo; compare the wall-clock instant.
    assert event.ts.replace(tzinfo=UTC) == datetime.fromtimestamp(1_700_000_000, tz=UTC)


def test_ingest_stats_helpers_count_repeated_pairs_and_percentiles():
    import scripts.ingest_stats as stats

    gaps = [1.0, 2.0, 3.0, 4.0, 100.0]
    assert stats.percentile(gaps, 50) == 3.0
    assert stats.percentile([], 90) == 0.0

    # (user -> purchases in time order); pair (i1, i2) happens for two users.
    sequences = {1: [11, 12, 13], 2: [11, 12, 14], 3: [11, 15]}
    assert stats.repeated_pairs(sequences) == 1


def test_ingest_stats_helpers_count_users_with_two_purchases():
    import scripts.ingest_stats as stats

    per_user = stats.purchases_per_user([(1, 10), (1, 11), (2, 10), (2, 12), (3, 10)])
    assert per_user == {1: 2, 2: 2, 3: 1}
    assert stats.share_at_least(per_user, 2) == 0.6666666666666666


def test_load_meta_respects_limit_and_deduplicates(tmp_path):
    meta_path = tmp_path / "meta.jsonl"
    meta_rows = [
        {"parent_asin": "P1", "title": "First"},
        {"parent_asin": "P1", "title": "Duplicate"},
        {"parent_asin": "P2", "title": "Second"},
        {"parent_asin": "P3", "title": "Third"},
    ]
    meta_path.write_text("\n".join(json.dumps(r) for r in meta_rows) + "\n", encoding="utf-8")

    loaded = ingest_amazon.load_meta(meta_path, limit=2)
    assert list(loaded) == ["P1", "P2"]
