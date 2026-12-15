"""Tests for CLI scripts (offline eval and Amazon ingest)."""

import json
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta

from sqlalchemy import select

import scripts.ingest_amazon as ingest_amazon
from app.models import Event, Interaction, Item, User
from scripts.eval import run_eval


def test_run_eval_compares_popularity_and_item_item(db_session):
    items = [
        Item(parent_asin=f"B0000000{i}", title=f"Item {i}", category="beauty") for i in range(1, 5)
    ]
    users = [User(email=f"eval{i}@example.com") for i in range(1, 5)]
    db_session.add_all(items + users)
    db_session.flush()

    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    events = [
        # u1, u2 co-occur on i1, i2, i3 (i3 held out for u1)
        Event(user_id=users[0].id, item_id=items[0].id, type="view", ts=t0),
        Event(user_id=users[0].id, item_id=items[1].id, type="view", ts=t0 + timedelta(hours=1)),
        Event(user_id=users[0].id, item_id=items[2].id, type="view", ts=t0 + timedelta(hours=2)),
        Event(user_id=users[1].id, item_id=items[0].id, type="view", ts=t0),
        Event(user_id=users[1].id, item_id=items[1].id, type="view", ts=t0 + timedelta(hours=1)),
        Event(user_id=users[1].id, item_id=items[2].id, type="view", ts=t0 + timedelta(hours=2)),
        # u3, u4 make i4 globally popular without co-occurring with i1/i2/i3
        Event(user_id=users[2].id, item_id=items[3].id, type="view", ts=t0),
        Event(user_id=users[2].id, item_id=items[3].id, type="view", ts=t0 + timedelta(hours=1)),
        Event(user_id=users[3].id, item_id=items[3].id, type="view", ts=t0),
        Event(user_id=users[3].id, item_id=items[3].id, type="view", ts=t0 + timedelta(hours=1)),
    ]
    db_session.add_all(events)
    db_session.commit()

    results = run_eval(db_session, k=2, test_fraction=0.3)

    assert set(results) == {"popularity", "item-item"}
    assert results["popularity"].n_users == 4
    assert results["item-item"].n_users == 4
    assert 0.0 <= results["popularity"].recall <= 1.0
    assert 0.0 <= results["item-item"].ndcg <= 1.0
    assert 0.0 <= results["item-item"].coverage <= 1.0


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
