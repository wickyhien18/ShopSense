"""Round-trip test for the .npz event log (the Colab eval path)."""

from datetime import UTC, datetime, timedelta

from app.recsys.dataset import load_events, save_events
from app.recsys.eval import Interaction


def test_save_then_load_events_restores_every_field(tmp_path):
    base = datetime(2026, 1, 1, tzinfo=UTC)
    interactions = [
        Interaction(1, 10, base, 5.0, "purchase"),
        Interaction(1, 11, base + timedelta(microseconds=123456), 4.0, "rating"),
        Interaction(2, 10, base + timedelta(days=2), 1.0, "view"),
    ]
    category_of = {10: "video_games", 11: None}
    path = tmp_path / "events.npz"

    save_events(path, interactions, 42, category_of)
    loaded, n_items, loaded_category_of = load_events(path)

    assert n_items == 42
    assert loaded_category_of == category_of
    assert loaded == interactions
