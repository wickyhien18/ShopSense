"""On-disk event log: one compact .npz so eval can run without Postgres.

The training/eval code stays in `app.recsys` (pure numpy); this module is only
the interchange format used to move events between the local DB and Colab.
Timestamps are stored as integer microseconds since the epoch, so the temporal
split survives the round trip exactly (no float rounding at the boundary).
"""

from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from app.recsys.eval import Interaction

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _to_us(ts: datetime) -> int:
    if ts.tzinfo is None:  # SQLite can hand back naive datetimes; treat them as UTC
        ts = ts.replace(tzinfo=UTC)
    return (ts - _EPOCH) // timedelta(microseconds=1)


def save_events(
    path: str | Path,
    interactions: Iterable[Interaction],
    n_items: int,
    category_of: dict[int, str | None],
) -> None:
    events = list(interactions)
    count = len(events)
    np.savez_compressed(
        path,
        user_id=np.fromiter((e.user_id for e in events), dtype=np.int64, count=count),
        item_id=np.fromiter((e.item_id for e in events), dtype=np.int64, count=count),
        ts_us=np.fromiter((_to_us(e.ts) for e in events), dtype=np.int64, count=count),
        score=np.fromiter((e.score for e in events), dtype=np.float32, count=count),
        event_type=np.array([e.event_type for e in events], dtype=str),
        n_items=np.int64(n_items),
        category_item=np.fromiter(category_of, dtype=np.int64, count=len(category_of)),
        category_name=np.array([name or "" for name in category_of.values()], dtype=str),
    )


def load_events(path: str | Path) -> tuple[list[Interaction], int, dict[int, str | None]]:
    with np.load(path) as data:
        category_of = {
            int(item): str(name) or None
            for item, name in zip(data["category_item"], data["category_name"], strict=True)
        }
        interactions = [
            Interaction(
                int(user),
                int(item),
                _EPOCH + timedelta(microseconds=int(ts)),
                float(score),
                str(kind),
            )
            for user, item, ts, score, kind in zip(
                data["user_id"],
                data["item_id"],
                data["ts_us"],
                data["score"],
                data["event_type"],
                strict=True,
            )
        ]
        n_items = int(data["n_items"])
    return interactions, n_items, category_of
