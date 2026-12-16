"""R4 statistics after an Amazon ingest. Thresholds are registered in
Project_Note.md appendix J.6 before any number is looked at.

Usage:
    uv run python -m scripts.ingest_stats
    uv run python -m scripts.ingest_stats --reviews data/All_Beauty.jsonl
"""

import argparse
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select

from app.db import SessionLocal
from app.models import Event, Item
from scripts.ingest_amazon import _lines

JOIN_LOSS_MAX = 0.10
REPEATED_PAIRS_MIN = 500


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(p / 100 * (len(ordered) - 1)))]


def purchases_per_user(pairs: list[tuple[int, int]]) -> dict[int, int]:
    counts: Counter[int] = Counter()
    for user_id, _item_id in pairs:
        counts[user_id] += 1
    return dict(counts)


def share_at_least(counts: dict[int, int], minimum: int) -> float:
    if not counts:
        return 0.0
    return sum(1 for value in counts.values() if value >= minimum) / len(counts)


def repeated_pairs(sequences: dict[int, list[int]]) -> int:
    """(anchor, next) pairs seen for at least two different users."""
    users_by_pair: dict[tuple[int, int], set[int]] = defaultdict(set)
    for user_id, items in sequences.items():
        for anchor, nxt in zip(items, items[1:], strict=False):
            if anchor != nxt:
                users_by_pair[(anchor, nxt)].add(user_id)
    return sum(1 for users in users_by_pair.values() if len(users) >= 2)


def duplicate_timestamps(
    rows_by_user: dict[int, list[tuple[int, datetime]]],
) -> tuple[float, float]:
    """Share of purchases that share a second / a day with another purchase of the user."""
    total = same_second = same_day = 0
    for rows in rows_by_user.values():
        by_second = Counter(ts for _, ts in rows)
        by_day = Counter(ts.date() for _, ts in rows)
        for _item, ts in rows:
            total += 1
            same_second += by_second[ts] > 1
            same_day += by_day[ts.date()] > 1
    if not total:
        return 0.0, 0.0
    return same_second / total, same_day / total


def first_gap_days(rows_by_user: dict[int, list[tuple[int, datetime]]]) -> list[float]:
    gaps = []
    for rows in rows_by_user.values():
        if len(rows) >= 2:
            gaps.append((rows[1][1] - rows[0][1]).total_seconds() / 86_400)
    return gaps


def join_loss(reviews: Path, known_parents: set[str]) -> tuple[int, int]:
    verified = missing = 0
    for row in _lines(reviews):
        if not row.get("verified_purchase"):
            continue
        verified += 1
        if row.get("parent_asin") not in known_parents:
            missing += 1
    return missing, verified


def _check(label: str, ok: bool, detail: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {detail}")


def main() -> None:
    parser = argparse.ArgumentParser(description="R4 statistics on ingested Amazon data")
    parser.add_argument("--reviews", type=Path, help="raw reviews file, to measure join loss")
    args = parser.parse_args()

    with SessionLocal() as db:
        rows = db.execute(
            select(Event.user_id, Event.item_id, Event.ts)
            .where(Event.type == "purchase")
            .order_by(Event.user_id, Event.ts)
        ).all()
        known = set(db.scalars(select(Item.parent_asin)).all())

    rows_by_user: dict[int, list[tuple[int, datetime]]] = defaultdict(list)
    for user_id, item_id, ts in rows:
        rows_by_user[user_id].append((item_id, ts))
    sequences = {user: [item for item, _ in items] for user, items in rows_by_user.items()}

    counts = purchases_per_user(
        [(user, item) for user, items in sequences.items() for item in items]
    )
    gaps = first_gap_days(rows_by_user)
    same_second, same_day = duplicate_timestamps(rows_by_user)

    print(f"purchases={len(rows)} users={len(counts)} items={len(known)}")
    print("1. users by purchases:")
    for minimum in (2, 3):
        print(f"   >={minimum}: {share_at_least(counts, minimum):.2%}")
    print(
        f"2. first->second purchase gap (days): median={percentile(gaps, 50):.1f} "
        f"p90={percentile(gaps, 90):.1f} (n={len(gaps)})"
    )
    print(f"3. same-second purchases={same_second:.2%}, same-day={same_day:.2%}")
    print(f"4. (anchor, next) pairs seen for >=2 users: {repeated_pairs(sequences)}")

    print("\nThresholds (appendix J.6 as amended by Q):")
    two_purchase_share = share_at_least(counts, 2)
    # Info only: this measures Amazon review habits, not eval feasibility (appendix Q).
    print(
        f"   (c) users with >=2 purchases: {two_purchase_share:.2%} "
        f"({sum(1 for v in counts.values() if v >= 2)} users) — informational"
    )
    pairs = repeated_pairs(sequences)
    _check(
        "(d) repeated (anchor, next) pairs",
        pairs >= REPEATED_PAIRS_MIN,
        f"{pairs} vs >= {REPEATED_PAIRS_MIN}",
    )

    future = sum(1 for _user, _item, ts in rows if ts.replace(tzinfo=UTC) > datetime.now(UTC))
    _check("(b) timestamps in the future", future == 0, f"{future} events")

    if args.reviews:
        missing, verified = join_loss(args.reviews, known)
        loss = missing / verified if verified else 1.0
        _check(
            "(a) verified reviews lost to missing metadata",
            loss <= JOIN_LOSS_MAX,
            f"{loss:.2%} ({missing}/{verified}) vs <= {JOIN_LOSS_MAX:.0%}",
        )
    else:
        print("  [SKIP] (a) join loss: pass --reviews to measure")


if __name__ == "__main__":
    main()
