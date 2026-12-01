from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Event, Item


# Phase 1 baseline: global/category popularity.
# Every later model is measured against this. If ALS loses to it, suspect a bug.
def popular_items(
    db: Session,
    *,
    category: str | None = None,
    limit: int = 20,
    exclude_ids: set[int] | None = None,
) -> list[tuple[Item, int]]:
    score = func.count(Event.id)
    stmt = (
        select(Item, score.label("score"))
        .outerjoin(Event, Event.item_id == Item.id)
        .group_by(Item.id)
        .order_by(score.desc(), Item.id)
        .limit(limit)
    )
    if category:
        stmt = stmt.where(Item.category == category)
    if exclude_ids:
        stmt = stmt.where(Item.id.not_in(exclude_ids))
    return list(db.execute(stmt).all())
