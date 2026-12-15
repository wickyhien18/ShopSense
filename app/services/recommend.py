from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Event, Interaction, Item
from app.recsys.item_item import ItemItemRecommender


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


def _fit_item_item(db: Session) -> ItemItemRecommender:
    rows = db.execute(select(Interaction.user_id, Interaction.item_id, Interaction.score)).all()
    if not rows:
        rows = db.execute(
            select(Event.user_id, Event.item_id, func.count(Event.id)).group_by(
                Event.user_id, Event.item_id
            )
        ).all()
    return ItemItemRecommender.fit((int(u), int(i), float(s)) for u, i, s in rows)


def _hydrate_items(db: Session, scored: list[tuple[int, float]]) -> list[tuple[Item, float]]:
    item_ids = [item_id for item_id, _ in scored]
    items_by_id = {
        row.id: row for row in db.scalars(select(Item).where(Item.id.in_(item_ids))).all()
    }
    return [(items_by_id[item_id], score) for item_id, score in scored if item_id in items_by_id]


def similar_items(
    db: Session,
    item: Item,
    *,
    limit: int = 10,
) -> tuple[list[tuple[Item, float]], str]:
    """Recommend similar items via item-item cosine, falling back to category popularity."""
    scored = _fit_item_item(db).similar_items(item.id, k=limit)
    if not scored:
        fallback = popular_items(db, category=item.category, limit=limit, exclude_ids={item.id})
        return [(row_item, float(score)) for row_item, score in fallback], "popularity-category"
    return _hydrate_items(db, scored), "item-item"


def recommended_items(
    db: Session,
    user_id: int,
    *,
    limit: int = 10,
) -> tuple[list[tuple[Item, float]], str]:
    """Recommend for a user via item-item cosine, falling back to global popularity."""
    scored = _fit_item_item(db).recommend(user_id, k=limit)
    if not scored:
        fallback = popular_items(db, limit=limit)
        return [(row_item, float(score)) for row_item, score in fallback], "popularity"
    return _hydrate_items(db, scored), "item-item"
