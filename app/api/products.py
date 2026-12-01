from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Item
from app.schemas import ItemOut, ItemPage, RecommendationPage, ScoredItem
from app.services.recommend import popular_items

router = APIRouter(prefix="/products", tags=["products"])


@router.get("", response_model=ItemPage)
def list_products(
    q: str | None = None,
    category: str | None = None,
    cursor: int | None = Query(default=None, ge=1, description="last id from previous page"),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> ItemPage:
    stmt = select(Item)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Item.title.ilike(like), Item.description.ilike(like)))
    if category:
        stmt = stmt.where(Item.category == category)
    if cursor is not None:
        stmt = stmt.where(Item.id > cursor)

    rows = db.scalars(stmt.order_by(Item.id).limit(limit + 1)).all()
    page = rows[:limit]
    next_cursor = page[-1].id if len(rows) > limit else None
    return ItemPage(items=[ItemOut.model_validate(i) for i in page], next_cursor=next_cursor)


@router.get("/{item_id}", response_model=ItemOut)
def get_product(item_id: int, db: Session = Depends(get_db)) -> ItemOut:
    item = db.get(Item, item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="item not found")
    return ItemOut.model_validate(item)


@router.get("/{item_id}/similar", response_model=RecommendationPage)
def similar_products(
    item_id: int,
    limit: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_db),
) -> RecommendationPage:
    """Placeholder until Phase 1 item-item cosine lands."""
    item = db.get(Item, item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="item not found")

    rows = popular_items(db, category=item.category, limit=limit, exclude_ids={item_id})
    return RecommendationPage(
        items=[ScoredItem(item=ItemOut.model_validate(i), score=float(s)) for i, s in rows],
        model="popularity-category",
    )
