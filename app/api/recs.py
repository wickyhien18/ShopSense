from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db import get_db
from app.schemas import ItemOut, RecommendationPage, ScoredItem
from app.services.recommend import popular_items

router = APIRouter(tags=["recommendations"])


@router.get("/me/recommendations", response_model=RecommendationPage)
def my_recommendations(
    user_id: int = Query(gt=0),
    limit: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_db),
) -> RecommendationPage:
    """No auth yet, so the caller passes user_id. Replaced by JWT in a later phase."""
    rows = popular_items(db, limit=limit)
    return RecommendationPage(
        items=[ScoredItem(item=ItemOut.model_validate(i), score=float(s)) for i, s in rows],
        model="popularity",
    )
