from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Item
from app.schemas import HealthOut

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthOut)
def health(db: Session = Depends(get_db)) -> HealthOut:
    try:
        count = db.scalar(select(func.count()).select_from(Item)) or 0
    except Exception as exc:  # noqa: BLE001 - surface the real driver error
        raise HTTPException(status_code=503, detail=f"db unavailable: {exc}") from exc
    return HealthOut(status="ok", db="ok", items=count)
