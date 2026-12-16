from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import User
from app.schemas import UserIn, UserOut

router = APIRouter(tags=["users"])


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(payload: UserIn, db: Session = Depends(get_db)) -> User:
    """Idempotent by email, so seeding and retries are safe."""
    existing = db.scalar(select(User).where(User.email == payload.email))
    if existing is not None:
        return existing

    user = User(email=payload.email)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user
