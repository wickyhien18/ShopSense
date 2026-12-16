from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Event, Item, User
from app.schemas import EventIn, EventOut

router = APIRouter(tags=["events"])


@router.post("/events", response_model=EventOut, status_code=201)
def create_event(payload: EventIn, db: Session = Depends(get_db)) -> Event:
    if db.get(User, payload.user_id) is None:
        raise HTTPException(status_code=404, detail="user not found")
    if db.get(Item, payload.item_id) is None:
        raise HTTPException(status_code=404, detail="item not found")

    event = Event(**payload.model_dump())
    db.add(event)
    db.commit()
    db.refresh(event)
    return event
