from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field

EventType = Literal["view", "cart", "purchase", "rating"]


class ItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    parent_asin: str
    title: str
    description: str | None
    category: str | None
    price: float | None
    image_url: str | None


class ItemPage(BaseModel):
    items: list[ItemOut]
    next_cursor: int | None


class ScoredItem(BaseModel):
    item: ItemOut
    score: float


class RecommendationPage(BaseModel):
    items: list[ScoredItem]
    model: str


class EventIn(BaseModel):
    user_id: int = Field(gt=0)
    item_id: int = Field(gt=0)
    type: EventType
    session_id: str | None = None


class EventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    item_id: int
    type: str
    ts: datetime


class HealthOut(BaseModel):
    status: str
    db: str
    items: int


class UserIn(BaseModel):
    email: EmailStr


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
