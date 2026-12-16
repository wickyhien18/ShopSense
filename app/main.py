from fastapi import FastAPI

from app.api import events, health, products, recs, users
from app.config import settings

app = FastAPI(title="ShopSense", version="0.1.0", debug=settings.debug)

app.include_router(health.router)
app.include_router(products.router)
app.include_router(recs.router)
app.include_router(events.router)
app.include_router(users.router)


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"service": "shopsense", "docs": "/docs"}
