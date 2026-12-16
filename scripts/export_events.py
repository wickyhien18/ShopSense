"""Export the raw event log to a .npz file (input for the Colab eval notebook).

Usage:
    uv run python -m scripts.export_events
    uv run python -m scripts.export_events --out data/events.npz
"""

import argparse
from pathlib import Path

from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.recsys.dataset import save_events
from scripts.eval import load_from_db


def export_events(db: Session, path: str | Path) -> int:
    interactions, n_items, category_of = load_from_db(db)
    save_events(path, interactions, n_items, category_of)
    return len(interactions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export raw ShopSense events to a .npz file.")
    parser.add_argument("--out", default="data/events.npz", help="output path")
    args = parser.parse_args()

    with SessionLocal() as db:
        count = export_events(db, args.out)
    print(f"wrote {args.out}: {count} events")


if __name__ == "__main__":
    main()
