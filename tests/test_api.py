from app.models import Item


def _add_items(db, n: int = 3) -> list[Item]:
    items = [
        Item(
            parent_asin=f"B{i:08d}",
            title=f"Item {i}",
            category="books",
            price=9.99,
        )
        for i in range(1, n + 1)
    ]
    db.add_all(items)
    db.commit()
    return items


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "db": "ok", "items": 0}


def test_products_pagination(client, db_session):
    _add_items(db_session, 3)

    first = client.get("/products", params={"limit": 2}).json()
    assert len(first["items"]) == 2
    assert first["next_cursor"] == 2

    second = client.get("/products", params={"limit": 2, "cursor": first["next_cursor"]}).json()
    assert len(second["items"]) == 1
    assert second["next_cursor"] is None


def test_products_search(client, db_session):
    _add_items(db_session, 3)
    body = client.get("/products", params={"q": "Item 2"}).json()
    assert [item["title"] for item in body["items"]] == ["Item 2"]


def test_product_not_found(client):
    assert client.get("/products/999").status_code == 404


def test_create_user_and_event(client, db_session):
    item = _add_items(db_session, 1)[0]

    user_response = client.post("/users", json={"email": "a@example.com"})
    assert user_response.status_code == 201
    user_id = user_response.json()["id"]

    event_response = client.post(
        "/events", json={"user_id": user_id, "item_id": item.id, "type": "view"}
    )
    assert event_response.status_code == 201
    assert event_response.json()["type"] == "view"


def test_create_user_is_idempotent(client):
    first = client.post("/users", json={"email": "dup@example.com"}).json()
    second = client.post("/users", json={"email": "dup@example.com"}).json()
    assert first["id"] == second["id"]


def test_event_rejects_missing_refs(client):
    response = client.post("/events", json={"user_id": 1, "item_id": 1, "type": "view"})
    assert response.status_code == 404


def test_recommendations_rank_by_popularity(client, db_session):
    items = _add_items(db_session, 3)
    user_id = client.post("/users", json={"email": "b@example.com"}).json()["id"]

    for item_id in (items[2].id, items[2].id, items[0].id):
        client.post("/events", json={"user_id": user_id, "item_id": item_id, "type": "view"})

    body = client.get("/me/recommendations", params={"user_id": user_id, "limit": 3}).json()
    assert body["model"] == "popularity"
    assert body["items"][0]["item"]["id"] == items[2].id


def test_recommendations_use_item_item_cosine(client, db_session):
    items = _add_items(db_session, 4)
    target = client.post("/users", json={"email": "target@example.com"}).json()
    client.post(
        "/events", json={"user_id": target["id"], "item_id": items[0].id, "type": "view"}
    )

    # Three users co-view i1 with i3, two co-view i1 with i2 -> i3 ranks first.
    for i in range(5):
        user = client.post("/users", json={"email": f"co{i}@example.com"}).json()
        other = items[2] if i < 3 else items[1]
        for item in (items[0], other):
            client.post(
                "/events", json={"user_id": user["id"], "item_id": item.id, "type": "view"}
            )

    body = client.get("/me/recommendations", params={"user_id": target["id"], "limit": 2}).json()

    assert body["model"] == "item-item"
    assert [row["item"]["id"] for row in body["items"]] == [items[2].id, items[1].id]


def test_similar_products_uses_item_item_cosine(client, db_session):
    items = _add_items(db_session, 3)
    users = [client.post("/users", json={"email": f"sim{i}@example.com"}).json() for i in range(4)]

    # i1 co-occurs with i2 for three users, with i3 for one -> i2 ranks first.
    for user in users[:3]:
        for item in (items[0], items[1]):
            client.post("/events", json={"user_id": user["id"], "item_id": item.id, "type": "view"})
    client.post("/events", json={"user_id": users[3]["id"], "item_id": items[0].id, "type": "view"})
    client.post("/events", json={"user_id": users[3]["id"], "item_id": items[2].id, "type": "view"})

    body = client.get(f"/products/{items[0].id}/similar", params={"limit": 2}).json()

    assert body["model"] == "item-item"
    assert [row["item"]["id"] for row in body["items"]] == [items[1].id, items[2].id]


def test_similar_products_falls_back_to_popularity_for_cold_item(client, db_session):
    items = _add_items(db_session, 2)
    body = client.get(f"/products/{items[0].id}/similar", params={"limit": 5}).json()

    assert body["model"] == "popularity-category"
    assert [row["item"]["id"] for row in body["items"]] == [items[1].id]
