---
Hub: "[[MOC - AI & ML]]"
created: 2026-12-01
status: đang thực hiện
repo: ShopSense
---

# Ý tưởng dự án

ShopSense là dự án học backend và ML/DL trên một codebase thật: một recommender
cho thương mại điện tử. Nguyên tắc xuyên suốt là "baseline trước, model tốt hơn
sau" — mỗi model mới phải được đo bằng offline eval trên cùng một cách chia dữ
liệu, và phải thắng model trước đó (popularity baseline). Nếu một model phức tạp
thua baseline thì nghi ngờ bug trước, không tin kết quả ngay.

# Tech Stack

| Thành phần | Công nghệ | Lý do chọn |
| ---------- | --------- | ---------- |
| API | FastAPI + Uvicorn | Nhanh, có `/docs` tự sinh làm client tạm thời |
| ORM / DB | SQLAlchemy 2 + Postgres 17 (pgvector) | Quan hệ rõ ràng; pgvector sẵn cho embedding ở Phase 3 |
| Migration | Alembic | Schema có version, tách khỏi ORM model |
| Config | pydantic-settings | Đọc env với prefix `SHOPSENSE_`, có default khớp docker-compose |
| Test | pytest + httpx TestClient | Chạy trên SQLite in-memory, không cần Docker |
| Lint / format | Ruff | Một tool thay black + flake8 + isort |
| Python | 3.12 (quản lý bằng uv) | Wheel của torch/implicit chưa theo kịp 3.14 |
| Hạ tầng dev | Docker Compose | Postgres host `:5433`, Redis host `:6380` (tránh port mặc định bị chiếm) |
| Tính toán | numpy + scipy | Đủ cho item-item cosine ở Phase 1, không thêm dependency |

# Nhật ký kỹ thuật

## Giai đoạn 0 — Skeleton, schema, seed, popularity baseline

**Mục tiêu giai đoạn:** Dựng bộ khung chạy được end-to-end: API, schema, dữ liệu
mẫu, ingest dữ liệu thật, và một baseline đủ đơn giản để làm mốc so sánh.

**Đã làm:**

- API FastAPI với `/health`, `/products`, `/products/{id}`,
  `/products/{id}/similar`, `/me/recommendations`, `POST /users`, `POST /events`.
- Schema `users`, `items`, `events`, `interactions` + migration `0001_initial`.
- `scripts/seed.py`: 300 item / 80 user / 6000 event, random seed cố định (42).
- `scripts/ingest_amazon.py`: ingest Amazon Reviews'23, join theo `parent_asin`.
- `app/services/recommend.py::popular_items`: baseline đếm số event, có lọc
  category và `exclude_ids`.
- Test API trên SQLite in-memory + override `get_db`.

**Quyết định kỹ thuật (nếu có):**

- **Vấn đề:** test nên chạy trên Postgres hay SQLite?
- **Đã chọn:** SQLite in-memory cho test, Postgres cho production.
- **Vì sao:** test nhanh và không phụ thuộc Docker; đánh đổi là ORM phải portable
  (`BigIntPK` trong `app/models.py`), còn tính năng chỉ Postgres có (ví dụ
  `CREATE EXTENSION vector`) phải nằm trong migration.

- **Vấn đề:** baseline chọn model nào?
- **Đã chọn:** popularity toàn cục, và popularity theo category cho trang similar.
- **Vì sao:** luôn trả được kết quả, dễ hiểu, là mốc để mọi model sau phải vượt.

**Bug gặp phải (nếu có):** Không ghi nhận.

**Việc còn tồn đọng từ giai đoạn này (nếu có):**

- `scripts/ingest_amazon.py` chưa có test — hoãn vì cần file dữ liệu thật dung
  lượng lớn; hiện chỉ kiểm tra gián tiếp qua seed và API test.

## Giai đoạn 1 — Item-item cosine + offline eval harness

**Mục tiêu giai đoạn:** Thay popularity bằng item-item cosine và dựng eval
harness để so sánh hai model trên cùng một cách chia dữ liệu (Recall@K, NDCG@K,
coverage). Đây là giai đoạn đang làm.

**Đã làm:**

- Khảo sát repo, đối chiếu README/Makefile/pyproject với code thật, cập nhật
  `AGENTS.md` (port, migration, test SQLite, luồng `events` → `interactions`).
- Viết test trước (TDD) cho toàn bộ Phase 1:
  - `tests/test_recsys.py`: 29 test cho temporal split, Recall@K, NDCG@K,
    coverage, `evaluate`, `ItemItemRecommender`.
  - `tests/test_api.py`: 1 test cho `/products/{id}/similar` trả model
    `item-item` và xếp hạng đúng theo cosine.
- Tạo stub chỉ có chữ ký trong `app/recsys/eval.py` và
  `app/recsys/item_item.py`, mọi hàm `raise NotImplementedError`.
- Ghi quy tắc "test trước, code sau" vào `AGENTS.md`.
- Trạng thái hiện tại: 8 test cũ pass, 30 test mới đỏ đúng lý do (29 test
  recsys + 1 test endpoint).

**Quyết định kỹ thuật (nếu có):**

- **Vấn đề:** chia train/test ngẫu nhiên hay theo thời gian?
- **Đã chọn:** temporal split theo từng user, dựng từ bảng `events`.
- **Vì sao:** `interactions` chỉ giữ một `last_ts` cho mỗi cặp (user, item) nên
  không đủ lịch sử để split; chia ngẫu nhiên làm lộ hành vi tương lai và thổi
  phồng metric. User chỉ có 1 event thì giữ nguyên trong train vì không thể eval.

- **Vấn đề:** công thức Recall@K dùng mẫu số nào?
- **Đã chọn:** `hits / len(relevant)`.
- **Vì sao:** đơn giản và nhất quán; đánh đổi là nếu user có nhiều hơn K item
  trong test set thì recall tối đa nhỏ hơn 1, nên kết quả phải báo kèm K và số
  user được eval.

- **Vấn đề:** tính cosine bằng dense numpy hay sparse?
- **Đã chọn:** `scipy.sparse`, ma trận `users × items`, `S = X.T @ X` rồi chuẩn
  hoá theo `sqrt(diag(S))`.
- **Vì sao:** numpy/scipy đã có sẵn; sparse chịu được dữ liệu ingest ~50k item,
  không cần thêm package ở Phase 1.

- **Vấn đề:** làm sao để test đỏ mà không chặn cả test suite?
- **Đã chọn:** stub chỉ có chữ ký + `NotImplementedError`.
- **Vì sao:** thiếu module làm pytest dừng ở bước collection, 8 test cũ cũng
  không chạy; stub biến lỗi thành từng test thất bại rõ ràng và giữ suite chạy.

- **Vấn đề:** có nên loại item đã thấy khỏi danh sách gợi ý khi eval?
- **Đã chọn:** có, `evaluate` truyền `seen` (item trong train) cho recommender.
- **Vì sao:** nếu không, popularity thắng một cách vô nghĩa bằng cách gợi ý lại
  đúng những item đã dùng để train.

**Bug gặp phải (nếu có) — đánh số theo thứ tự toàn dự án, không reset theo giai đoạn:**

- **Bug 1 — Collection error chặn toàn bộ test suite:** Thêm
  `tests/test_recsys.py` import `app.recsys.eval` khi module chưa tồn tại →
  pytest báo `ModuleNotFoundError` và dừng cả lượt chạy, 8 test cũ không chạy.
  Nguyên nhân thật sự: import ở cấp module bị pytest coi là lỗi collection, không
  phải test fail. Cách sửa: tạo stub `eval.py` / `item_item.py` chỉ có dataclass
  và chữ ký hàm, mọi hàm `raise NotImplementedError`; test đỏ theo từng case,
  suite vẫn tiếp tục.

**Việc còn tồn đọng từ giai đoạn này (nếu có):**

- Chưa implement `temporal_split`, các metric, `evaluate`, `ItemItemRecommender`.
- Chưa có `scripts/eval.py` để đo popularity và item-item trên cùng split.
- Chưa nối `/products/{id}/similar` sang model mới (hiện trả
  `popularity-category`).
- Chưa quyết fallback cho cold item (item chưa có event) và candidate sampling
  khi catalogue lớn.

# Kiến thức đã áp dụng

- **Temporal split:** chia theo thời gian của từng user, không chia ngẫu nhiên,
  để tránh leakage từ tương lai vào train.
- **Recall@K và NDCG@K:** Recall đo tỉ lệ item liên quan được lấy trong top-K;
  NDCG chiết khấu theo vị trí bằng `log2(i+1)`, IDCG lấy theo thứ hạng lý tưởng.
- **Coverage:** số item khác nhau được gợi ý trên toàn catalogue — metric bổ sung
  để phát hiện model chỉ gợi ý một nhóm item phổ biến cho mọi user.
- **Item-item cosine:** biểu diễn mỗi item bằng vector cột (các user đã tương
  tác), chuẩn hoá tích vô hướng để so sánh mức tương đồng.
- **Loại item đã thấy:** bắt buộc khi eval recommender, nếu không metric bị lạc
  quan.
- **TDD:** viết test trước, chạy cho đỏ, implement tối thiểu, rồi refactor; test
  là hợp đồng, không được nới lỏng chỉ để pass.
- **Portable ORM:** giữ model chạy được trên cả SQLite (test) và Postgres
  (production), đưa tính năng riêng của Postgres vào migration.
