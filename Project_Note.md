---
Hub: "[[MOC - AI & ML]]"
created: 2026-12-01
status: đang thực hiện (Phase 1 xong)
repo: ShopSense
---

# Ý tưởng dự án

ShopSense là dự án học backend và ML/DL trên một codebase thật: một recommender
cho thương mại điện tử. Nguyên tắc xuyên suốt là "baseline trước, model tốt hơn
sau": mỗi model mới phải đo bằng cùng một offline eval và phải thắng popularity
baseline. Kết quả bất ngờ — **thắng quá nhiều hay thua bất ngờ** — đều phải kiểm
tra bug/rò rỉ trước khi tin.

Mục tiêu đo được là "dự đoán món khách **mua kế tiếp**", không phải "tăng sức
mua": dữ liệu hiện có không cho biết ai được hiển thị gì, nên không tách được
khách vốn sẽ mua với khách chỉ mua vì được gợi ý.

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

pgvector (Phase 3) và Redis chưa có lý do dùng ở Phase 0–1: hạ tầng đang đi trước câu hỏi.

# Nhật ký kỹ thuật

## Giai đoạn 0 — Skeleton, schema, seed, popularity baseline

**Mục tiêu giai đoạn:** Dựng bộ khung chạy được end-to-end: API, schema, dữ liệu mẫu, ingest dữ liệu thật, và một baseline đủ đơn giản để làm mốc so sánh.

**Đã làm:**

- API FastAPI với `/health`, `/products`, `/products/{id}`, `/products/{id}/similar`, `/me/recommendations`, `POST /users`, `POST /events`.
- Schema `users`, `items`, `events`, `interactions` + migration `0001_initial`.
- `scripts/seed.py`: 300 item / 80 user / 6000 event, random seed cố định (42).
- `scripts/ingest_amazon.py`: ingest Amazon Reviews'23, join theo `parent_asin`.
- `app/services/recommend.py::popular_items`: baseline đếm số event, có lọc category và `exclude_ids`.
- Test API trên SQLite in-memory + override `get_db`.

**Quyết định kỹ thuật (nếu có):**

- **Vấn đề:** test nên chạy trên Postgres hay SQLite?
- **Đã chọn:** SQLite in-memory cho test, Postgres cho production.
- **Vì sao:** test nhanh và không phụ thuộc Docker; đánh đổi là ORM phải portable (`BigIntPK`), còn tính năng chỉ Postgres có (ví dụ `CREATE EXTENSION vector`) phải nằm trong migration.

- **Vấn đề:** baseline chọn model nào?
- **Đã chọn:** popularity toàn cục, và popularity theo category cho trang similar.
- **Vì sao:** luôn trả được kết quả, dễ hiểu, là mốc để mọi model sau phải vượt.

**Bug gặp phải (nếu có):** Không ghi nhận.

**Việc còn tồn đọng từ giai đoạn này:**

- Ingest mới chỉ chạy trên file mẫu nhỏ, chưa kiểm chứng trên dữ liệu Amazon thật (đã xử lý ở Giai đoạn 1).

## Giai đoạn 1 — Item-item cosine + offline eval harness

**Mục tiêu giai đoạn:** Thay popularity bằng item-item cosine và dựng eval harness đủ tin để so sánh hai model trên dữ liệu Amazon thật (Recall@K, NDCG@K, coverage, bootstrap).

**Đã làm:**

- `app/recsys/eval.py`: split theo từng user và split theo mốc thời gian toàn cục; một hợp đồng chung cho mọi recommender `fn(query_id, k, seen) -> [item_id]`; `evaluate` (bề mặt cá nhân hoá), `evaluate_anchor` (bề mặt trang sản phẩm), `bootstrap_diff` (1000 lần, theo user), `skip_cold`.
- `scripts/eval.py`: 2 split × 2 bề mặt × 2 model; in trần recall, tỉ lệ user `|relevant| > K`, coverage, khoảng tin cậy bootstrap, `cold_skipped`; in tiến độ từng split.
- Test: 4 ca "đáp án vàng" (`tests/test_golden_cases.py`) + R1a–d và R3 (`tests/test_eval_sanity.py`) + ingest/eval CLI (`tests/test_scripts.py`). Tổng 65 test.
- `scripts/ingest_stats.py`: 4 thống kê R4 + ngưỡng PASS/FAIL.
- Nạp 3 category Amazon, chạy R4 cả 3, chạy R5 cả 3 (số chính thức lấy trên Video_Games).
- Sửa 10 bug (danh sách dưới).

**Kết quả đo — R4, ba category (chỉ `verified_purchase = true`):**

| Category | review → purchase | user | item | (a) mất join | (c) user ≥2 lần mua | (d) cặp lặp ≥2 user | Kết quả |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| All_Beauty | 701.528 → 634.969 | 584.592 | 112.590 | 0,00% | 6,96% | 316 | loại (quá thưa) |
| Musical_Instruments | 3.017.439 → 2.780.515 | 1.665.790 | 213.593 | 0,00% | 25,44% | 36.761 | dự phòng |
| **Video_Games** | 4.624.615 → 3.982.807 | 2.507.761 | 137.269 | 0,00% | 26,48% | **92.338** | **chọn** |

- Khoảng cách lần mua 1 → 2 (trung vị / p90): All_Beauty 145 / 1.163 ngày · MI 38,6 / 1.169 · VG 48,8 / 1.258.
- Trùng giây / trùng ngày các lần mua: All_Beauty 1,89% / 4,28% · MI 2,06% / 26,60% · VG 2,14% / 25,84%.
- (b) timestamp ở tương lai: 0 ở cả ba.

**Kết quả đo — R5 trên Video_Games (k = 10, test_fraction = 0,2):**

| Split | Model | queries | recall@10 | ndcg@10 | coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| toàn cục (chính thức) | popularity | 644.134 | 0,0135 | 0,0077 | 0,0025 |
| toàn cục | item-item | 644.134 | 0,0004 | 0,0002 | 0,5214 |
| toàn cục | popularity-anchor | 298.236 | 0,0091 | 0,0053 | 0,0001 |
| toàn cục | item-item-anchor | 298.236 | 0,0081 | 0,0048 | 0,5162 |
| theo user (phụ) | popularity | 682.181 | 0,0217 | 0,0117 | 0,0027 |
| theo user | item-item | 682.181 | 0,0214 | 0,0126 | 0,6065 |
| theo user | popularity-anchor | 680.720 | 0,0259 | 0,0130 | 0,0001 |
| theo user | item-item-anchor | 680.720 | 0,0246 | 0,0150 | 0,6015 |

- Bootstrap NDCG, split toàn cục: popularity thắng cả hai bề mặt — [−0,0077; −0,0073] và [−0,0009; −0,0003].
- Bootstrap NDCG, split theo user: item-item thắng cả hai bề mặt — [+0,0007; +0,0013] và [+0,0017; +0,0024]; coverage 0,61 ≫ 0,0027 nên đạt cả điều kiện coverage.
- Hai split mâu thuẫn **có nguyên nhân cơ học**: split toàn cục cắt một mốc chung, nên user chỉ hoạt động ở 20% cuối **không có lịch sử trong train** → item-item trả rỗng. Bằng chứng: recall item-item 0,0004 (toàn cục) so với 0,0214 (theo user).
- Vì vậy thước toàn cục đo "popularity chịu lạnh giỏi đến bao nhiêu", không đo cá nhân hoá: **522.690 trong 644.134 user test (81%) không có event nào trong train**.
- Đã lọc user lạnh theo `skip_cold` (quyết định bên dưới). Chạy lại cùng ngày:

| Split | Model | queries | cold_skipped | recall@10 | ndcg@10 | coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| toàn cục (chính thức) | popularity | 121.444 | 522.690 | 0,0083 | **0,0052** | 0,0025 |
| toàn cục | item-item | 121.444 | 522.690 | 0,0023 | 0,0013 | 0,5214 |

- Bootstrap trên mẫu user ấm: CI [−0,0043; −0,0035] → item-item **vẫn thua** popularity. Vậy lọc user lạnh **không** cứu được item-item ở split toàn cục; split theo user vẫn kết luận ngược lại. Trần recall 0,9988, 0,38% user có `|relevant| > K`.
- Cùng bộ đo trên hai category còn lại: Musical_Instruments popularity thắng item-item ở **cả 4** phép so (toàn cục [−0,0049; −0,0046], toàn cục-anchor [−0,0016; −0,0011], theo user [−0,0035; −0,0030], theo user-anchor [−0,0020; −0,0014]); All_Beauty thì hai split mâu thuẫn nhau ở bề mặt trang sản phẩm.

**Kết quả đo — R1 và R3 trên seed tổng hợp (k = 10, test = 0,2):**

| Phép thử | Kết quả | Đạt? |
| --- | --- | --- |
| R1a random thua cả hai baseline | random 0,0302–0,0321 · popularity toàn cục 0,0212 · item-item 0,1079 | **Không** — popularity thua random |
| R1b oracle = trần, NDCG = 1 | recall 0,7191 = trần trung bình · NDCG 1,0000 · 96% user có \|relevant\| > K | Đạt |
| R1c split toàn cục không rò rỉ | `max(ts_train) < min(ts_test)` | Đạt |
| R1d split thật sự dùng timestamp | xáo timestamp → metric đổi rõ | Đạt |
| R3 tìm lại nhóm | 100/100 item neo có 10/10 láng giềng cùng nhóm (ngưỡng ≥ 8/10) | Đạt |

- R1a trượt vì **baseline**, không vì eval: `seed.py` dồn 65% event vào category ưa thích, nên popularity toàn cục yếu thật. Đổi sang popularity trong category của user: recall 0,1105, xấp xỉ item-item (0,1079).
- Hệ quả: con số "item-item hơn popularity ~5 lần" ở bản ghi cũ **không còn giá trị** (so với baseline chưa tinh chỉnh, trên dữ liệu có cấu trúc sẵn).
- R2 (độ lệch metric giữa hai split trên seed) không ghi lại được vì DB đã đổi sang Amazon; cơ chế đã có test.

**Đáp án vàng (người dùng tự tính tay, thành test `tests/test_golden_cases.py`):**

Điểm chiết khấu `1/log2(vị trí + 1)`: vị trí 1 = 1,000; 2 = 0,631; 3 = 0,500; 4 = 0,431; 5 = 0,387. IDCG = tổng `min(K, số món cần tìm)` vị trí đầu.

| Ca | Món cần tìm | K | Gợi ý | Recall@K | NDCG@K |
| --- | --- | ---: | --- | ---: | ---: |
| 1 | {A, B} | 3 | [X, A, B] | 1,0 | 0,69 (DCG 1,131 / IDCG 1,631) |
| 2 | {A, B, C} | 5 | [X, A, Y, C, Z] | 0,667 | 0,50 (DCG 1,06 / IDCG 2,13) |
| 3 | {A, B, C} | 5 | [A, B, C, X, Y] | 1 | 1 |
| 4 | 7 món | 5 | 5 món đúng, đúng thứ tự | 0,714 (5/7) | 1 |

**Quyết định kỹ thuật:**

- **Vấn đề:** chia train/test ngẫu nhiên hay theo thời gian?
- **Đã chọn:** theo thời gian, dựng từ bảng `events`; báo **cả hai** split, kèm số user được eval.
- **Vì sao:** `interactions` chỉ giữ một `last_ts` cho mỗi cặp (user, item) nên không đủ lịch sử; chia ngẫu nhiên làm lộ hành vi tương lai và thổi phồng metric.

- **Vấn đề:** split nào là số chính thức?
- **Đã chọn:** **split theo mốc thời gian toàn cục**, split theo user là số phụ. Hai split mâu thuẫn thì không kết luận, điều tra theo thứ tự (a) số user khác nhau, (b) tập user chung, (c) rò rỉ.
- **Vì sao:** sát triển khai thật (train quá khứ, dự đoán tương lai). Đánh đổi đã lộ ra ở R5: mốc chung làm phần lớn user không có lịch sử.

- **Vấn đề:** user không có lịch sử trong train thì chấm thế nào?
- **Đã chọn:** `evaluate(..., skip_cold=True)` — bỏ khỏi mẫu và **đếm riêng** (`EvalResult.skipped_cold`, in ra `cold_skipped=`).
- **Vì sao:** không recommender nào cá nhân hoá được cho user chưa có lịch sử; giữ họ trong mẫu là trừng phạt model cá nhân hoá vì lý do không liên quan tới chất lượng model. Đây là **đổi luật sau khi thấy số**, ghi rõ để trung thực.

- **Vấn đề:** event nào được tính là "đúng" khi eval?
- **Đã chọn:** chỉ `purchase`. `view` / `cart` / `rating` vẫn là tín hiệu đầu vào khi fit (trọng số 1/3/5/4).
- **Vì sao:** rating/review không phải hành vi mua; tính chúng là "đúng" làm metric lạc quan giả tạo.

- **Vấn đề:** "đúng" trên trang sản phẩm là gì?
- **Đã chọn:** **món mua kế tiếp** của cùng user sau món neo, chỉ xét `purchase`, bỏ cặp trùng thời điểm.
- **Vì sao:** đúng ý "mua món 1 rồi gợi ý món 2", kiểm tra tay được, và relevant = 1 món nên Recall@K chính là hit rate. Đánh đổi: cần dữ liệu đủ dày — 25,84% lần mua của Video_Games trùng ngày nên luật bỏ cặp trùng là bắt buộc.

- **Vấn đề:** thước chính, công thức Recall và luật gọi "thắng"?
- **Đã chọn:** **NDCG@K** là thước chính; Recall dùng `hits / len(relevant)` kèm **trần** `min(K, |relevant|) / |relevant|` cho oracle. Chỉ gọi "thắng" khi (a) bootstrap 1000 lần **theo user**, khoảng 95% của hiệu NDCG không chứa 0, **và** (b) coverage không thấp hơn baseline popularity đã tinh chỉnh trên cùng split và K.
- **Vì sao:** NDCG tính cả vị trí; bootstrap theo user vì event của cùng user không độc lập; coverage chặn model chỉ gợi ý một nhóm item phổ biến. Đánh đổi của Recall: trần < 1 khi user có nhiều hơn K món, nên phải báo kèm K, số user và tỉ lệ user có `|relevant| > K`.

- **Vấn đề:** tiêu chí đạt cho R3 (ghi trước khi chạy)?
- **Đã chọn:** fixture 5 nhóm × 20 item, 40 user, mỗi user mua cả nhóm mình + 3 item ngoài nhóm, hạt giống 42; đạt khi **100% item neo** có ≥ **8/10** láng giềng cùng nhóm.
- **Vì sao:** kiểm tra item-item học được cấu trúc dựng sẵn, tách khỏi câu hỏi "có hiệu quả thật không".

- **Vấn đề:** ngưỡng chấp nhận cho R4 (ghi trước khi chạy)?
- **Đã chọn:** (a) mất khi join `parent_asin` ≤ 10%; (b) 100% timestamp hợp lệ, không ở tương lai; (c) ≥ 30% user có ≥ 2 lần mua; (d) ≥ 500 cặp (món neo, món kế tiếp) lặp ở ≥ 2 user.
- **Vì sao:** (c) và (d) là hai cách đo "có đủ tín hiệu để dự đoán món kế tiếp". Đánh đổi: (c) trượt ở **cả ba** category (6,96% · 25,44% · 26,48%), nên sau khi thấy số đã chuyển (c) thành thông tin tham khảo và giữ (d) làm cổng — (d) dư 73 lần (MI) và 185 lần (VG). Việc đổi này ghi rõ là **đổi sau khi thấy số**; lý do: (c) đo thói quen review của người mua Amazon (đa số review đúng 1 món), không đo khả năng eval.

- **Vấn đề:** item-item cosine tính bằng dense hay sparse, có tinh chỉnh, có candidate sampling không?
- **Đã chọn:** `scipy.sparse`, ma trận `users × items`, `S = X.T @ X`, chuẩn hoá theo `sqrt(diag(S))`. **Chưa** tinh chỉnh (chuẩn hoá trọng số item phổ biến, cắt top-N láng giềng) và **chưa** candidate sampling — vẫn dùng toàn bộ ma trận.
- **Vì sao:** numpy/scipy có sẵn, chịu được catalogue 213k item. Đánh đổi: cosine thuần thiên về item phổ biến, nên "item-item thua popularity" ở trên chưa phải phán quyết cuối — chưa ai tinh chỉnh nó; candidate sampling để dành khi cần đo hiệu năng phục vụ.

- **Vấn đề:** có loại item đã thấy khỏi danh sách gợi ý khi eval?
- **Đã chọn:** có — `evaluate` truyền `seen` (item trong train) cho recommender.
- **Vì sao:** nếu không, popularity thắng vô nghĩa bằng cách gợi ý lại chính item đã dùng để train.

- **Vấn đề:** khi serving, lấy dữ liệu và trả kết quả thế nào?
- **Đã chọn:** fit bằng `interactions`, chỉ fallback sang aggregate `events` khi `interactions` rỗng. Cold item → popularity theo category (`model = popularity-category`); cold user → global popularity (`model = popularity`).
- **Vì sao:** `interactions` là training matrix đã gộp score; fallback giúp luôn trả được kết quả và trường `model` phản ánh đúng model đã tạo ra nó. Lưu ý `POST /events` **không** cập nhật `interactions`, nên dữ liệu mới phải re-derive (seed/ingest) mới thấy.

**Bug gặp phải — đánh số theo thứ tự toàn dự án:**

- **Bug 1 — Collection error chặn toàn bộ suite:** thêm test import `app.recsys.eval` khi module chưa tồn tại → pytest dừng ở bước collection, 8 test cũ không chạy → tạo stub chữ ký + `NotImplementedError`.
- **Bug 2 — Timestamp Amazon đọc sai đơn vị:** `fromtimestamp(1588687728923)` → `ValueError: year 52313 is out of range`; Amazon Reviews'23 dùng **mili-giây** → `_event_ts()` chia 1000 khi > 1e11, có test.
- **Bug 3 — `--reset` không xoá items/users:** ingest Amazon đè lên seed cũ → dữ liệu trộn, eval không sạch → xoá đủ 4 bảng theo thứ tự phụ thuộc.
- **Bug 4 — Postgres từ chối `price: "—"`:** `invalid input syntax for type double precision: "—"` (38/213.593 item) → `_number()` trả `None`, áp cho cả `rating`.
- **Bug 5 — Reset treo 34 phút:** `DELETE FROM items` từng dòng + kiểm tra khoá ngoại không index; phát hiện qua `pg_stat_activity` → `TRUNCATE ... RESTART IDENTITY CASCADE` (giữ `DELETE` cho SQLite).
- **Bug 6 — Eval chậm vô ích:** nạp 635k `Event` thành ORM object, 7 phút chưa xong → đọc cột `select(Event.user_id, ...)`.
- **Bug 7 — CI hoàn toàn âm vẫn in "no difference":** verdict chỉ kiểm tra `low > 0` → thêm nhánh `high < 0` → "loss", có test.
- **Bug 8 — Ingest chậm vì `flush()` mỗi user mới:** flush kéo theo cả event đang chờ nên INSERT bị đẩy ra lẻ tẻ (3 triệu review = 57 phút) → Core `INSERT ... RETURNING` trong `no_autoflush` (4,6 triệu review = 48 phút).
- **Bug 9 — Popularity quét cả catalogue mỗi user:** list comprehension không dừng ở k → `islice` dừng sau k hit.
- **Bug 10 — Ước lượng từ 60 MB đầu file:** cho 34,9% / 40,7% user mua ≥ 2 lần, chạy full file chỉ 25,4% / 26,5% → user nhiều review nằm sớm trong file, mẫu đầu file bị lệch. **Không quyết định dựa trên phần đầu file.**

**Việc còn tồn đọng từ giai đoạn này:**

- Item-item **chưa tinh chỉnh** (chuẩn hoá trọng số item phổ biến, cắt top-N láng giềng) — cần làm trước khi kết luận nó thua popularity.
- Chưa có candidate sampling / cache model; eval mất 30–60 phút cho 4,6 triệu event vì chấm mọi user.
- Số R2 (độ lệch giữa hai split trên seed) không lưu lại được.
- Impression log + một phần traffic gợi ý ngẫu nhiên (đo uplift) vẫn ở backlog; bảng `events` đã đủ linh hoạt để thêm loại `impression`.
- `POST /events` chưa vào `interactions` → chưa có vòng huấn luyện lại.
- pgvector, Redis chưa có lý do dùng.
- Phase 2 và Phase 4 chưa được định nghĩa; thang đề xuất: P0 định nghĩa bài toán + thẻ dữ liệu · P1 harness đúng và baseline tinh chỉnh · P2 một model mạnh hơn · P3 phục vụ thật (log hiển thị, thăm dò ngẫu nhiên, huấn luyện lại).

## Giai đoạn 2 — Một model học được nhiều hơn popularity (chưa bắt đầu)

**Mục tiêu giai đoạn:** tìm một model thắng được popularity trên số chính thức, bắt đầu bằng BPR (bayesian personalised ranking) tự viết, rồi đối chiếu với thư viện `implicit`.

**Đã làm:** chưa bắt đầu model nào. Đã dựng đường chạy Colab trước để không phải chờ laptop: `scripts/export_events.py` xuất 4,6 triệu event ra `data/events_Video_Games.npz` (47 MB, 24 giây), `scripts/eval.py --events-npz` chạy đúng harness cũ mà không cần Postgres, `notebooks/eval_colab.ipynb` là entry point. Test mới: round trip `.npz` và `run_eval(npz=...)` cho cùng số với `run_eval(db)` (67 test). Chưa chạy eval trên Colab.

**Thứ tự đã chốt trước khi làm:**

1. **Tinh chỉnh item-item** (chuẩn hoá trọng số item phổ biến, cắt top-N láng giềng). Vì sao trước: item-item hiện **chưa tinh chỉnh** mà đã so với popularity — xây BPR để thắng một baseline yếu là "chiến thắng rẻ", đúng bẫy đã ghi ở Kiến thức.
2. **Làm eval nhanh** (candidate sampling hoặc cache model): mỗi lần eval hiện mất 30–60 phút cho 4,6 triệu event, Phase 2 cần hàng chục lần chạy.
3. **BPR tự viết** trong `app/recsys/bpr.py`: numpy, SGD trên bộ ba (user, món đã mua, món không mua), hạt giống cố định. Test trước bằng fixture nhóm dựng sẵn (như R3): món cùng nhóm phải xếp trên món ngoài nhóm — chứng minh model **học được**, tách khỏi câu hỏi hiệu quả.
4. **Eval BPR** trên Video_Games bằng đúng harness này (2 split, 2 bề mặt, bootstrap, coverage), rồi chạy `implicit` để kiểm tra bản tự viết có sai không.
5. **Nối vào serving** với `model = "bpr"` và fallback cold như cũ — chỉ sau khi số đã đạt.

**Điều kiện của giai đoạn (ghi trước):**

- NDCG@10 trên split chính thức (toàn cục, user ấm) phải thắng **cả popularity lẫn item-item đã tinh chỉnh**.
- Bootstrap 1000 lần theo user, khoảng 95% của hiệu không chứa 0.
- Coverage không thấp hơn baseline popularity trên cùng split và K.
- Kết quả phải tái lập được với hạt giống cố định.

# Kiến thức đã áp dụng

- **Split và rò rỉ:** chia theo thời gian, không chia ngẫu nhiên. Leakage là thông tin của test lọt vào train; non-independence là event của cùng một user dính nhau, làm độ chắc chắn bị thổi phồng khi đếm theo event.
- **Recall@K, NDCG@K, coverage:** NDCG chiết khấu theo vị trí bằng `log2(i+1)`, IDCG lấy theo thứ hạng lý tưởng; trần recall là `min(K, |relevant|) / |relevant|`, không phải 1; coverage (số item khác nhau được gợi ý trên catalogue) bắt model chỉ gợi ý một nhóm item phổ biến.
- **Bootstrap:** bốc **user** có hoàn lại, lặp 1000 lần, đo lại hiệu hai model; khoảng 95% chứa 0 thì chưa kết luận.
- **Item-item cosine:** biểu diễn mỗi item bằng vector cột (các user đã tương tác), chuẩn hoá tích vô hướng; cosine thuần thiên về item phổ biến.
- **Cold start là thuộc tính của thước, không phải của model:** một mốc thời gian chung biến user mới thành user lạnh, và model cá nhân hoá không thể thắng trên mẫu đó.
- **Model đơn giản được tinh chỉnh kỹ thường khó thắng:** thắng một baseline chưa tinh chỉnh là chiến thắng rẻ.
- **Dự đoán khác nhân quả:** gợi ý ốp lưng cho người đã định mua điện thoại là "đoán đúng" nhưng không bán thêm đơn. Bốn loại khách: chắc chắn mua · chỉ mua khi được gợi ý (đáng gợi ý nhất) · không mua dù được gợi ý · bị gợi ý làm khó chịu.
- **Hệ thống thật chạy theo tầng:** lấy ứng viên → xếp hạng → xếp hạng lại theo luật kinh doanh. Popularity là nguồn ứng viên và phương án dự phòng, không chỉ là "đối thủ".
- **Đo lường:** không quyết định dựa trên phần đầu file dữ liệu; đo trên toàn bộ.

## Tài liệu tham khảo

- [Building a Scalable, Effective, and Steerable Search and Ranking Platform (Zalando)](https://arxiv.org/abs/2409.02856)
- [A Critical Study on Data Leakage in Recommender System Offline Evaluation](https://arxiv.org/abs/2010.11060)
- [Widespread Flaws in Offline Evaluation of Recommender Systems](https://arxiv.org/abs/2307.14951)
- [Are We Really Making Much Progress?](https://arxiv.org/abs/1907.06902)
- [A Troubling Analysis of Reproducibility and Progress in Recommender Systems Research](https://arxiv.org/abs/1911.07698)
- [Estimating the Causal Impact of Recommendation Systems from Observational Data](https://arxiv.org/abs/1510.05569)
- [Amazon Reviews 2023 (McAuley Lab)](https://amazon-reviews-2023.github.io/)
