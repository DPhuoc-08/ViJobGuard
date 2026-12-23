# N2: "tin này giống N tin đã biết" (#228)

Module `src/features/similar.py` đếm số tin trong tập train giống văn bản người dùng dán vào. Nó chỉ trả số đếm và độ giống cao nhất, không trả văn bản, mã tin hay nhãn (điều kiện ở [data_card.md](data_card.md)). Mọi số dưới đây đo trên **train**; không đọc val và test.

**Kết luận: không ghép vào app.** Module nhẹ và nhanh, nhưng không có tin nào trong 300 bản chép ảnh tin thật của nhóm giống tin train từ ngưỡng trở lên. Người dùng hiện nay gần như không bao giờ thấy dòng này, và khi tin đăng lại hiếm như vậy thì phần lớn lần hiện ra có thể là báo nhầm (xem Giới hạn).

## Cách làm

1. Văn bản người dùng đi qua `preprocess_free_text()`, không qua `build_text()`.
2. Lấy tập các cụm 3 từ liền nhau. Độ giống của hai tin là Jaccard: số cụm chung chia cho tổng số cụm khác nhau của cả hai.
3. Ước lượng Jaccard bằng MinHash: mỗi tin train chỉ còn 256 số, mỗi số 8 bit. Sai số chuẩn của ước lượng quanh ngưỡng khoảng 0,03 (theo công thức).
4. So với mọi tin trong chỉ mục, đếm số tin có độ giống từ 0,35 trở lên. Văn bản có dưới 20 cụm trả `None` (quá ngắn để so), khác với 0 tin giống.

| Lựa chọn | Lý do |
|---|---|
| MinHash thay cho TF-IDF | TF-IDF phải lưu từ vựng n-gram, có thể lộ đoạn chữ của tin |
| Cụm 3 từ thay cho cụm 5 ký tự | Ở dạng `page`, Jaccard ≥ 0,5, cụm 5 ký tự báo nhầm 38,9% tin không có bản đăng lại, cụm 3 từ 0,8% (Jaccard chính xác, script khảo sát chạy một lần, không có trong repo) |
| Chỉ mục dùng dạng `post` (tiêu đề + mô tả) | Tên trường ("Mô tả:", "Kinh nghiệm:") lặp ở mọi tin dạng `page`, làm hai tin khác nhau trông giống nhau |

**Chỉ mục chứa gì:** ma trận 8.396 × 256 byte, hệ số của 256 hàm băm, số phiên bản và độ dài cụm. 41 tin quá ngắn không được đưa vào. Các hàng được sắp lại theo giá trị nên không còn thứ tự của file train.

**Rủi ro còn lại:** 8 bit của mỗi giá trị băm không đủ để đọc ngược ra chữ, nhưng ai đã có sẵn một tin thì kiểm được tin đó có trong train hay không. Nhóm chưa thử tấn công chỉ mục. Vì vậy nên giữ file ở repo private như trọng số mô hình, không commit.

## Chọn ngưỡng

Mỗi tin train lần lượt làm truy vấn và bị loại khỏi chỉ mục. Tin có **bản đăng lại** là tin có ít nhất một tin train khác cùng `cluster_id` (1.521 trên 8.437 tin). `cluster_id` dựng từ cosine ≥ 0,7 trên đủ mọi trường, nên hai thước đo không trùng nhau: 0,35 ở đây là Jaccard, không so trực tiếp được với 0,7.

- **Tìm được:** tỷ lệ tin có bản đăng lại mà module tìm ra ít nhất một bản.
- **Báo nhầm:** tỷ lệ tin không có bản đăng lại mà module vẫn đếm từ 1 trở lên.

| Ngưỡng | `post`: tìm được | `post`: báo nhầm | `page`: tìm được | `page`: báo nhầm |
|---|---|---|---|---|
| 0,25 | 97,3% | 7,7% | 90,4% | 4,2% |
| 0,30 | 94,4% | 5,5% | 84,4% | 2,2% |
| **0,35** | **91,3%** | **3,6%** | **75,3%** | **1,1%** |
| 0,40 | 87,9% | 2,5% | 66,0% | 0,5% |
| 0,50 | 76,9% | 0,8% | 40,8% | 0,0% |

Chọn 0,35 vì đó là ngưỡng thấp nhất trong các mức đã thử có báo nhầm không quá 5% ở mọi kiểu văn bản. Mức 5% được đặt sau khi đã xem bảng, nên các số này có thể hơi lạc quan.

Dạng `page` thấp hơn `post` vì phần công ty, địa điểm, lương làm tăng số cụm không có trong chỉ mục. Ở ngưỡng 0,35, khi văn bản bị thay đổi thêm:

| Văn bản dán vào | Tìm được | Báo nhầm |
|---|---|---|
| `page`, thay mã che bằng tên và số giả | 73,8% | 1,1% |
| `page`, mất ngẫu nhiên 10% số từ (giống lỗi OCR hoặc sửa chữ) | 44,0% | 0,2% |
| `post`, chỉ dán nửa đầu | 46,4% | 0,7% |

## Thử trên tin thật

300 bản chép tay của ảnh tin tuyển dụng thật (bộ B7, tin ngoài ViReCAX), ngưỡng đã chọn ở trên, không đọc nhãn:

| Số bản chép | Quá ngắn để so | Có tin train giống | Độ giống cao nhất |
|---|---|---|---|
| 300 | 0 | 0 | 0,31 |

Hạ ngưỡng xuống 0,30 cũng chỉ thêm một bản. Cận trên 95% của tỷ lệ khớp khoảng 1% (quy tắc 3/n).

```bash
python -m src.features.similar count --index models/similar/similar.npz --texts <thư mục bản chép real_300>
```

## Số tin giống và nhãn

Tin giống nhiều tin khác có tỷ lệ WARNING cao hơn, nhưng một cụm lớn (107 tin) chi phối nhóm từ 10 tin trở lên. Bảng dùng truy vấn dạng `page`, ngưỡng 0,35:

| Số tin giống | Số tin | WARNING | WARNING khi bỏ cụm lớn nhất |
|---|---|---|---|
| 0 | 7.211 | 31,2% | không tính |
| 1–2 | 789 | 35,2% | không tính |
| 3–9 | 320 | 50,9% | 47,3% |
| ≥ 10 | 117 (8 cụm) | 62,4% | 46,9% (49 tin) |

Đây là mô tả trên train, không phải quan hệ nhân quả. App không nên nói "giống nhiều tin nên đáng ngờ". Cột cuối tính bằng script chạy một lần, không có trong repo.

## RAM và độ trễ

Máy MacBook Apple M1, RAM 8 GB, macOS 26.6.2, numpy 2.5.4. Chưa đo trên Render (512 MB RAM, CPU yếu hơn).

| Đo | Kết quả |
|---|---|
| File chỉ mục | 2,00 MB |
| Nạp chỉ mục | 8,8 ms |
| RAM chỉ mục giữ | 2,06 MB |
| RAM tạm khi truy vấn 100 / 1.000 / 10.000 từ | 2,18 / 3,97 / 6,14 MB |
| RSS tăng thêm sau khi đã import app và nạp B8 (5 lần) | 6,8–7,5 MB, trên nền 222–236 MB |
| Truy vấn 100 từ, p50 / p95 | 0,9 / 3,4 ms |
| Truy vấn 1.000 từ, p50 / p95 | 2,9 / 8,4 ms |
| Truy vấn 10.000 từ, p50 / p95 | 21,3 / 44,1 ms |

```bash
python -m src.features.similar build --out models/similar/similar.npz
python -m src.features.similar eval
python -m src.features.similar bench --index models/similar/similar.npz
```

Dòng RSS đo bằng script riêng chạy một lần; các dòng còn lại lấy từ `bench`.

## Giới hạn

- Tỷ lệ đúng khi app hiện "giống N tin" phụ thuộc vào việc người dùng có hay gặp tin đăng lại không. Trên train, 18% tin có bản đăng lại và 93,4% lần hiện (dạng `page`) là đúng. Nếu ngoài đời chỉ 1% tin có bản đăng lại thì tỷ lệ này chỉ còn khoảng 41% (0,01 × 0,753 so với 0,99 × 0,011).
- "Báo nhầm" tính theo `cluster_id`. Một phần có thể là hai tin dùng chung mẫu câu; chưa đọc tay để xác nhận.
- Không bắt được tin viết lại bằng lời khác, tin không dấu, hoặc tin bị chèn ký tự để che chữ.
- 0 tin giống không có nghĩa là tin an toàn.

## Nếu sau này ghép vào app

Chỉ xem lại nếu sau này có dữ liệu mới hơn để dựng chỉ mục.

**Câu hiện trong app**, đặt dưới phần "Điểm nên tự kiểm tra", chỉ hiện khi N ≥ 1:

> Nội dung này giống khoảng N tin trong dữ liệu nghiên cứu của nhóm (tin đăng từ 05/2022 đến 07/2023). Có thể đây là tin đăng lại hoặc dùng chung mẫu câu. Điều này không cho biết tin đáng tin hay không.

Khi N = 0 hoặc `None` thì không hiện gì. Không hiện `max_similarity`: con số này giúp người khác dò xem một tin có trong train hay không.

**Các chỗ cần sửa:**
1. Đưa `similar.npz` lên repo private trên Hugging Face, tải lúc khởi động cùng cách với mô hình và kiểm sha256. Không có file thì app vẫn chạy và ẩn dòng này.
2. Gọi `load_index()` một lần trong `lifespan`, rồi `query(index, text)` trong `_ui_predict`.
3. Thêm `src/features/similar.py` vào dòng `COPY` của `Dockerfile` và `Dockerfile.ocr`. Không cần thêm thư viện.
