# Ghi chú OCR: chọn công cụ, quyết định 5 và 6 (#41)

**Đã chốt phương án local ngày 10/11/2026:** dùng Paddle detector + VietOCR
`vgg_transformer`; ghi quyết định nguồn tập cặp (quyết định 5) và đề xuất phạm vi
chọn ngưỡng hợp lệ (quyết định 6, còn cần nhóm xác nhận). Có lượt chạy mới trên
12 tin tự viết / 24 ảnh, không đọc v2.
Issue vẫn OPEN: thay đổi chưa commit/merge; kết quả pilot 10 ảnh cũ chưa được tái lập.

## Dự đoán ghi trước khi chạy lại (10/11/2026)

Ghi sau khi đã kiểm tra từ điển ký tự của các mô hình và đã biết số pilot cũ
(20,66% / 7,67%), nhưng **trước** khi chạy so sánh trên ảnh dựng ở máy này.

- G1: dùng chung vùng phát hiện, VietOCR `vgg_transformer` có CER thấp hơn cả ba bộ
  nhận dạng Paddle trên ảnh dựng sạch và ảnh dựng nhiễu. Lý do: từ điển của các mô
  hình Paddle thiếu 44–50 trong 67 chữ thường có dấu.
- G2: sau khi bỏ dấu ở cả hai phía, khoảng cách CER thu hẹp mạnh, tức phần lớn lỗi
  thừa của Paddle là lỗi dấu. Chưa dự đoán được bên nào thấp hơn sau khi bỏ dấu.
- G3: trong ba mô hình Paddle, CER giảm dần theo đời: PP-OCRv3 ≥ PP-OCRv5 ≥ PP-OCRv6.

## Môi trường

Môi trường OCR tách riêng khỏi `.venv` (VietOCR cần `setuptools<81`):

```bash
python3.12 -m venv .runtime/ocr-venv
.runtime/ocr-venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.runtime/ocr-venv/bin/python -m pip install -r requirements-ocr.txt
.runtime/ocr-venv/bin/python -X utf8 -m src.ocr.prepare_models
```

Phiên bản của lượt chạy: paddlepaddle 3.3.1, paddleocr 3.7.0, vietocr 0.3.13,
torch 2.15.0+cpu, jiwer 4.0.0, Python 3.12.16, Linux, CPU, `enable_mkldnn=False`.

## Từ điển ký tự của từng bộ nhận dạng

Lệnh: `python -m src.ocr.charset`. Đọc từ `inference.yml` của mô hình đã tải (Paddle)
và `vocab` trong config VietOCR. Không từ điển Paddle nào có dấu tổ hợp (Unicode Mn),
nên chữ thiếu không thể được ghép từ chữ gốc và dấu.

| Bộ nhận dạng | Cỡ từ điển | Thiếu chữ thường có dấu (trên 67) | Thiếu chữ hoa có dấu (trên 67) |
|---|---:|---:|---:|
| `latin_PP-OCRv3_mobile_rec` (pilot cũ) | 185 | 50 | 52 |
| `latin_PP-OCRv5_mobile_rec` | 836 | 45 | 45 |
| `PP-OCRv6_medium_rec` (mặc định của PaddleOCR 3.7 cho `lang="vi"`) | 18.708 | 44 | 44 |
| VietOCR `vgg_transformer` | 229 | 0 | 0 |

Điều này xác nhận nhận xét của Phước ở #41: mô hình Paddle của pilot không thể xuất ra
50/67 chữ thường có dấu. Hai mô hình Paddle mới hơn cũng không khắc phục được.

## Lượt chạy trên bộ ảnh dựng demo

Lượt `data/ocr_pairs/runs/20261110T124029_355760Z`, bộ
`data/ocr_pairs/render_real_images_demo` (văn bản tự tạo, không lấy từ test). Cả bốn bộ
nhận dạng đọc cùng các vùng do `PP-OCRv5_mobile_det` phát hiện. CER = tổng số phép sửa /
tổng số ký tự đáp án. Bảng in bằng `python -m src.ocr.compare_engines <thư mục lượt chạy>`.

| Loại ảnh | Bộ nhận dạng | Số ảnh | CER | CER sau khi bỏ dấu | Mất hẳn dấu | Sai dấu |
|---|---|---:|---:|---:|---:|---:|
| dựng sạch | latin_PP-OCRv3 | 14 | 20,10% | 2,56% | 745 | 414 |
| dựng sạch | latin_PP-OCRv5 | 14 | 12,23% | 11,81% | 1 | 27 |
| dựng sạch | PP-OCRv6_medium | 14 | 11,45% | 11,03% | 4 | 24 |
| dựng sạch | VietOCR | 14 | 3,30% | 2,11% | 2 | 77 |
| dựng nhiễu | latin_PP-OCRv3 | 14 | 22,68% | 5,34% | 1.004 | 135 |
| dựng nhiễu | latin_PP-OCRv5 | 14 | 12,53% | 10,84% | 9 | 103 |
| dựng nhiễu | PP-OCRv6_medium | 14 | 12,07% | 10,81% | 31 | 53 |
| dựng nhiễu | VietOCR | 14 | 4,96% | 3,97% | 10 | 56 |

Mỗi loại ảnh có 6.670 ký tự đáp án, trong đó 1.351 chữ có dấu. VietOCR có CER thấp nhất
trên cả 28/28 ảnh. PP-OCRv3 thay chữ có dấu bằng chữ không dấu hoặc sai dấu (2.516 phép
thay); PP-OCRv5 và PP-OCRv6 chủ yếu **bỏ mất cả chữ** (khoảng 1.450–1.500 phép xoá), nên
CER sau khi bỏ dấu của hai mô hình này vẫn khoảng 11%.

**Giới hạn:** bộ demo chỉ có hai văn bản khác nhau (một tin ngắn dựng 8 kiểu, một tin dài
lặp câu chia 6 trang), ảnh sạch và ảnh nhiễu là cùng văn bản. Số trên chưa đủ đa dạng từ
vựng để làm căn cứ duy nhất; cần lượt chạy trên 12 tin tự viết.

Đối chiếu dự đoán: G1 đúng. G2 đúng với PP-OCRv3 (20,10% → 2,56%), sai với PP-OCRv5 và
PP-OCRv6. G3 đúng theo CER, nhưng sau khi bỏ dấu thì PP-OCRv3 lại thấp nhất trong ba.

## Pilot cũ trên 10 ảnh thật

CER 20,66% (Paddle) và 7,67% (Paddle + VietOCR) thuộc 10 ảnh Facebook của pilot ngày
31/10/2026. Ảnh, đáp án và kết quả gốc của pilot không còn trên máy đang dùng nên không
kiểm chứng lại được; 10 ảnh đó không nằm trong bộ 30 ảnh thật hiện hành.

## Lượt kiểm chứng trên 12 tin tự viết

Lượt hoàn tất: `data/ocr_pairs/runs/20261110T130612_730995Z`, đầu vào
`data/ocr_pairs/engine_trial_20261110`. Gồm 12 nội dung khác nhau, mỗi nội dung có
một ảnh sạch và một ảnh nhiễu: **24 ảnh / 12 nhóm nguồn độc lập**, đủ 3 giao diện
và 3 font. Không lấy văn bản từ train/val/test của dự án. Các tin tự viết bao phủ
67 chữ thường có dấu; đây là kiểm chứng phát triển có chủ đích, không phải mẫu
ngẫu nhiên đại diện cho thị trường tuyển dụng.

| Loại | Nhận dạng | CER | CER bỏ dấu | Trung vị CER | Mất dấu | Sai dấu |
|---|---|---:|---:|---:|---:|---:|
| sạch | latin_PP-OCRv3 | 20,93% | 3,38% | 21,24% | 443 | 256 |
| sạch | latin_PP-OCRv5 | 12,29% | 11,71% | 12,02% | 9 | 15 |
| sạch | PP-OCRv6_medium | 11,69% | 10,33% | 11,27% | 27 | 30 |
| sạch | VietOCR | **2,55%** | **2,21%** | **2,52%** | 3 | 11 |
| nhiễu | latin_PP-OCRv3 | 25,26% | 7,76% | 23,64% | 579 | 135 |
| nhiễu | latin_PP-OCRv5 | 15,55% | 13,93% | 12,90% | 21 | 47 |
| nhiễu | PP-OCRv6_medium | 16,10% | 12,74% | 13,62% | 65 | 75 |
| nhiễu | VietOCR | **7,24%** | **6,57%** | **3,59%** | 6 | 22 |

Mỗi loại có 4.200 ký tự đáp án, trong đó 862 chữ có dấu. VietOCR có CER thấp nhất
trên 12/12 ảnh sạch và 12/12 ảnh nhiễu; hai biến thể cùng tin không phải hai mẫu
độc lập. Không suy ra ý nghĩa thống kê hoặc kết quả trên ảnh thật từ số thắng này.

Đối chiếu G1–G3: G1 đúng trên bộ phát triển này. G2 đúng rõ với PP-OCRv3; với v5/v6,
phần lớn lỗi vẫn còn sau khi bỏ dấu. Hai mô hình này xoá 478/430 ký tự trên ảnh sạch
và 568/512 trên ảnh nhiễu; các cột mất/sai dấu chỉ đếm phép thay ký tự cùng chữ gốc,
không đếm chữ bị xoá. G3 không đúng hoàn toàn: v6 tốt hơn v5 ở ảnh sạch nhưng tệ hơn
ở ảnh nhiễu. Không loại kết quả trái dự đoán.

Ba ví dụ từ `synth_001_p001_clean` (văn bản tự tạo, không chứa liên hệ thật):

| Đáp án | Kết quả thực tế | Nhận xét |
|---|---|---|
| `TUYỂN DỤNG` | v3: `TUYEN DUNG` | Mất dấu, nhưng chữ gốc còn |
| `TUYỂN DỤNG` | v5: `TUYN DNG` | Mất cả ký tự; bỏ dấu không sửa được lỗi |
| `cao đẳng` | VietOCR: `cao đảng` | Sai dấu dù từ điển có đủ ký tự |

Đã đối chiếu 24 hash ảnh và đáp án, 96 bản dự đoán, vùng cắt/thứ tự đọc giống nhau
cho cả 4 bộ, và tính lại toàn bộ số phép sửa từ dự đoán/đáp án. Bằng chứng ở
`comparison_integrity.json` và `comparison_summary.json` trong thư mục lượt chạy.
Có một dòng VietOCR trả chuỗi rỗng và confidence không hữu hạn; CER vẫn tính chuỗi
rỗng như lỗi xoá. Giữ nguyên đầu ra thô, không đổi confidence thành 0 hay dùng nó
để chọn ngưỡng. Việc biểu diễn confidence thiếu hợp lệ cần xử lý ở runner #44
trước bước hiệu chỉnh ngưỡng.

## Công cụ được chọn và giới hạn

Chọn **`PP-OCRv5_mobile_det` + VietOCR `vgg_transformer`** làm cấu hình OCR tiếp
theo cho #44. Lý do: đủ bảng ký tự tiếng Việt, CER thấp hơn trên cả hai loại ảnh
của lượt phát triển mới, và phù hợp với xu hướng pilot thật lịch sử. Giữ
`latin_PP-OCRv3_mobile_rec` làm baseline lịch sử và giữ cả kết quả v5/v6 để đối chiếu.

Đây không phải so sánh hai recognizer có cùng khả năng biểu diễn: các từ điển
Paddle thiếu nhiều ký tự mà VietOCR có. Không kết luận PaddleOCR nói chung kém hơn
VietOCR, hoặc mọi mô hình Paddle đều thiếu tiếng Việt; kết luận chỉ áp dụng cho
các model/config đã kiểm tra. Cùng detector giúp cố định vùng chữ nhưng không
loại bỏ sai lệch từ từ điển hoặc lỗi phát hiện chung.

Thời gian nhận dạng tổng trên 24 ảnh: v3 khoảng 24,0 giây, v5 56,8 giây, v6
96,3 giây, VietOCR 52,2 giây. Đây là lượt đầu trên CPU, không gồm tải model;
không có warm-up/lặp đo để coi là benchmark độ trễ. Confidence giữa hai họ model
không được coi là cùng thang xác suất đã hiệu chuẩn.

## Quyết định 5 — nguồn tập cặp

Bộ đánh giá cuối kết hợp ảnh chụp tin tuyển dụng thật và ảnh dựng từ **văn bản
test v2** như mô tả #41, nhưng giữ nguồn gốc và
báo cáo kết quả **riêng cho ảnh thật, ảnh dựng sạch, ảnh dựng nhiễu**. Không gộp ba
loại thành một CER duy nhất để chọn công cụ. Các biến thể sạch/nhiễu, nhiều trang
và nhiều khung của cùng tin giữ chung `source_group_id`.

Ảnh dựng từ test chỉ dùng cho đánh giá cuối cùng theo #45 và #4. Bộ 12 tin tự viết
trong lượt so sánh này là dữ liệu phát triển độc lập, không phải bộ 100 tin test
và không thay thế bằng chứng #45. CER trên ảnh dựng là kết quả trong điều kiện
kiểm soát; không suy ra cùng mức lỗi trên screenshot ngoài thực tế.

30 ảnh thật hiện hành chưa có ground truth do người gõ/rà độc lập theo #46. Vì
vậy đầu ra nhận dạng của chúng chỉ phục vụ kiểm tra vận hành và mô tả ký tự xuất
ra; không thể tính CER, đo tỷ lệ mất dấu hay chọn bộ nhận dạng từ các đầu ra đó.

## Quyết định 6 — 20% để chọn ngưỡng rà soát OCR

**Cần nhóm xác nhận phạm vi tập đủ điều kiện.** Đây là đề xuất local để đồng thời
đáp ứng ý định giữ riêng 20% ở #41 và luật không chọn tham số bằng test ở #4;
chưa phải quyết định đã được chủ nhiệm issue duyệt.

Chốt nguyên tắc: dành **20% nhóm nguồn của tập phát triển đủ điều kiện** để hiệu
chỉnh ngưỡng rà soát; giữ 80% còn lại để đánh giá ngưỡng đã chốt. Chia ở cấp tin
nguồn với seed 42, không chia ở cấp ảnh/trang. Mọi biến thể của cùng tin nằm cùng
phía. Nếu cần cân bằng loại nguồn, phân tầng theo ảnh thật/ảnh dựng ở cấp nhóm.

Tập đủ điều kiện chỉ gồm nguồn phát triển độc lập hoặc văn bản từ train được
phép dùng cho phát triển. **Toàn bộ ảnh dựng từ test bị loại khỏi tập chọn
ngưỡng**, kể cả bản sạch, nhiễu và các trang của chúng; không dùng val của bài
toán phân loại để chọn ngưỡng OCR. Các ảnh test này chỉ được đánh giá sau khi
đã khóa công cụ, cách chuẩn hóa và ngưỡng.

Chưa thực hiện phép chia hay chọn giá trị ngưỡng trong #41: việc này để tiến độ
2 như mô tả issue. Khi có ground truth đủ điều kiện, phải lưu danh sách nhóm và
nguồn gốc, chốt cách làm tròn 20% trước khi chia, rồi báo riêng hiệu quả trên
nhóm hiệu chỉnh và nhóm đánh giá. Nếu kế hoạch nhóm yêu cầu lấy 20% của cả tập
có ảnh test, cần điều chỉnh kế hoạch theo #4 trước khi chạy; không tự dùng test.

## Nhật ký tiếp tục kiểm chứng

Ngày 10/11/2026: cho phép dùng G1–G3 đã ghi ở đầu tài liệu làm bản đăng ký trước
local cho lượt so sánh trên 12 tin tự viết; chưa đồng bộ tab registry của Sheet.
Lượt này không đọc bộ chia v2 và không chạy CV/val của mô hình phân loại.

## Kiểm chứng và phần còn lại

- Kiểm tra OCR liên quan trong môi trường `.runtime/ocr-venv`: **53 passed,
  0 failed, 1 skipped**. Skip do thiếu pilot 10 ảnh riêng, không phải kiểm chứng
  CER lịch sử thành công.
- Lượt chạy 24 ảnh mới hoàn tất; kết quả và phép đối chiếu hash/vùng cắt đã kiểm tra.
- Chưa có ground truth cho bộ thật hiện hành, chưa tính CER bỏ dấu của pilot cũ,
  chưa tạo split 20% hoặc chọn ngưỡng, chưa đánh giá bộ test v2.
- Lượt thật `20261110T124646_242835Z` còn trạng thái `running`, checkpoint 11 ảnh;
  không dùng đầu ra chưa hoàn tất đó làm bảng so sánh đủ 30 ảnh.
- Chưa commit/push/PR/merge hoặc cập nhật trạng thái GitHub trong lượt này. Tài
  liệu này chốt phương án local, không thay phê duyệt của nhóm theo #4.
- Rà lại toàn bộ comment #41: các package OCR còn trùng trong `requirements.txt`,
  hai file `scripts/activate.sh` và `src/data/preprocess.py` chưa được bỏ, nhánh
  còn tên `OCR`. Chưa đối chiếu 100 ID với v2 và chưa tìm thấy mục báo cáo 4.6 để
  sửa trực tiếp. Các mục cleanup/đối chiếu này chưa được coi là hoàn thành.

Tái lập mà không đọc v2 (chọn đường dẫn đầu ra mới khi chạy lại):

```bash
.runtime/ocr-venv/bin/python -m src.ocr.trial_posts data/ocr_pairs/new_trial_posts.csv
.venv/bin/python -m src.ocr.render --input data/ocr_pairs/new_trial_posts.csv --output data/ocr_pairs/new_engine_trial --seed 42
.runtime/ocr-venv/bin/python -m src.ocr.run_ocr --dataset data/ocr_pairs/new_engine_trial --torch-threads 4 --paddle-threads 4 --batch-size 8
.runtime/ocr-venv/bin/python -m src.ocr.compare_engines data/ocr_pairs/runs/<completed_run>
.runtime/ocr-venv/bin/python -m pytest tests/test_ocr*.py tests/test_cer.py tests/test_real_dataset.py -q -rs
```
