# Ghi chú OCR: chọn công cụ, quyết định 5 và 6 (#41)

## Kết luận

- **Công cụ:** `PP-OCRv5_mobile_det` (PaddleOCR) phát hiện dòng chữ, **VietOCR
  `vgg_transformer`** nhận dạng. Đây là cấu hình mặc định của `src/ocr/run_ocr.py` (#44).
- **Quyết định 5 (nguồn tập cặp):** dùng cả ảnh chụp tin tuyển dụng thật (#43) và ảnh
  dựng từ văn bản test v2 (#45); báo cáo CER **riêng** cho ảnh thật, ảnh dựng sạch và ảnh
  dựng nhiễu, không gộp thành một số.
- **Quyết định 6 (dữ liệu chọn ngưỡng rà soát OCR):** tách 20% theo **nhóm tin nguồn**,
  seed 42, **chọn phương án A**: chỉ nguồn không bắt nguồn từ test. Ảnh dựng từ
  test v2 giữ riêng cho đánh giá cuối; chưa chia và chưa chọn ngưỡng ở tiến độ 1.

Lý do chọn VietOCR: ba bộ nhận dạng của Paddle đã thử đều thiếu 44–50 trong 67 chữ
thường có dấu của tiếng Việt, còn VietOCR có đủ; trên 24 ảnh dựng từ 12 tin tự viết,
VietOCR có CER thấp nhất ở cả 24 ảnh (2,55% ảnh sạch, 7,24% ảnh nhiễu).

**Lưu ý khi đọc kết quả:** đây không phải so sánh hai mô hình trong cùng điều kiện.
Các mô hình Paddle đã thử không thể xuất ra phần lớn chữ có dấu, nên khoảng cách CER
chủ yếu đến từ từ điển ký tự. Kết luận chỉ áp dụng cho các mô hình và cấu hình liệt
kê dưới đây, không phải cho PaddleOCR nói chung.

## Môi trường

Thư viện OCR nằm ở `requirements-ocr.txt`, cài vào môi trường riêng vì VietOCR cần
`setuptools<81`:

```bash
python3.12 -m venv .runtime/ocr-venv
.runtime/ocr-venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.runtime/ocr-venv/bin/python -m pip install -r requirements-ocr.txt
.runtime/ocr-venv/bin/python -X utf8 -m src.ocr.prepare_models   # tải mô hình vào data/ocr_pairs/models (khoảng 334 MB)
```

Phiên bản của các lượt chạy dưới đây: paddlepaddle 3.3.1, paddleocr 3.7.0, vietocr
0.3.13, torch 2.15.0+cpu, jiwer 4.0.0, Python 3.12.16, Linux, CPU, Paddle chạy với
`enable_mkldnn=False`. Mỗi lượt chạy ghi phiên bản và cấu hình vào `run_status.json`.

## Định nghĩa CER sử dụng trong #44 và B7 (#47)

**Chủ ý:** chỉ số hiện hành là CER sau chuẩn hóa nội dung, không phải CER chỉ NFC.
`src/ocr/cer.py::normalize_for_cer` áp dụng cùng một hàm cho đáp án và dự đoán:

1. Chuẩn hóa Unicode NFC.
2. Bỏ toàn bộ ký tự thuộc nhóm Unicode `So`, cùng variation selectors, ký tự nối
   emoji và dấu keycap. Đây là phạm vi rộng hơn emoji: ký hiệu ©/® cũng bị bỏ.
3. Bỏ marker đầu dòng (`•`, `·`, `*`, `=>`, gạch đầu dòng có khoảng trắng).
4. Đổi gạch `–`, `—`, `−` thành `-`.
5. Gộp mọi khoảng trắng và xuống dòng thành một khoảng trắng, bỏ khoảng trắng đầu/cuối.

Không đổi chữ hoa/thường, chữ số, dấu tiếng Việt hoặc dấu câu còn lại.
Ví dụ `📌 Tuyển dụng\n- Lương 8–10 triệu` và `Tuyển dụng Lương 8-10 triệu`
cho CER = 0 theo định nghĩa này; nếu chỉ NFC thì chúng khác nhau. Quy ước bỏ emoji
của văn bản chuẩn #46 và việc renderer xuống dòng theo khung là lý do giữ các bước
trên. B7 phải ghi **“CER sau chuẩn hóa nội dung (NFC + bỏ ký hiệu/marker + chuẩn hóa
gạch và khoảng trắng)”**, không ghi “chỉ NFC”. Không thay đổi hàm sau khi nhìn điểm test.

`character_errors` dùng jiwer tính số thay thế + xóa + chèn, chia cho số ký tự đáp
án sau chuẩn hóa. CER có thể lớn hơn 100% khi có nhiều ký tự chèn. CER bỏ dấu chạy
lại phép căn chỉnh sau NFD, bỏ dấu tổ hợp, ánh xạ `đ/Đ` thành `d/D` rồi NFC, vẫn giữ
hoa/thường và số. Chuẩn hóa này có thể làm CER thấp hơn phép chấm chỉ NFC và không
thể so trực tiếp với kết quả dùng quy tắc khác.

`[?]` không tự bị loại hoặc coi là wildcard trong hàm hiện tại; đây là giới hạn
cần ghi nếu bộ tham chiếu còn phần không đọc được. Thứ tự chữ của các cột vẫn ảnh
hưởng CER vì chỉ gộp khoảng trắng, không sắp xếp lại nội dung.

## Từ điển ký tự của từng bộ nhận dạng

Một bộ nhận dạng chỉ xuất ra được ký tự có trong từ điển của nó. Lệnh
`python -m src.ocr.charset` đọc từ điển kèm mô hình đã tải (`inference.yml` của Paddle,
`vocab` trong config VietOCR). Không từ điển Paddle nào có dấu tổ hợp, nên chữ thiếu
cũng không ghép được từ chữ gốc và dấu.

| Bộ nhận dạng | Cỡ từ điển | Thiếu chữ thường có dấu (trên 67) | Thiếu chữ hoa có dấu (trên 67) |
|---|---:|---:|---:|
| `latin_PP-OCRv3_mobile_rec` (dùng trong pilot 31/10) | 185 | 50 | 52 |
| `latin_PP-OCRv5_mobile_rec` | 836 | 45 | 45 |
| `PP-OCRv6_medium_rec` (mặc định của PaddleOCR 3.7 cho `lang="vi"`) | 18.708 | 44 | 44 |
| VietOCR `vgg_transformer` | 229 | 0 | 0 |

Kết quả này khớp với nhận xét của Phước ở #41 về `latin_dict.txt`: mô hình Paddle của
pilot không thể xuất ra 50/67 chữ thường có dấu (ơ, ư, ế, ộ…). Hai mô hình Paddle mới
hơn cũng không khắc phục.

## So sánh trên ảnh dựng từ 12 tin tự viết

Dữ liệu: 12 tin tuyển dụng tự viết (`src/ocr/trial_posts.py`, không lấy từ ViReCAX,
không có công ty, người hay số điện thoại thật), dùng đủ 67 chữ thường có dấu, có chữ
in hoa, số, emoji và chữ che giấu. Mỗi tin dựng một ảnh sạch và một ảnh nhiễu bằng
`render.py` (seed 42, đủ 3 mẫu giao diện và 3 font): **24 ảnh từ 12 tin**. Bốn bộ nhận
dạng đọc cùng các dòng chữ do `PP-OCRv5_mobile_det` phát hiện và cắt, theo cùng thứ tự
đọc, nên chênh lệch nằm ở bước nhận dạng.

CER = tổng số phép sửa / tổng số ký tự đáp án của cả nhóm ảnh, tính bằng jiwer sau khi
chuẩn hóa nội dung hai phía theo định nghĩa #44 ở trên (gồm NFC). "CER bỏ dấu" tính lại sau khi bỏ dấu ở cả hai phía. "Mất dấu"
là số chữ có dấu bị đọc thành đúng chữ gốc không dấu; "sai dấu" là đọc thành chữ gốc
đó với dấu khác. Mỗi loại ảnh có 4.200 ký tự đáp án, trong đó 862 chữ có dấu.

| Loại ảnh | Bộ nhận dạng | CER | Trung vị CER từng ảnh | CER bỏ dấu | Mất dấu | Sai dấu |
|---|---|---:|---:|---:|---:|---:|
| sạch | latin_PP-OCRv3 | 20,93% | 21,24% | 3,38% | 443 | 256 |
| sạch | latin_PP-OCRv5 | 12,29% | 12,02% | 11,71% | 9 | 15 |
| sạch | PP-OCRv6_medium | 11,69% | 11,27% | 10,33% | 27 | 30 |
| sạch | VietOCR | **2,55%** | **2,52%** | **2,21%** | 3 | 11 |
| nhiễu | latin_PP-OCRv3 | 25,26% | 23,64% | 7,76% | 579 | 135 |
| nhiễu | latin_PP-OCRv5 | 15,55% | 12,90% | 13,93% | 21 | 47 |
| nhiễu | PP-OCRv6_medium | 16,10% | 13,62% | 12,74% | 65 | 75 |
| nhiễu | VietOCR | **7,24%** | **3,59%** | **6,57%** | 6 | 22 |

### Lỗi mất dấu

- **PP-OCRv3 mất dấu nhưng giữ chữ gốc.** Trên ảnh sạch, 699/862 chữ có dấu bị đọc
  thành chữ không dấu hoặc sai dấu; bỏ dấu ở hai phía thì CER giảm từ 20,93% còn 3,38%.
- **PP-OCRv5 và PP-OCRv6 bỏ mất cả chữ.** Hai mô hình này xoá 478 và 430 ký tự trên ảnh
  sạch (568 và 512 trên ảnh nhiễu), nên CER sau khi bỏ dấu vẫn trên 10%. Cột mất dấu /
  sai dấu của chúng thấp vì chữ bị xoá không được đếm ở hai cột đó.
- **VietOCR hầu như không mất dấu:** 3 chữ mất dấu và 11 chữ sai dấu trên 862 chữ có
  dấu (ảnh sạch). Lỗi còn lại chủ yếu không liên quan đến dấu (CER bỏ dấu 2,21%).
- Số chữ có dấu khác nhau mà mỗi bộ viết ra được trên ảnh sạch (trên 134 chữ hoa và
  thường): PP-OCRv3 6, PP-OCRv5 28, PP-OCRv6 32, VietOCR 84.

Ví dụ từ ảnh `synth_001_p001_clean` (văn bản tự viết):

| Đáp án | Kết quả | Nhận xét |
|---|---|---|
| `TUYỂN DỤNG` | PP-OCRv3: `TUYEN DUNG` | Mất dấu, còn chữ gốc |
| `TUYỂN DỤNG` | PP-OCRv5: `TUYN DNG` | Mất cả ký tự; bỏ dấu cũng không khớp |
| `cao đẳng` | VietOCR: `cao đảng` | Sai dấu dù từ điển có đủ ký tự |

### Dự đoán ghi trước khi chạy và kết quả

Ba dự đoán được ghi ngày 10/11/2026, sau khi kiểm tra từ điển ký tự nhưng trước khi
chạy so sánh; kết quả trái dự đoán được giữ nguyên.

| Dự đoán | Kết quả |
|---|---|
| G1: VietOCR có CER thấp hơn cả ba mô hình Paddle trên ảnh sạch và ảnh nhiễu | Đúng (12/12 ảnh sạch, 12/12 ảnh nhiễu) |
| G2: sau khi bỏ dấu, khoảng cách CER thu hẹp mạnh | Đúng với PP-OCRv3; sai với PP-OCRv5 và PP-OCRv6 vì hai mô hình này xoá cả chữ |
| G3: CER của Paddle giảm dần theo đời v3 ≥ v5 ≥ v6 | Đúng trên ảnh sạch; sai trên ảnh nhiễu (v6 16,10% cao hơn v5 15,55%) |

### Giới hạn của lượt so sánh

- 24 ảnh là 12 tin, mỗi tin hai biến thể; không phải 24 mẫu độc lập và không đủ để
  kiểm định thống kê.
- Tin tự viết để phủ đủ ký tự, không phải mẫu ngẫu nhiên của tin tuyển dụng thật. Ảnh
  dựng "sạch" hơn ảnh chụp thật, nên các CER này không dự báo CER trên ảnh thật.
- Một dòng VietOCR trả về chuỗi rỗng kèm độ tin cậy không phải số; CER vẫn tính dòng
  đó là lỗi xoá, và `run_ocr.py` ghi độ tin cậy của dòng đó là giá trị thiếu.
- Thời gian nhận dạng 24 ảnh trên CPU (không gồm tải mô hình, chạy một lượt): v3 24,0
  giây, v5 56,8 giây, v6 96,3 giây, VietOCR 52,2 giây. Độ tin cậy của hai họ mô hình
  không cùng thang nên không so trực tiếp được.

## Các lượt chạy khác

**Bộ demo của `render.py`** (28 ảnh, văn bản tự tạo): cùng xu hướng. CER sạch / nhiễu:
PP-OCRv3 20,10% / 22,68%, PP-OCRv5 12,23% / 12,53%, PP-OCRv6 11,45% / 12,07%, VietOCR
3,30% / 4,96%. Bộ này chỉ có hai văn bản khác nhau nên không dùng làm căn cứ chính.

**Pilot 31/10/2026 trên 10 ảnh Facebook thật:** số CER 20,66% / 7,67% là
kết quả lịch sử chưa thể tái lập vì ảnh và đáp án không còn; không dùng lượt này
làm bằng chứng nghiệm thu ô 3 của #41, cũng không dùng làm kết quả của 30 ảnh thật
hiện hành. Không khôi phục dữ liệu bằng cách đổi ID bộ mới.

### Bằng chứng thay thế để tái lập ô 3 của #41

Dùng **toàn bộ 24 ảnh từ 12 tin tự viết** của mục so sánh ở trên, thay cho bộ 10 ảnh
pilot đã mất. Số ảnh lớn hơn yêu cầu 10; không chọn lại ảnh dựa trên điểm. Hai
cấu hình bắt buộc là `PP-OCRv5_mobile_det + latin_PP-OCRv3_mobile_rec` và cùng bộ
phát hiện đó + `VietOCR vgg_transformer`. Hai bộ nhận dạng Paddle mới hơn là các
so sánh bổ sung được giữ đầy đủ.

Văn bản đầu vào có sẵn trong `src/ocr/trial_posts.py`, nên máy khác không cần lấy
ảnh/đáp án pilot hay truy cập ViReCAX. Mục Tái lập tạo CSV, dựng 24 PNG kèm đáp án,
tải mô hình và chạy lại hai cấu hình trên cùng vùng chữ. Giữ nguyên thư mục lượt
chạy với `run_status.json`, `ocr_outputs.csv`, `predictions.json` và `lines/` để
kiểm tra cấu hình, phiên bản và phép chấm. Dự đoán trước lượt so sánh đã ghi ở mục
trên; kiểm tra hiện tại chỉ tái lập dữ liệu và tổng hợp lượt chạy đã lưu, không
mở kết quả test v2 hay chọn lại công cụ.

Bộ gốc dùng seed 42, Pillow 13.0.0 và font có hash ghi trong `provenance.json`.
SHA-256 CSV đầu vào: `a3af8b0e180c42b9980ef501b2af31b90ee37556f25f315caeac1336bcb85cbe`.
Kiểm tra tái lập ngày 11/11/2026: tạo lại CSV bằng `trial_posts.py`, dựng lại với
seed 42; **24/24 PNG và 12/12 file đáp án giống từng byte** với bộ đã chạy ngày
10/11. Lượt lưu có 96 dòng chấm điểm = 24 ảnh × 4 bộ nhận dạng; đủ cả hai cấu
hình bắt buộc. Tổng hợp lại lượt đã lưu cho đúng bảng CER ở trên. Không lấy
số liệu pilot 10 ảnh bị mất để thay cho bằng chứng này.

Khi font hoặc phiên bản Pillow khác, báo đúng môi trường và kết quả mới; không
cam kết số CER phải giống tuyệt đối giữa mọi máy.

**30 ảnh thật hiện hành:** đã có 30 bản chép có trợ lý hỗ trợ được chuẩn bị local,
nhưng chưa ghi nhận người rà độc lập; không coi đó là CER ảnh thật đã hoàn thành.
Việc rà tham chiếu và lập B7 thuộc #46/#47.

## Quyết định 5: nguồn tập cặp

- Tập cặp ảnh–văn bản gồm hai nguồn: 30 ảnh chụp tin tuyển dụng thật (#43, văn bản
  chuẩn do người gõ ở #46) và ảnh dựng từ 100 tin test v2 (#45, mỗi tin một bản sạch và
  một bản nhiễu, văn bản chuẩn là phần `text_base` hiển thị trong ảnh).
- Bảng B7 (#47) báo cáo riêng ba loại: ảnh thật, ảnh dựng sạch, ảnh dựng nhiễu. CER trên
  ảnh dựng là **cận dưới** của lỗi trên ảnh thật.
- Các trang và các biến thể sạch/nhiễu của cùng một tin giữ chung `source_group_id`, để
  khi chia tập hay tính khoảng tin cậy không bị coi là các tin độc lập.
- Ảnh dựng từ test chỉ dùng để đánh giá sau khi đã chốt công cụ và cấu hình; không dùng
  để chọn công cụ, tham số hay ngưỡng (luật 5 ở #4). Việc chọn công cụ ở trên chỉ dùng
  tin tự viết.

## Quyết định 6: dữ liệu để chọn ngưỡng rà soát OCR

Đã chốt cách chia: 20% để chọn ngưỡng, 80% để đánh giá ngưỡng đã chọn; chia theo **tin
nguồn** (`source_group_id`) với seed 42, mọi trang và biến thể của một tin nằm cùng
một phía.

**Chốt phương án A:** tập lấy 20% chỉ gồm ảnh thật và ảnh dựng từ tin tự viết
hoặc từ train. Không đưa bất kỳ tin test v2, trang hoặc biến thể nào của tin đó vào
tập chọn ngưỡng. Trong nhóm nguồn hợp lệ này, 20% nhóm dùng chọn ngưỡng và 80%
nhóm còn lại đánh giá ngưỡng; bộ ảnh dựng từ test là tập đánh giá cuối tách biệt.
Chia theo `source_group_id`, seed 42, không chia từng ảnh rời nhau.

Phương án B (lấy 20% cả ảnh từ test) không được dùng vì trái luật test của #4.
Nếu chỉ có 30 ảnh thật, 20% mới có 6 nhóm: cần bổ sung tin tự viết hoặc train trước
khi chọn ngưỡng ở tiến độ 2. Không học đặc trưng hay tham số từ val/test, không
báo cáo ảnh từng dùng chọn ngưỡng như kết quả cuối. Quyết định nguồn được chốt ở
đây; việc chia tập thực tế và chọn giá trị ngưỡng vẫn thuộc tiến độ 2.

## Tái lập

```bash
# 1. Tin tự viết -> ảnh sạch/nhiễu (môi trường .venv thường)
.venv/bin/python -m src.ocr.trial_posts data/ocr_pairs/trial_posts.csv
.venv/bin/python -m src.ocr.render --input data/ocr_pairs/trial_posts.csv --output data/ocr_pairs/engine_trial --seed 42

# 2. Chạy bốn bộ nhận dạng trên cùng các dòng chữ (môi trường OCR)
.runtime/ocr-venv/bin/python -m src.ocr.run_ocr --dataset data/ocr_pairs/engine_trial \
  --rec-model latin_PP-OCRv3_mobile_rec latin_PP-OCRv5_mobile_rec PP-OCRv6_medium_rec

# 3. Bảng CER, lỗi dấu và bảng từ điển
.runtime/ocr-venv/bin/python -m src.ocr.compare_engines data/ocr_pairs/runs/<thư mục lượt chạy>
.runtime/ocr-venv/bin/python -m src.ocr.charset

# 4. Test
.runtime/ocr-venv/bin/python -m pytest tests/test_cer.py tests/test_run_ocr.py tests/test_ocr_compare.py tests/test_ocr_model_assets.py -q
```

Ảnh dựng giống từng byte khi cùng văn bản, seed, font và phiên bản Pillow; trên máy có
font khác thì ảnh và CER có thể lệch nhẹ. Ảnh, kết quả chạy và mô hình nằm trong
`data/ocr_pairs/` và không đưa lên repo.
