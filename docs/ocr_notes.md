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

Hai lượt OCR dùng cho [CER](../reports/progress2/figures/B7_cer.md) và RQ3 là
`20261112T073342_094944Z` (282 ảnh dựng) và `20261123T134033_006383Z` (300 ảnh thật).
Cả hai `run_status.json` ghi Python 3.12.16, Linux, CPU, `paddlepaddle==3.3.1`,
`paddleocr==3.7.0`, `vietocr==0.3.13`, `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`,
`jiwer==4.0.0` và `opencv-python==5.0.0.93`. Paddle chạy với `enable_mkldnn=False`.

**Lưu ý khi tái lập OpenCV:** `run_ocr.py` ghi phiên bản gói qua `importlib.metadata`.
Trong môi trường OCR kiểm lại ngày 21/12, `opencv-python` và `opencv-python-headless`
đều có phiên bản 5.0.0.93, nhưng `cv2.__version__` là 4.10.0. Mã băm của
`cv2/cv2.abi3.so` khớp với `RECORD` của `opencv-contrib-python==4.10.0.84`.
Hai lượt cũ không ghi `cv2.__version__`, nên chưa thể xác nhận thư viện thực nạp
khi đó chỉ từ phiên bản gói. Khi tái lập, kiểm tra cả hai trước khi chạy:

```bash
.runtime/ocr-venv/bin/python -c 'import cv2, importlib.metadata as m; print(m.version("opencv-python"), cv2.__version__)'
```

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

## App API and CPU benchmark (#117)

`src/ocr/pipeline.py` exposes `ocr_image(image_bytes)`. Both this API and the batch
CLI call `src/ocr/engine.py`: the existing detector, row ordering, perspective
rectification and batched recognition were moved there. The CLI still accepts
paths, saves the same crops/checkpoints, supports optional Paddle comparisons,
and keeps its inference-only stage timings and reference/evaluation rules.

```python
from pathlib import Path
from src.ocr.engine import EngineConfig
from src.ocr.pipeline import OCRPipeline, OCRInputError, OCRRuntimeError

ocr = OCRPipeline(EngineConfig(
    models_dir=Path("/your/local/models"),
    cache_dir=Path("data/ocr_pairs/model_cache"),
    torch_threads=1, paddle_threads=1, batch_size=8,
))
try:
    result = ocr.ocr_image(Path("/your/local/image.png").read_bytes())
except OCRInputError as exc:
    # Display the English input error in the app.
    message = str(exc)
except OCRRuntimeError as exc:
    # Handle a missing local runtime/model or a failed inference request.
    message = str(exc)
```

The result has exactly `text`, `lines: [{text, conf}]`, and `mean_conf`. Text is
joined with newlines in the runner's existing reading order. `conf` is VietOCR's
recognition score, with non-finite scores represented as `None`; detector scores
are not used in this field. `mean_conf` is the unweighted arithmetic mean of the
finite line scores, or `None` if no score is available. No detections returns
`{"text": "", "lines": [], "mean_conf": None}`. These scores are not calibrated
probabilities of correct text and are not comparable to other recognizer families.

For the module-level convenience function, set `VIJOBGUARD_OCR_MODELS_DIR` and
optionally `VIJOBGUARD_OCR_CACHE_DIR` **before the first call**. It keeps one lazy
process-local pipeline. Reuse one instance in a service; each instance serializes
model initialization and inference. Heavy PaddleOCR/VietOCR/Torch/OpenCV imports
and model loading happen only after valid image decoding on the first image call.
`load_models()` is an optional explicit startup/benchmark hook. Multiple workers
load separate model pairs and consume additional RAM; initialize after creating
workers rather than forking a loaded engine. Thread settings and backend
cache environment variables are process-wide; establish them at process startup
(existing `PADDLE_PDX_CACHE_HOME`, `HF_HOME`, `TORCH_HOME` values take precedence).

CPU defaults remain Torch/Paddle one thread, Paddle MKL-DNN disabled, VietOCR
`device=cpu`, CNN pretrained initialization disabled, beam search disabled,
batch size eight. Only the selected detector and VietOCR assets are required.
Use `prepare_models` separately to provision assets; app calls use local files.
VietOCR's YAML weight path is resolved from the configured model directory, so
moving that directory does not require editing its original workstation path.

Input safeguards (defaults, adjustable using `ImageLimits` on an explicit instance):

- At most **20 MiB encoded**, **25,000,000 decoded pixels**, and **32,768 pixels
  on either axis**. Boundary values are accepted. These are resource bounds,
  not thresholds fitted to a dataset, and do not bound total model/process RAM.
- Single-frame PNG, JPEG, WebP and BMP only; other formats and animation are rejected.
- Validate byte type/length, format and dimensions, verify the file, reopen and
  fully decode/convert to RGB before requesting models. No automatic resize or
  truncated-image override. Pillow bomb warnings/errors become `OCRInputError`.
- Empty, invalid, corrupt and oversized images raise English `OCRInputError`
  (`ValueError`). Dependency/model/inference failures raise `OCRRuntimeError`
  (`RuntimeError`) with a message that does not include recognized text or the
  backend's potentially sensitive error. App callers must catch these exceptions.
  The API does not save images, line crops, or text.

### Reproduce the measurement

Use Python 3.12 and `requirements-ocr.txt` in the designated OCR environment;
no project environment needs to be recreated. Supply your own local assets and
choose a fresh **private/ignored** output directory for each run:

```bash
python -m src.ocr.benchmark_pipeline \
  --models-dir /your/local/models \
  --real-images /your/local/real/originals \
  --synthetic-images /your/local/synthetic_test_v2 \
  --real-count 3 --synthetic-count 3 --repeats 3 \
  --output data/ocr_pairs/benchmarks/117/run1
python -m pytest tests/test_ocr_pipeline.py -q
python -m pytest tests/test_run_ocr.py tests/test_ocr_model_assets.py tests/test_cer.py -q
```

The script selects the lexicographically first three image paths in each supplied
folder (recursively), **before inference**. It reads no transcripts or dataset
labels, tunes nothing, computes no CER/classification score, and suppresses
backend stdout/stderr to avoid logging private text. Metrics contain paths,
dimensions, counts, configuration and timings, never OCR text. Keep this output
private even though it contains no predictions. The additional generated public
smoke image is 1000×180 with two lines of arbitrary public test text; successful
nonempty real-engine output and JSON schema are checked independently of unit mocks.

Timing uses `perf_counter()` for elapsed seconds and `process_time()` for process
CPU seconds (summed across threads). Model loading includes heavy imports and
initialization in a fresh process, excluding interpreter startup and top-level
Pillow/NumPy imports; OS disk caches are not flushed. First inference
is on the public smoke image. Each of the seven images then has one separately timed
warm-up, excluded from the summaries, followed by three timed warm calls. Inference timing
includes input validation, decoding and RGB/BGR conversion, excludes file reads,
schema checks and model loading. Thus it is broader than the CLI's stage sum.

RAM uses Linux `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024` in MiB:
a cumulative **process peak RSS**, including Python/native imports, models and
inference. It excludes child processes and is not an independent per-image peak,
current usage, or a memory increment. No sampling dependency is needed. A 25M-pixel
input can require much more memory than its compressed file size; the benchmark
is not a service concurrency/capacity test.

### API sources verified during implementation

- [PaddleOCR 3.7 TextDetection](https://www.paddleocr.ai/v3.7.0/en/version3.x/module_usage/text_detection.html):
  local model directory, CPU options, array input and detection output.
- [PaddleX image reader](https://github.com/PaddlePaddle/PaddleX/blob/develop/paddlex/inference/common/reader/image_reader.py):
  arrays follow the BGR input convention; the installed reader was also inspected.
- [VietOCR predictor](https://github.com/pbcquoc/vietocr/blob/master/vietocr/tool/predictor.py):
  local weights and `predict_batch(..., return_prob=True)`; installed 0.3.13 code
  and its file-based configuration loader were inspected.
- [Pillow Image reference](https://pillow.readthedocs.io/en/stable/reference/Image.html):
  lazy decoding, verification and decompression-bomb handling.
- [Pillow 10.2.0 PNG decoder](https://github.com/python-pillow/Pillow/blob/10.2.0/src/PIL/PngImagePlugin.py):
  malformed gAMA/cHRM metadata can raise `struct.error` during full decoding;
  the app normalizes this to `OCRInputError` before model loading.
- [Pillow ImageFont](https://pillow.readthedocs.io/en/stable/reference/ImageFont.html):
  the public smoke image uses the bundled default font at an explicit size.
- [Python 3.12 resource](https://docs.python.org/3.12/library/resource.html):
  process resource accounting and `ru_maxrss` (Linux unit conversion above).

### Local validation (2026-11-17)

- The configured command `python -m pytest tests/test_ocr_pipeline.py -q` in the
  supplied OCR environment passes **25 tests**, with no failures or skips.
  This includes generated CRC-valid PNGs with malformed one-byte gAMA/cHRM
  metadata: verification succeeds, full decoding raises the documented English
  `OCRInputError`, and neither case loads a model. Both regressions failed with
  uncaught `struct.error` before the review fix.
- `tests/test_run_ocr.py tests/test_ocr_model_assets.py tests/test_cer.py` passes
  **17 tests**, with no failures or skips. The CLI regression runs the actual
  shared crop/batch/output flow with injected models. Unit mocks establish the
  contract and reuse behavior, not recognition quality or model performance.
- A separate **actual-engine** generated-image smoke check detects nonempty
  text and validates the result schema. The actual batch CLI also completes on
  that public image with VietOCR and `latin_PP-OCRv3_mobile_rec`: one image,
  two pipelines, two lines per pipeline, crops/checkpoints/CSV present and no CER
  columns. No reference was supplied, and no dataset CER/classification experiment
  was run.
- After the corrupt-metadata fix, a fresh actual-engine public-image smoke call
  also passes: two nonempty lines, valid schema, **5.854 s** including model
  loading. Recognized text was not logged. This single call is a functional
  check, not a replacement performance benchmark.
- Full `pytest -q` in the OCR environment stops at collection: **1 error**,
  `transformers` missing in `tests/test_phobert_data.py`; no suite pass is claimed.
- Full `pytest -ra -q` in the supplied base environment: **431 passed, 9 failed,
  8 skipped, 13 errors**. Six failures (including the new shared-core regressions)
  are due to missing `cv2`; three failures and thirteen fixture errors are due to
  the renderer discovering no fonts in its configured search roots. Five skips
  lack `jiwer`, three lack `data/raw/`. These checks were left intact. Fixing the
  unrelated renderer's font discovery or installing the rest of the project ML
  stack is outside #117; a complete green full-suite run remains unverified.

### Measured CPU results (2026-11-17)

The reported run uses Intel Core i5-11400H @ 2.70 GHz, 12 logical CPUs (affinity
12), Linux 7.3.4-arch1-1 x86_64, Python 3.12.16. Torch intra-op and Paddle CPU
threads are **1**; Torch inter-op is 6 and OpenCV reports 12 threads (unchanged
backend defaults). Paddle MKL-DNN is disabled, VietOCR beam search and CNN
pretrained initialization are disabled, device is CPU, recognition batch size 8.
Packages: PaddlePaddle 3.3.1, PaddleOCR 3.7.0, VietOCR 0.3.13, Torch 2.15.0+cpu,
torchvision 0.29.2+cpu, Pillow 10.2.0, NumPy 2.3.5, OpenCV 5.0.0.93,
setuptools 80.10.2.

Private numeric evidence: `data/ocr_pairs/benchmarks/117/run2/metrics.json`
(ignored by Git). This run finished after pytest and the CLI smoke had exited;
it used the supplied external asset/image directories directly, with no symlink
or private asset copy. The file records exact selections and source hashes.
These measurements precede the corrupt-PNG metadata fix: `engine.py` and
`benchmark_pipeline.py` still match those hashes; `pipeline.py` now additionally
catches `struct.error` on invalid input. The full benchmark was not repeated
for that exception-only change.

| Image group | Images | Measured warm calls | Mean elapsed s/call | Elapsed range s/call | Mean process CPU s/call |
|---|---:|---:|---:|---:|---:|
| Real | 3 | 9 | 24.300 | 13.775–38.963 | 24.220 |
| Synthetic dataset | 3 | 9 | 11.719 | 10.706–13.086 | 11.687 |
| Generated public smoke | 1 | 3 | 0.630 | 0.627–0.632 | 0.632 |

Model initialization in this fresh process: **5.362 s elapsed /
6.449 process CPU s**. First public-image inference after initialization:
**0.673 s elapsed / 0.679 CPU s**. The smoke image produced two
nonempty lines. There were 29 engine calls in this benchmark: one first inference,
seven separately timed warm-ups, and 21 measured warm calls, using one reused model
pair. The three real image dimensions were 1086×919, 1086×919 and 1101×932;
the three synthetic dimensions were 640×960, 640×960 and 720×960.

**Peak process RSS: 1327.8 MiB**, measured as described above.
The high-water mark was already reached during model initialization and was not
exceeded by these inference calls. It does not measure steady-state model RAM or
an independent peak for each image. This is a small deterministic sample on a
shared desktop, with OS file caches already warmed by earlier engine checks;
“cold” here describes a new process/model pair, not a disk-cold boot. These times
are descriptive, not representative app latency or evidence of OCR accuracy.

An earlier complete run (`run1/metrics.json`, also retained privately) overlapped
pytest and subsequent CLI checks: real mean 24.801 s elapsed / 24.713 CPU s,
synthetic mean 12.263 s elapsed / 12.208 CPU s, public smoke mean 0.682 s elapsed /
0.683 CPU s. It is preserved as preliminary evidence and excluded from the table;
no configuration or reference-based tuning was performed between runs.

### Full-suite validation after review

On 2026-11-17 the writable OCR environment was supplemented with the declared
base requirements (`uv pip install --python <ocr-python> -r requirements.txt`).
Note: that historical step predated pinning `requirements.txt` (`Pillow==13.0.0`);
do **not** install the pinned `requirements.txt` into an OCR venv because it
replaces the `Pillow==10.2.0` version required by VietOCR.
Liberation 2.1.5 fonts from the Arch `ttf-liberation` package were temporarily
provided in the renderer's supported user font search directory. No test or
renderer code was changed. Full `python -m pytest -ra -q` then completed:
**456 passed, 5 skipped in 55.80 s**, with zero failures or errors. Three skips
require absent private `data/raw`; two optional glyph tests require Noto Sans
Math and a color emoji font. The earlier environment failures above are retained
as history; this full run supersedes the previous incomplete validation.
