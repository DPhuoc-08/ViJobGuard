# Danh sách kiểm trước buổi bảo vệ (A5, #220)

Dùng cho buổi vấn đáp online CN 03/01/2027. Người mở app làm theo thứ tự, tick từng ô. Lý do chọn nơi chạy và các phương án dự phòng: mục 9.1 của báo cáo cuối kỳ.

| | Bản chính (Azure) | Bản dự phòng (Render) |
|---|---|---|
| URL | https://vijobguard.agreeablemeadow-f880f696.eastasia.azurecontainerapps.io | https://vijobguard.onrender.com |
| Dán văn bản, `/explain` | Có | Có |
| Đọc ảnh | Có | Không, `/ocr` trả 503 |
| `model_id` | `b8_lr` | `b8_lr` |
| `model_sha256` | `a8de08dc70ad548271a69f869ac1aa4e9bb02ff67ceacd07d094001db088bab0` | Giống bên trái |

**Từ nay đến buổi bảo vệ:** không đẩy lại `b8_lr` lên repo model và không đổi `MODEL_ID`. Mỗi lần xuất cho một `sha256` khác, nên app sẽ lệch với mã ghi ở đây và trong báo cáo.

**Từ sau lượt kiểm ở mục 1 đến hết buổi bảo vệ:** không merge vào `main`. Render gắn nhánh `main`, nên một lần merge có thể làm bản dự phòng build lại đúng lúc trình diễn. Nếu buộc phải merge, chờ Render build xong rồi kiểm lại `/health` và `/explain`.

## 1. Một ngày trước (T7 02/01)

- [ ] Chạy `python -m qa.scripts.mech_check --only app`: bản Azure đạt 18/18 ca.
- [ ] Mở `/health` của cả hai nơi: đúng `model_id` và `model_sha256` ở bảng trên.
- [ ] Chuẩn bị một tin mẫu và một ảnh mẫu **do nhóm tự soạn**. Không dùng tin ViReCAX, không có số điện thoại, tên người hay địa chỉ thật.
- [ ] Thử trọn một lượt trên `/ui`: dán tin và phân loại; tải ảnh, sửa bản chép rồi phân loại.
- [ ] Mở được video dự phòng (#222), và lưu một bản trên máy của người trình bày.
- [ ] Thử phương án chạy trên máy (mục 4) khi đã ngắt mạng.
- [ ] Báo cả nhóm ngừng merge vào `main` cho đến hết buổi bảo vệ.
- [ ] Chốt ai chia sẻ màn hình và ai thay nếu người đó mất mạng.

## 2. Mười lăm phút trước

- [ ] Mở `/health` của Azure. App tự tắt khi không có người dùng, nên lần mở đầu phải chờ (khoảng 12–18 giây trong hai lần đo 20/12 và 29/12/2026).
- [ ] Mở `/health` của Render. Gói miễn phí ngủ sau 15 phút, lần mở đầu có thể chờ khoảng 1 phút.
- [ ] So lại `model_sha256` của hai nơi với bảng trên.
- [ ] Trên `/ui` của Azure, tải ảnh mẫu một lần để nạp sẵn mô hình OCR. Ảnh đầu tiên luôn lâu hơn các ảnh sau.
- [ ] Mở sẵn các tab theo thứ tự: `/ui` Azure, `/health` Azure, `/ui` Render, video.
- [ ] Ngay trước khi tới lượt, tải lại `/health` của cả hai nơi để app không ngủ lại.

## 3. Khi trình diễn

- [ ] Nói rõ: nhãn chỉ hỗ trợ người đọc, nhãn CLEAN không có nghĩa là tin an toàn.
- [ ] Với ảnh: sửa bản chép trước khi bấm **Phân loại**. App không tự gán nhãn từ ảnh.
- [ ] Danh sách "điểm nên tự kiểm tra" do luật tìm ra, không giải thích vì sao mô hình chọn nhãn.
- [ ] Không dán tin thật có thông tin cá nhân lên app.

## 4. Khi có sự cố

| Sự cố | Làm ngay | Phần không trình diễn được |
|---|---|---|
| Đọc ảnh lỗi hoặc quá chậm | Dán văn bản của tin mẫu vào ô văn bản trên cùng giao diện | Bước đọc ảnh |
| Azure không mở được | Chuyển sang tab `/ui` của Render | Bước đọc ảnh |
| Cả hai nơi không mở được | Mở video dự phòng, hoặc chạy app trên máy | Truy cập qua URL công khai |
| Người trình bày mất mạng | Người dự phòng chia sẻ màn hình thay | |

**Chạy trên máy.** Chuẩn bị khi còn mạng, theo mục "Chạy local" và "OCR trên CPU" trong [app/README.md](../app/README.md). Đặt `model.joblib` và `meta.json` của bản cuối, tải từ repo model private, vào `models/b8_lr/`. Không chạy `python -m app.export_model` để tạo file này, vì lệnh đó huấn luyện lại. Sau đó:

```bash
uvicorn app.main:app --port 7860 --workers 1   # mở http://127.0.0.1:7860/ui
```

`/health` trên máy cũng phải trả đúng `model_sha256` ở bảng trên.

## 5. Kết quả kiểm bản cuối

| Ngày, giờ | Nơi | Kết quả |
|---|---|---|
| 28/12/2026, 21:08 | Azure | `mech_check --only app`: 18/18 ca; `/health` đúng mã |
| 28/12/2026, 21:10 | Render | 16/18 ca; `/health` đúng mã, `/explain` trả 200. Hai ca không đạt là ca ảnh: `image-no-text` nhận 503 vì không cài OCR; `image-too-large-file` hết giờ vì Render nhận dữ liệu tải lên rất chậm (Phước đo: file 21 MB mới gửi được khoảng 1 MB sau 110 giây), chưa tới bước ứng dụng kiểm dung lượng. Các ca văn bản đều đạt |
| | Chạy trên máy | Chưa thử |
