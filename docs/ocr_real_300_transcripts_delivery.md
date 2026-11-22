# Bàn giao tổng hợp 300 văn bản tham chiếu ảnh thật (#46, #118, #119)

Tài liệu ghi nhận kết quả chuẩn bị và kiểm định cục bộ bộ 300 văn bản chuẩn cho ảnh thật theo quyết định D3 (không đưa nội dung bản chép, ảnh gốc, tên cá nhân hay số điện thoại trong tin lên Git).

## Tổng quan bộ 300 văn bản

- **Phạm vi:** 300 tệp `originals/real_001.txt`–`real_300.txt` (UTF-8, chuẩn Unicode NFC, kết thúc dòng LF, không BOM, không emoji).
- **Tổng số liệu:** `21.639` dòng, `600.281` ký tự, `403` chỗ `[?]` trên `174` tệp.
- **Đối chiếu 300 cặp ảnh/văn bản:** xác minh đầy đủ qua `sha256sum --check TRANSCRIPTS_SHA256SUMS` (**300/300 OK**) và `python -m src.ocr.reference_preflight ... --expected 300` (**300/300**).

## Nguồn gốc và kiểm định từng phần

| Khoảng ID | Phụ trách | Gói bàn giao / nguồn | Số dòng | Số ký tự | `[?]` (tệp) | Cách kiểm tra & ghi chú |
|---|---|---|---:|---:|---:|---|
| `real_001–030` | Đạt (PR #89) | Giữ nguyên từng byte từ `originals/` đã duyệt | 1.034 | 28.155 | 24 (13) | Bảo toàn byte-for-byte qua `reference_merge --merge`. |
| `real_031–120` | Đạt (#46) | `reviewed_dat_20261122.zip` (`153.980` B) | 7.805 | 209.758 | 183 (72) | Đạt rà từng dòng (5–7 phút/ảnh); nhóm đã kiểm tra độc lập 6 ảnh (`seed 20261122` + `real_118`, kết luận đạt) và Đạt sửa 2 điểm ở `real_080.txt` trước khi gộp. |
| `real_121–210` | Khang (#118) | `reviewed_khang_20261121.zip` (`155.358` B) | 7.701 | 208.854 | 149 (64) | Khang tự xác nhận từng chỗ sửa theo gợi ý đọc ảnh của Claude (16/90 tệp sửa so với ứng viên); Đạt & Phước chốt cách ghi nhận trong báo cáo. |
| `real_211–300` | Đạt làm thay Phúc (#119, Dự phòng) | `reviewed_phuc_20261122.zip` (`123.266` B) | 5.099 | 153.514 | 47 (25) | Phúc không thể hoàn thành vì lý do cá nhân nên Đạt nhận phần dự phòng: Đạt rà tay trước, sau đó dùng AI đối chiếu từng dòng đề xuất sửa và Đạt duyệt áp dụng 62 dòng sửa trên 33/90 tệp (`reviewer=Nguyễn Thành Đạt`). |

## Dấu vân tay SHA-256 kiểm định cục bộ

- `reviewed_dat_20261122.zip`: `ce9c4d1428f7a520fc210106c7027001617e94c4eae173998dffac6b156a48d0`
- `reviewed_khang_20261121.zip`: `fbccae2a7411d91d27af10495d8abf0759208e276ed807ee66a40553215ac68b`
- `reviewed_phuc_20261122.zip`: `fb746129c3ef3a5f090a72f3e5c0cd21cb4c083ccb5113288b5528d55bd469aa`
- `real_300_merged_20261122.zip` (`518.103` B): `1ccffce54b7ba95cc9713dcc249fd11f4ad0bd4fbd6259c1f1dd723d30fec0a1`
- `TRANSCRIPTS_SHA256SUMS`: `faecbabbd254ebddbbe1bcda1f671c800e9b7a15cb7d9824bd8460915860bf35`
- `REFERENCE_PROVENANCE.json`: `5bd12db8539df71dcbf8132c37a335d6963d1cad716d25ee4374c64f688841ae`
- `PREFLIGHT_INVENTORY_300.json`: `679d4fda20e95f9a2974253779997d86f77e1c3315e94c7e80758389dae20fb2`

## Tái lập kiểm tra trên bộ Drive

Sau khi tải gói bàn giao và thư mục ảnh gốc từ Drive nhóm vào `data/ocr_pairs/`:

```bash
python -m src.ocr.reference_merge --verify-part Dat=reviewed_dat_20261122.zip --images <originals_dir>
python -m src.ocr.reference_merge --verify-part Khang=reviewed_khang_20261121.zip --images <originals_dir>
python -m src.ocr.reference_merge --verify-part Phuc=reviewed_phuc_20261122.zip --images <originals_dir>
(cd real_300_merged && sha256sum --check TRANSCRIPTS_SHA256SUMS)
```

> **Ghi chú minh bạch:** Phần `121–210` (#118) và lượt rà kiểm soát lại của phần `211–300` (#119) có AI hỗ trợ đối chiếu/đề xuất sửa trước khi người rà xác nhận; phần `001–030` giữ nguyên như PR #89, phần `031–120` (#46) đã qua đối chiếu độc lập 6 ảnh của reviewer. Trạng thái sẵn sàng cho #47 (B7/H13 trên 300 ảnh) phụ thuộc việc reviewer xác nhận bàn giao #119, cách ghi nhận nguồn gốc AI trên BC2 và hoàn tất tải gói gộp lên Drive nhóm.
