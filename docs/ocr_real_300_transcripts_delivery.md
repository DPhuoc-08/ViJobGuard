# Bàn giao tổng hợp 300 văn bản tham chiếu ảnh thật (#46, #118, #119)

Tài liệu ghi nhận kết quả chuẩn bị và kiểm định cục bộ bộ 300 văn bản chuẩn cho ảnh thật theo quyết định D3 (không đưa nội dung bản chép, ảnh gốc, tên cá nhân hay số điện thoại trong tin lên Git).

## Tổng quan bộ 300 văn bản

- **Phạm vi:** 300 tệp `originals/real_001.txt`–`real_300.txt` (UTF-8, chuẩn Unicode NFC, kết thúc dòng LF, không BOM, không emoji).
- **Tổng số liệu:** `21.639` dòng, `600.281` ký tự, `403` chỗ `[?]` trên `174` tệp.
- **Đối chiếu 300 cặp ảnh/văn bản:** xác minh đầy đủ qua `sha256sum --check TRANSCRIPTS_SHA256SUMS` (**300/300 OK**) và `python -m src.ocr.reference_preflight ... --expected 300` (**300/300**).

## Nguồn gốc và kiểm định từng phần

| Khoảng ID | Phụ trách | Gói bàn giao / nguồn | Số dòng | Số ký tự | `[?]` (tệp) | Cách kiểm tra & ghi chú |
|---|---|---|---:|---:|---:|---|
| `real_001–030` | Đạt (PR #89) | Giữ nguyên từng byte từ `originals/` đã duyệt | 1.034 | 28.155 | 24 (13) | 001 do Đạt gõ; 002–030 chép có AI hỗ trợ, Đạt rà theo ảnh (chi tiết `TRANSCRIPTS.md`); bảo toàn byte-for-byte qua `reference_merge --merge`. |
| `real_031–120` | Đạt (#46) | `reviewed_dat_20261122.zip` (`153.980` B) | 7.805 | 209.758 | 183 (72) | Bản ứng viên có AI hỗ trợ; Đạt đối chiếu từng dòng (5–7 phút/ảnh) và giữ nguyên 89/90 bản, sửa 2 điểm ở `real_080.txt` sau đối chiếu độc lập 6 ảnh của nhóm (`seed 20261122` + `real_118`, kết luận đạt). |
| `real_121–210` | Khang (#118) | `reviewed_khang_20261121.zip` (`155.358` B) | 7.701 | 208.854 | 149 (64) | Bản ứng viên có AI hỗ trợ; Khang tự xác nhận từng chỗ sửa theo gợi ý đọc ảnh của Claude (16/90 tệp sửa so với ứng viên). |
| `real_211–300` | Đạt làm thay Phúc (#119, Dự phòng) | `reviewed_phuc_20261122.zip` (`123.266` B) | 5.099 | 153.514 | 47 (25) | Bản ứng viên có AI hỗ trợ; Phúc không thể hoàn thành vì lý do cá nhân nên Đạt nhận phần dự phòng (#119, Phước đồng ý ngày 23/11): Đạt rà tay trước, sau đó dùng AI đối chiếu từng dòng đề xuất sửa và Đạt duyệt áp dụng 62 dòng sửa trên 33/90 tệp (`assigned_reviewer=Phuc`, `reviewer=Nguyễn Thành Đạt`). |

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

> **Ghi chú minh bạch:** Toàn bộ bản ứng viên (trừ `real_001`) do AI hỗ trợ chép; người rà của từng phần đối chiếu với ảnh và tự xác nhận mọi chỗ sửa. Cụ thể: `001–030` theo PR #89; `031–120` Đạt đối chiếu từng dòng, giữ nguyên 89/90 bản và sửa `real_080.txt`; `121–210` Khang tự xác nhận chỗ sửa theo gợi ý đọc ảnh của Claude; `211–300` Đạt rà thay theo vai trò Dự phòng và tự duyệt 62 dòng sửa.
>
> **Hạn chế về đối chiếu độc lập:** đợt kiểm định độc lập ngày 22/11 chỉ lấy mẫu 6 ảnh trong khoảng `real_031–120`; hai phần `real_121–210` (#118) và `real_211–300` (#119) chưa có đối chiếu độc lập.
>
> **Trạng thái ngày 23/11:** Phước đã xác nhận bàn giao #119, giao Đạt quyết định cách ghi nhận nguồn gốc AI trên BC2 và đồng ý tải bộ 300 bản lên Drive nhóm. **Đã hoàn tất tải bộ 300 bản lên Drive nhóm ngày 23/11/2026** và tải ngược kiểm tra khớp từng byte toàn bộ `8/8` tệp (`sha256sum --check TRANSCRIPTS_SHA256SUMS` đạt `300/300 OK`, `reference_preflight --expected 300` đạt `300/300`), giữ nguyên quyền `Restricted` 4 tài khoản, không tạo bản trùng, sẵn sàng chạy #47.

## Vị trí và kiểm chứng trên Drive nhóm (23/11/2026)

- **Thư mục đích:** [`images_data/data/ocr_pairs/real/`](https://drive.google.com/drive/folders/1rH6o2sBGaZHlbdLN2UXQpzzaZ38ECEvL) (giữ nguyên ID thư mục và quyền `Restricted` 4 tài khoản hiện có; giữ nguyên các tệp v1 và `reviewed_khang_20261121.zip`).
- **Liên kết từng tệp đã tải lên / cập nhật phiên bản (tải ngược ngày 23/11 khớp 100% SHA-256 cục bộ ở trên):**
  - [`real_300_merged_20261122.zip`](https://drive.google.com/file/d/1q3RC-pCjAVrpGVUSmSHZECitqvvvWh3t/view) (`518.103` B, `1ccffce54b7ba95cc9713dcc249fd11f4ad0bd4fbd6259c1f1dd723d30fec0a1`)
  - [`reviewed_dat_20261122.zip`](https://drive.google.com/file/d/1YVN0tL8O28hJDHDjPYXIVG19RKszWNSs/view) (`153.980` B, `ce9c4d1428f7a520fc210106c7027001617e94c4eae173998dffac6b156a48d0`)
  - [`reviewed_khang_20261121.zip`](https://drive.google.com/file/d/1WLxJKGRYpwSRPrbfumVeYm2CmGhYIuvC/view) (`155.358` B, `fbccae2a7411d91d27af10495d8abf0759208e276ed807ee66a40553215ac68b`, bản gốc do Khang tải ngày 21/11)
  - [`reviewed_phuc_20261122.zip`](https://drive.google.com/file/d/1rVbabmc8I-NhWGYMqM4Ui0BTn3nynwsY/view) (`123.266` B, `fb746129c3ef3a5f090a72f3e5c0cd21cb4c083ccb5113288b5528d55bd469aa`)
  - [`TRANSCRIPTS_SHA256SUMS`](https://drive.google.com/file/d/18N7E3K99C9ied1o4e5HgZqyTSGba4DXm/view) (thay thế phiên bản 3 cùng ID, `faecbabbd254ebddbbe1bcda1f671c800e9b7a15cb7d9824bd8460915860bf35`)
  - [`REFERENCE_PROVENANCE.json`](https://drive.google.com/file/d/1tW08l72e8BR5Og9maJlLTEWMjaPCphi9/view) (`5bd12db8539df71dcbf8132c37a335d6963d1cad716d25ee4374c64f688841ae`)
  - [`PREFLIGHT_INVENTORY_300.json`](https://drive.google.com/file/d/1-rTjIIVgpVeFPCslnARq_Q4ZY-ebmMO4/view) (`679d4fda20e95f9a2974253779997d86f77e1c3315e94c7e80758389dae20fb2`)
  - [`TRANSCRIPTS.md`](https://drive.google.com/file/d/1iLpVB1dlt0AXZgHMra9WFd0uDB-2hkzk/view) (thay thế phiên bản 3 cùng ID, khớp từng byte cục bộ `bd782d74ef59372205b81082ad1c44ddec1b589c3e0af4c5e0dc1c96bbb50343`)
- **Kiểm tra giải nén từ bản tải ngược `real_300_merged_20261122.zip`:** `sha256sum --check TRANSCRIPTS_SHA256SUMS` đạt **300/300 OK**; `python -m src.ocr.reference_preflight ... --expected 300` đối chiếu với 300 ảnh gốc đạt **300/300 OK**.
