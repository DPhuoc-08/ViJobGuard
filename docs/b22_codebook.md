# B22: bảng mã nguyên nhân (đặt trước khi đọc tin; #128)

Áp dụng cho tin train có nhãn gốc WARNING hoặc SEEDING mà các mô hình đoán là CLEAN. Mỗi tin đọc được gán **đúng một**
mã chính, theo thứ tự ưu tiên dưới đây (mã nào đúng trước thì lấy mã đó). Người đọc thấy văn bản và nhãn gốc, không thấy
xác suất của mô hình. Ví dụ đưa vào báo cáo phải che số điện thoại, tên người, địa chỉ và không kèm `recruitment_id`.

| Mã | Tên | Gán khi |
|---|---|---|
| N1 | `nhan_dang_ngo` | Đọc hết tin, không thấy dấu hiệu nào của nhãn gốc theo định nghĩa của ViReCAX; tin trông như CLEAN. |
| N2 | `ngoai_van_ban` | Nhãn gốc chỉ hợp lý nếu biết điều không có trong tin (công ty có thật không, mức lương thị trường, tin đã đăng nơi khác). |
| N3 | `thieu_thong_tin` | Tin quá ngắn hoặc nhiều trường trống, không đủ căn cứ cho cả hai phía. |
| N4 | `dau_hieu_ro_bi_bo` | Văn bản có dấu hiệu rõ của nhãn gốc, người đọc chỉ ra được câu hoặc trường cụ thể, mà mô hình vẫn đoán CLEAN. |
| N5 | `dau_hieu_tinh_vi` | Dấu hiệu chỉ là mức độ hoặc văn phong (chung chung, quảng bá nhẹ, lương hơi cao), không có câu nào đủ để chỉ ra. |
| N9 | `khac` | Không rơi vào mã nào ở trên; ghi một dòng lý do. |

Đếm theo mã chính. Hai chỉ số tính bằng máy, không cần đọc: tin có thuộc cặp gần trùng khác nhãn của BC1 (P6) hay không,
và số trường trống.
