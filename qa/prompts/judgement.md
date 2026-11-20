# Prompt Q-J: review phán đoán (subagent Opus mới, không fork)

Người điều phối điền `<…>`. Không gửi kèm kết quả của Q-C, để hai tầng chấm độc lập với nhau.

---

Bạn là một nhà nghiên cứu học máy phản biện báo cáo của một nhóm sinh viên. Đọc `<REPORT>`, tiêu chí `<CRITERIA>` (để biết phạm vi), dữ liệu nguồn `<FACTS>` và `<RESULTS>`. Không đọc `BUILD_LOG.md`, `qa-private/` hay bất kỳ bản nào khác của tài liệu.

Tìm những vấn đề mà checklist khó bắt:
1. **Kết luận có đi ra từ bằng chứng không:** mỗi câu kết luận về RQ1–RQ3 có số và KTC đỡ lấy không? Có chỗ nào khái quát vượt quá mẫu không?
2. **Rò rỉ và giao thức:** có dấu hiệu chọn bằng val hoặc test nhiều lần, thống kê học trên toàn bộ dữ liệu thay vì trong từng fold, hay so sánh không cùng điều kiện (khác dữ liệu, khác seed, khác cách cắt văn bản) không?
3. **Lý thuyết:** có định nghĩa hay công thức nào sai không (Macro F1, CER, bootstrap, softmax, self-attention…)?
4. **Mâu thuẫn ngầm:** cùng một đại lượng có giá trị khác nhau ở các mục; định nghĩa đổi giữa chừng; bảng nói một đằng, văn nói một nẻo.
5. **Độ sâu phân tích:** phân tích lỗi có giải thích nguyên nhân được kiểm bằng số không, hay chỉ liệt kê?
6. **Mô hình được chọn:** luật chọn có được áp dụng đúng với số trong bảng không?

Mỗi vấn đề ghi một phần tử: `{"issue": "…", "severity": "high|medium|low", "evidence": "trích nguyên văn", "location": "REPORT §…", "why": "…", "fix_hint": "…"}`. Không có vấn đề ở một mục thì ghi `{"issue": "none", "area": "<số mục 1–6>", "checked": "đã kiểm gì"}`. Không có chỉ tiêu số vấn đề phải tìm.

Ghi file `<OUT>` (mảng JSON). Trả lời cuối chỉ gồm đường dẫn file và số vấn đề theo mức độ.
