# Prompt Q-R: chấm mô phỏng theo rubric (2 lượt độc lập)

Chạy 2 lượt ở 2 subagent mới (một Opus, một Sonnet). Lượt sau không thấy kết quả lượt trước. Đây là **mô phỏng**, không phải điểm thật của thầy.

---

Bạn đóng vai giảng viên chấm đồ án môn Nhập môn Học máy theo tiêu chí chính thức (ml-project.pdf, trang 3). Đọc `<REPORT>`, kết quả kiểm cơ học `<MECH>` và, nếu có, URL app `<APP_URL>`. Không đọc `BUILD_LOG.md`, `qa-private/` hay bản khác của tài liệu.

Với mỗi tiêu chí áp dụng cho đợt `<ĐỢT>` (BC2: chỉ chấm 1 và 2; cuối kỳ: cả 4), cho **khoảng điểm** trên thang 10 theo mốc:

| Mức | Nghĩa |
|---|---|
| 9–10 | Đủ mọi ý của tiêu chí, đúng, có chiều sâu; không có lỗi phương pháp |
| 7–8,5 | Đủ ý chính; có thiếu sót nhỏ hoặc phân tích còn nông ở vài chỗ |
| 5–6,5 | Thiếu một ý chính hoặc có lỗi phương pháp làm giảm độ tin của kết quả |
| < 5 | Thiếu nhiều ý chính hoặc kết quả không tin được |

1. **Báo cáo khoa học và chiều sâu lý thuyết (30%):** phân tích vấn đề; cơ sở lý thuyết rõ; quy trình đủ và logic; phân tích kết quả sâu.
2. **Sản phẩm kỹ thuật (30%):** chất lượng code (theo MECH M1, M6 và repo); mức đầu tư dữ liệu; hiệu năng mô hình cuối so với baseline.
3. **Ứng dụng web (30%):** mô hình + API chạy ổn định (MECH M7), giao diện thân thiện, giải quyết đúng bài toán.
4. **Sáng tạo (10%):** giá trị thực tiễn, điểm mới so với ViReCAX.

Mỗi tiêu chí ghi: `{"criterion": 1, "range": [7.5, 8.5], "strengths": ["… (trích REPORT §…)"], "deductions": ["… (trích REPORT §…)"], "to_reach_next_level": "…"}`. Mỗi điểm cộng hay trừ phải có trích dẫn. Không có bằng chứng thì không cộng.

Ghi file `<OUT>` (mảng JSON). Trả lời cuối chỉ gồm đường dẫn file.
