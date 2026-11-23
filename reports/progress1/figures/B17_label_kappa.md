# Inter-rater agreement on real recruitment images (#51)

Label sets: Dat, Phuoc; labels clean, warning, seeding as defined in docs/data_card.md.

Human-rater inputs as declared by the caller. Independent collection must be verified separately; the calculation cannot establish it.

| metric | value |
|---|---|
| images | 30 |
| agreement | 20/30 (66,7%) |
| Cohen's kappa [95% bootstrap CI, 1000 resamples] | 0,45 [0,15; 0,72] |

Rows: Dat; columns: Phuoc.

| | clean | warning | seeding |
|---|---|---|---|
| clean | 6 | 5 | 1 |
| warning | 2 | 11 | 1 |
| seeding | 0 | 1 | 3 |

## Disagreements (10)

| image | Dat | reason (Dat) | Phuoc | reason (Phuoc) |
|---|---|---|---|---|
| real_002 | warning | Không có lương, thưởng hỗ trợ. | clean | Không có mức lương cụ thể; Chỉ liên hệ qua kênh cá nhân |
| real_003 | clean | Đầy đủ những thông tin cần thiết cho người lao động | warning | Thiếu địa chỉ làm việc cụ thể; Tiêu đề nhấn mạnh lương |
| real_011 | clean | Mô tả công việc và mức lương đầy đủ, có địa chỉ và số điện thoại | warning | Chỉ liên hệ qua kênh cá nhân |
| real_012 | seeding | Có thể seeding vì tin tuyển dụng tuy có đủ lương thưởng, mô tả nhưng lại quá ngắn | warning | Không có tên công ty rõ ràng; Chỉ liên hệ qua kênh cá nhân; Đưa BHXH/BHYT như quyền lợi |
| real_013 | clean | Tương đối nhiều thông tin về lương, mô tả công việc, yêu cầu công việc | warning | Không có tên công ty rõ ràng; Thiếu địa chỉ làm việc cụ thể; Chỉ liên hệ qua kênh cá nhân; Đưa BHXH/BHYT như quyền lợi; Lương cao bất thường |
| real_014 | clean | đầy đủ thông tin về kinh nghiệm, yêu cầu, mô tả công việc, mức lương thỏa thuận | warning | Thiếu địa chỉ làm việc cụ thể; Mô tả công việc mơ hồ; Đưa BHXH/BHYT như quyền lợi |
| real_018 | clean | Đầy đủ thông tin | seeding | Chỉ liên hệ qua kênh cá nhân; Tiêu đề nhấn mạnh lương |
| real_022 | clean | Đầy đủ, rõ ràng | warning | Không có tên công ty rõ ràng; Thiếu địa chỉ làm việc cụ thể; Tiêu đề nhấn mạnh lương |
| real_026 | warning | Viết không đúng chính tả, hết hạn nộp hồ sơ | seeding | Không có mức lương cụ thể; Quảng bá quyền lợi phóng đại; Câu kéo, gây áp lực; Lương cao bất thường |
| real_027 | warning | Không thấy lương, quyền lợi | clean | Không thấy dấu hiệu nào trong checklist |
