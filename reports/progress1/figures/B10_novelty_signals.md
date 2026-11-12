# B10: signals for the direction new compared with ViReCAX (v2, train)

Each cell: % of posts with the signal [95% Wilson CI] (posts with the signal / posts in the denominator). Only train is used; the vocabulary of (a) and the job-type medians of (c) are fitted on train. Sources: (a) `B10a_obfuscation.md` (#48), (c) `B10c_salary_deviation.md` (#22). (b) #38 and (d) #29 have no numbers yet and are left out, as #50 asks.

| signal (train) | clean | warning | seeding | all |
|---|---|---|---|---|
| (a) obfuscated text, any pattern: % of posts | 2,3 [1,9–2,8] (84/3654) | 4,1 [3,4–4,9] (114/2767) | 3,8 [3,1–4,7] (77/2016) | 3,3 [2,9–3,7] (275/8437) |
| (a) obfuscated text, except styled letters: % of posts | 0,4 [0,2–0,7] (15/3654) | 1,4 [1,0–1,9] (38/2767) | 0,5 [0,3–1,0] (11/2016) | 0,8 [0,6–1,0] (64/8437) |
| (b) pressure words (#38) | no numbers yet | no numbers yet | no numbers yet | no numbers yet |
| (c) salary > 2 x job-type median: % of posts with salary | 2,4 [2,0–3,0] (85/3499) | 9,6 [8,4–11,0] (194/2023) | 6,1 [5,1–7,2] (118/1939) | 5,3 [4,8–5,9] (397/7461) |
| (c) salary > 2 x job-type median: % of all posts | 2,3 [1,9–2,9] (85/3654) | 7,0 [6,1–8,0] (194/2767) | 5,9 [4,9–7,0] (118/2016) | 4,7 [4,3–5,2] (397/8437) |
| (d) risk sentence after token 256 (#29) | no numbers yet | no numbers yet | no numbers yet | no numbers yet |

## Nhận xét

- (a) Chữ bị che giấu hiếm nhưng tách nhãn. Không tính chữ kiểu (thường chỉ để làm nổi tiêu đề), WARNING 1,4% so với CLEAN 0,4%, KTC Wilson không chồng nhau, còn SEEDING 0,5% gần CLEAN; tính cả chữ kiểu thì WARNING 4,1% và SEEDING 3,8% so với CLEAN 2,3%. Paper ViReCAX nêu hạn chế "ngôn ngữ tự do, nhiều viết tắt, văn phong đa dạng" (mục 7) nhưng chỉ tiền xử lý bằng bỏ emoji, HTML và chuyển chữ thường (mục 5.1); P0 làm theo cách đó nên giữ nguyên chữ kiểu và chữ Cyrillic, và các chuỗi `𝐓𝐔𝐘𝐄̂̉𝐍` hay `gấр` khác dạng chữ thông thường; tác động lên tokenizer và mô hình cần đo riêng. Vì vậy Tuần 7 sẽ thử chuẩn hóa chữ kiểu và chữ giả về chữ Latin trước TF-IDF, thêm cờ `any_except_styled` làm đặc trưng, rồi đo ΔMacro F1 so với P0 bằng 5-fold CV.
- (c) Trong các tin có lương, tỷ lệ lương lớn hơn 2 lần trung vị ngành là 9,6% ở WARNING và 6,1% ở SEEDING, so với 2,4% ở CLEAN; KTC không chồng nhau. Guideline gán nhãn của ViReCAX (Bảng 3) coi "lương quá cao/thấp bất thường" là dấu hiệu NEGATIVE của khía cạnh OTHER, nhưng mô hình chỉ thấy lương như các token "000", chưa được cung cấp trực tiếp tỷ lệ lương so với trung vị ngành. Paper cũng báo SEEDING và WARNING hay bị đoán thành CLEAN (mục 6; baseline B8 của nhóm: warning → clean 27,0%, seeding → clean 23,2%). Vì vậy Tuần 7 sẽ thêm đặc trưng số `salary_ratio` (lương / trung vị ngành, fit lại trong từng fold) và cờ lệch nhiều cạnh TF-IDF, rồi đo ΔMacro F1 so với P0 và xem lỗi WARNING → CLEAN có giảm không (câu của Hiệp, #22).
- (b) và (d) chưa có số (#38 và #29 còn mở) nên chưa đưa vào bảng, theo #50. Khi có số, (b) dẫn về lỗi "dấu hiệu tinh tế" paper nêu ở mục 6 ("tuyển nhanh", "đi làm ngay"), (d) dẫn về hạn chế văn bản dài bị cắt theo giới hạn token (mục 7; PhoBERT dùng 256 token, mục 5.1).
- Các tỷ lệ trên là mô tả trên train; chưa có tín hiệu nào được kiểm chứng là làm tăng Macro F1. Mỗi so sánh ở Tuần 7 cần ghi giả thuyết vào registry trước khi chạy và báo KTC của chênh lệch F1 bằng paired bootstrap.

## Nháp mục 4.7: tín hiệu cho hướng mới so với ViReCAX

ViReCAX ghép các thuộc tính của tin thành một chuỗi và phân loại bằng mô hình BERTology (thêm LSTM hoặc CNN); theo bản tóm tắt phương pháp được cung cấp, chưa thấy mô tả đặc trưng số thủ công bổ sung cạnh văn bản. Hướng **mới so với ViReCAX** của nhóm là đo thêm, bằng luật hoặc thống kê trên train, những tín hiệu mà guideline gán nhãn hoặc phần phân tích lỗi của paper có nhắc tới nhưng mô hình văn bản khó thấy, rồi đưa chúng vào cạnh mô hình văn bản. Nhóm chỉ nói mới so với ViReCAX, không nói mới so với mọi nghiên cứu trước. Mọi tỷ lệ tính trên train v2 (bảng B10); chưa có tín hiệu nào được kiểm chứng là làm tăng Macro F1.

**Chữ bị che giấu (a).** Có người đăng tin viết số điện thoại bằng emoji keycap, chèn dấu giữa các chữ cái hay dùng chữ Cyrillic giống chữ Latin về mặt hình thức; phép đếm không xác định ý định lách bộ lọc. Bộ luật trong `obfuscation.py` (đọc tay 20 tin ngẫu nhiên bị gắn cờ: 20/20 đúng mẫu, phần lớn là chữ kiểu) gắn cờ 1,4% tin WARNING so với 0,4% tin CLEAN khi không tính chữ kiểu. Paper nêu văn phong đa dạng là một hạn chế, nhưng chỉ tiền xử lý bằng bỏ emoji và chuyển chữ thường, nên các ký tự này có thể còn khác dạng chữ thông thường; tác động lên tokenizer cần được kiểm chứng. Tuần 7 sẽ chuẩn hóa chữ kiểu và chữ giả về chữ Latin và thêm cờ che giấu làm đặc trưng.

**Lương lệch so với ngành (c).** Trong các tin có lương, 9,6% tin WARNING và 6,1% tin SEEDING có lương lớn hơn 2 lần trung vị của ngành, so với 2,4% tin CLEAN. Guideline của ViReCAX đã coi lương cao hoặc thấp bất thường là dấu hiệu tiêu cực, nhưng đầu vào văn bản chưa biểu diễn trực tiếp tỷ lệ lương so với trung vị ngành; khía cạnh OTHER chứa lương cũng là khía cạnh paper đánh giá kém, một phần vì nằm cuối chuỗi nên bị cắt. Paper báo WARNING và SEEDING hay bị đoán thành CLEAN, và baseline của nhóm cũng vậy (warning → clean 27,0%). Tuần 7 sẽ thêm đặc trưng `salary_ratio` cạnh TF-IDF.

Hai tín hiệu còn lại sẽ bổ sung khi có số: từ thúc ép (b, #38), ứng với các "dấu hiệu tinh tế" như "tuyển nhanh", "đi làm ngay" mà paper nêu là nguồn lỗi, và câu rủi ro nằm sau token thứ 256 mà PhoBERT bỏ qua (d, #29), ứng với hạn chế văn bản dài bị cắt. Với mỗi tín hiệu, Tuần 7 ghi giả thuyết vào registry trước, chọn cấu hình bằng 5-fold CV (mọi bước học fit lại trong từng fold), rồi báo ΔMacro F1 so với P0 kèm KTC 95% paired bootstrap; nếu KTC chứa 0 thì ghi là chưa có bằng chứng khác biệt.
