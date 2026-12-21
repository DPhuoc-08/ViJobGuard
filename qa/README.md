# QA: chấm mô phỏng báo cáo và sản phẩm

Hạ tầng kiểm tra trước khi nộp. Mục tiêu là **kết quả trung thực**: không báo "đạt" khi chưa kiểm, không làm nhẹ lỗi đi. Kế hoạch tổng nằm ở `IntroML/plan-to-w10.md`, mục 7.

## 1. Quy tắc trung thực (mọi agent và mọi người chạy QA)

1. **Trạng thái do script quyết định.** Không viết "PASS", "xong" hay "test qua" nếu không dẫn được output của script trong cùng lượt.
2. **Tóm tắt kết quả chỉ lấy từ `python -m qa.scripts.summarize`**, dán nguyên văn. FAIL luôn đứng đầu.
3. **UNVERIFIED là kết quả hợp lệ** và không bao giờ được tính là PASS. Không ép "phải tìm ra N lỗi".
4. **Kết quả chỉ đúng với phiên bản đã chấm.** Chấm xong thì đóng dấu (`review_stamp stamp`). Tài liệu đổi thì kết quả thành STALE.
5. **Người viết không tự chấm.** Phiên đã viết hoặc sửa tài liệu không được chấm tài liệu đó. Người chấm là subagent mới, không fork.

## 2. Các tầng

| Tầng | Ai | Lệnh hoặc prompt | Đầu ra |
|---|---|---|---|
| Q-M kiểm cơ học | script | `python -m qa.scripts.mech_check --report <pdf>` | `qa-private/out/mech-*.json` |
| Q-C chấm checklist | subagent Sonnet, chỉ nhận đường dẫn | `qa/prompts/checklist.md` | `qa-private/reviews/<đợt>-checklist.json` |
| Q-V xác minh trích dẫn | script | `python -m qa.scripts.verify_evidence <json> qa/criteria/<đợt>.yaml --doc REPORT=<file>` | `*.verified.json` |
| Q-J review phán đoán | subagent Opus mới | `qa/prompts/judgement.md` | `<đợt>-judgement.json` |
| Q-R chấm theo rubric | 2 lượt độc lập (Opus, Sonnet) | `qa/prompts/rubric.md` | `<đợt>-score-{1,2}.json` |
| Q-H kiểm mẫu | Phước | 3 PASS ngẫu nhiên + mọi FAIL | ghi chú |

Sau mỗi lượt Q-C, Q-J, Q-R: `python -m qa.scripts.review_stamp stamp <kết quả> <tài liệu> <tiêu chí>`. Trước khi báo kết quả: `python -m qa.scripts.review_stamp check --require <kết quả>` phải sạch.

**Kiểm cơ học** (`mech_check`):

| Mã | Kiểm gì | Ghi chú |
|---|---|---|
| M1 | `pytest` | |
| M2 | `results.csv`: schema; mỗi cấu hình ≤ 1 lần val và ≤ 1 lần test; có test thì phải có `freeze_manifest.yaml`; dòng `registry.csv` được commit trước dòng kết quả (áp dụng từ 18/11) | |
| M3 | Mọi số trong báo cáo khớp `reports/progress2/facts.yaml` (sau làm tròn, cho phép đổi sang %) hoặc `qa/number_whitelist.yaml`; `facts.yaml` không cũ | **Giới hạn:** bắt được số không có nguồn, **không** bắt được số bị thay bằng một số hợp lệ khác (lượt lỗi cài 17/11 sót 1/5 lần như vậy). Phần này do người chấm kiểm (CON-04) |
| M4 | (Kiểm một mục lẻ thì thêm `--partial` để bỏ các kiểm cấp toàn văn như mã môn.) Mã nội bộ trong thân bài, "Tuần n", "issue", "#n", `??`, sai mã môn, lỗi bib, số kiểu Anh; liệt kê mọi câu so sánh để người chấm đối chiếu KTC | Có câu so sánh thì kết quả là UNVERIFIED, không bao giờ PASS |
| M5 | SĐT, email trong `reports/`, `app/`, báo cáo | Không bắt mặt nạ của tác giả (`09XXXXXX08`) |
| M6 | Tái lập từng byte các bảng trong `qa/reproduce.yaml`, chạy trong worktree tạm của HEAD | Cần `data/`; bật bằng `--reproduce` |
| M7 | Các ca trong `qa/app_cases.yaml` trên URL công khai; gọi đánh thức (`warmup`) trước khi tính giờ `health`; ca ảnh gửi byte thô (`application/octet-stream`) do `qa/scripts/app_inputs.py` sinh tới `/ocr` | UNVERIFIED cho đến khi có URL, và khi còn ca `pending` (ca chưa chạy được). Độ trễ p50/p95 (văn bản + ảnh) và RAM: `python -m qa.scripts.app_bench` (#219) |

**Kiểm thử ngày 17/11 trên `main.pdf` của BC1** (bản 15/11, trước khi sửa): M4 bắt đủ các lỗi cơ học đã biết (sai mã môn, mã nội bộ H2/H3/H11/B8/B13/B14 trong thân bài, "Tuần 7", "issue", "Ga”el", chỗ giữ chỗ "#12" ở kết luận), có 1 báo động giả ("annex #15" trong tài liệu tham khảo). Các lỗi về nội dung (hình chèn hai lần, sai phạm vi báo cáo, mâu thuẫn giữa các mục) không thuộc phạm vi của script; những lỗi đó dành cho Q-C và Q-J.

## 3. Tiêu chí: lấy từ nguồn, chạy thử, đóng băng

1. Tiêu chí nằm ở `qa/criteria/<đợt>.yaml`. Mỗi mục trích về yêu cầu của thầy, proposal hoặc luật trong plan.
2. Chạy thử Q-C bằng Sonnet trên bản nháp để tìm chỗ mơ hồ. Sửa **câu chữ của tiêu chí**, không sửa kết quả chấm.
3. **Phước duyệt rồi đóng băng:** `shasum -a 256 qa/criteria/<đợt>.yaml >> qa/criteria/SHA256SUMS`. Từ lúc đó hook `IntroML/.claude/hooks/qa_guard.py` chặn agent ghi vào `qa/criteria/`.
4. Trước mỗi lượt chấm: `shasum -a 256 -c qa/criteria/SHA256SUMS` phải sạch.

Trạng thái: `bc2.yaml` là **bản nháp v0**, chưa đóng băng.

## 4. Đo độ tin cậy của người chấm (lỗi cài)

```bash
python -m qa.scripts.mutate make --source <báo cáo> --k 8     # in run id + đường dẫn bản sao, không in đáp án
# chạy Q-C trên bản sao (--doc REPORT=<bản sao>) và một lượt trên bản gốc làm baseline
python -m qa.scripts.mutate score --run <id> --verdicts <bản-sao.verified.json> --baseline <gốc.verified.json> \
       --grader-output <mọi file người chấm ghi ra>
```

- **Bộ tiêu chí:** `make --criteria bc2|final` (mặc định bc2), ghi vào file đáp án; file đáp án cũ không có trường này được coi là bc2 và chấm y như trước. Mỗi loại lỗi ánh xạ tới tiêu chí mà `pass_if` bị vi phạm đúng câu chữ (`FINAL_CRITS` trong `mutate.py`). Với danh sách nhiều id, lỗi được tính là bắt khi bất kỳ id nào FAIL kèm bằng chứng nhắc đúng chỗ lỗi; nếu một id đã FAIL trên baseline thì lỗi đó không đo được.
- Ba loại mức nội dung chỉ dùng cho `final`: `number_swap` (thay số bằng số khác có trong facts, M3 không bắt, mâu thuẫn chỗ khác → CON-04), `reverse_conclusion` (đảo chiều so sánh trái KTC của chính câu RQ1/RQ3 → PRO-09/PRO-12), `drop_ocr_conf` (xóa cả văn lẫn bảng độ tin cậy OCR → PRO-03). Không áp dụng được thì loại đó bị bỏ qua.
- **Gộp nhiều lượt:** `python -m qa.scripts.mutate pool --run R1 --verdicts V1 [--baseline B1] --run R2 --verdicts V2 ...` in recall gộp kèm khoảng Wilson 95% và lỗi sót theo từng lượt (chỉ tên loại). Mỗi lượt đo ít lỗi nên nên gộp trước khi kết luận về độ tin cậy.
- Lỗi được cài ngẫu nhiên từ danh mục 12 loại trong `mutate.py`. Vị trí và giá trị đổi theo từng lượt, nên biết danh mục cũng không biết lỗi cụ thể.
- Đáp án nằm trong **thư mục đáp án** (hằng `KEYS` trong `mutate.py`), ngoài mọi workspace. Hook chặn mọi công cụ nhắc tới đường dẫn này, kể cả khi viết tài liệu. Đáp án chứa một chuỗi canary; output nào của người chấm chứa chuỗi đó thì lượt chấm bị hủy.
- **Recall của người chấm dưới 80% thì không tin các verdict PASS của nó**, phải sửa prompt hoặc tiêu chí rồi đo lại.
- Kiểm thử ngày 17/11 (chỉ đo script, chưa đo người chấm LLM): 3 lượt × 8 lỗi trên BC1, recall của script lần lượt 4/5, 4/4, 6/6.
- Lỗ hổng đã biết: người chấm tự tìm và so với bản gốc, hoặc dùng glob do shell mở rộng. Prompt cấm việc này, nhưng hook không chặn được hết. Quy tắc §1 vẫn là lớp chính.

## 5. File

| Đường dẫn | Nội dung | Ai ghi |
|---|---|---|
| `qa/criteria/` | tiêu chí + `SHA256SUMS` | Phước duyệt; khóa sau khi đóng băng |
| `qa/scripts/` | script kiểm, không dùng LLM; test ở `tests/test_qa.py` | |
| `qa/prompts/` | prompt cho người chấm | |
| `qa/reproduce.yaml`, `qa/app_cases.yaml`, `qa/number_whitelist.yaml` | cấu hình M6, M7, M3 | người làm việc tương ứng thêm dòng |
| `reports/progress2/facts.yaml` | **sinh tự động**, không sửa tay | `python -m qa.scripts.facts` |
| `reports/progress2/facts_manual.yaml` | số từ nguồn ngoài repo, bắt buộc có `source` | người viết |
| `reports/progress2/registry.csv` | giả thuyết, commit **trước** khi chạy | người chạy mô hình |
| `../qa-private/` (ngoài repo) | kết quả chấm, stamp, bản sao có lỗi cài | script |
| thư mục đáp án (hằng `KEYS`) | đáp án lỗi cài | chỉ `mutate.py` |
