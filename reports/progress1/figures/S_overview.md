# S_overview: sơ đồ tổng thể ViJobGuard (#52)

![S_overview](S_overview.png)

Nguồn: `S_overview.mmd` (Mermaid). Dựng lại PNG:
`npx -y @mermaid-js/mermaid-cli -i S_overview.mmd -o S_overview.png -b white -s 2`.

## Nhận xét

- Ảnh và văn bản đi chung một đường từ `build_text()` trở đi, nên mô hình, đặc trưng rủi ro và app dùng đúng
  một cách ghép văn bản. Lỗi của OCR (CER 24,8% trên ảnh thật, phần lớn do thứ tự đọc trang nhiều cột, B7) đi
  thẳng vào văn bản mà mô hình nhận.
- Đặc trưng rủi ro tính trên `text_base` (còn chữ hoa, emoji, chữ kiểu), tách khỏi `text` (P0) mà mô hình dùng,
  để giải thích được bằng chính đoạn chữ trong tin. Ở Tuần 7 các đặc trưng này còn được thử làm đầu vào thêm cho
  mô hình (nét đứt), cùng với PhoBERT.
- Các số trên sơ đồ lấy từ B7 (#47) và B8 (#20); khi các bảng đó thay đổi thì cập nhật `S_overview.mmd` rồi dựng
  lại PNG.
