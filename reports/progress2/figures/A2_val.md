# A2 bước 2: val một lần cho mô hình của app

`b8_lr_mix` (chọn ở `A2_app_model_cv.md`) fit trên toàn bộ train trộn ba dạng, dự đoán val ở dạng có cấu trúc một lần. Đăng ký trước ở `registry.csv`, dòng `A2-val`. KTC 95% bootstrap 1.000 lần theo tin; hiệu số ghép cặp so với `b8_lr` trên cùng val. Mô hình này không có số test (test đã mở một lần ở G4 cho mô hình đóng băng).

| Mô hình | Macro F1 [KTC 95%] | F1 clean | F1 warning | F1 seeding | Hiệu số so với `b8_lr` [KTC 95%] |
|---|---|---|---|---|---|
| `b8_lr_mix` | 0.6503 [0.6186, 0.6814] | 0.7174 | 0.6162 | 0.6172 | -0.0045 [-0.0191, +0.0100] |

Trọng số cho app: `checkpoints/b8_lr_mix.joblib` (không commit), SHA-256 `e27388a865db7110b5498a744d2a7c5afffcd7defaebffa348e3e5d7688e294d`.
