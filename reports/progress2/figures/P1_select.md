# P1 bước 1: hiệu chuẩn và ngưỡng rà soát, chọn trên OOF

Đăng ký trước: `registry.csv`, ma P1. ECE top-label 15 bin đều; sau hiệu chuẩn tính bằng cross-fitting (T fit trên 4 fold, áp lên fold còn lại). τ = phân vị 20% của MSP đã hiệu chuẩn (T fit trên toàn OOF).

| Mô hình | T | ECE trước | ECE sau | NLL trước | NLL sau | Brier trước | Brier sau | τ | Tỉ lệ rà trên OOF | AURC |
|---|---|---|---|---|---|---|---|---|---|---|
| `b8_lr` | 0.761 | 0.0633 | 0.0174 | 0.8200 | 0.8086 | 0.4805 | 0.4741 | 0.4928 | 20.0% | 0.2199 |
| `phobert` | 1.429 | 0.1050 | 0.0312 | 0.7555 | 0.7160 | 0.4308 | 0.4115 | 0.5869 | 20.0% | 0.1578 |
| `svm` | 0.861 | 0.0417 | 0.0135 | 0.8047 | 0.8013 | 0.4699 | 0.4674 | 0.5050 | 20.0% | 0.2116 |

![H14](H14_calibration.png)

![H15](H15_risk_coverage.png)

