| Epoch | Loss fold 0 | Macro F1 fold 0 |
|---|---|---|
| 1 | 0.8636 | 0.6296 |
| 2 | 0.7327 | 0.6816 |
| 3 | 0.7078 | 0.7005 |

## Nhận xét

Loss trên fold 0 giảm từ 0,8636 (epoch 1) xuống 0,7078 (epoch 3), Macro F1 tăng từ 0,6296 lên 0,7005; mức giảm loss đã chậm lại ở epoch 3 (0,7327 xuống 0,7078) nhưng F1 vẫn tăng, nên chưa thấy dấu hiệu quá khớp trong 3 epoch.
Đây là kết quả một fold (n = 1.686, KTC bootstrap chưa tính theo cụm), không so trực tiếp được với baseline TF-IDF + LR trên CV 5 fold (0,6212); kết luận cho RQ1 chờ CV 5 fold ở #124.
Vì F1 còn tăng ở epoch cuối, số epoch của #124 nên chọn theo đường Macro F1 CV trung bình, không cố định 3.
