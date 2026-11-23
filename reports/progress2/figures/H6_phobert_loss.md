| Epoch | Loss fold 0 | Macro F1 fold 0 |
|---|---|---|
| 1 | 0.8636 | 0.6296 |
| 2 | 0.7327 | 0.6816 |
| 3 | 0.7078 | 0.7005 |

## Nhận xét

Loss trên fold 0 giảm từ 0,8636 (epoch 1) xuống 0,7078 (epoch 3), Macro F1 tăng từ 0,6296 lên 0,7005; mức giảm loss đã chậm lại ở epoch 3 (0,7327 xuống 0,7078) nhưng F1 vẫn tăng, nên chưa thấy dấu hiệu quá khớp trong 3 epoch.
Đây là kết quả một fold (n = 1.686; KTC 95% bootstrap theo cụm 0,6706-0,7230). Mốc so sánh cùng fold: baseline B8 đã chọn (TF-IDF + LR, class_weight balanced) đạt 0,6525 trên fold 0, nên PhoBERT hơn khoảng +0,048 (KTC bootstrap theo cụm của hiệu [+0,025; +0,072], do Phước tính). Con số 0,6212 trong giả thuyết là LR không dùng class_weight, và 0,6336 là Macro F1 CV 5 fold của B8: hai số này không cùng điều kiện với một fold nên không dùng làm mốc. Kết luận cho RQ1 chờ CV 5 fold ở #124.
Vì F1 còn tăng ở epoch cuối, số epoch của #124 nên chọn theo đường Macro F1 CV trung bình, không cố định 3.
