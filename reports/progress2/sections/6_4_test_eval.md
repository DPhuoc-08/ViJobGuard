## Đánh giá trên tập test
\label{sec:test-results}

Tập test được mở một lần cho ba mô hình đóng băng (mục \ref{sec:setup}). Các số dưới đây dùng chung 1.988 tin và dự đoán đã ghi trong lượt đó. Macro F1 và hiệu số ghép cặp dùng khoảng tin cậy bootstrap 95% theo tin. Test chỉ dùng để báo cáo; mô hình giữ nguyên theo mục \ref{sec:model-selection}.

| Mô hình | Accuracy | Macro F1 [KTC 95%] | Page: Macro F1 [KTC 95%] | Post: Macro F1 [KTC 95%] |
|---|---:|---:|---:|---:|
| TF-IDF + LR | 0,6489 | 0,6316 [0,6084; 0,6532] | 0,6111 [0,5897; 0,6333] | 0,5488 [0,5269; 0,5709] |
| TF-IDF + SVM | 0,6424 | 0,6121 [0,5896; 0,6328] | 0,5859 [0,5644; 0,6086] | 0,5691 [0,5465; 0,5922] |
| PhoBERT seed 42 | 0,7103 | 0,6921 [0,6706; 0,7132] | 0,6361 [0,6139; 0,6568] | 0,5946 [0,5716; 0,6169] |

Accuracy và cột Macro F1 đầu tiên dùng dạng có cấu trúc. Macro F1 test có cấu trúc nằm trong KTC val tương ứng của cả ba mô hình: LR [0,6246; 0,6846], SVM [0,6050; 0,6674] và PhoBERT [0,6586; 0,7193]. Thứ tự PhoBERT, LR, SVM giữ nguyên; điểm ở dạng page và post đều thấp hơn dạng có cấu trúc. Các quan sát này phù hợp với dự đoán đã đăng ký trước khi mở test; việc một điểm nằm trong KTC val không chứng minh val và test tương đương.

| Mô hình | CLEAN: P / R / F1 | WARNING: P / R / F1 | SEEDING: P / R / F1 | Macro P / R |
|---|---:|---:|---:|---:|
| TF-IDF + LR | 0,6952 / 0,7450 / 0,7192 | 0,6605 / 0,5235 / 0,5841 | 0,5564 / 0,6310 / 0,5914 | 0,6374 / 0,6332 |
| TF-IDF + SVM | 0,6486 / 0,8177 / 0,7234 | 0,6583 / 0,5089 / 0,5740 | 0,6042 / 0,4864 / 0,5389 | 0,6370 / 0,6043 |
| PhoBERT seed 42 | 0,7495 / 0,8132 / 0,7800 | 0,7625 / 0,5203 / 0,6185 | 0,6097 / 0,7631 / 0,6778 | 0,7072 / 0,6989 |

![Ma trận nhầm lẫn trên test có cấu trúc. Hàng là nhãn thật, cột là nhãn dự đoán, đơn vị là số tin.](../figures/H12_confusion_test.png)

Ở dạng có cấu trúc, lỗi nhiều nhất của cả ba mô hình là dự đoán WARNING thành CLEAN: 174 tin với LR, 221 với SVM và 176 với PhoBERT. So với LR trên cùng tin, hiệu Macro F1 của SVM là −0,0194 [−0,0338; −0,0040] và của PhoBERT là +0,0606 [+0,0398; +0,0822]. Cả hai KTC không chứa 0; kết luận này giới hạn ở test có cấu trúc.
