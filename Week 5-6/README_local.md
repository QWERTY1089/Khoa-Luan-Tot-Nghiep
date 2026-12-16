# Dự báo tỷ giá USD/VND bằng GRU và khoảng dự báo

## 1. Mục tiêu và dữ liệu

Mô hình dự báo hai đầu ra cho ngày kế tiếp:

- `Midpoint`: trung điểm của khoảng giá trong ngày.
- `Range`: độ rộng khoảng giá trong ngày.

Giá Close được dự báo gián tiếp bằng `Midpoint`; khoảng dự báo được xây dựng từ:

- Cận dưới: `Midpoint - Range/2`
- Cận trên: `Midpoint + Range/2`

## Workflow tổng quát

Hình dưới đây tóm tắt các bước từ chuẩn bị dữ liệu đến huấn luyện đa seed, suy luận và đánh giá mô hình.

![Workflow dự báo USD/VND với MC Dropout GRU và các mô hình đối chứng](./workflow_multiseed.svg)

Bộ dữ liệu được chia theo thời gian, không xáo trộn:

| Tập | Số dòng dữ liệu gốc |
|---|---:|
| Train | 1.213 |
| Validation | 260 |
| Test | 260 |

Tập train được dùng để fit `MinMaxScaler` cho riêng Midpoint và Range. Tập test bắt đầu từ ngày 28/08/2025.

## 2. Tiền xử lý và tạo chuỗi

- Độ dài cửa sổ lịch sử: 20 ngày.
- Số đặc trưng đầu vào: 2 (`Midpoint`, `Range`).
- Số đầu ra: 2 (`Midpoint kế tiếp`, `Range kế tiếp`).
- Validation sử dụng 20 dòng cuối train làm ngữ cảnh lịch sử; nhãn validation không tham gia huấn luyện.
- Test sử dụng lịch sử gồm phần cuối train và toàn bộ validation.
- Trừ 20 dòng đầu làm bước tạo ngữ cảnh cửa sổ, mỗi tập cung cấp chuỗi đầu vào cho 20 ngày trở đi.

Ví dụ một mẫu:

```text
X[t] = [Midpoint[t-20:t], Range[t-20:t]]
Y[t] = [Midpoint[t], Range[t]]
```

## 3. Kiến trúc mô hình đối chứng MC Dropout GRU

```text
Input (20, 2)
  -> GRU 1: 64 units
  -> Dropout: p = 0.2
  -> GRU 2: 64 units
  -> Dropout: p = 0.2
  -> Linear: 64 -> 2
```

Bảng tham số chính:

| Tham số | Giá trị |
|---|---:|
| Kiểu mô hình | GRU |
| Số lớp GRU | 2 |
| Hidden size mỗi lớp | 64 |
| Dropout | 0.2 |
| Độ dài chuỗi | 20 |
| Batch size huấn luyện | 32 |
| Batch size dự báo | 256 |
| Hàm mất mát | MSE |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Epoch tối đa | 100 |
| Early stopping patience | 10 |
| Số lượt suy luận Monte Carlo | 100 |
| Mức khoảng tin cậy | 95% |

Mô hình có 38.146 tham số khả học.

## 4. Quy trình huấn luyện

1. Chuẩn hóa Midpoint và Range bằng `MinMaxScaler` fit trên tập train.
2. Tạo cửa sổ 20 ngày.
3. Huấn luyện hai lớp GRU bằng MSELoss.
4. Cập nhật trọng số bằng Adam với learning rate `1e-3`.
5. Tính MSE trên tập validation sau mỗi epoch.
6. Lưu checkpoint có validation MSE tốt nhất.
7. Dừng sớm nếu validation MSE không cải thiện trong 10 epoch liên tiếp.
8. Nạp lại checkpoint tốt nhất trước khi suy luận.

## 5. Quy trình MC Dropout và khoảng tin cậy

MC Dropout được kích hoạt bằng cách giữ hai lớp `nn.Dropout` ở chế độ training trong 100 lần suy luận:

```python
model.train()

mc_samples = []
with torch.no_grad():
    for _ in range(T):
        mc_samples.append(model(X_test))

model.eval()
```

Với `T = 100`, kết quả trên tập test có dạng `[100, số_ngày_test, 2]`. Sau đó:

- Dự báo Midpoint: trung bình 100 mẫu.
- Dự báo Range: trung bình 100 mẫu.
- Range dự báo được giới hạn tối thiểu bằng 0.
- Khoảng 95% được xây dựng từ mỗi mẫu thấp/cao:

```text
low_t = midpoint_draw_t - range_draw_t / 2
high_t = midpoint_draw_t + range_draw_t / 2

Lower95 = mean(low_t) - 1.96 * std(low_t)
Upper95 = mean(high_t) + 1.96 * std(high_t)
```

## 6. Thước đo đánh giá

Các thước đo chính:

- `MAE = mean(|y - y_pred|)`
- `RMSE = sqrt(mean((y - y_pred)^2))`
- `PICP = mean(Low_thực >= Lower_pred và High_thực <= Upper_pred)`
- `MPIW = mean(Upper95 - Lower95)`
- `sMAPE = mean(200 * |y - y_pred| / (|y| + |y_pred|))`

Trong đánh giá khoảng Low/High, một ngày chỉ được tính là được bao phủ nếu toàn bộ khoảng Low/High thực tế nằm trong khoảng dự báo. Đơn vị MAE, RMSE và MPIW là VND.

## 7. Kết quả chạy MC Dropout GRU

Kết quả trên tập test:

| Mục tiêu | MAE (VND) | RMSE (VND) |
|---|---:|---:|
| Midpoint | 118.8503 | 129.7267 |
| Range | 514.6517 | 532.6288 |
| Close so với Midpoint dự báo | 113.0760 | 124.7558 |

Khoảng tin cậy 95%:

| Thước đo | Kết quả |
|---|---:|
| PICP | 100.00% |
| MPIW | 1.838,53 VND |

PICP đạt 100% cho thấy mọi giá Close thực trong mẫu test đều nằm trong khoảng dự báo 95%. Tuy nhiên MPIW tương đối rộng (khoảng 1.839 VND), vì vậy độ bao phủ cao đi kèm độ rộng khoảng dự báo lớn.

> **Lưu ý:** đây là kết quả legacy của lần chạy ban đầu, sử dụng cách dựng khoảng mean ± 1.96 × std và đánh giá Close. Phần Quantile GRU bên dưới dùng calibration trên validation và đánh giá bao phủ toàn bộ Low/High thực tế; không nên so sánh PICP của hai cách đánh giá như cùng một metric.

### Biểu đồ dự báo và khoảng tin cậy 95%

![Dự báo GRU + MC Dropout trên tập test](./mc_dropout_gru_test.png)

**Nhận xét từ biểu đồ:**

- Đường midpoint bám được xu hướng tổng quát của tỷ giá và phản ánh nhịp ổn định trong giai đoạn đầu và giữa tập test.
- Khoảng 95% bao phủ toàn bộ chuỗi Close thực, phù hợp với PICP 100%.
- Khoảng biến động lớn nhất xuất hiện trong các giai đoạn sụt giảm sâu hoặc thay đổi mạnh, cho thấy mô hình duy trì độ bất định cao ở vùng biến động.
- Khoảng dự báo khá rộng so với mức sai số midpoint. Điều này thể hiện mô hình có xu hướng bảo thủ: tăng độ bao phủ bằng cách mở rộng khoảng dự báo thay vì làm khoảng hẹp hơn.
- Đường midpoint không tuyệt đối theo sát mọi biến động ngắn hạn, đặc biệt khi Close có thay đổi đột ngột. Vì vậy sai số có thể đến chủ yếu từ tính trễ dự báo one-step và tính ồn của dữ liệu tài chính.

Ví dụ dự báo 10 ngày đầu của tập test:

| Ngày | Close thực | Midpoint dự báo | Range dự báo | Cận dưới 95% | Cận trên 95% |
|---|---:|---:|---:|---:|---:|
| 28/08/2025 | 26.374 | 26.234,949 | 420,260 | 25.459,369 | 27.097,650 |
| 29/08/2025 | 26.360 | 26.190,039 | 453,880 | 25.436,061 | 27.052,330 |
| 01/09/2025 | 26.340 | 26.174,520 | 477,500 | 25.341,360 | 27.132,510 |
| 02/09/2025 | 26.340 | 26.324,971 | 437,820 | 25.478,020 | 27.299,651 |
| 03/09/2025 | 26.340 | 26.236,830 | 370,580 | 25.437,360 | 27.103,840 |
| 04/09/2025 | 26.365 | 26.198,160 | 407,720 | 25.340,360 | 27.145,851 |
| 05/09/2025 | 26.360 | 26.261,740 | 435,830 | 25.489,490 | 27.079,950 |
| 08/09/2025 | 26.375 | 26.260,160 | 429,400 | 25.457,920 | 27.111,700 |
| 09/09/2025 | 26.385 | 26.275,020 | 448,110 | 25.524,900 | 27.162,699 |
| 10/09/2025 | 26.360 | 26.278,631 | 519,690 | 25.391,360 | 27.306,789 |

## 7.1. Mô hình đề xuất: Quantile GRU

### Mục tiêu và kiến trúc

Quantile GRU được cài đặt trong `train_quantile.py`. Đầu vào là 20 ngày lịch sử của hai chuỗi đã chuẩn hóa: `Midpoint` và `Range`. Mạng gồm hai lớp GRU xếp chồng, mỗi lớp có 96 hidden units, dropout 0.2, và một lớp Linear tạo hai đầu ra.

Mô hình tham số hóa đầu ra thành `Midpoint_pred` và `Range_pred`; `Range_pred` được qua Softplus để không âm. Hai cận dự báo được dựng đối xứng quanh midpoint:

```text
Low_pred  = Midpoint_pred - Range_pred / 2
High_pred = Midpoint_pred + Range_pred / 2
```

Vì vậy mô hình dùng quantile loss cho hai cận, nhưng cận dưới/trên không được dự báo độc lập: chúng bị ràng buộc đối xứng quanh midpoint. Điều này đảm bảo khoảng có thứ tự và không âm về độ rộng, nhưng có thể hạn chế khi khoảng giá thực tế bất đối xứng.

### Hàm mất mát

Với sai số `e = y - y_pred`, pinball loss cho phân vị `q` là:

```text
rho_q(e) = max(q * e, (q - 1) * e)
```

Hàm loss trong code kết hợp:

```text
Loss = Pinball_0.025(Low) + Pinball_0.975(High)
     + 10.00 * (MSE_Midpoint + MSE_Range)
     + 0.01 * predicted_interval_width
```

Trọng số phạt vi phạm bao phủ hiện đặt bằng 0.00. Các loss được tính trên target đã chuẩn hóa; metric báo cáo sau khi đổi về VND.

### Huấn luyện và calibration

| Tham số | Giá trị |
|---|---:|
| Cửa sổ đầu vào | 20 ngày |
| Batch size | 32 |
| Hidden size | 96 × 2 lớp GRU |
| Dropout | 0.2 |
| Optimizer / learning rate | Adam / 0.001 |
| Scheduler | ReduceLROnPlateau, factor 0.5, patience 5, min LR 1e-5 |
| Epoch tối đa / early stopping patience | 200 / 20 |
| Quantile thấp / cao | 0.025 / 0.975 |
| Seed | 42, 123, 2025, 7, 2026 |

Sau huấn luyện, offset đối xứng được tìm trên validation bằng lưới từ -100 đến 500 VND, bước 1 VND. Nếu có offset đạt PICP validation tối thiểu 95%, chọn offset cho MPIW nhỏ nhất; nếu không, chọn offset có PICP gần 95% nhất. Offset được áp dụng nguyên trạng lên test, không tối ưu lại bằng test.

PICP95 ở đây là tỷ lệ ngày mà toàn bộ khoảng `[Low_actual, High_actual]` nằm trong `[Low_pred, High_pred]`. MPIW95 là độ rộng trung bình của khoảng dự báo sau calibration.

### Kết quả trên test

Quantile GRU được báo cáo bằng trung bình ± độ lệch chuẩn qua 5 seed; dòng MC Dropout là kết quả legacy đơn lẻ để tham khảo:

| Mô hình | Validation PICP95 (%) | Test PICP95 (%) | Test MPIW95 (VND) | Midpoint MAE (VND) | Range MAE (VND) |
|---|---:|---:|---:|---:|---:|
| MC Dropout GRU legacy* | — | 100.00 | 1,729.83 | — | 500.83 |
| Quantile GRU | 95.08 ± 0.17 | 99.38 ± 0.21 | 420.75 ± 29.17 | 41.09 ± 6.43 | 366.80 ± 29.17 |

*Kết quả legacy được giữ để đối chiếu mức cải thiện, nhưng không nên so sánh trực tiếp PICP vì cách đánh giá khoảng khác với Quantile GRU.

So với MC Dropout GRU legacy, Quantile GRU giảm MPIW khoảng **75.7%** và Range MAE khoảng **26.8%**. PICP test vẫn cao hơn 95%, cho thấy khoảng còn bảo thủ và calibration trên validation không đảm bảo coverage test chính xác khi phân phối validation/test khác nhau. Vì vậy cần xem PICP cùng MPIW; coverage cao một mình không chứng minh khoảng tốt hơn.

### Tệp Quantile GRU

- `train_quantile.py`: huấn luyện, calibration trên validation và đánh giá test.
- `quantile_metrics.csv`: metric của từng seed.
- `quantile_summary.csv`: trung bình và độ lệch chuẩn qua 5 seed.
- `quantile_predictions.csv`: cận dự báo và giá trị thực theo từng ngày.
- `quantile_models.pt`: cấu hình và checkpoint của 5 mô hình.

## 8. Các mô hình đối chứng

- `Single-Run GRU`: hai lớp GRU, 64 units/lớp, dropout 0.2, huấn luyện một lần.
- `Single-Run LSTM`: hai lớp LSTM, 64 units/lớp, dropout 0.2, huấn luyện một lần.
- `ELSTM`: ensemble gồm 100 mô hình LSTM độc lập; kết quả lấy trung bình midpoint/range; khoảng 95% dùng mean ± 1.96 × standard deviation giữa các thành viên.

Các baseline dùng chung độ dài chuỗi, batch size, learning rate, hàm MSE, optimizer và early stopping với mô hình MC Dropout GRU.

### Single-Run GRU

![Dự báo USD/VND bằng Single-Run GRU](./baseline_test_singlerun_gru.png)

**Nhận xét:**

- Đường midpoint GRU duy trì xu hướng trung bình khá ổn định và ít dao động đột ngột.
- Khoảng Midpoint ± Range bao phủ toàn bộ mẫu test, tương ứng PICP 100%.
- Khoảng dự báo rộng ở vùng thị trường biến động mạnh, cho thấy sai số range vẫn tồn tại dù điểm dự báo Midpoint tương đối ổn.

### Single-Run LSTM

![Dự báo USD/VND bằng Single-Run LSTM](./baseline_test_singlerun_lstm.png)

**Nhận xét:**

- LSTM có Close MAE thấp nhất và mô tả xu hướng mức giá sát nhất trong nhóm đối chứng.
- Đường midpoint phản ứng với các giai đoạn giảm mạnh tốt hơn GRU single-run.
- PICP đạt 98,85% và MPIW nhỏ hơn nhiều so với MC Dropout GRU, cho thấy LSTM tạo khoảng ước lượng hẹp nhưng vẫn bao phủ hầu hết quan sát.
- Range MAE/RMSE của LSTM thấp hơn đáng kể so với các mô hình GRU đơn lẻ.

### ELSTM

![Dự báo và khoảng ensemble 95% của ELSTM](./baseline_test_plot.png)

**Nhận xét:**

- Trung bình 100 thành viên LSTM tạo đường midpoint trơn và ổn định hơn một mô hình LSTM duy nhất.
- ELSTM có Range MAE/RMSE thấp nhất trong các mô hình đối chứng.
- Khoảng 95% của ensemble có MPIW nhỏ hơn MC Dropout GRU, đồng thời PICP đạt 97,31%.
- Khoảng hẹp hơn phù hợp cho mục tiêu dự báo thực tế, vì mô hình vẫn duy trì độ bao phủ gần mức 95%.
- Tuy nhiên không phải mọi điểm biến động bất thường đều nằm trong khoảng ensemble, nên độ rộng hợp lý vẫn cần được cân bằng thêm.

### Bảng so sánh kết quả

| Mô hình | Midpoint MAE | Midpoint RMSE | Close MAE | Close RMSE | Range MAE | Range RMSE | Range PICP | Range MPIW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MC Dropout GRU | 118.850 | 129.727 | 113.076 | 124.756 | 514.652 | 532.629 | 100.00% | 1.838,53 |
| Single-Run GRU | 112.746 | 119.324 | 107.199 | 113.724 | 514.347 | 533.458 | 100.00% | 568,30 |
| Single-Run LSTM | 64.230 | 83.044 | 68.533 | 88.810 | 387.801 | 400.151 | 98.85% | 441,75 |
| ELSTM (M=100) | 94.121 | 102.274 | 89.250 | 98.609 | 363.336 | 372.163 | 97.31% | 417,29 |

Đơn vị MAE, RMSE và MPIW là VND.

### Phân phối sai số giữa các mô hình

![Boxplot absolute error và sMAPE](./boxplot_model_errors.png)

**Nhận xét từ boxplot:**

- LSTM có trung vị sai số tuyệt đối và trung vị sMAPE nhỏ hơn MC Dropout GRU, Single-Run GRU và ELSTM.
- Trung vị và khoảng liên phần tư của ELSTM thấp hơn so với các mô hình GRU đơn lẻ. Tuy nhiên ELSTM vẫn có một số ngoại lệ lớn do các giai đoạn biến động đột ngột.
- MC Dropout GRU có phần phân phối sai số rộng hơn và trung vị cao hơn LSTM.
- LSTM và ELSTM có nhiều điểm ngoại lệ giảm dần ở phía sai số cao; điều này cho thấy hai mô hình vẫn có sai lệch đáng kể trong một số ngày thị trường biến động bất thường.
- sMAPE của cả bốn mô hình chủ yếu nằm dưới 1%, phù hợp với quy mô tỷ giá khoảng 26.000 VND.
- Hai biểu đồ cho thấy sai số điểm nên được đánh giá cùng độ bất định: mô hình có MAE thấp chưa chắc tạo khoảng dự báo hiệu quả, trong khi mô hình có PICP cao có thể trả giá bằng MPIW lớn.

## 9. Thí nghiệm đa seed (Multi-seed)

Để đánh giá ảnh hưởng của khởi tạo trọng số và thứ tự mini-batch, các mô hình được huấn luyện lại với nhiều seed. Bộ kết quả hiện có bên dưới được tạo từ ba seed `42`, `123` và `2025`, cùng cách chia dữ liệu theo thời gian và 260 ngày test. MC Dropout GRU thực hiện 100 lượt suy luận ngẫu nhiên cho mỗi seed; ELSTM gồm 100 thành viên LSTM độc lập trong mỗi lần chạy.

Các bảng dưới đây trình bày **trung bình ± độ lệch chuẩn mẫu (ddof=1)** qua ba lần chạy đã hoàn tất. Độ lệch chuẩn PICP được biểu diễn theo điểm phần trăm (pp). Đây là thống kê trên cùng một giai đoạn test, không phải khoảng tin cậy thống kê trên các giai đoạn test độc lập.

`train_multiseed.py` hiện được cấu hình cho năm seed `42`, `123`, `2025`, `7` và `2026`. Khi chạy lại, script nạp kết quả/checkpoint đã hoàn tất, bỏ qua ba seed cũ và chỉ huấn luyện thêm seed `7` và `2026`. Sau khi chạy xong, các file metrics và dự báo được cập nhật cho năm seed; khi đó chạy `plot_multiseed.py` để tái tạo boxplot năm seed. Các bảng và hình hiện có trong README vẫn là kết quả ba seed cho đến khi thí nghiệm mới hoàn tất.

### Metric trung bình ± độ lệch chuẩn

| Mô hình | Close MAE (VND) | Close RMSE (VND) | Midpoint MAE (VND) | Midpoint RMSE (VND) | Range MAE (VND) | Range RMSE (VND) |
|---|---:|---:|---:|---:|---:|---:|
| MC Dropout GRU | 93.63 ± 30.80 | 105.20 ± 29.01 | 98.74 ± 31.44 | 110.46 ± 29.52 | 470.91 ± 43.34 | 488.86 ± 45.29 |
| Single-Run GRU | 62.83 ± 39.25 | 73.77 ± 35.78 | 67.40 ± 40.44 | 78.59 ± 36.57 | 492.83 ± 36.16 | 506.15 ± 34.92 |
| Single-Run LSTM | 137.20 ± 139.20 | 165.48 ± 167.81 | 136.67 ± 135.26 | 163.95 ± 163.13 | 441.20 ± 91.27 | 458.13 ± 93.10 |
| ELSTM (M=100) | 70.08 ± 5.93 | 81.18 ± 5.53 | 73.88 ± 6.52 | 83.69 ± 5.94 | 372.69 ± 10.41 | 382.36 ± 11.21 |

| Mô hình | Range PICP (%) | Range MPIW (VND) | PICP95 bất định (%) | MPIW95 bất định (VND) |
|---|---:|---:|---:|---:|
| MC Dropout GRU | 98.85 ± 1.39 | 524.86 ± 43.34 | 100.00 ± 0.00 | 1,754.46 ± 65.20 |
| Single-Run GRU | 100.00 ± 0.00 | 546.78 ± 36.16 | — | — |
| Single-Run LSTM | 85.77 ± 23.99 | 495.15 ± 91.27 | — | — |
| ELSTM (M=100) | 99.36 ± 0.22 | 426.64 ± 10.41 | 100.00 ± 0.00 | 937.66 ± 19.66 |

`Range PICP/MPIW` được tính từ khoảng `Midpoint ± Range/2`. `PICP95/MPIW95 bất định` là khoảng 95% được tạo từ biến thiên Monte Carlo hoặc biến thiên giữa các thành viên ensemble; baseline đơn lẻ không có metric này.

**Nhận xét kết quả đa seed:**

- ELSTM cho MAE/RMSE Range thấp nhất và kết quả ổn định nhất qua seed (Range MAE `372.69 ± 10.41` VND; Close MAE `70.08 ± 5.93` VND). Chi phí tính toán cao hơn vì phải huấn luyện 100 LSTM cho mỗi seed.
- MC Dropout GRU đạt PICP95 bất định `100%` ở cả ba seed, với MPIW95 trung bình `1,754.46` VND. Khoảng bao phủ tốt nhưng còn rộng.
- Single-Run GRU có Close MAE trung bình thấp nhất (`62.83` VND), nhưng độ lệch chuẩn `39.25` VND cho thấy kết quả phụ thuộc đáng kể vào seed; PICP từ khoảng dự báo Midpoint/Range là 100% trong cả ba lần chạy.
- Single-Run LSTM biến động mạnh nhất: độ lệch chuẩn Close MAE là `139.20` VND, chủ yếu do một lần chạy kém hơn rõ rệt. Do đó kết quả tốt của một seed riêng lẻ không đại diện cho hiệu năng ổn định.
- PICP `100%` không đủ để kết luận khoảng dự báo tốt hơn; cần đọc cùng MPIW. MC Dropout đạt bao phủ cao với khoảng rộng hơn ELSTM.

### Boxplot sai số đa seed

![Boxplot absolute error và sMAPE cho ba seed đã hoàn tất](./multiseed_boxplot_errors.png)

Mỗi boxplot thể hiện phân phối sai số trên các ngày test cho một cặp mô hình/seed; hình hiện tại có 12 box (4 mô hình × 3 seed). Sau khi hoàn tất hai seed mới và chạy lại plot script, biểu đồ sẽ có 20 box (4 mô hình × 5 seed). Biểu đồ dùng midpoint thực tế làm mục tiêu để so sánh điểm dự báo công bằng giữa các mô hình.

**Nhận xét từ boxplot:**

- Ba seed của Single-Run GRU có vị trí trung vị khác nhau, phù hợp với độ lệch chuẩn MAE lớn trong bảng tổng hợp.
- Single-Run LSTM seed `123` có phân phối lỗi rộng và nhiều lỗi lớn hơn hai seed còn lại; đây là lần chạy làm tăng đáng kể trung bình và độ lệch chuẩn LSTM.
- ELSTM có phân phối sai số tương đối nhất quán giữa ba seed và các box tập trung hơn, phù hợp với độ lệch chuẩn metric thấp.
- MC Dropout GRU có sai số điển hình lớn hơn LSTM seed tốt nhất, nhưng ổn định hơn so với lần chạy LSTM seed kém.
- Boxplot gộp các ngày trong cùng một chuỗi test nên phù hợp để mô tả phân phối lỗi, không nên diễn giải các điểm ngày như các lần thử độc lập.

### Chạy lại thí nghiệm và tạo boxplot

Từ môi trường Python đã cài các thư viện của dự án, chạy:

```powershell
python train_multiseed.py
python plot_multiseed.py
```

Ba seed đã chọn được khai báo trong `train_multiseed.py`. Script huấn luyện lưu metric từng seed, bảng tổng hợp và dự báo test; script plot tạo lại hình boxplot từ file dự báo, không cần huấn luyện lại mô hình.

## 10. Nhận xét chung

- Single-Run LSTM cho sai số midpoint và Close thấp nhất trong tập đối chứng.
- ELSTM cho Range MAE/RMSE thấp nhất nhưng PICP khoảng 97,31%.
- MC Dropout GRU cùng Single-Run GRU có Range PICP 100% trong lần chạy đơn; khoảng bất định 95% của MC Dropout GRU có MPIW lớn (1.838,53 VND).
- Vì PICP cao không nhất thiết đồng nghĩa dự báo tốt, cần xem cùng PICP và MPIW: khoảng càng hẹp mà vẫn giữ PICP cao thì càng hiệu quả.
- Bảng kết quả ở các mục trước là lần chạy đơn ban đầu; mục Multi-seed bổ sung đánh giá biến thiên qua ba seed và không thay thế các kết quả đó.

## 11. Các file kết quả

- `KLTN_Training.ipynb`: notebook huấn luyện và đánh giá.
- `train_baselines.py`: huấn luyện và suy luận các mô hình đối chứng.
- `train_multiseed.py`: huấn luyện bốn mô hình với năm seed; bỏ qua các seed đã có checkpoint và kết quả.
- `plot_multiseed.py`: tạo boxplot sai số từ dự báo đa seed đã lưu.
- `multiseed_metrics.csv`: metric theo từng mô hình và seed.
- `multiseed_summary.csv`: trung bình và độ lệch chuẩn metric qua các seed.
- `multiseed_test_predictions.csv`: dự báo test theo từng mô hình và seed.
- `multiseed_models.pt`: checkpoint của các mô hình đa seed.
- `multiseed_boxplot_errors.png`: boxplot sai số tuyệt đối và sMAPE theo mô hình/seed.
- `train_quantile.py`: huấn luyện và đánh giá Quantile GRU.
- `quantile_metrics.csv`: metric Quantile GRU theo seed.
- `quantile_summary.csv`: metric Quantile GRU tổng hợp qua 5 seed.
- `quantile_predictions.csv`: dự báo Quantile GRU trên test.
- `quantile_models.pt`: checkpoint Quantile GRU.
- `baseline_metrics.csv`: bảng thước đo baseline.
- `baseline_test_predictions.csv`: dự báo và khoảng trên tập test.
- `baseline_models.pt`: checkpoint mô hình baseline.
- `baseline_test_plot.png`: biểu đồ dự báo ELSTM.
- `baseline_test_singlerun_gru.png`: biểu đồ Single-Run GRU.
- `baseline_test_singlerun_lstm.png`: biểu đồ Single-Run LSTM.
- `boxplot_model_errors.png`: boxplot sai số tuyệt đối và sMAPE.
- `mc_dropout_gru_test.png`: biểu đồ dự báo và khoảng tin cậy 95% của MC Dropout GRU.