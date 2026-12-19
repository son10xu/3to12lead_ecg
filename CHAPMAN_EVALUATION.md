# Đánh giá tái tạo ECG trên Chapman

Chạy từ thư mục gốc repo:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python evaluate_chapman.py \
  --checkpoint checkpoints/finetune_ptbxl \
  --data-root data/chapman_ecg \
  --output results/chapman_finetune \
  --batch-size 4
```

Thư mục checkpoint tự chọn `best.pt`; truyền đường dẫn `last.pt` để đánh giá checkpoint cuối.
Tự tìm `.hea` trong các thư mục con, đọc waveform `.mat` bằng WFDB.
`--device auto` mặc định chọn CUDA nếu có, nếu không dùng CPU. Mặc định FP32;
trên GPU có thể thêm `--precision fp16`. `--num-workers 2` để đọc song song.
`--batch-size` là số cửa sổ tối đa mỗi lượt forward.

Mặc định đánh giá **500 bản ghi được lấy ngẫu nhiên**, xuất **20 hình**: 10 mẫu tốt
và 10 mẫu xấu. Dùng `--samples` để đổi số bản ghi, `--plots-per-group 5` để xuất
10 hình tổng cộng, hoặc `--plots-per-group 0` để tắt vẽ.
500 là số bản ghi trước QC; mỗi bản ghi có tối đa hai cửa sổ 5 giây hợp lệ.
Chạy thử: thêm `--samples 10 --output results/chapman_smoke`.
Lấy mẫu theo record với seed 42, giữ cả hai cửa sổ hợp lệ của mỗi record.
Nếu thư mục output đã tồn tại, script tự thêm hậu tố `_001`, `_002`, ...
để giữ nguyên kết quả cũ. Đường dẫn thực tế được in khi bắt đầu và kết thúc.

Script dành cho checkpoint protocol 5 giây trong thư mục đã cung cấp:

- Input I, II, V2; giữ cấu hình suy ra limb leads của checkpoint.
- Sắp xếp 12 leads, đổi về mV; lấy 10 giây đầu ở 500 Hz.
- Lọc Butterworth bậc 3, zero-phase 0.5–40 Hz trên cả 10 giây, rồi chia hai cửa sổ 5 giây.
- Loại record ngắn/không hữu hạn, loại cửa sổ nếu bất kỳ lead nào có SD <0.005 mV.
- Resample mỗi cửa sổ về 400 Hz, chuyển qua float16 giống cache train,
  pad phải từ 2000 lên 4096 mẫu. Chỉ tính metrics trên 2000 mẫu thật.
- Đánh giá toàn bộ record tìm được sau QC, không áp dụng fold PTB-XL cho Chapman.

Kết quả:

- `plots/best/`, `plots/worst/`: hình 12 leads, ECG gốc và đầu ra mô hình ở đơn vị mV.
  Xếp hạng bản ghi theo PCC trung bình trên các cửa sổ hợp lệ và 5 chest leads thiếu
  (V1,V3,V4,V5,V6). Mỗi bản ghi chỉ có một hình: cửa sổ tốt nhất/xấu nhất tương ứng.
  Hai nhóm không trùng bản ghi; nếu không đủ dữ liệu thì giảm số hình mỗi nhóm.
- `plot_selection.csv`: record, cửa sổ, điểm xếp hạng và đường dẫn hình.
- `summary.json`: metrics của 5 chest leads thiếu, 9 leads thiếu, 12 leads và từng lead.
  `raw_metrics` dùng trung bình trên các cặp window–lead, MAE/RMSE ở đơn vị mV.
  `protocol_metrics` khớp cách tính trong `bima_protocol.py`: median PCC gộp,
  MAE/RMSE chuẩn hóa bằng SD của target (không có đơn vị).
- `per_window_lead_metrics.csv`: metrics mV cho từng cửa sổ và lead, kèm cờ observed.
- `protocol_pairs.npz`: PCC, MAE/RMSE chuẩn hóa, record ID, window và thứ tự lead.
- `selected_records.txt`, `exclusions.csv`: tập record đã chọn và lý do loại.

Metrics 12 leads bao gồm 3 leads đầu vào được giữ nguyên; nhóm 5 chest leads thiếu
phản ánh riêng phần tái tạo bằng mạng. Nhóm 9 leads thiếu còn bao gồm các limb leads
suy ra theo công thức khi `derive_limb_leads=True`. Đây là đánh giá tái tạo waveform,
không phải phân loại bệnh; không cần ánh xạ nhãn Chapman sang PTB-XL.

Kiểm tra preprocessing:

```bash
.venv/bin/python -m unittest src.test.test_chapman -v
```
