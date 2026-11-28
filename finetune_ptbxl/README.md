# Fine-tune phân loại ECG trên PTB-XL

Chạy từ thư mục gốc repository. Pipeline dùng encoder hiện tại trong `src/model/encoder`, nạp **student encoder** từ `checkpoints/code15_full_ddp/best.pt` với `strict=True`, bỏ decoder/predictor tái tạo và thêm pooling + LayerNorm + Dropout + Linear. Có thể chọn EMA teacher bằng `--source teacher`.

## Bài toán và dữ liệu

Phân loại **đa nhãn**, 5 nhóm theo thứ tự `NORM, MI, STTC, CD, HYP`: bình thường, nhồi máu cơ tim, biến đổi ST/T, rối loạn dẫn truyền, phì đại. Một ECG có thể mang nhiều nhãn; dùng BCEWithLogitsLoss và sigmoid, không dùng softmax. Ánh xạ mã SCP diagnostic sang `diagnostic_class`; lấy sự hiện diện của mã kể cả likelihood bằng 0. Loại bản ghi không có nhãn thuộc 5 nhóm này.

Theo [PTB-XL trên PhysioNet](https://physionet.org/content/ptb-xl/1.0.0/), dùng `strat_fold` 1–8 train, 9 validation, 10 test và kiểm tra không trùng bệnh nhân. Macro-AUROC validation chọn checkpoint; test chỉ chạy sau khi chọn xong. F1 dùng ngưỡng cố định 0.5. AUROC lớp chỉ có một giá trị nhãn được ghi `null` và loại khỏi macro; xem support từng lớp khi diễn giải kết quả.

Cấu trúc dữ liệu cần có:

```text
/path/to/ptbxl/
  ptbxl_database.csv
  scp_statements.csv
  records500/...
```

Tái sử dụng preprocessing của `src/dataset/ptbxl.py`: sắp xếp 12 leads, đổi đơn vị về mV, resample 500 → 400 Hz, bandpass 0.5–40 Hz, pad/cắt về độ dài checkpoint (4096). Không chuẩn hóa biên độ từng bản ghi. Chưa hỗ trợ records100.

## Chạy huấn luyện

Dependencies: `torch numpy pandas scipy wfdb scikit-learn` (đã có trong `.venv` hiện tại).

```bash
.venv/bin/python -m finetune_ptbxl.train \
  --data-root /path/to/ptbxl \
  --pretrained checkpoints/code15_full_ddp/best.pt \
  --output runs/ptbxl_12lead \
  --epochs 30 --freeze-epochs 2 --batch-size 2 \
  --lr-encoder 1e-5 --lr-head 1e-4
```

Mặc định đủ 12 leads; để phân loại trực tiếp từ I, II, V2, thêm `--leads I II V2` và chọn output riêng. Các lead khác bị mask trước encoder, không dùng waveform tái tạo làm đầu vào. Pooling chỉ lấy token của lead quan sát được.

Hai epoch đầu chỉ train head, sau đó fine-tune toàn bộ encoder. Encoder đóng băng luôn ở eval mode để không đổi BatchNorm. Dùng AdamW, gradient clipping 1.0, early stopping sau 8 epoch không cải thiện (`--patience`). `--pos-weight` bật trọng số mất cân bằng từ nhãn train; mặc định tắt. `--device cpu` chạy CPU, mặc định chọn CUDA nếu có. Pipeline một thiết bị, float32; giảm batch size nếu thiếu VRAM. Không có CLI resume/DDP/AMP ở phiên bản này.

Thư mục output phải chưa tồn tại để tránh ghi đè lần chạy trước. Kết quả:

- `best.pt`, `last.pt`: encoder + head, optimizer và cấu hình.
- `config.json`, `history.jsonl`: tham số và loss/metrics theo epoch.
- `train_records.csv`, `val_records.csv`, `test_records.csv`: ID và fold thực tế.
- `test_metrics.json`: AUROC, average precision, F1 và support từng lớp.
- `test_predictions.npz`: xác suất, nhãn thật, ECG IDs và thứ tự lớp.

## Nạp model đã fine-tune

```python
import torch
from finetune_ptbxl.model import load_classifier

model, metadata = load_classifier('runs/ptbxl_12lead/best.pt', device='cpu')
# x: tensor float32 [batch, 12, 4096], preprocessing giống mô tả phía trên.
# Luôn giữ đủ 12 vị trí lead; model tự mask theo cấu hình đã lưu.
with torch.no_grad():
    probabilities = model(x).sigmoid()
labels = metadata['classes']
```

## Kiểm tra

```bash
.venv/bin/python -m unittest finetune_ptbxl.test_pipeline -v
.venv/bin/python -m finetune_ptbxl.train --help
```

Test dùng metadata giả và checkpoint thật: split/nhãn đa nhãn, lớp thiếu nhãn trong metrics, forward/backward, đóng băng encoder, gradient khi mở encoder, tính độc lập với lead bị mask và lưu/nạp lại. Đây chưa phải kết quả huấn luyện hay đánh giá trên PTB-XL thật.

Chạy thử nhỏ trên dữ liệu thật (8 ECG mỗi split, 1 epoch, mở encoder):

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m finetune_ptbxl.train \
  --data-root data/ptbxl/ptb-xl-1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 \
  --output runs/ptbxl_smoke_8 --epochs 1 --freeze-epochs 0 \
  --batch-size 2 --max-samples 8 --device cpu
```

`--max-samples` lấy ngẫu nhiên tối đa N ECG ở mỗi split theo seed, chỉ dành cho debug. Metrics tập nhỏ không đánh giá chất lượng model; có thể thiếu lớp và AUROC không xác định. Đổi output nếu chạy lại.
