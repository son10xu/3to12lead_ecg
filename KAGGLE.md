# Fine-tune ECG 3 → 12 leads trên Kaggle

Dùng pipeline `src/finetune`, đầu vào I, II, V2. Pipeline phân loại bệnh riêng nằm trong [finetune_ptbxl](finetune_ptbxl/README.md).

## 1. Chuẩn bị

- Tạo notebook, bật Internet để clone/cài dependencies và chọn GPU.
- Gắn dataset PTB-XL có `ptbxl_database.csv` và `records500/`.
- Upload checkpoint pretrained `checkpoints/code15_full_ddp/best.pt` hoặc `last.pt` thành Kaggle Dataset riêng, rồi gắn vào notebook. Checkpoint khoảng 1,1 GB, không nằm trong GitHub.

## 2. Lấy code (cell notebook)

```python
!git clone https://github.com/son10xu/3to12lead_ecg.git /kaggle/working/3to12lead_ecg
%cd /kaggle/working/3to12lead_ecg
%pip install -r requirements-kaggle.txt
```

Nếu đã clone, chạy `!git pull --ff-only` trong thư mục repo thay cho clone.

## 3. Chạy fine-tune (cell notebook)

Sửa hai đường dẫn bên dưới theo dataset đã gắn. `DATA_ROOT` là thư mục trực tiếp chứa `ptbxl_database.csv` và `records500/`. Dùng tên experiment mới cho mỗi lần chạy để giữ kết quả cũ.

```python
import os
import subprocess
import sys
from pathlib import Path

DATA_ROOT = Path('/kaggle/input/YOUR-PTBXL-DATASET/ptbxl')
CHECKPOINT = Path('/kaggle/input/YOUR-CHECKPOINT-DATASET/best.pt')
assert (DATA_ROOT / 'ptbxl_database.csv').is_file(), DATA_ROOT
assert (DATA_ROOT / 'records500').is_dir(), DATA_ROOT
assert CHECKPOINT.is_file(), CHECKPOINT

env = dict(os.environ, PYTHONPATH=str(Path.cwd() / 'src'))
command = [
    sys.executable, '-m', 'finetune.run_finetune',
    '--data-root', str(DATA_ROOT),
    '--init-checkpoint', str(CHECKPOINT),
    '--cache-dir', '/kaggle/working/ptbxl_cache_400hz_bp40',
    '--output-root', '/kaggle/working/runs/finetune',
    '--experiment-name', 'ptbxl_I_II_V2_run1',
    '--epochs', '15', '--freeze-encoder-epochs', '2',
    '--batch-size', '2', '--precision', 'fp16',
]
subprocess.run(command, env=env, check=True)
```

Lệnh trên dùng một GPU. Nếu thiếu VRAM, giảm batch size xuống 1. Cache và kết quả nằm trong `/kaggle/working`; lưu output notebook sau khi chạy để giữ checkpoint và metrics. Lần đầu sẽ tạo cache dữ liệu trước khi train.

Để xem các tùy chọn:

```python
!PYTHONPATH=src python -m finetune.run_finetune --help
```

Code được kiểm tra cục bộ; chưa xác nhận một lần huấn luyện hoàn chỉnh trên Kaggle.
