# ECG Dual ↔ LeXT-Net: triển khai và audit

## Cửa sổ 10 giây

Khởi tạo từ Part 17. Không resume checkpoint 5 giây. Cache mới dùng khóa riêng. Với Fold 1, 10 epoch và batch hiệu dụng 8, mỗi epoch tuning có 1.985 lần cập nhật dự kiến thay vì 3.969. Các split có số ECG lẻ cần NUM_GPUS=1 để tránh lặp mẫu.

## Trạng thái lần kiểm tra cũ

Đã triển khai pipeline và notebook; chưa chạy fine-tuning 10 epoch hoặc báo cáo benchmark. Không có checkpoint Part 17 được xác minh trong môi trường hiện tại. Không có CUDA khả dụng. Không tạo `best.pt`, `last.pt` hay số liệu thực nghiệm giả.

Dữ liệu thật: PTB-XL 1.0.3, **21.799 ECG / 18.869 bệnh nhân**, loader gốc không loại record nào. Đã xuất `lext_splits/` và `lext_splits.zip` (khoảng 2,2 MB). Không có manifest tác giả để chứng minh cohort của checkpoint công bố khớp tuyệt đối.

## 1. File source và notebook

Các file gốc về encoder CNN1D/CNN2D, fusion, Transformer, decoder, loss và pipeline cũ được giữ nguyên. Thay đổi được triển khai bằng entry point và adapter mới để không phá thí nghiệm BiMa trước đây.

Trong LeXT_Net:

- `.gitignore`: thêm ngoại lệ lưu CSV manifest và log verification vào version control.
- `ecg_comparison/splits.py`: manifest, hash, kiểm tra tất cả fold và đối chiếu hàm gốc.
- `ecg_comparison/data.py`: dataset CSV, cache riêng, preprocessing, ghép prediction.
- `ecg_comparison/dual.py`: FinetuneConfig mở rộng, nạp Student/Decoder strict, kiểm tra Part17, tạo loss từ source gốc.
- `ecg_comparison/train.py`: training DDP, tuning/refit, validation, atomic checkpoint và resume.
- `ecg_comparison/inference.py`: inference, leakage check, đo tài nguyên.
- `ecg_comparison/metrics.py`: metric từng ECG/lead, aggregation và paired patient bootstrap.
- `scripts/export_lext_splits.py`, `scripts/evaluate_lext_comparison.py`, `scripts/check_data_leakage.py`.
- `scripts/smoke_lext_dual.py`, `scripts/build_comparison_notebook.py`, `scripts/install_ecg_dual_integration.py`.
- `tests/test_lext_comparison.py`, `tests/test_lext_resume.py`, `tests/ddp_metric_worker.py`.
- `ecg_dual_lext_fold1_finetune.ipynb`: 12 code cells, snapshot source đầy đủ được SHA-256 kiểm tra; không thay code bằng string replacement.
- `comparison_source_sha256.json`, `verification/`: provenance và log kiểm thử thực.

Trong ECG Dual, bước install chỉ thêm:

- `src/finetune/run_lext.py`.
- `notebooks/ecg_dual_lext_fold1_finetune.ipynb`.
- `LEXT_COMPARISON_AUDIT.md`.

Implementation chung ở LeXT_Net để gọi đúng `src.datasets` / `src.crossval`, tránh xung đột hai package cùng tên `src`.

## 2. Chia dataset

Exporter gọi trực tiếp `load_ptbxl(records100, normalize=True)`. Metadata được loader sắp theo ecg_id; split dùng valid_ids thật, patient_id bắt buộc, chuyển về ID nguyên như training script gốc. Gọi `sequential_patient_folds(..., n_folds=5)` với thứ tự record này. Không shuffle outer folds, không strat_fold, không fallback record-wise. Bệnh nhân xếp theo xuất hiện đầu, chia nhóm liên tiếp, dư vào fold 5.

Train giữ toàn bộ phần bù test. Validation là `ceil(10% số bệnh nhân train)`, lấy không hoàn lại bằng `np.random.default_rng(2026)` trên danh sách bệnh nhân xuất hiện đầu. Inner-train là phần bù validation; thứ tự ECG vẫn giữ nguyên.

| Fold 1 | ECG | Bệnh nhân | Windows dự kiến |
|---|---:|---:|---:|
| train | 17.646 | 15.096 | 17.646 |
| inner_train | 15.876 | 13.586 | 15.876 |
| val | 1.770 | 1.510 | 1.770 |
| test | 4.153 | 3.773 | 4.153 |

Cache chỉ được tạo sau khi chọn CSV. Key gồm version, fold, split, manifest hash, sampling rate, filter order/config/scope, window length, padded length và dtype. Cache BiMa không được sử dụng. Không loại flat/saturated/PCC thấp. Lỗi đọc waveform được ghi vào `cache/.../exclusions.csv` và dừng; phải sửa dữ liệu trước khi tiếp tục, không tự thay cohort test.

## 3. Thay đổi so với notebook cũ

- Bỏ continuation 3 epoch từ checkpoint fine-tune; mặc định pretrained Part17, 10 epoch, encoder LR 1e-5, decoder LR 1e-4.
- Giữ batch/GPU=2, accumulation=2, freeze encoder 2 epoch, cosine/warmup của FinetuneTrainer gốc, precision FP16. Effective batch trên 2 GPU = 8 windows.
- Loss chính xác: time=2, peak=1.5, peak_alpha=2, freq=25, diff=5, mse=3, phys=0.5, amp=0.05, amp_eps=1e-6. Notebook cũ thực tế dùng mặc định peak/mse=0.5; hai hệ số này được đặt theo yêu cầu mới, không sửa công thức.
- Physics config vẫn 0.5; **implementation gốc tự đặt effective coefficient=0 khi derive_limb_leads=True**. Không thay quy tắc này. Log cả phys raw/weighted bằng 0.
- Amplitude Loss giữ `mean(abs(log(sd_pred+eps)-log(sd_target+eps)))`, population SD, FP32, chỉ valid 4000. Không sửa flat-target behavior.
- Không tạo Teacher/EMA/predictor. Nạp riêng Student encoder và decoder, strict=True; kiểm tra namespace, missing/unexpected/shape mismatch; bỏ có chủ đích teacher và latent predictor của pretraining.
- TUNING chỉ đọc waveform inner_train/val; manifest metadata test được kiểm tra để phát hiện overlap, không dùng test signal/metric. Validation đầy đủ, không subset 1024 cũ.
- FINAL_REFIT khởi tạo mới từ pretrained; train toàn bộ train.csv với epoch chốt trước; không validation/best. Evaluation chỉ chấp nhận last.pt đã hoàn tất epoch cố định.
- Resume lưu optimizer/scheduler/scaler/RNG từng rank, epoch, next batch, thống kê epoch dở. Dừng thời gian ở optimizer boundary; đổi world size hoặc hyperparameter quan trọng bị từ chối. Bị kill đột ngột chỉ khôi phục tới checkpoint định kỳ gần nhất. Giữ cả best.pt của phiên tuning trước nếu cần historical best.
- Rank 0 ghi checkpoint atomic (`flush`, `fsync`, `os.replace`); log raw/weighted mọi loss, ETA, LR, VRAM mỗi 50 batch. Full validation chạy một lần trên rank 0 rồi broadcast, không padded distributed evaluation sampler.

Mỗi ECG là một cửa sổ liên tục. records500 mV → Butterworth order 3 zero-phase 0.5–40Hz trên 10s → resample_poly 500→400 → valid 4000 → right-pad 4096. Cache mới dùng float32 thay float16 để tránh thêm sai số lượng tử. Đây là thay đổi độ chính xác lưu trữ, không thay filter, model hoặc loss. Không zscore signal Dual.

## 4. Đánh giá

LeXT v2 EGV2 thật dùng lead indices [0,1,7]. Model chỉ nhận zscore của ba observed leads; không cần missing-target stats ở inference. LeXT dùng 100Hz/10s. Dual model dùng 400Hz/10s. Hai model vẫn khác bước tiền xử lý.

Bỏ 96 mẫu padding cuối dự đoán Dual, rồi `resample_poly(1,4)` trên cả 10s, tạo grid 1000 mẫu. Reference chung lấy records100 mV bằng logic loader gốc; không thay reference theo model. Một manifest/order dùng cho hai model; lỗi dữ liệu dừng cả cặp.

- A_MORPHOLOGY (primary): PCC từng ECG/lead; standardized MAE/RMSE chuẩn hóa prediction và reference độc lập **chỉ trong metric**.
- B_DEPLOYABLE_MV: chỉ ECG Dual có mV output không cần target stats.
- RETROSPECTIVE_TARGET_SCALED: tùy chọn riêng cho LeXT, denormalize bằng target mean/std sau inference; không trộn hoặc lấy amplitude delta với deployable Dual.
- Primary group precordial_5; secondary all_9_missing và all_12_leads.
- MAE/RMSE mV, peak-to-peak ratio, absolute ratio error, RMS ratio, uncentered-energy PRD/SNR được tính riêng từng record/lead. Zero denominator, constant signals và nonfinite metric được ghi NaN kèm `undefined_metrics.csv`, không zero-fill hoặc loại ECG khỏi cohort.
- Summary phân biệt mean per-record, pooled median ECG×lead, equal-lead macro, equal-patient mean. CI dùng 5000 patient-cluster draws seed2026 cho equal-patient mean của từng metric và pooled median PCC. Delta chỉ trong cùng protocol, paired cùng patient draws. Khi không xác định, count/defined_replicates được lưu; paired mean delta dùng bệnh nhân có cả hai giá trị.
- Parameter count, inference time có warmup, peak GPU memory ở `resources.csv`. Inference FP32 cho cả hai; thời gian bao gồm forward/transfer/CPU output, không gồm disk/cache.

Kết quả runtime: config.json, history.json, train_records.csv, val_records.csv (TUNING), test_records.csv (sau explicit evaluation), exclusions.csv, per_record_lead_metrics.csv, per_lead_summary.csv, summary.csv/json, bootstrap_ci.csv, comparison_table.csv, environment.json, resources.csv, evaluation_provenance.json, predictions_100hz.npz và checkpoints/best.pt + last.pt (FINAL_REFIT chỉ last.pt). Không tạo file kết quả trước khi thực sự chạy. ZIP reports không chứa checkpoint để tránh nhân đôi dung lượng.

## 5. Kiểm thử đã chạy

- 9 unit tests: split gốc + phần dư, toàn bộ 5 manifest thật, patient leakage, amplitude gradient/weighted gradient, padding, alignment/resampling, independence normalization/preprocessing, metrics/undefined values, paired bootstrap, strict prefix loading và từ chối sai Part.
- 1 integration test resume trên model nhỏ: ngắt ở optimizer boundary giữa epoch, resume; model weights, AdamW state, scheduler, global step và history trùng **bit-for-bit** với chạy liên tục.
- 2 tiến trình DDP CPU/gloo thật: aggregation loss có sample weights đúng khi local batch count khác nhau. Sandbox chặn socket localhost; kiểm thử được chạy ngoài sandbox sau approval.
- Smoke CPU với ECG PTB-XL thật ecg_id=4081 và checkpoint pretrain cục bộ **chỉ để kiểm tra cấu trúc**, không training/optimizer step: strict load 67.861.945 parameters, missing/unexpected/shape mismatch rỗng; full Student+Decoder forward/backward hữu hạn; amplitude gradient khác 0, padding gradient bằng 0.
- Thay missing input leads, giữ I/II/V2: prediction Dual thay đổi tối đa 0; LeXT checkpoint Fold1 thay đổi tối đa 0.
- Notebook validated bằng nbformat; 12 code cells; syntax kiểm tra bằng compile/AST.
- Smoke xuất các CSV/JSON báo cáo trên dữ liệu tổng hợp (50 bootstrap draws để kiểm tra chức năng); output tạm được xóa, không đưa vào kết quả thực nghiệm.

Các loss trong smoke log chỉ là chẩn đoán một batch, **không phải kết quả benchmark**.

## 6. Chưa thể xác minh

- Part17: local best.pt metadata CODE15/data-00 epoch9 step40466; local last.pt ghi Part06 epoch5 step22459. Không dùng chúng làm Part17. Link continuation cũ không được tái sử dụng. Nếu checkpoint đúng thiếu Part17 metadata, cần SHA256 đã xác minh kèm mô tả nguồn; tên file Part17 không đủ.
- Không có author split manifest, không chứng minh checkpoint LeXT đã train chính xác cohort vừa export.
- Chưa chạy DDP/NCCL/FP16 trên T4×2, chưa xây toàn bộ cache Fold1 và chưa chạy fine-tuning/refit/evaluation toàn bộ test.
- Reproducibility bitwise trên CUDA khác version/hardware chưa được bảo đảm; environment và source hashes được lưu.

## 7. Kaggle từ đầu

1. Upload notebook mới; bật Internet và T4×2. Attach PTB-XL đầy đủ records100 + records500, `lext_splits.zip`, checkpoint pretrained Part17 và checkpoint EGV2/leXT-netv2/fold1.pth (nếu clone không kèm).
2. Cell 1: sửa DATA_ROOT, SPLITS_ZIP, CHECKPOINT_INPUT hoặc PART17_DRIVE_URL, thông tin SHA256/provenance; chọn TUNING. Không dùng old fine-tuned checkpoint.
3. Chạy cells 2–8: clone pinned revisions, khôi phục snapshot hash-verified, kiểm tra manifest/checkpoint, config và smoke backward. Mọi đường lưu ở /kaggle/working.
4. Cell 9 train; cells 10/12 xem validation và lưu Kaggle Output. Nếu bị giới hạn thời gian, đưa last.pt vào phiên mới và đặt RESUME_CHECKPOINT; giữ nguyên total EPOCHS và config.
5. Chốt cấu hình/epoch bằng val. Chạy một phiên mới PHASE="FINAL_REFIT", RESUME_CHECKPOINT="", pretrained Part17 ban đầu; output /kaggle/working/results/fold1.
6. Sau khi hoàn tất fixed epochs, bật RUN_FINAL_TEST=True trong cấu hình, dùng cell 11 với last.pt; không cần retrain bằng cell 9 nếu chỉ thực hiện evaluation trong cùng phiên. RETROSPECTIVE mặc định False. Cell 12 tạo reports ZIP và link checkpoint riêng.
7. Fold khác: đổi FOLD 1..5, dùng đúng fold*.pth EGV2 tương ứng, output riêng; không ensemble.

Local entry points (cần Python có torch/wfdb/scipy/pandas/skimage/openpyxl):

```bash
python scripts/export_lext_splits.py --records100 /path/to/PTB-XL/records100 --output lext_splits_new
PYTHONPATH=/path/to/ECG_Dual/src torchrun --standalone --nproc_per_node=2 --module finetune.run_lext --lext-root /path/to/LeXT_Net --config /path/to/config.json
python scripts/check_data_leakage.py --splits lext_splits --lext-checkpoint results/weights/ptbxl/EGV2/leXT-netv2/fold1.pth
python scripts/evaluate_lext_comparison.py --dual-root ../3to12lead_ecg --config /path/to/config.json --checkpoint /path/to/results/fold1/checkpoints/last.pt
```
