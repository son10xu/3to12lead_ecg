# Audit biên độ 3to12lead_ecg

> Cập nhật 2026-12-20: theo yêu cầu mới, đã bật lại tích hợp amplitude loss bằng
> `LogStdAmplitudeLoss`: mean absolute log ratio của population SD, epsilon cộng
> sau SD đúng công thức yêu cầu. Notebook Kaggle mặc định `lambda_amp=0.05`,
> `amp_eps=1e-6` mV; config source mặc định 0 để tương thích baseline cũ.
> Các đoạn bên dưới nói “không amplitude loss” mô tả trạng thái audit 2026-12-19.
> Module CenteredRMSAmplitudeLoss cũ vẫn là thử nghiệm riêng, không dùng trong
> training. Notebook có phân tích công thức và kế hoạch so sánh validation.
> Đã qua 16 unit tests và kiểm tra cú pháp/source nhúng notebook; chưa chạy
> fine-tune Kaggle hoặc đo cải thiện chất lượng, môi trường hiện tại không có CUDA.

Ngày kiểm tra: 2026-12-19. Phạm vi: các đường chạy hoạt động trong `src/dataset`,
`src/model`, `src/train`, `src/finetune`, các script evaluation ở root, pipeline
phân loại `finetune_ptbxl`, và notebook Kaggle (kể cả cell nhúng source).
Không chỉnh waveform/metric để đạt mục tiêu, không fit Chapman, không chạy training dài.

## 1. Kết luận đã xác minh

**Không tìm thấy lỗi scale, per-lead z-score hoặc denormalization trong đường
Chapman 5 giây đang tạo kết quả 0.821731.** Đây là thiếu biên độ thực của output
so với target đã lọc, không phải suy luận từ việc so sánh CODE-15 và Chapman.
RMS Ratio và SD Ratio cũng xấp xỉ 0.822. Không có bằng chứng rằng một phép đổi
đơn vị hay sửa inference đơn giản sẽ khôi phục biên độ; không áp dụng gain 1/0.82.

**Checkpoint Epoch 9 chọn theo median PCC của 9 missing leads, không theo
biên độ hay 5 chest leads.** PCC bất biến với gain dương (ngoại trừ epsilon số học);
4 limb leads gần hoàn hảo do công thức sinh lý làm median của nhóm 9 ít phản ánh
chất lượng 5 chest leads hơn. Đây là điểm không phù hợp giữa tiêu chí chọn model
và mục tiêu biên độ, không phải bằng chứng duy nhất giải thích under-amplitude.

**Có khác biệt padding/protocol thật giữa pretrain và fine-tune:** pretraining
không loại padding từng record khỏi waveform losses và metrics; fine-tune 5 giây
loại đúng `[2000:4096]` khỏi loss/metrics, nhưng không loại khỏi encoder/decoder.
Không thay cơ chế padding/normalization bên trong model đã train: thay như vậy
là thay phân phối feature, không phải phép sửa scale có thể chứng minh đúng.

**Có đường inference PTB-XL cũ dùng sai protocol nếu đưa checkpoint 5 giây vào.**
`test_finetune_inference.py` và entrypoint generic `finetune.run_finetune` dùng
resample → crop → filter bậc 4, khác filter bậc 3 ở 500 Hz → windows → resample.
Đã thêm fail-fast yêu cầu `finetune.bima_protocol`. Đường Chapman hiện tại vốn
đúng nên không tạo một biến thể C “corrected” giả. C được ghi `not applicable`.

**Provenance chưa đủ:** fine-tuned `best.pt` xác nhận epoch 9, step 39172.
`checkpoints/code15_full_ddp/best.pt` hiện có epoch 9, step 40466, config data-00,
17990 mẫu train và history không khớp trực tiếp số Macro PCC 0.903788 đã nêu.
Không thể chứng minh đây là Best Part 17 hoặc chính checkpoint khởi tạo fine-tune.
Đã yêu cầu đường dẫn Part 17. Kết quả A dưới đây chỉ là pretrained file hiện có;
script nhận `--pretrained` để thay đúng file và lưu toàn bộ config + SHA256.

Giả thuyết còn lại: dịch chuyển domain giữa PTB-XL và China; hồi quy trung bình/
median với thông tin thiếu từ 3 leads; cân bằng L1/MSE/peak/frequency; BatchNorm
running statistics và feature normalization; thay đổi phân bố thời lượng/padding;
phân bố biên độ và vị trí điện cực V5/V6. Chưa có ablation PTB-XL chứng minh từng
cơ chế. Không coi LayerNorm hoặc shared decoder tự động là lỗi.

## 2. Kết quả chạy thực tế, cùng cohort và protocol

Thư mục: `results/amplitude_diagnostics_479/`. Cohort đóng băng bằng
`results/chapman_finetune_002/protocol_pairs.npz`: 479 ECG, 958 windows, 4790
window–chest-lead pairs. FP16 GPU RTX 4060, batch 4, seed 42, 1000 bootstrap
replicates theo ECG. Không lấy mẫu window/lead độc lập. CI điều kiện trên cohort
sau QC, không phải patient bootstrap khi không có patient ID đáng tin cậy.

| Metric, 5 chest leads | A: pretrained hiện có, common adapter | B: fine-tuned Epoch 9 |
|---|---:|---:|
| Mean PCC | 0.814134 | 0.903223 |
| Pooled median protocol PCC | 0.893418 | 0.957259 |
| MAE (mV) | 0.087075 | 0.066721 |
| RMSE (mV) | 0.157414 | 0.113966 |
| Standardized MAE | 0.358902 | 0.260799 |
| Standardized RMSE | 0.651252 | 0.433483 |
| Mean Amp Ratio (peak-to-peak) | 1.102298 | 0.821731 |
| CI95% Amp Ratio | [1.076575, 1.128065] | [0.808126, 0.836582] |
| RMS Ratio, uncentered | 1.066113 | 0.821965 |
| SD Ratio, centered RMS | 1.064850 | 0.821868 |
| Mean absolute Amp Ratio error | 0.317483 | 0.252707 |
| Tỷ lệ Amp Ratio < 1 | 44.363% | 80.647% |
| PRD (%) | 65.094701 | 43.326817 |
| Mean SNR (dB) | 4.704145 | 8.271368 |
| Signed mean bias (mV) | 0.002635 | -0.000794 |

B: V5 Amp Ratio 0.789000, CI [0.768133, 0.810933]; V6 0.743801,
CI [0.722732, 0.764033]. Median PCC CI [0.954198, 0.960300].
Sai số khoảng vài phần triệu so với lượt GPU trước phù hợp khác biệt số học chạy
FP16; không đổi công thức hoặc cohort. **Mean Amp Ratio gần 1 hơn chưa đồng nghĩa
mô hình tốt hơn:** A có sai số tuyệt đối ratio lớn hơn B dù mean ratio gần 1 hơn.
A và B dùng cùng input tensor, analytic-limb adapter, target và valid slice.
Khác biệt này là so sánh hai bộ trọng số hiện có trên một protocol, không chứng minh
nguyên nhân của chênh lệch CODE-15 → external, cũng không xác nhận chuỗi Part17 → B.

Đầu ra đầy đủ: `amplitude_diagnostics.json`, `per_window_lead_metrics.csv`,
`per_lead_summary.csv`, `amplitude_distribution.png`, `amplitude_scatter.png`,
`waveform_comparison.png`, `preprocessing_audit.md`, `cohort.npz`,
`selected_records.txt`, `exclusions.csv`. Hình waveform lấy ba cửa sổ đầu cohort
đã cố định, không chọn hình để làm đẹp model nào.

## 3. Bản đồ source và preprocessing

Các số dòng dưới đây ứng với source sau thay đổi audit; tên hàm là định danh ổn định.

| Vị trí | Hàm/đường chạy | Kết quả kiểm tra |
|---|---|---|
| `src/dataset/code15.py:23`, `:275` | `CODE15Dataset.__init__`, `preprocess` | HDF5 `(4096,12)` → transpose; 400 Hz sẵn, không resample/đổi đơn vị/z-score. Bandpass mặc định bậc 4, 0.5–40 Hz chỉ vùng nonzero, giữ vị trí padding hai đầu. Lead order I,II,III,aVR,aVL,aVF,V1…V6. Split theo patient trước chọn part. |
| `src/dataset/ptbxl.py:64` | `PTBXLDataset.__getitem__` | WFDB physical signal, reorder; µV/1000, V×1000, mV giữ nguyên; 500→400, filter bậc 4, right pad 4096. Không z-score. |
| `src/dataset/ptbxl_finetune.py:31`, `:57` | `_reorder_and_convert_to_mv`, `preprocess_ptbxl_signal` | Cùng unit/lead mapping. Generic path resample rồi crop/pad valid_length rồi filter bậc 4; không phải protocol checkpoint Epoch 9. `nan_to_num` trong generic path và cache skip lỗi có thể thay cohort; không dùng cho chẩn đoán này. |
| `src/dataset/ptbxl_finetune.py:108` | `build_ptbxl_cache` | Cache generic có float16; kiểm tra tồn tại file nhưng chưa kiểm tra đầy đủ provenance tham số. Không tái dùng cache này cho protocol 5 giây. |
| `src/finetune/bima_protocol.py:15`, `:60` | `build_protocol`, `WindowDataset` | Filter bậc 3 zero-phase tại 500 Hz trên 5000 mẫu đầu; hai windows 2500; QC SD từng lead ≥0.005 mV; resample 4/5 → float16; 2000 mẫu vào 4096 zeros. Folds1–8/9/10; val_select_1024 seed0; giữ split/selection/cache hiện có. |
| `src/dataset/chapman.py:13`, `:63` | `protocol_windows`, `__getitem__` | Khớp chính xác protocol trên; WFDB đọc `.hea/.mat`, resample sau windowing; không z-score hoặc denormalization. Dùng 10 giây đầu nếu record dài hơn. Lỗi/short/flat được ghi QC. |
| `src/model/encoder/torch_stft.py:24` | `ECGSTFT.forward` | FP32, Hann160, n_fft256, hop40, center=True, constant boundary; chia tổng Hann≈80 để khớp spectrum scaling SciPy. Tuyến tính với biên độ; không phải normalization theo data. |
| `src/model/encoder/encoder.py:131` | `encode_visible` | Chỉ CNN hóa leads visible. Lead mask không phải temporal valid mask. |
| `src/model/encoder/cnn1d.py:22`, `:50`, `:87`, `:160` | Conv/Residual/SE/CNN | BatchNorm1d, global temporal mean ở SE, LayerNorm feature dimension; có padding trong feature statistics. |
| `src/model/encoder/cnn2d.py:33`, `:62`, `:218`, `:243` | Conv/SE/CNN2D | BatchNorm2d; SE mean time+frequency, pooling frequency; LayerNorm features. Không raw waveform normalization. |
| `src/model/encoder/{fusion.py,embedding.py,transformer.py}` | fusion/embedding/attention | LayerNorm feature dimension; temporal attention không có padding mask. Không GroupNorm trên active model. |
| `src/model/decoder/decoder.py:37`, `:114`, `:121` | upsample blocks, projection, forward | Shared CNN1D residual/BN/SE, linear interpolate; Conv1d cuối tuyến tính, không tanh/sigmoid/clipping output. Crop model-internal 4121 về4096, không crop2000 bên trong model. |
| `src/finetune/model.py:97`, `:122` | `_prepare_inputs`, `forward` | Zero missing trước suy ra limb từ I,II; encoder thấy 7 leads (3 đo +4 suy ra); target chỉ dùng làm loss. Missing waveform tự dự đoán ở mV, không có amplitude restoration stage. |
| `src/model/ssl/pretrain_model.py:33`, `teacher.py:32` | pretrain forward, EMA update | Teacher xem ECG đầy đủ để tạo supervised latent target; Student chỉ visible. EMA parameters + copy BN buffers, Teacher eval; không Teacher ở fine-tune/inference. |
| `src/model/loss/total_loss.py:50` | pretrain loss | Time L1 + real/imag STFT L1 + latent MSE + diff L1 + waveform MSE + optional physics. Không per-record temporal mask. |
| `src/finetune/loss.py:25`, `:77` | peak, fine-tune loss | Slice valid trước mọi loss; peak dùng magnitude target chỉ trong supervised loss; amplitude bổ sung cũng chỉ valid/missing chest. |
| `src/finetune/evaluator.py:63` | `compute_metrics` | Amp Ratio = PTP(pred)/PTP(target), threshold target PTP>1e-8. Mean/SD của PCC, PRD, error dùng dữ liệu đã slice bởi caller. |
| `src/train/pretrain.py:1373`, `:1452`; `src/train/evaluator.py:473` | pretrain evaluation | valid_length=4096, không loại padding CODE theo record. Không được so trực tiếp với metrics2000 trên Chapman. |
| `src/finetune/bima_protocol.py:93` | `ProtocolEvaluator.evaluate` | Slice2000, affine bằng mean/SD target chỉ để tính metric; old keys median PCC/standardized errors giữ nguyên. Thêm `raw_metrics` để theo dõi amplitude trên validation. |
| `finetune_ptbxl/` | classification pipeline | Đây là classifier đa nhãn riêng; sigmoid ở head phân loại, không phải output waveform của checkpoint reconstruction đang kiểm tra. |
| `src/ecg_stft.py`, `src/model/encoder/stft.py`, `src/model/loss/backup/` | utility/backup | SciPy STFT/ISTFT và loss backup không phải đường reconstruction đang chạy. Không lấy activation/loss trong backup để mô tả checkpoint hiện tại. |

CODE HDF5 không có trong workspace để xác minh unit/gain gốc từng part. Loader
**giả định giá trị lưu đã ở thang vật lý mong muốn**, không đọc unit metadata.
Không có cơ sở tự thêm hệ số10/1000. Tài liệu CODE-15 xác nhận shape, thứ tự lead
và400Hz; cần file/manifests nguồn thật để xác minh lịch sử scaling của bản đã train.
Nguồn: [CODE-15 release](https://zenodo.org/records/4916206).

Notebook `notebooks/Kaggle_Finetune_3to12_DDP2_Drive.ipynb` trước đây nhúng
trainer/protocol cũ. Notebook đã được cập nhật: cell8 đồng bộ10module fine-tune
hiện tại, kiểm tra không có amplitude loss và ghi SHA256 source; upload Kaggle
mặc định tắt. Mặc định continuation Epoch9 trong3epoch, giữ loss/hệ số gốc;
có lựa chọn pretrained và resume. Các lệnh bên dưới chỉ lưu checkpoint cục bộ.

## 4. Padding: tác động chính xác và giới hạn kết luận

Với n=2000, L=4096, a=n/L=0.48828125, zero-pad raw waveform:

- mean padded = a × mean valid.
- uncentered RMS padded = sqrt(a) × RMS valid = 0.698771 × RMS valid.
- variance padded = a×variance valid + a(1−a)×mean_valid².
- Peak-to-peak có thể thay đổi khi thêm zero nếu waveform chỉ nằm một phía zero.
  Không áp dụng những hệ số này để sửa output: metric đang tính trên valid samples.

| Nơi tính | Padding excluded? | Hệ quả |
|---|---|---|
| QC protocol SD | Có, trước pad | Không bị giảm SD vì zeros4096. |
| Input normalization/denormalization | Không tồn tại | Không có bug mean/SD raw input bị kéo xuống để scale model. |
| Encoder STFT | Không | Nhiều zero frames và boundary quanh mẫu2000; model đã train với cách này. |
| CNN BatchNorm, SE, decoder | Không | Training BN dùng batch/time(/freq), eval dùng running stats; SE vẫn pool cả time. |
| Feature LayerNorm | Theo feature, không theo toàn thời gian | Không trực tiếp lấy raw SD4096, nhưng feature/attention chịu ảnh hưởng padded tokens. |
| Temporal attention | Không | Tokens padded vẫn tham gia qua embedding/attention. |
| CODE pretrain losses/latent | Không | MSE/L1 có padding zero-target, diff/STFT có boundary; không sửa lại lịch sử checkpoint hoặc pretrain lại. |
| CODE pretrain metrics | Không loại per-record | Mean/RMSE/PCC có thể bị ảnh hưởng; AmpRatio cũng có thể có extrema của prediction ở padding. |
| Fine-tune time/peak/MSE/diff/physics/amp | Có | Slice trước loss. Frequency loss STFT chỉ đoạn valid, vẫn có boundary padding riêng của STFT như định nghĩa. |
| PTBXL protocol và Chapman metrics | Có | Mean/std/RMS/error chỉ2000. Tests thay padding bằng±999 vẫn giữ metric/loss. |

Không được suy ra “0.82 do padding” chỉ vì hệ số RMS padded≈0.699: đó không phải
ratio đang đo. Thử đổi temporal mask, BN hoặc padding alignment phải là thí nghiệm
riêng có train/validation PTB-XL, không phải patch inference tùy tiện.

## 5. Leakage và định nghĩa metric

Đã kiểm tra runtime: cùng I,II,V2, thay toàn bộ 9 missing signals bằng17mV;
output trước/sau **bitwise identical** cho A và B. Checkpoint loader strict chỉ
Student encoder+decoder; không nạp Teacher/predictor vào inference. Analytic
III/aVR/aVL/aVF chỉ dùng I,II. Không fit gain, không oracle denormalization.
Mean/SD target trong `ProtocolEvaluator` và `amplitude_metrics` chỉ tính **sau**
forward để đo sai số. Không đưa chúng quay lại model hoặc phục hồi biên độ.

QC dùng SD của đủ12 leads để chọn cohort có target đo được: cần công khai vì
đây là lựa chọn cohort dựa trên ground truth, không phải inference scaling.
Không thay QC trên Chapman để tối ưu kết quả. Bootstrap giữ mọi cửa sổ của cùng
ECG chung cluster. Không chứng minh patient independence của China chỉ từ record ID.

Các metric cũ (`pearson`, `mae`, `rmse`, `diff_mae`, `amplitude_ratio`, `prd`) gọi
thẳng evaluator FP32 cũ. Median thêm tên riêng `pooled_median_pcc`.
`protocol_pcc`/`pooled_median_protocol_pcc` giữ epsilon/cách tính float64 của
protocol cũ; không âm thầm thay nó bằng PCC FP32.

Metric mới: RMS Ratio uncentered; SD Ratio population SD; Peak-to-Peak Ratio là
alias rõ ràng của AmpRatio cũ; absolute error=|ratio−1|; signed bias=mean(pred−target)
mV, không phải gain bias. Standardized MAE/RMSE = error mV / SD(target), chỉ evaluation.
SNR=20log10(RMS(target)/RMSE), tương đương10log10(sum target²/sum error²).
Perfect signal có+inf được đếm riêng; CI/mean SNR dùng finite pairs, JSON dùng null
khi không xác định. Diff MAE không nhân400Hz. Tỷ lệ ratio<1 nằm[0,1], không phải%.

## 6. Loss trước/sau và nhu cầu fine-tuning

Pretrain active: `λt L1 + λf L_STFT(real,imag) + λlatent Llatent_MSE + λd Ldiff
+ λm LMSE + λphys·warmup Lphys`. Checkpoint pretrained hiện có lưu hệ số
1,5,0.1,5,2 cho năm term đầu; lambda_phys không có trong metadata cũ nên không
khẳng định lịch sử term này chỉ từ default source hiện tại.

Fine-tune Epoch9 (mV, valid2000, 5 chest missing):

`L_existing = 2 L_time + 0.5 L_peak + 25 L_freq + 5 L_diff + 0.5 L_mse + 0 L_phys`.

`L_peak`: w=1+2·min(|target|/max(mean|target|,1e-4),6), chia w cho mean(w),
rồi mean(w·|pred−target|). Physics bị tắt vì derive_limb_leads=True; nếu False thì
hệ số0.5 cho residual Einthoven/Goldberger. Không latent loss khi không Teacher.

Theo yêu cầu cập nhật của người dùng, fine-tuning **giữ nguyên toàn bộ loss và
hệ số gốc**. `src/finetune/loss.py` đã trở lại đúng nội dung baseline trong Git.
Không có amplitude loss trong hàm loss, config, CLI hoặc trainer logging.
Không có latent consistency loss khi không có Teacher. Khi derive_limb_leads=True,
physics loss vẫn tự tắt như code gốc; không thay đổi công thức hay miền tín hiệu.

Module `src/finetune/amplitude.py` chỉ được giữ như mã thử nghiệm độc lập từ lần
audit trước, không được pipeline fine-tuning import hoặc gọi. Các test riêng của
module này không có nghĩa amplitude loss đang được dùng để train. Config thử nghiệm
cũ có lambda_amp khác0 bị từ chối thay vì âm thầm chạy baseline dưới tên ablation.

Chưa có inference-only correction đáng tin cậy. Không tự chạy continuation hoặc
thay đổi loss để tối ưu biên độ. Các kết quả chẩn đoán và kết luận về uncertainty
ở trên vẫn giữ nguyên.

## 7. Linux evaluation và Kaggle continuation giữ loss gốc

Tái lập cohort hiện tại; thay đường pretrained bằng đúng Part17 khi đã xác minh:

```bash
.venv/bin/python diagnose_amplitude.py \
  --pretrained checkpoints/code15_full_ddp/best.pt \
  --finetuned checkpoints/finetune_ptbxl/best.pt \
  --reference-pairs results/chapman_finetune_002/protocol_pairs.npz \
  --device cuda --precision fp16 --batch-size 4 --bootstrap 1000
```

Không có cohort cũ: bỏ `--reference-pairs`, dùng `--samples 500 --seed 42`, hoặc
`--records-file selected_records.txt`. Thêm `--include-native-pretrained` để
kiểm tra encoder pretrained chỉ thấy3leads; vẫn là common protocol5giây, không
phải native CODE15 preprocessing. Không thay input scaling để tăng metric.

Script `prepare_amplitude_ablation.py` được giữ tên để tránh mất entrypoint, nhưng
hiện **chỉ tạo một baseline continuation config**, không còn bốn nhánh amplitude
loss. Kế thừa các hệ số loss và tiêu chí chọn checkpoint từ Epoch9. Chỉ tạo config,
không tự train. Đường dẫn Kaggle dưới đây cần thay theo mount thực tế:

```bash
python prepare_amplitude_ablation.py \
  --checkpoint /kaggle/input/epoch9-checkpoint/best.pt \
  --data-root /kaggle/input/ptbxl/ptb-xl-root \
  --cache-dir /kaggle/working/ptbxl_protocol_5s_v1 \
  --output-root /kaggle/working/amplitude_runs \
  --config-dir /kaggle/working/continuation_configs --epochs 3

PYTHONPATH=src python -m finetune.bima_protocol \
  --config /kaggle/working/continuation_configs/baseline.json
```

Giữ nguyên cache protocol, folds1–8/9/10 và val_select_1024.npy. Không dùng cache
generic ptbxl_cache_400hz_bp40. Continuation tùy chọn: optimizer mới AdamW,
constant encoder LR1e-6, decoder LR5e-6, không freeze/warmup, seed gốc, FP16,
batch2×accum2; không dùng --resume. Checkpoint lưu local vào experiment riêng,
không upload. skip_final_test=True giữ test ngoài vòng theo dõi validation.
Nếu dùng notebook, dùng bản cập nhật có source snapshot đồng bộ và upload mặc định tắt.

## 8. Kế hoạch hiện tại

| Nhánh | Init | Epochs | Loss | Trạng thái |
|---|---|---:|---|---|
| Reference | Epoch9 | 0 | Không training | Đã đánh giá |
| Continuation tùy chọn | Epoch9 | 2–3 | Giữ nguyên loss/hệ số gốc | Chỉ có script tạo config, chưa train |

Kế hoạch lambda_amp 0/0.01/0.05/0.1 trước đó đã được hủy theo yêu cầu cập nhật.
Tiếp tục dùng amplitude/RMS/SD metrics để chẩn đoán, không đưa chúng vào training
objective. Không tune hay fit calibration trên Chapman.

## 9. So sánh công bằng với BiMa-SR và LeXT-Net

Không gọi đây là tái lập nguyên bản hoặc bảng xếp hạng vượt trội. Khác nhau ở
pretraining CODE15, capacity~67.9M, 400Hz vs grid gốc của baseline, cửa sổ/thời lượng,
normalization và error units, predicted-only vs all12, analytic limb derivation,
split/patient QC, validation subset, model selection và cohort external.

BiMa-SR mô tả backbone500Hz, targets z-scored, chọn pooled median PCC và reported
errors theo normalized target. Model này học trực tiếp mV; standardized error sau
inference không biến nó thành cùng training objective. Cần rerun baseline cùng
cohort, inputs và định nghĩa metrics; không dùng missing-target mean/SD để biến
normalized prediction thành mV trong kết quả chính. Nguồn:
[BiMa-ECGSR Methods](https://arxiv.cnoctave.top/pdf/2611.23345#page=14).

LeXT-Net báo cáo nhiều target scopes, gồm mAll12; bản paper cũng nhấn mạnh khác
protocol giữa nghiên cứu. Không so trực tiếp mean/mAll PCC với pooled median trên
5 chest leads ở đây. Nguồn:
[LeXT-Net comparative evaluation](https://www.nature.com/articles/s41598-026-78943-y_reference.pdf#page=22).
Chưa xác minh toàn bộ preprocessing của release LeXT-Net từ full text/code khả dụng;
không khẳng định có/không leakage trong paper đó chỉ từ tên normalization.

Cohort local45152 records thuộc release China lớn hơn tập Chapman nhỏ thường được
nhắc tới; báo đúng tên release và số QC, không gọi ngầm toàn bộ là cùng cohort với
mọi benchmark Chapman-Shaoxing/Ningbo. Bootstrap ECG không thay thế kiểm tra overlap
bệnh nhân hoặc provenance giữa dữ liệu pretrain/fine-tune/external.

## 10. Lịch sử audit và xác minh

Thêm `diagnose_amplitude.py`, `prepare_amplitude_ablation.py`,
`src/finetune/amplitude.py`, `src/finetune/amplitude_metrics.py`,
`src/test/test_amplitude.py`, `src/test/smoke_amplitude_gpu.py`, báo cáo này.
Sửa `src/finetune/config.py`, `loss.py`, `run_finetune.py`, `trainer.py` (chỉ thêm
amp vào loss logging, giữ chỉnh sửa có sẵn của người dùng), `bima_protocol.py`
(thêm raw validation diagnostics, không đổi metric cũ), `test_finetune_inference.py`
(chặn5giây dùng generic path). Không sửa trọng số, kiến trúc, waveform, split,
pretrain objective lịch sử, hoặc CODE15/Chapman preprocessing.

Tests: unit amplitude+Chapman (13 tests); known gain/offset, units/order, STFT
linearity, baseline bitwise loss+gradient, valid/missing mask, near-flat/NaN,
AMP dtype, clustered CI, legacy metrics và raw protocol evaluation. Strict-load
hai checkpoint thật và test leakage thành công. Diagnostic smoke6ECG và full
479ECG đều hoàn thành. Một bước FP16 forward/backward/AdamW trên tín hiệu **tổng hợp**,
không dùng bệnh nhân/Chapman để fit, thành công; gradient finite, peak allocated
1517MiB, không ghi checkpoint. Không chạy fine-tune dài; hiệu quả amplitude loss
trên PTBXL/external vẫn chưa biết.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m unittest \
  src.test.test_amplitude src.test.test_chapman -v
.venv/bin/python -m src.test.smoke_amplitude_gpu
```

Cập nhật theo yêu cầu giữ loss gốc: đã bỏ tích hợp amplitude loss, khôi phục
`src/finetune/loss.py` đúng baseline, bỏ lambda_amp khỏi config/CLI/logging;
script GPU smoke hiện dùng loss gốc. Các kết quả smoke amplitude-loss được nhắc
ở lịch sử trên thuộc lần audit trước, không mô tả pipeline training hiện hành.
Unit tests hiện bổ sung kiểm tra API không nhận lambda_amp và loss/gradient gốc.
