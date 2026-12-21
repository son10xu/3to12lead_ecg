# ECG Dual AmpPhase — PTB-XL Fold 1

Mở ECG_Dual_AmpPhase_10s_B4.ipynb trong phiên Kaggle mới, bật Internet và T4 ×2, cấu hình nguồn dữ liệu trước khi chọn Run All. Notebook chứa sẵn mã nguồn, không cần tải ZIP lên Kaggle. Điền PTBXL_DRIVE_ID, SPLITS_DRIVE_ID và PART17_DRIVE_ID ở cell 1 hoặc sử dụng Kaggle Inputs. Không commit ID cá nhân. Nếu Drive hết hạn mức, dùng các biến Input ở cell 1.

## Cấu hình
- Fine-tune từ Student encoder và decoder Part 17. Hai head mới khởi tạo ngẫu nhiên. Không resume từ bản baseline. Chỉ resume last.pt của cùng cấu hình AmpPhase.
- I, II, V2 → 7 lead khả dụng → 5 lead cần học theo thứ tự V1, V3, V4, V5, V6. Một ECG dài 10 giây ở 400 Hz, thêm 96 mẫu đệm bên phải.
- 10 epoch, 4 ECG/GPU, 2 GPU, tích lũy 1 bước. Trong 2 epoch đầu encoder đóng băng, decoder và head dùng cùng nhóm AdamW. Từ epoch 3 cập nhật cả backbone.
- Cell 1 dùng AUX_WEIGHTS. Loss cũ vẫn giữ nguyên, kể cả output amplitude và STFT. Các trọng số mới là giá trị thử nghiệm.
- aux_amp 0.10 giám sát log STD, RMS và peak-to-peak từ CNN1D. aux_mag 0.05 và aux_phase 0.05 giám sát phổ phức của CNN2D với FFT 256, cửa sổ 160, hop 40. Pha dùng 1 − cosine có trọng số biên độ target. pcc_loss 0.50 áp dụng lên waveform ở 400 Hz. Loss dùng 4000 mẫu hợp lệ. Head phụ không chạy khi model.eval().
- Chọn best.pt theo validation PCC 100 Hz. Cell 10B mặc định đánh giá ECG Dual trên test sau khi TUNING hoàn tất. Khi so sánh nhiều cấu hình, đặt AUTO_TEST=False trước Run All và chỉ dùng validation để chọn. Cell 11 giữ riêng cho FINAL_REFIT và so sánh LeXT.
- Báo cáo trong /kaggle/working/dual_amp_phase_b4/tuning/results/fold1 và file fold1_amp_phase_best_test.zip. Chạy phiên sạch cho mỗi thí nghiệm.

## Sửa mã
- dual/src/finetune/amp_phase.py triển khai hai head và loss.
- dual/src/model/encoder/encoder.py trả đặc trưng trước fusion. dual/src/finetune/model.py và trainer.py nối head vào forward và optimizer.
- lext/ecg_comparison/dual.py cấu hình và nạp checkpoint. lext/tests/test_lext_amp_phase.py kiểm tra pha, gradient, freeze và inference.
- Chạy python build_notebook.py trong thư mục này sau khi sửa file Python để đồng bộ source nhúng. Giữ notebook hiện có làm mẫu.
