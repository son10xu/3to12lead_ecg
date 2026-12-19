# PhysioDual-Recon — 3-to-12-lead ECG reconstruction

**Kaggle:** Xem [hướng dẫn fine-tune 3 → 12 leads](KAGGLE.md) cho pipeline hiện tại trong `src/finetune`. Các đường dẫn `recon/` và `scripts/` trong phần mô tả cũ bên dưới không có trong checkout này.

Research implementation based on the *user-provided* original PhysioDual source and 12-lead SSL student checkpoint `last.pt`. **No reconstruction training results are claimed.**

## Architecture

Observed leads: **I, II, V2**. Predict **V1, V3, V4, V5, V6**. Other limb leads are derived algebraically, and measured leads copied exactly. Input/target units are **mV** (same as original preprocessing).

- Identity lead placement + residual `Conv1d(3,12,1)` adapter (initialized to zero).
- Original pretrained `DualEncoder` CNN1D/CNN2D/STFT/gated fusion, uses `encoder(...)["local"]`.
- Three residual temporal convolution decoder blocks (350→700→1400→2800 for 2800-sample input).
- Frozen encoder warm-up; then full encoder fine-tuning, with trainable adapter and decoder throughout. Encoder learning rate: `--lr-encoder 1e-4`; adapter/decoder: `--lr-head 3e-4`.
- MAE + multiresolution log-magnitude STFT + derivative loss on **only five predicted leads**.
- Optional feature KD to a **frozen, pretrained 12-lead teacher**, loss weighted by temporal validity mask; use `--kd-weight 0.05` only for KD experiments.

## Source layout

- `recon/model.py`, `recon/loss.py`: reconstruction architecture and losses.
- `recon/data.py`, `recon/metrics.py`: dataset loading and evaluation.
- `recon/training.py`, `recon/checkpoint.py`: training phases and pretrained weights.
- `scripts/train_recon.py`: training CLI; `scripts/smoke_test.py`: quick checks.
- `src/physiodual/`: original PhysioDual implementation.

## Setup

Python 3.10+, PyTorch, numpy, scipy, pandas, wfdb, scikit-learn. Install according to original source requirements, including `wfdb`. The code imports original PhysioDual files from `src/` and does not modify them.

```bash
pip install torch numpy scipy pandas wfdb scikit-learn
```

## Training (PTB-XL)

Download/extract the official PTB-XL dataset so `ptbxl_database.csv`, `scp_statements.csv`, `records500/` are present under the same root. Patient-aware official folds 1–8 train, 9 validation, 10 test are used. Files are loaded from `records500/` because the SSL checkpoint uses **400 Hz**, and the original dataset's WFDB loader resamples 500 Hz → 400 Hz and center-crops to **2800 samples/7 s**. No per-record amplitude normalization is applied.

```bash
python scripts/train_recon.py \
  --pretrained /path/to/last.pt \
  --ptbxl-root /path/to/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 \
  --out runs/recon_base --batch-size 8 --warmup-epochs 10 --finetune-epochs 30
```

For KD ablation, train another model using `--kd-weight 0.05`. To test frozen-only baseline use `--finetune-epochs 0`. For debugging only, supply `--max-train-batches 1 --max-eval-batches 1`.

Saved artifacts: `warmup_best.pt`, `finetune_best.pt` (when applicable), `run_config.json`, `test_metrics.json` with per-lead MAE/RMSE, Pearson correlation, R², PRD. MAE/RMSE in **mV**, multiply by 1000 for µV. Test data is read only after validation-based training selection.

**Cautions:** Original checkpoint training on CODE-15% must be disclosed. Do not compare metrics across datasets/protocols as matched baselines. For fair paper ablations fix data/splits/decoder/seeds and run scratch, frozen, full fine-tune, and KD variants. The decoder currently uses interpolation without original high-resolution raw skips, and early/late STFT alignment has invalid-support positions; consider ablation with raw skip connections and boundary-aware decoding. The optional KD is a hypothesis, not proven to help.

## Security

The user checkpoint contains NumPy RNG state. `recon.checkpoint.load_ssl` uses `weights_only=True` plus narrow NumPy safe-global allowlisting. Never change to unrestricted `weights_only=False` for unknown sources.

## Smoke test

```bash
python scripts/smoke_test.py --pretrained /path/to/last.pt
```

## Optional LoRA fine-tuning

Add `--finetune-mode lora --lora-rank 8 --lora-alpha 16` to the training command.
`--finetune-epochs` controls the LoRA phase length and `--lr-encoder` its learning rate.
Warm-up remains unchanged. Raw/spectral convolution weights are frozen; low-rank updates,
fusion/filter (or projection), input adapter and decoder are trained.
The default `--finetune-mode full` keeps full encoder fine-tuning.
Use a separate output directory, such as `--out runs/recon_lora`.
LoRA checkpoints are saved as `lora_best.pt` with rank/alpha metadata.
Load for inference with `recon.checkpoint.load_reconstruction(path, device='cpu')`.
# 3to12lead_ecg
