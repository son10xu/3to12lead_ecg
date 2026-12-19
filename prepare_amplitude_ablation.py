"""Write a continuation config preserving the original losses; does NOT train."""
import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from finetune.config import FinetuneConfig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--cache-dir', required=True, help='Original PTBXL 5 s protocol cache, including val_select_1024.npy')
    p.add_argument('--output-root', default='/kaggle/working/amplitude_runs')
    p.add_argument('--config-dir', type=Path, default=Path('configs/amplitude_ablation'))
    p.add_argument('--epochs', type=int, choices=[2, 3], default=3)
    args = p.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('epoch') != 9:
        raise ValueError('Expected best fine-tuned epoch 9; verify provenance before continuing')
    cfg = FinetuneConfig.from_dict(checkpoint['config'])
    if (cfg.valid_start, cfg.valid_length, cfg.signal_length, cfg.sampling_rate,
            tuple(cfg.observed_leads), cfg.derive_limb_leads) != (0, 2000, 4096, 400, ('I','II','V2'), True):
        raise ValueError('Checkpoint does not match the audited protocol')
    cfg.data_root, cfg.cache_dir = args.data_root, args.cache_dir
    cfg.output_root = args.output_root
    cfg.init_checkpoint = str(args.checkpoint.resolve())
    cfg.resume, cfg.checkpoint_path = False, None  # fresh optimizer, weights-only continuation
    cfg.epochs, cfg.freeze_encoder_epochs = args.epochs, 0
    cfg.learning_rate, cfg.encoder_lr_scale = 5e-6, .2
    cfg.scheduler, cfg.min_learning_rate = 'constant', 0.0
    cfg.encoder_unfreeze_warmup_epochs, cfg.warmup_ratio = 0.0, 0.0
    cfg.precision, cfg.device = 'fp16', 'auto'
    cfg.batch_size, cfg.grad_accum_steps = 2, 2
    cfg.skip_final_test = True
    # Original split and val subset come from unchanged protocol cache.
    cfg.max_train_samples = cfg.max_val_samples = cfg.max_test_samples = None
    args.config_dir.mkdir(parents=True, exist_ok=False)
    cfg.experiment_name = f'epoch9_continue_original_loss_seed{cfg.seed}'
    cfg.validate()
    if cfg.output_dir.exists():
        raise FileExistsError(f'Refusing to reuse training output: {cfg.output_dir}')
    path = args.config_dir / 'baseline.json'
    path.write_text(json.dumps(cfg.to_dict(), indent=2))
    print(f'PYTHONPATH=src python -m finetune.bima_protocol --config {path}')
    print('Config only. Original loss terms, weights and checkpoint selection criterion preserved.')


if __name__ == '__main__':
    main()
