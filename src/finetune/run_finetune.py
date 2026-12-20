import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train.distributed import (
    setup_distributed,
    cleanup_distributed,
    is_main_process,
    barrier,
    get_world_size,
)
from dataset.ptbxl_finetune import PTBXL400Dataset, build_ptbxl_cache
from .config import FinetuneConfig
from .loss import ECGFinetuneLoss
from .model import ECGFinetune3to12Model
from .evaluator import FinetuneEvaluator
from .trainer import FinetuneTrainer


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune & Ablate Student-only 3-to-12 Lead ECG on PTB-XL")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--output-root", type=str, default=None)
    p.add_argument("--experiment-name", type=str, default=None)
    p.add_argument("--init-checkpoint", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--freeze-encoder-epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--encoder-lr-scale", type=float, default=None)
    p.add_argument("--lambda-amp", type=float, default=None)
    p.add_argument("--amp-eps", type=float, default=None)
    p.add_argument("--lambda-peak", type=float, default=None)
    p.add_argument("--skip-final-test", action="store_true", default=None)
    p.add_argument("--peak-alpha", type=float, default=None)
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default=None)
    p.add_argument("--derive-limb-leads", dest="derive_limb_leads", action="store_true")
    p.add_argument("--no-derive-limb-leads", dest="derive_limb_leads", action="store_false")
    p.add_argument("--eval-only", action="store_true", help="Zero-shot / checkpoint evaluation on Test Fold 10 only (Ablations A0/A1)")
    p.set_defaults(derive_limb_leads=None)
    return p.parse_args()


def _limit(ds, max_samples, seed):
    if max_samples is None or max_samples >= len(ds):
        return ds
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:max_samples].tolist()
    return Subset(ds, idx)


def plot_history(history: dict, figure_dir: Path):
    train_h = history.get("train", [])
    val_h = history.get("val", [])
    if train_h:
        epochs = [r["epoch"] for r in train_h]
        fig, ax = plt.subplots(figsize=(10, 5))
        for k in ("total", "time", "peak", "diff", "mse"):
            ax.plot(epochs, [r.get(k, 0.0) for r in train_h], marker="o", label=k)
        ax.set_title("Fine-tune Training Losses (Student Only)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / "finetune_train_loss.png", dpi=160)
        plt.close(fig)

    if val_h:
        epochs = [r["epoch"] for r in val_h]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, metric in zip(axes.flat, ("mae", "rmse", "pearson", "amplitude_ratio")):
            ax.plot(epochs, [r["precordial_5"][metric] for r in val_h], marker="s", label="Precordial 5")
            ax.plot(epochs, [r["all_9_missing"][metric] for r in val_h], marker="o", linestyle="--", label="All 9 Missing")
            ax.plot(epochs, [r["all_12_leads"][metric] for r in val_h], marker="^", linestyle=":", label="All 12 Leads")
            if metric in ("pearson", "amplitude_ratio"):
                ax.axhline(1.0, linestyle=":", color="gray")
            ax.set_title(metric.upper())
            ax.set_xlabel("Epoch")
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / "finetune_val_metrics.png", dpi=160)
        plt.close(fig)


def main():
    args = parse_args()
    cfg = FinetuneConfig.load_json(args.config) if args.config else FinetuneConfig()

    for key in (
        "data_root", "cache_dir", "output_root", "experiment_name",
        "init_checkpoint", "epochs", "freeze_encoder_epochs",
        "batch_size", "learning_rate", "encoder_lr_scale",
        "lambda_amp", "amp_eps", "lambda_peak", "skip_final_test", "peak_alpha", "precision", "derive_limb_leads",
    ):
        val = getattr(args, key)
        if val is not None:
            setattr(cfg, key, val)

    if args.resume is not None:
        cfg.resume = True
        cfg.checkpoint_path = args.resume

    cfg.validate()
    if cfg.valid_length == 2000 and PTBXL400Dataset.__name__ != 'WindowDataset':
        raise ValueError('5 s checkpoint requires finetune.bima_protocol and its protocol cache; '
                         'the generic PTBXL loader uses a different filter/window order.')
    if not cfg.resume and not args.eval_only:
        if any((cfg.checkpoint_dir / name).exists() for name in ('best.pt', 'last.pt')):
            raise FileExistsError(f'Use a new experiment directory; existing checkpoints in {cfg.checkpoint_dir}')
    cfg.create_directories()
    FinetuneTrainer.set_seed(cfg.seed)

    splits_needed = ("test",) if args.eval_only else (("train", "val") if cfg.skip_final_test else ("train", "val", "test"))
    if cfg.cache_dir is not None:
        if is_main_process():
            build_ptbxl_cache(
                ptbxl_root=cfg.data_root,
                cache_dir=cfg.cache_dir,
                splits=splits_needed,
                bandpass=(cfg.bandpass_low, cfg.bandpass_high),
                valid_length=cfg.valid_length,
                signal_length=cfg.signal_length,
            )
        barrier()

    if is_main_process():
        cfg.save_json()
        print("\n===== FINETUNE CONFIGURATION (STUDENT ONLY, v3) =====")
        for k, v in cfg.to_dict().items():
            print(f"{k:30s}: {v}")

    t0 = time.perf_counter()
    bp = (cfg.bandpass_low, cfg.bandpass_high)

    model = ECGFinetune3to12Model(
        num_leads=cfg.num_leads,
        signal_length=cfg.signal_length,
        dim=cfg.dim,
        observed_leads=cfg.observed_leads,
        derive_limb_leads=cfg.derive_limb_leads,
    )

    if cfg.init_checkpoint is not None and not cfg.resume:
        model.load_pretrained(cfg.init_checkpoint)

    test_ds = None
    if args.eval_only or not cfg.skip_final_test:
        test_ds = _limit(
            PTBXL400Dataset(cfg.data_root, "test", cfg.cache_dir, cfg.valid_length, cfg.signal_length, bp),
            cfg.max_test_samples, cfg.seed + 2,
        )
        test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)

    # Zero-shot / Eval-only mode (for Ablation A0 & A1 on PTB-XL Fold 10)
    if args.eval_only:
        if not is_main_process():
            return
        model = model.to(cfg.torch_device).eval()
        print(f"\n===== EVAL-ONLY MODE (PTB-XL TEST FOLD 10 | N={len(test_ds)}) =====")
        test_evaluator = FinetuneEvaluator(cfg, test_loader)
        test_results = test_evaluator.evaluate(model, split_name="TEST_FOLD10_EVAL_ONLY")
        test_evaluator.save_results(test_results, cfg.output_dir / "test_metrics.json")
        test_evaluator.save_sample_plots(model, cfg.figure_dir, num_samples=4)
        print("Saved eval-only results to:", cfg.output_dir)
        return

    train_ds = _limit(
        PTBXL400Dataset(cfg.data_root, "train", cfg.cache_dir, cfg.valid_length, cfg.signal_length, bp),
        cfg.max_train_samples,
        cfg.seed,
    )
    val_ds = _limit(
        PTBXL400Dataset(cfg.data_root, "val", cfg.cache_dir, cfg.valid_length, cfg.signal_length, bp),
        cfg.max_val_samples,
        cfg.seed + 1,
    )

    print(f"\n[DATA] Train(Folds 1-8)={len(train_ds)} | Val(Fold 9)={len(val_ds)} | Test(Fold 10)={len(test_ds) if test_ds is not None else 'not loaded'}")

    sampler = DistributedSampler(train_ds, shuffle=True, seed=cfg.seed, drop_last=False) if get_world_size() > 1 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)

    criterion = ECGFinetuneLoss(
        valid_start=cfg.valid_start,
        valid_length=cfg.valid_length,
        lambda_time=cfg.lambda_time,
        lambda_peak=cfg.lambda_peak,
        peak_alpha=cfg.peak_alpha,
        lambda_freq=cfg.lambda_freq,
        lambda_diff=cfg.lambda_diff,
        lambda_mse=cfg.lambda_mse,
        lambda_phys=cfg.lambda_phys,
        lambda_amp=cfg.lambda_amp,
        amp_eps=cfg.amp_eps,
        derive_limb_leads=cfg.derive_limb_leads,
    )

    val_evaluator = FinetuneEvaluator(cfg, val_loader)
    trainer = FinetuneTrainer(cfg, model, criterion, train_loader)

    history = trainer.fit(val_evaluator=val_evaluator)

    if not is_main_process():
        return

    (cfg.output_dir / "history.json").write_text(json.dumps(history, indent=4), encoding="utf-8")
    plot_history(history, cfg.figure_dir)

    if cfg.skip_final_test:
        print('Validation-only run complete; test split was not loaded or evaluated.')
        return

    print("\n===== FINAL TEST EVALUATION (PTB-XL FOLD 10) =====")
    best_val = trainer.load_best()
    test_evaluator = FinetuneEvaluator(cfg, test_loader)
    test_results = test_evaluator.evaluate(trainer.model, split_name="TEST_FOLD10")
    test_evaluator.save_results(test_results, cfg.output_dir / "test_metrics.json")
    test_evaluator.save_sample_plots(trainer.model, cfg.figure_dir, num_samples=4)

    summary = {
        "experiment_name": cfg.experiment_name,
        "observed_leads": list(cfg.observed_leads),
        "derive_limb_leads": cfg.derive_limb_leads,
        "best_val_metric": best_val,
        "test_precordial_5": test_results["precordial_5"],
        "test_all_9_missing": test_results["all_9_missing"],
        "test_all_12_leads": test_results["all_12_leads"],
        "elapsed_hours": (time.perf_counter() - t0) / 3600.0,
    }
    (cfg.output_dir / "summary.json").write_text(json.dumps(summary, indent=4), encoding="utf-8")
    print("\n===== FINE-TUNING COMPLETED =====")
    print("Results saved to:", cfg.output_dir)


if __name__ == "__main__":
    setup_distributed()
    if not is_main_process():
        sys.stdout = open(os.devnull, "w")
    try:
        main()
    finally:
        cleanup_distributed()
