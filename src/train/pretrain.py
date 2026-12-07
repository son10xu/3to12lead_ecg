import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch

from torch.utils.data import (
    DataLoader,
    Subset,
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .config import TrainConfig
from .distributed import setup_distributed, cleanup_distributed, is_main_process, barrier, get_world_size, get_rank
from torch.utils.data.distributed import DistributedSampler
from .trainer import ECGTrainer
from .evaluator import ECGEvaluator

from model.ssl.pretrain_model import ECGPretrainModel
from model.loss.total_loss import ECGTotalLoss


# ======================================================
# 1. Environment
# ======================================================

def is_kaggle():

    return Path("/kaggle/working").is_dir()


def print_environment(config):

    print("\n===== Runtime Environment =====")

    print(
        f"Platform: "
        f"{'Kaggle' if is_kaggle() else 'Local'}"
    )

    print(f"PyTorch: {torch.__version__}")

    print(f"CUDA version: {torch.version.cuda}")

    print(f"Device: {config.torch_device}")

    print(f"Precision: {config.precision}")

    print(
        f"CUDA devices: "
        f"{torch.cuda.device_count()}"
    )

    if config.torch_device.type == "cuda":

        for i in range(torch.cuda.device_count()):

            gpu = torch.cuda.get_device_properties(i)

            print(
                f"GPU {i}: {gpu.name} | "
                f"{gpu.total_memory / 1024**3:.2f} GiB"
            )

    disk = shutil.disk_usage(config.output_dir)

    print(
        f"Available disk: "
        f"{disk.free / 1024**3:.2f} GiB"
    )

    if disk.free < 4 * 1024**3:

        print(
            "WARNING: Low disk space for checkpoints."
        )


# ======================================================
# 2. Command Line Arguments
# ======================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="ECG Self-Supervised Pretraining"
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default=None,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default=None,
    )

    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-val-samples",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to last.pt",
    )

    parser.add_argument(
        "--best-checkpoint",
        type=str,
        default=None,
        help="Previous best.pt when resuming",
    )

    parser.add_argument(
        "--full-data",
        action="store_true",
    )

    parser.add_argument(
        "--fast-validation",
        action="store_true",
    )

    parser.add_argument(
        "--no-tensorboard",
        action="store_true",
    )

    parser.add_argument(
        "--encoder-ablation",
        type=str,
        default=None,
        choices=[
            "full",
            "no_fusion_add",
            "no_fusion_concat",
            "no_transformer",
            "no_embedding",
            "cnn_only",
            "no_cnn2d",
            "no_cnn1d",
        ],
        help="Preset cắt giảm kiến trúc ECGEncoder",
    )
    parser.add_argument("--no-cnn1d", action="store_true")
    parser.add_argument("--no-cnn2d", action="store_true")
    parser.add_argument("--no-fusion", action="store_true")
    parser.add_argument("--fusion-mode", choices=["add", "concat"], default=None)
    parser.add_argument("--no-embedding", action="store_true")
    parser.add_argument("--no-transformer", action="store_true")
    parser.add_argument("--scheduler", choices=["constant", "cosine"], default=None)
    parser.add_argument("--lambda-phys", type=float, default=None)
    parser.add_argument("--phys-warmup-steps", type=int, default=None)

    return parser.parse_args()


# ======================================================
# 3. Build Configuration
# ======================================================

def build_config(args):

    if args.config is not None:

        config = TrainConfig.load_json(
            args.config
        )

    else:

        config = TrainConfig()

    # Automatically select writable Kaggle directory.

    if is_kaggle() and args.config is None:

        config.output_root = (
            "/kaggle/working/runs/pretrain"
        )

    override_keys = (

        "data_root",
        "output_root",
        "experiment_name",
        "epochs",
        "batch_size",
        "grad_accum_steps",
        "learning_rate",
        "num_workers",
        "precision",
        "device",
        "max_train_samples",
        "max_val_samples",
    )

    for key in override_keys:

        value = getattr(args, key)

        if value is not None:

            setattr(config, key, value)

    if args.full_data:

        config.max_train_samples = None

    if args.fast_validation:

        config.eval_all_missing_counts = False

    if args.no_tensorboard:

        config.use_tensorboard = False

    if args.encoder_ablation is not None:
        config.apply_encoder_ablation(args.encoder_ablation)

    if args.no_cnn1d:
        config.use_cnn1d = False
    if args.no_cnn2d:
        config.use_cnn2d = False
    if args.no_fusion:
        config.use_fusion = False
    if args.fusion_mode is not None:
        config.fusion_mode = args.fusion_mode
    if args.no_embedding:
        config.use_embedding = False
    if args.no_transformer:
        config.use_transformer = False
    if args.scheduler is not None:
        config.scheduler = args.scheduler
    if args.lambda_phys is not None:
        config.lambda_phys = args.lambda_phys
    if args.phys_warmup_steps is not None:
        config.phys_warmup_steps = args.phys_warmup_steps

    if args.resume is not None:

        config.resume = True

        config.checkpoint_path = args.resume

    config.persistent_workers = False

    if config.torch_device.type == "cpu":

        config.pin_memory = False

    config.validate()

    return config


# ======================================================
# 4. Dataset Subsampling
# ======================================================

def limit_dataset(
    dataset,
    max_samples,
    seed,
):

    if max_samples is None:

        return dataset

    if max_samples >= len(dataset):

        return dataset

    generator = torch.Generator()

    generator.manual_seed(seed)

    indices = torch.randperm(
        len(dataset),
        generator=generator,
    )[:max_samples].tolist()

    return Subset(
        dataset,
        indices,
    )


# ======================================================
# 5. Build Dataset
# ======================================================

def build_datasets(config):

    # Dataset adapter.
    # Adjust this import and constructor if your
    # CODE15Dataset uses a different interface.

    from dataset.code15 import CODE15Dataset

    if config.dataset_name != "code15":

        raise ValueError(
            f"Unsupported dataset: "
            f"{config.dataset_name}"
        )

    data_root = Path(config.data_root)

    if not data_root.is_dir():

        raise FileNotFoundError(
            f"Dataset directory not found: {data_root}"
        )

    print("\n===== Loading Dataset =====")

    print(f"Root: {data_root}")

    split_kwargs = {
        "root": str(data_root),
        "seed": config.seed,
        "train_ratio": config.train_ratio,
        "val_ratio": config.val_ratio,
        "test_ratio": config.test_ratio,
    }

    train_dataset = CODE15Dataset(
        split="train",
        **split_kwargs,
    )

    val_dataset = CODE15Dataset(
        split="val",
        **split_kwargs,
    )

    print(
        f"Full train split: "
        f"{len(train_dataset)}"
    )

    print(
        f"Full validation split: "
        f"{len(val_dataset)}"
    )

    # Subsample AFTER patient-level splitting.

    train_dataset = limit_dataset(
        train_dataset,
        config.max_train_samples,
        config.seed,
    )

    val_dataset = limit_dataset(
        val_dataset,
        config.max_val_samples,
        config.val_seed,
    )

    if len(train_dataset) == 0:

        raise ValueError(
            "Empty training dataset."
        )

    if len(val_dataset) == 0:

        raise ValueError(
            "Empty validation dataset."
        )

    print(
        f"Selected train ECGs: "
        f"{len(train_dataset)}"
    )

    print(
        f"Selected validation ECGs: "
        f"{len(val_dataset)}"
    )

    return train_dataset, val_dataset


# ======================================================
# 6. Dataset Sanity Check
# ======================================================

def extract_ecg(sample):

    if isinstance(sample, torch.Tensor):

        return sample

    if isinstance(sample, (tuple, list)):

        return sample[0]

    if isinstance(sample, dict):

        return sample["ecg"]

    raise TypeError(
        f"Unsupported sample type: {type(sample)}"
    )


def check_dataset(dataset, config, name):

    print(f"\n===== {name} Sanity Check =====")

    indices = sorted({
        0,
        len(dataset) // 2,
        len(dataset) - 1,
    })

    for index in indices:

        x = extract_ecg(dataset[index])

        if not isinstance(x, torch.Tensor):

            raise TypeError(
                "Dataset must return a torch.Tensor."
            )

        expected_shape = (
            config.num_leads,
            config.signal_length,
        )

        if x.shape != expected_shape:

            raise ValueError(
                f"Expected {expected_shape}, "
                f"got {x.shape}"
            )

        if x.dtype != torch.float32:

            raise TypeError(
                f"Expected float32, got {x.dtype}"
            )

        if not torch.isfinite(x).all():

            raise ValueError(
                "ECG contains NaN or Inf."
            )

        print(
            f"Sample {index} | "
            f"Shape: {tuple(x.shape)} | "
            f"Min: {x.min().item():.6f} | "
            f"Max: {x.max().item():.6f} | "
            f"Mean: {x.mean().item():.6f} | "
            f"Std: {x.std().item():.6f}"
        )

    print(f"{name}: PASSED")


# ======================================================
# 7. Build DataLoaders
# ======================================================

def build_dataloaders(
    config,
    train_dataset,
    val_dataset,
):

    train_generator = torch.Generator()

    train_generator.manual_seed(
        config.seed
    )

    val_generator = torch.Generator()

    val_generator.manual_seed(
        config.val_seed
    )

    common_kwargs = {

        "batch_size": config.batch_size,

        "num_workers": config.num_workers,

        "pin_memory": config.pin_memory,

        "persistent_workers": (
            config.persistent_workers
            and config.num_workers > 0
        ),
    }

    if config.num_workers > 0:

        common_kwargs["prefetch_factor"] = 2

    sampler = None
    if get_world_size() > 1:
        if len(train_dataset) % get_world_size():
            raise ValueError("DDP requires train sample count divisible by world size; use an even --max-train-samples")
        sampler = DistributedSampler(train_dataset, shuffle=config.shuffle, seed=config.seed, drop_last=False)

    train_loader = DataLoader(

        train_dataset,

        shuffle=config.shuffle if sampler is None else False,
        sampler=sampler,

        drop_last=config.drop_last,

        generator=train_generator,

        **common_kwargs,
    )

    val_loader = DataLoader(

        val_dataset,

        shuffle=False,

        drop_last=False,

        generator=val_generator,

        **common_kwargs,
    )

    if len(train_loader) == 0:

        raise ValueError(
            "Empty training DataLoader."
        )

    print("\n===== DataLoader =====")

    print(
        f"Train batches: "
        f"{len(train_loader)}"
    )

    print(
        f"Validation batches: "
        f"{len(val_loader)}"
    )

    print(
        f"Batch size: "
        f"{config.batch_size}"
    )

    print(
        f"Effective batch size: "
        f"{config.effective_batch_size}"
    )

    print(
        f"Workers: "
        f"{config.num_workers}"
    )

    return train_loader, val_loader


# ======================================================
# 8. Build Model
# ======================================================

def build_model(config):

    print("\n===== Building Model =====")

    print(f"Encoder kwargs: {config.encoder_kwargs}")

    model = ECGPretrainModel(
        momentum=config.ema_momentum,
        encoder_kwargs=config.encoder_kwargs,
    )

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    student_params = sum(
        p.numel()
        for p in model.student.parameters()
    )

    teacher_params = sum(
        p.numel()
        for p in model.teacher.parameters()
    )

    if any(
        p.requires_grad
        for p in model.teacher.parameters()
    ):

        raise RuntimeError(
            "EMA Teacher must be frozen."
        )

    print(
        f"Student parameters: "
        f"{student_params:,}"
    )

    print(
        f"Teacher parameters: "
        f"{teacher_params:,}"
    )

    print(
        f"Trainable parameters: "
        f"{trainable_params:,}"
    )

    print(
        f"Total parameters: "
        f"{total_params:,}"
    )

    return model


# ======================================================
# 9. Build Loss
# ======================================================

def build_criterion(config):

    criterion = ECGTotalLoss(

        lambda_time=config.lambda_time,

        lambda_freq=config.lambda_freq,

        lambda_latent=config.lambda_latent,

        lambda_diff=config.lambda_diff,

        lambda_mse=config.lambda_mse,

        lambda_phys=config.lambda_phys,
    )

    print("\n===== Loss Weights =====")

    for key, value in config.loss_weights.items():

        print(
            f"{key:15s}: {value}"
        )

    print(f"{'phys_warmup':15s}: {config.phys_warmup_steps} steps")

    return criterion


# ======================================================
# 10. Prepare Checkpoint Directory
# ======================================================

def prepare_checkpoints(config, args):

    last_path = (
        config.checkpoint_dir / "last.pt"
    )

    best_path = (
        config.checkpoint_dir / "best.pt"
    )

    # Prevent accidental overwrite of previous runs.

    if not config.resume:

        if last_path.exists() or best_path.exists():

            raise FileExistsError(
                "Existing checkpoints found. "
                "Use --resume or a new experiment name."
            )

        return

    source_last = Path(
        config.checkpoint_path
    )

    source_best = (

        Path(args.best_checkpoint)

        if args.best_checkpoint is not None

        else source_last.parent / "best.pt"
    )

    # Preserve previous best checkpoint when moving
    # from /kaggle/input to /kaggle/working.

    if source_best.is_file():

        if (
            source_best.resolve()
            != best_path.resolve()
        ):

            shutil.copy2(
                source_best,
                best_path,
            )

        print(
            f"[CHECKPOINT] Previous best preserved: "
            f"{best_path}"
        )

    elif not best_path.is_file():

        checkpoint = torch.load(
            source_last,
            map_location="cpu",
            weights_only=True,
        )

        best_metric = checkpoint.get(
            "best_metric",
            float("inf"),
        )

        del checkpoint

        if math.isfinite(best_metric):

            raise FileNotFoundError(
                "Previous best.pt is missing. "
                "Provide --best-checkpoint."
            )


# ======================================================
# 11. JSON Serialization
# ======================================================

def sanitize_json(value):

    if isinstance(value, float):

        return (
            value
            if math.isfinite(value)
            else None
        )

    if isinstance(value, dict):

        return {
            str(key): sanitize_json(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            sanitize_json(item)
            for item in value
        ]

    return value


def save_json(data, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            sanitize_json(data),
            f,
            indent=4,
            allow_nan=False,
        )

    print(f"Saved: {path}")


# ======================================================
# 12. Plot Training History
# ======================================================

def plot_training_history(
    history,
    figure_dir,
):

    train_history = history.get(
        "train",
        [],
    )

    if not train_history:

        return

    keys = (
        "total",
        "time",
        "freq",
        "latent",
        "diff",
        "mse",
        "phys",
    )

    epochs = [
        row["epoch"]
        for row in train_history
    ]

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(14, 15),
    )

    for ax, key in zip(
        axes.flat,
        keys,
    ):

        values = [
            row.get(key, 0.0)
            for row in train_history
        ]

        ax.plot(
            epochs,
            values,
            marker="o",
            linewidth=1.5,
        )

        ax.set_title(
            f"{key.upper()} Loss"
        )

        ax.set_xlabel("Epoch")

        ax.set_ylabel("Loss")

        ax.grid(alpha=0.3)

    axes.flat[-1].axis("off")

    fig.tight_layout()

    fig.savefig(
        figure_dir / "training_loss.png",
        dpi=160,
    )

    plt.close(fig)

    # Weighted loss curves

    weighted_keys = (
        "weighted_time",
        "weighted_freq",
        "weighted_latent",
        "weighted_diff",
        "weighted_mse",
        "weighted_phys",
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    for key in weighted_keys:

        ax.plot(

            epochs,

            [
                row.get(key, 0.0)
                for row in train_history
            ],

            marker="o",

            label=key,
        )

    ax.set_title(
        "Weighted Loss Components"
    )

    ax.set_xlabel("Epoch")

    ax.set_ylabel("Weighted Loss")

    ax.legend()

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        figure_dir / "weighted_loss.png",
        dpi=160,
    )

    plt.close(fig)


# ======================================================
# 13. Plot Validation History
# ======================================================

def plot_validation_history(
    history,
    figure_dir,
):

    val_history = history.get(
        "val",
        [],
    )

    if not val_history:

        return

    keys = (
        "mae",
        "rmse",
        "diff_mae",
        "pearson",
        "amplitude_ratio",
    )

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(14, 12),
    )

    for ax, key in zip(
        axes.flat,
        keys,
    ):

        epochs = [
            row["epoch"]
            for row in val_history
        ]

        values = [
            row.get(key)
            for row in val_history
        ]

        ax.plot(
            epochs,
            values,
            marker="o",
            linewidth=1.5,
            label="Overall",
        )

        macro_values = [

            row.get(
                "macro_by_missing_count",
                {},
            ).get(key)

            for row in val_history
        ]

        ax.plot(
            epochs,
            macro_values,
            linestyle="--",
            label="Macro",
        )

        if key in (
            "pearson",
            "amplitude_ratio",
        ):

            ax.axhline(
                1.0,
                linestyle=":",
                label="Ideal",
            )

        ax.set_title(
            key.upper()
        )

        ax.set_xlabel("Epoch")

        ax.grid(alpha=0.3)

        ax.legend()

    axes.flat[-1].axis("off")

    fig.tight_layout()

    fig.savefig(
        figure_dir / "validation_metrics.png",
        dpi=160,
    )

    plt.close(fig)


# ======================================================
# 14. Plot Missing-Lead Performance
# ======================================================

def plot_missing_count(
    results,
    figure_dir,
):

    per_count = results[
        "per_missing_count"
    ]

    keys = (
        "mae",
        "rmse",
        "diff_mae",
        "pearson",
        "amplitude_ratio",
    )

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(14, 12),
    )

    for ax, key in zip(
        axes.flat,
        keys,
    ):

        counts = []

        values = []

        for k in range(1, 12):

            value = per_count[str(k)][key]

            if value is not None:

                counts.append(k)

                values.append(value)

        ax.plot(
            counts,
            values,
            marker="o",
            linewidth=1.5,
        )

        ax.set_xticks(
            range(1, 12)
        )

        ax.set_xlabel(
            "Number of Missing Leads"
        )

        ax.set_title(
            key.upper()
        )

        ax.grid(alpha=0.3)

        if key in (
            "pearson",
            "amplitude_ratio",
        ):

            ax.axhline(
                1.0,
                linestyle=":",
            )

    axes.flat[-1].axis("off")

    fig.tight_layout()

    fig.savefig(
        figure_dir / "per_missing_count.png",
        dpi=160,
    )

    plt.close(fig)


# ======================================================
# 15. Plot Per-Lead Performance
# ======================================================

def plot_per_lead(
    results,
    figure_dir,
):

    per_lead = results["per_lead"]

    leads = list(per_lead.keys())

    keys = (
        "mae",
        "rmse",
        "diff_mae",
        "pearson",
        "amplitude_ratio",
    )

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(14, 12),
    )

    for ax, key in zip(
        axes.flat,
        keys,
    ):

        values = [

            per_lead[lead][key]

            if per_lead[lead][key] is not None

            else float("nan")

            for lead in leads
        ]

        ax.bar(
            leads,
            values,
        )

        ax.set_title(
            key.upper()
        )

        ax.grid(
            axis="y",
            alpha=0.3,
        )

        if key in (
            "pearson",
            "amplitude_ratio",
        ):

            ax.axhline(
                1.0,
                linestyle=":",
            )

    axes.flat[-1].axis("off")

    fig.tight_layout()

    fig.savefig(
        figure_dir / "per_lead_metrics.png",
        dpi=160,
    )

    plt.close(fig)


# ======================================================
# 16. Main Pretraining Pipeline
# ======================================================

def main():

    args = parse_args()

    config = build_config(args)

    config.create_directories()

    if is_main_process():
        prepare_checkpoints(config, args)
    barrier()

    ECGTrainer.set_seed(
        config.seed
    )

    config.print_config()

    print_environment(config)

    if is_main_process():
        config.save_json()

    start_time = time.perf_counter()

    # ==============================================
    # Dataset
    # ==============================================

    train_dataset, val_dataset = (
        build_datasets(config)
    )

    check_dataset(
        train_dataset,
        config,
        "Training Dataset",
    )

    check_dataset(
        val_dataset,
        config,
        "Validation Dataset",
    )

    # ==============================================
    # DataLoader
    # ==============================================

    train_loader, val_loader = (
        build_dataloaders(
            config,
            train_dataset,
            val_dataset,
        )
    )

    # ==============================================
    # Model and Loss
    # ==============================================

    model = build_model(config)

    criterion = build_criterion(config)

    # ==============================================
    # Evaluator
    # ==============================================

    evaluator = ECGEvaluator(

        config=config,

        val_loader=val_loader,

        valid_length=config.signal_length,
    )

    # ==============================================
    # Trainer
    # ==============================================

    trainer = ECGTrainer(

        config=config,

        model=model,

        criterion=criterion,

        train_loader=train_loader,
    )

    # ==============================================
    # Training
    # ==============================================

    history = trainer.fit(
        evaluator=evaluator
    )

    # ==============================================
    # Save History
    # ==============================================

    if not is_main_process():
        return

    save_json(
        history,
        config.output_dir / "history.json",
    )

    plot_training_history(
        history,
        config.figure_dir,
    )

    plot_validation_history(
        history,
        config.figure_dir,
    )

    # ==============================================
    # Final Evaluation Using Best Checkpoint
    # ==============================================

    print("\n===== Final Evaluation =====")

    if not trainer.checkpoint.best_path.is_file():

        raise FileNotFoundError(
            "No valid best.pt was produced."
        )

    best_metric = trainer.checkpoint.load_best(
        trainer.model
    )

    # Final evaluation always covers all 11
    # missing-lead counts.

    final_config = TrainConfig.from_dict(
        config.to_dict()
    )

    final_config.eval_all_missing_counts = True

    final_evaluator = ECGEvaluator(

        config=final_config,

        val_loader=val_loader,

        valid_length=config.signal_length,
    )

    final_results = final_evaluator.evaluate(
        trainer.model
    )

    final_evaluator.save_results(

        final_results,

        config.output_dir
        / "best_validation_metrics.json",
    )

    plot_missing_count(
        final_results,
        config.figure_dir,
    )

    plot_per_lead(
        final_results,
        config.figure_dir,
    )

    # ==============================================
    # Experiment Summary
    # ==============================================

    elapsed = (
        time.perf_counter()
        - start_time
    )

    summary = {

        "experiment_name": config.experiment_name,

        "dataset": config.dataset_name,

        "train_samples": len(train_dataset),

        "val_samples": len(val_dataset),

        "epochs": trainer.epoch,

        "global_step": trainer.global_step,

        "skipped_steps": trainer.skipped_steps,

        "best_monitor_metric": (
            config.monitor_metric
        ),

        "best_monitor_value": best_metric,

        "final_validation": final_results,

        "session_elapsed_seconds": elapsed,

        "session_elapsed_hours": elapsed / 3600,

        "last_checkpoint": str(
            trainer.checkpoint.last_path
        ),

        "best_checkpoint": str(
            trainer.checkpoint.best_path
        ),
    }

    save_json(
        summary,
        config.output_dir / "summary.json",
    )

    print("\n" + "=" * 60)

    print("PRETRAINING COMPLETED")

    print("=" * 60)

    print(
        f"Experiment: {config.experiment_name}"
    )

    print(
        f"Completed epochs: {trainer.epoch}"
    )

    print(
        f"Optimizer steps: {trainer.global_step}"
    )

    print(
        f"Best validation {config.monitor_metric}: "
        f"{best_metric:.8f}"
    )

    print(
        f"Final MAE: "
        f"{final_results['mae']:.8f}"
    )

    print(
        f"Final RMSE: "
        f"{final_results['rmse']:.8f}"
    )

    print(
        f"Final Pearson: "
        f"{final_results['pearson']}"
    )

    print(
        f"Session time: "
        f"{elapsed / 3600:.2f} hours"
    )

    print(
        f"Results saved to: "
        f"{config.output_dir}"
    )

    print("=" * 60)


# ======================================================
# Entry Point
# ======================================================

if __name__ == "__main__":

    setup_distributed()
    if not is_main_process():
        import sys, os
        sys.stdout = open(os.devnull, "w")
    try:
        main()
    finally:
        cleanup_distributed()
