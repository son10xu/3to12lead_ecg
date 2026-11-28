import json
import time
from pathlib import Path

import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from dataset.ptbxl import PTBXLDataset
from model.ssl.pretrain_model import ECGPretrainModel
from model.loss.total_loss import ECGTotalLoss


# ==================================================
# Configuration
# ==================================================

ROOT = Path(
    "data/ptbxl/ptb-xl-1.0.3/"
    "ptb-xl-a-large-publicly-available-"
    "electrocardiography-dataset-1.0.3"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SEED = 42

NUM_ECG = 8
STEPS = 2000
LR = 1e-4
WEIGHT_DECAY = 1e-4

EMA_MOMENTUM = 0.996
GRAD_CLIP = 1.0

EVAL_INTERVAL = 100
LOG_INTERVAL = 10

FS = 400
VALID_LENGTH = 4000

LAMBDA_TIME = 1.0
LAMBDA_FREQ = 5.0
LAMBDA_LATENT = 0.1
LAMBDA_DIFF = 5.0
LAMBDA_MSE = 2.0

MISSING_COUNTS = [
    1, 3, 5, 7, 9, 11, 4, 8
]

LEADS = [
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6"
]


# ==================================================
# Resume Configuration
# ==================================================

RESUME = True

CHECKPOINT_PATH = Path(
    "runs/test_ptbxl_diff_5_mse_2_steps_1000/"
    "checkpoint.pt"
)

SAVE_DIR = Path(
    f"runs/test_ptbxl_diff_{LAMBDA_DIFF:g}"
    f"_mse_{LAMBDA_MSE:g}"
    f"_steps_{STEPS}"
)

if RESUME:

    assert CHECKPOINT_PATH.is_file(), (
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

    assert CHECKPOINT_PATH.parent.resolve() != SAVE_DIR.resolve(), (
        "Cannot overwrite source checkpoint directory"
    )

SAVE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# Random Seed
# ==================================================

torch.manual_seed(SEED)

if DEVICE == "cuda":
    torch.cuda.manual_seed_all(SEED)
# ==================================================
# Utility
# ==================================================

def synchronize():

    if DEVICE == "cuda":
        torch.cuda.synchronize()


def create_mask(x, num_missing):

    B, C, L = x.shape

    assert 1 <= num_missing < C

    mask = torch.zeros(
        B,
        C,
        dtype=torch.bool,
        device=x.device
    )

    for b in range(B):

        indices = torch.randperm(
            C,
            device=x.device
        )[:num_missing]

        mask[b, indices] = True

    return mask


def cycle_average(values):

    means = [
        sum(values[i:i + NUM_ECG]) / NUM_ECG

        for i in range(
            0,
            len(values) - NUM_ECG + 1,
            NUM_ECG
        )
    ]

    steps = [
        (i + 1) * NUM_ECG
        for i in range(len(means))
    ]

    return steps, means


# ==================================================
# Dataset Test
# ==================================================

def test_dataset():

    print("\n===== PTB-XL Dataset =====")

    dataset = PTBXLDataset(
        root=ROOT,
        split="train"
    )

    x = dataset[0]

    print("Dataset size:", len(dataset))
    print("ECG shape:", x.shape)
    print("Dtype:", x.dtype)
    print("Min:", x.min().item())
    print("Max:", x.max().item())
    print("Mean:", x.mean().item())
    print("Std:", x.std().item())

    assert x.shape == (12, 4096)
    assert x.dtype == torch.float32
    assert torch.isfinite(x).all()

    print("Dataset: PASSED")

    return dataset


# ==================================================
# Reconstruction Metrics
# ==================================================

def compute_metrics(pred, target):

    pred = pred.float()
    target = target.float()

    error = pred - target

    # MAE
    mae = error.abs().mean()

    # RMSE
    rmse = error.square().mean().sqrt()

    # Derivative MAE
    pred_diff = torch.diff(
        pred,
        dim=-1
    )

    target_diff = torch.diff(
        target,
        dim=-1
    )

    diff_mae = (
        pred_diff - target_diff
    ).abs().mean()

    # Pearson correlation per lead
    pred_centered = (
        pred - pred.mean(
            dim=-1,
            keepdim=True
        )
    )

    target_centered = (
        target - target.mean(
            dim=-1,
            keepdim=True
        )
    )

    numerator = (
        pred_centered * target_centered
    ).sum(dim=-1)

    denominator = (
        pred_centered.square().sum(dim=-1)
        *
        target_centered.square().sum(dim=-1)
    ).sqrt()

    pearson = (
        numerator
        / denominator.clamp_min(1e-8)
    ).mean()

    # Peak-to-peak amplitude
    pred_amp = (
        pred.amax(dim=-1)
        - pred.amin(dim=-1)
    )

    target_amp = (
        target.amax(dim=-1)
        - target.amin(dim=-1)
    )

    amplitude_ratio = (
        pred_amp
        / target_amp.clamp_min(1e-8)
    ).mean()

    return {
        "mae": mae.item(),
        "rmse": rmse.item(),
        "diff_mae": diff_mae.item(),
        "pearson": pearson.item(),
        "amplitude_ratio": amplitude_ratio.item()
    }


# ==================================================
# Evaluation
# ==================================================

@torch.no_grad()
def evaluate(model, samples, masks):

    was_training = model.training

    model.eval()

    results = []

    for x, mask in zip(samples, masks):

        x_masked = x.masked_fill(
            mask.unsqueeze(-1),
            0.0
        )

        pred = model.reconstruct(
            x_masked,
            mask
        )

        assert pred.shape == x.shape

        assert torch.isfinite(pred).all()

        # Observed leads must remain unchanged
        assert torch.equal(
            pred[~mask],
            x[~mask]
        )

        # Evaluate missing leads only
        # Exclude the 96 padded samples
        pred_missing = pred[mask][
            ..., :VALID_LENGTH
        ]

        target_missing = x[mask][
            ..., :VALID_LENGTH
        ]

        metrics = compute_metrics(
            pred_missing,
            target_missing
        )

        results.append(metrics)

    average = {
        key: sum(
            item[key]
            for item in results
        ) / len(results)

        for key in results[0]
    }

    model.train(was_training)

    return average


# ==================================================
# Zero Baseline
# ==================================================

@torch.no_grad()
def evaluate_zero_baseline(samples, masks):

    results = []

    for x, mask in zip(samples, masks):

        target = x[mask][
            ..., :VALID_LENGTH
        ]

        pred = torch.zeros_like(target)

        metrics = compute_metrics(
            pred,
            target
        )

        results.append(metrics)

    return {
        key: sum(
            item[key]
            for item in results
        ) / len(results)

        for key in results[0]
    }


# ==================================================
# Plot Reconstruction
# ==================================================

@torch.no_grad()
def plot_reconstruction(
    model,
    x,
    mask,
    filename
):

    was_training = model.training

    model.eval()

    x_masked = x.masked_fill(
        mask.unsqueeze(-1),
        0.0
    )

    pred = model.reconstruct(
        x_masked,
        mask
    )

    x = x[0].detach().cpu()
    pred = pred[0].detach().cpu()
    mask = mask[0].detach().cpu()

    t = torch.arange(
        VALID_LENGTH
    ) / FS

    fig, axes = plt.subplots(
        6,
        2,
        figsize=(20, 16),
        sharex=True
    )

    axes = axes.flatten()

    for lead_idx, ax in enumerate(axes):

        target = x[
            lead_idx,
            :VALID_LENGTH
        ]

        reconstructed = pred[
            lead_idx,
            :VALID_LENGTH
        ]

        ax.plot(
            t,
            target,
            color="black",
            linewidth=0.8,
            label="Ground truth"
        )

        if mask[lead_idx]:

            ax.plot(
                t,
                reconstructed,
                color="red",
                linewidth=0.8,
                alpha=0.85,
                label="Reconstruction"
            )

            status = "Missing"

        else:

            status = "Observed"

        ax.set_title(
            f"{LEADS[lead_idx]} - {status}"
        )

        ax.set_ylabel("mV")
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right")

    plt.tight_layout()

    plt.savefig(
        SAVE_DIR / filename,
        dpi=150
    )

    plt.close(fig)

    model.train(was_training)


# ==================================================
# Plot Raw Loss
# ==================================================

def plot_loss_curve(history):

    keys = [
        "total",
        "time",
        "freq",
        "latent",
        "diff",
        "mse"
    ]

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(16, 12)
    )

    axes = axes.flatten()

    for ax, key in zip(axes, keys):

        values = history[key]

        steps = list(
            range(1, len(values) + 1)
        )

        mean_steps, means = cycle_average(
            values
        )

        ax.plot(
            steps,
            values,
            alpha=0.25,
            label="Raw loss"
        )

        ax.plot(
            mean_steps,
            means,
            color="orange",
            linewidth=2,
            label="Cycle mean"
        )

        ax.set_title(key.upper())
        ax.set_xlabel("Training step")
        ax.set_ylabel("Loss")

        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout()

    plt.savefig(
        SAVE_DIR / "loss_curve.png",
        dpi=150
    )

    plt.close(fig)


# ==================================================
# Plot Weighted Loss
# ==================================================

def plot_weighted_loss(history):

    components = {
        "weighted_time": LAMBDA_TIME,
        "weighted_freq": LAMBDA_FREQ,
        "weighted_latent": LAMBDA_LATENT,
        "weighted_diff": LAMBDA_DIFF,
        "weighted_mse": LAMBDA_MSE
    }

    fig, ax = plt.subplots(
        figsize=(16, 8)
    )

    for key, weight in components.items():

        steps, means = cycle_average(
            history[key]
        )

        name = key.replace(
            "weighted_",
            ""
        )

        ax.plot(
            steps,
            means,
            linewidth=2,
            label=f"{name} x {weight}"
        )

    ax.set_title("Weighted Loss Components")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Weighted loss")

    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()

    plt.savefig(
        SAVE_DIR / "weighted_loss.png",
        dpi=150
    )

    plt.close(fig)


# ==================================================
# Plot Evaluation Metrics
# ==================================================

def plot_evaluation_curve(
    eval_history,
    zero_baseline
):

    keys = [
        "mae",
        "rmse",
        "diff_mae",
        "pearson",
        "amplitude_ratio"
    ]

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(16, 12)
    )

    axes = axes.flatten()

    steps = eval_history["step"]

    for ax, key in zip(axes, keys):

        ax.plot(
            steps,
            eval_history[key],
            marker="o",
            linewidth=2,
            label="Model"
        )

        ax.axhline(
            zero_baseline[key],
            color="gray",
            linestyle="--",
            label="Zero baseline"
        )

        if key == "amplitude_ratio":

            ax.axhline(
                1.0,
                color="green",
                linestyle="--",
                label="Ideal ratio"
            )

        ax.set_title(key.upper())
        ax.set_xlabel("Training step")
        ax.set_ylabel(key)

        ax.grid(alpha=0.3)
        ax.legend()

    axes[-1].axis("off")

    plt.tight_layout()

    plt.savefig(
        SAVE_DIR / "evaluation_curve.png",
        dpi=150
    )

    plt.close(fig)


# ==================================================
# Print Metrics
# ==================================================

def print_metrics(title, metrics):

    print(f"\n===== {title} =====")

    for key, value in metrics.items():

        print(
            f"{key:20s}: {value:.8f}"
        )


# ==================================================
# Overfit Test
# ==================================================

def test_training(dataset):

    print("\n===== PTB-XL Overfit Test =====")

    # Model
    model = ECGPretrainModel(
        momentum=EMA_MOMENTUM
    ).to(DEVICE)

    # Total Loss
    criterion = ECGTotalLoss(
        lambda_time=LAMBDA_TIME,
        lambda_freq=LAMBDA_FREQ,
        lambda_latent=LAMBDA_LATENT,
        lambda_diff=LAMBDA_DIFF,
        lambda_mse=LAMBDA_MSE
    ).to(DEVICE)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.student.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    # ----------------------------------------------
    # Fixed ECG samples and masks
    # ----------------------------------------------

    samples = []
    masks = []

    for i in range(NUM_ECG):

        x = dataset[i].unsqueeze(0)

        x = x.to(DEVICE)

        mask = create_mask(
            x,
            MISSING_COUNTS[i]
        )

        samples.append(x)
        masks.append(mask)

        observed = [
            LEADS[j]
            for j in range(12)
            if not mask[0, j].item()
        ]

        print(
            f"ECG {i:02d} | "
            f"Missing: {mask.sum().item():02d} | "
            f"Observed: {observed}"
        )

    # ----------------------------------------------
    # Before training
    # ----------------------------------------------

    zero_baseline = evaluate_zero_baseline(
        samples,
        masks
    )

    before = evaluate(
        model,
        samples,
        masks
    )

    print_metrics(
        "Zero Baseline",
        zero_baseline
    )

    print_metrics(
        "Before Training",
        before
    )

    plot_reconstruction(
        model,
        samples[4],
        masks[4],
        "before_training.png"
    )

    # ----------------------------------------------
    # History
    # ----------------------------------------------

    history = {
        "total": [],
        "time": [],
        "freq": [],
        "latent": [],
        "diff": [],
        "mse": [],

        "weighted_time": [],
        "weighted_freq": [],
        "weighted_latent": [],
        "weighted_diff": [],
        "weighted_mse": []
    }

    eval_history = {
        "step": [0],
        "mae": [before["mae"]],
        "rmse": [before["rmse"]],
        "diff_mae": [before["diff_mae"]],
        "pearson": [before["pearson"]],
        "amplitude_ratio": [
            before["amplitude_ratio"]
        ]
    }

    # ----------------------------------------------
    # Training
    # ----------------------------------------------

    if DEVICE == "cuda":

        torch.cuda.reset_peak_memory_stats()

    synchronize()

    start = time.perf_counter()

    model.train()

    for step in range(STEPS):

        index = step % NUM_ECG

        x = samples[index]
        mask = masks[index]

        optimizer.zero_grad(
            set_to_none=True
        )

        # Forward
        output = model(
            x,
            mask
        )

        losses = criterion(output)

        loss = losses["total"]

        assert torch.isfinite(loss), (
            f"Invalid loss at step {step + 1}"
        )

        # Backward
        loss.backward()

        # Gradient clipping
        grad_norm = (
            torch.nn.utils.clip_grad_norm_(
                model.student.parameters(),
                max_norm=GRAD_CLIP,
                error_if_nonfinite=True
            )
        )

        # Student update
        optimizer.step()

        # EMA Teacher update
        model.update_teacher()

        # Save loss history
        for key in history:

            history[key].append(
                losses[key].item()
            )

        # Logging
        if (step + 1) % LOG_INTERVAL == 0:

            print(
                f"Step {step + 1:04d}/{STEPS} | "
                f"Missing: {mask.sum().item():02d} | "
                f"Total: {losses['total'].item():.6f} | "
                f"Time: {losses['time'].item():.6f} | "
                f"Freq: {losses['freq'].item():.6f} | "
                f"Latent: {losses['latent'].item():.6f} | "
                f"Diff: {losses['diff'].item():.6f} | "
                f"MSE: {losses['mse'].item():.6f} | "
                f"Grad: {grad_norm.item():.4f}"
            )

        # ------------------------------------------
        # Periodic evaluation
        # ------------------------------------------

        if (
            (step + 1) % EVAL_INTERVAL == 0
            or step + 1 == STEPS
        ):

            metrics = evaluate(
                model,
                samples,
                masks
            )

            eval_history["step"].append(
                step + 1
            )

            for key, value in metrics.items():

                eval_history[key].append(value)

            print(
                f"\n[EVAL {step + 1:04d}] | "
                f"MAE: {metrics['mae']:.6f} | "
                f"RMSE: {metrics['rmse']:.6f} | "
                f"Diff MAE: {metrics['diff_mae']:.6f} | "
                f"Pearson: {metrics['pearson']:.6f} | "
                f"Amp Ratio: "
                f"{metrics['amplitude_ratio']:.6f}\n"
            )

            model.train()

    synchronize()

    elapsed = (
        time.perf_counter() - start
    )

    # ----------------------------------------------
    # After training
    # ----------------------------------------------

    after = evaluate(
        model,
        samples,
        masks
    )

    print_metrics(
        "After Training",
        after
    )

    plot_reconstruction(
        model,
        samples[4],
        masks[4],
        "after_training.png"
    )

    # ----------------------------------------------
    # Plot curves
    # ----------------------------------------------

    plot_loss_curve(history)

    plot_weighted_loss(history)

    plot_evaluation_curve(
        eval_history,
        zero_baseline
    )

    # ----------------------------------------------
    # Improvement
    # ----------------------------------------------

    mae_improvement = (
        (before["mae"] - after["mae"])
        / max(before["mae"], 1e-8)
        * 100
    )

    rmse_improvement = (
        (before["rmse"] - after["rmse"])
        / max(before["rmse"], 1e-8)
        * 100
    )

    diff_improvement = (
        (before["diff_mae"] - after["diff_mae"])
        / max(before["diff_mae"], 1e-8)
        * 100
    )

    zero_improvement = (
        (zero_baseline["mae"] - after["mae"])
        / max(zero_baseline["mae"], 1e-8)
        * 100
    )

    peak_vram = 0.0

    if DEVICE == "cuda":

        peak_vram = (
            torch.cuda.max_memory_allocated()
            / 1024 ** 2
        )

    print("\n===== Training Summary =====")

    print(
        f"MAE improvement: "
        f"{mae_improvement:.2f}%"
    )

    print(
        f"RMSE improvement: "
        f"{rmse_improvement:.2f}%"
    )

    print(
        f"Diff MAE improvement: "
        f"{diff_improvement:.2f}%"
    )

    print(
        f"MAE vs Zero Baseline: "
        f"{zero_improvement:.2f}%"
    )

    print(
        f"Training time: {elapsed:.2f} s"
    )

    print(
        f"Peak VRAM: {peak_vram:.2f} MiB"
    )

    print(
        f"Throughput: "
        f"{STEPS / elapsed:.2f} ECG/s"
    )

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    config = {
        "seed": SEED,
        "num_ecg": NUM_ECG,
        "steps": STEPS,
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "ema_momentum": EMA_MOMENTUM,
        "grad_clip": GRAD_CLIP,
        "missing_counts": MISSING_COUNTS,

        "lambda_time": LAMBDA_TIME,
        "lambda_freq": LAMBDA_FREQ,
        "lambda_latent": LAMBDA_LATENT,
        "lambda_diff": LAMBDA_DIFF,
        "lambda_mse": LAMBDA_MSE
    }

    # ----------------------------------------------
    # Save metrics
    # ----------------------------------------------

    metrics = {
        "config": config,
        "zero_baseline": zero_baseline,
        "before": before,
        "after": after,

        "mae_improvement": mae_improvement,
        "rmse_improvement": rmse_improvement,
        "diff_improvement": diff_improvement,
        "zero_improvement": zero_improvement,

        "training_time": elapsed,
        "peak_vram_mib": peak_vram,

        "eval_history": eval_history,

        "masks": [
            mask.cpu().tolist()
            for mask in masks
        ]
    }

    with open(
        SAVE_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    # ----------------------------------------------
    # Save checkpoint
    # ----------------------------------------------

    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),

            "config": config,
            "history": history,
            "eval_history": eval_history,

            "before": before,
            "after": after,
            "zero_baseline": zero_baseline,

            "masks": [
                mask.cpu()
                for mask in masks
            ]
        },

        SAVE_DIR / "checkpoint.pt"
    )

    # ----------------------------------------------
    # Final sanity check
    # ----------------------------------------------

    if (
        after["mae"] < before["mae"]
        and after["mae"] < zero_baseline["mae"]
    ):

        print("\nOVERFIT TEST: PASSED")

    else:

        print("\nOVERFIT TEST: FAILED")

    print(f"\nResults saved to: {SAVE_DIR}")


# ==================================================
# Main
# ==================================================

if __name__ == "__main__":

    print("Device:", DEVICE)

    dataset = test_dataset()

    test_training(dataset)
