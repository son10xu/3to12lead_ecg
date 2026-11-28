
import json
import math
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

LOSS_WEIGHTS = {
    "time": LAMBDA_TIME,
    "freq": LAMBDA_FREQ,
    "latent": LAMBDA_LATENT,
    "diff": LAMBDA_DIFF,
    "mse": LAMBDA_MSE
}


# ==================================================
# Resume Configuration
# ==================================================

RESUME = True

EXPECTED_START_STEP = 1000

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

    if not CHECKPOINT_PATH.is_file():

        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    if CHECKPOINT_PATH.parent.resolve() == SAVE_DIR.resolve():

        raise RuntimeError(
            "Cannot overwrite source checkpoint directory"
        )

SAVE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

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


def print_metrics(title, metrics):

    print(f"\n===== {title} =====")

    for key, value in metrics.items():

        print(f"{key:20s}: {value:.8f}")


def improvement(old, new):

    return (
        (old - new)
        / max(abs(old), 1e-8)
        * 100
    )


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

    assert len(dataset) >= NUM_ECG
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

    # Pearson correlation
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

    # Peak-to-peak amplitude ratio
    # Keep the same formula as checkpoint step 1000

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


def average_metrics(results):

    return {
        key: sum(
            item[key]
            for item in results
        ) / len(results)

        for key in results[0]
    }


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

    return average_metrics(results)


# ==================================================
# Model Evaluation
# ==================================================

@torch.no_grad()
def evaluate(
    model,
    samples,
    masks,
    verbose=False
):

    was_training = model.training

    model.eval()

    results = []

    for i, (x, mask) in enumerate(
        zip(samples, masks)
    ):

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
        # Exclude padded samples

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

        if verbose:

            print(
                f"ECG {i + 1:02d} | "
                f"Missing: {mask.sum().item():02d} | "
                f"MAE: {metrics['mae']:.6f} | "
                f"RMSE: {metrics['rmse']:.6f} | "
                f"Diff: {metrics['diff_mae']:.6f} | "
                f"PCC: {metrics['pearson']:.6f} | "
                f"Amp: {metrics['amplitude_ratio']:.6f}"
            )

    model.train(was_training)

    return average_metrics(results)


# ==================================================
# Plot Reconstruction
# ==================================================

@torch.no_grad()
def plot_reconstruction(
    model,
    x,
    mask,
    filename,
    duration=10.0,
    title=None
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

    length = min(
        VALID_LENGTH,
        int(duration * FS)
    )

    t = torch.arange(length) / FS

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
            :length
        ]

        reconstructed = pred[
            lead_idx,
            :length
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

    if title is not None:

        fig.suptitle(
            title,
            fontsize=16
        )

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

def plot_loss_curve(
    history,
    start_step=0
):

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

        if start_step > 0:

            ax.axvline(
                start_step,
                color="red",
                linestyle="--",
                label="Resume"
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

def plot_weighted_loss(
    history,
    start_step=0
):

    fig, ax = plt.subplots(
        figsize=(16, 8)
    )

    for key, weight in LOSS_WEIGHTS.items():

        weighted_key = f"weighted_{key}"

        steps, means = cycle_average(
            history[weighted_key]
        )

        ax.plot(
            steps,
            means,
            linewidth=2,
            label=f"{key} x {weight}"
        )

    if start_step > 0:

        ax.axvline(
            start_step,
            color="red",
            linestyle="--",
            label="Resume"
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
    zero_baseline,
    start_step=0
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

        if key != "pearson":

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

        if start_step > 0:

            ax.axvline(
                start_step,
                color="red",
                linestyle="--",
                label="Resume"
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
# Configuration Dictionary
# ==================================================

def get_config():

    return {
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


# ==================================================
# Validate Checkpoint Configuration
# ==================================================

def validate_checkpoint(checkpoint):

    required_keys = [
        "model",
        "optimizer",
        "history",
        "eval_history",
        "before",
        "after",
        "zero_baseline",
        "masks",
        "config"
    ]

    for key in required_keys:

        if key not in checkpoint:

            raise RuntimeError(
                f"Missing checkpoint key: {key}"
            )

    old_config = checkpoint["config"]

    new_config = get_config()

    # Only total training steps may change

    for key, new_value in new_config.items():

        if key == "steps":
            continue

        if key not in old_config:

            raise RuntimeError(
                f"Missing config key: {key}"
            )

        old_value = old_config[key]

        if old_value != new_value:

            raise RuntimeError(
                f"Configuration mismatch: {key}\n"
                f"Checkpoint: {old_value}\n"
                f"Current: {new_value}"
            )

    print("Checkpoint configuration: PASSED")


# ==================================================
# Overfit Test
# ==================================================

def test_training(dataset):

    print("\n===== PTB-XL Overfit Test =====")

    # ----------------------------------------------
    # Model
    # ----------------------------------------------

    model = ECGPretrainModel(
        momentum=EMA_MOMENTUM
    ).to(DEVICE)

    criterion = ECGTotalLoss(
        lambda_time=LAMBDA_TIME,
        lambda_freq=LAMBDA_FREQ,
        lambda_latent=LAMBDA_LATENT,
        lambda_diff=LAMBDA_DIFF,
        lambda_mse=LAMBDA_MSE
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.student.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    # ----------------------------------------------
    # Resume checkpoint
    # ----------------------------------------------

    start_step = 0
    checkpoint = None
    previous_training_time = 0.0

    if RESUME:

        print("\n===== Loading Checkpoint =====")

        print("Path:", CHECKPOINT_PATH)

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True
        )

        validate_checkpoint(checkpoint)

        # Restore Student and EMA Teacher
        model.load_state_dict(
            checkpoint["model"],
            strict=True
        )

        # Restore AdamW states
        optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        start_step = len(
            checkpoint["history"]["total"]
        )

        # Prevent accidental restart
        if start_step != EXPECTED_START_STEP:

            raise RuntimeError(
                f"Expected checkpoint step "
                f"{EXPECTED_START_STEP}, "
                f"but got {start_step}"
            )

        if start_step >= STEPS:

            raise RuntimeError(
                "Target STEPS must be greater "
                "than checkpoint step"
            )

        previous_training_time = checkpoint.get(
            "total_training_time",
            checkpoint.get("training_time", 0.0)
        )

        # Old checkpoint stores training time
        # in metrics.json instead of checkpoint.pt

        if previous_training_time == 0.0:

            old_metrics_path = (
                CHECKPOINT_PATH.parent
                / "metrics.json"
            )

            if old_metrics_path.is_file():

                with open(
                    old_metrics_path,
                    "r",
                    encoding="utf-8"
                ) as f:

                    old_metrics = json.load(f)

                previous_training_time = old_metrics.get(
                    "total_training_time",
                    old_metrics.get(
                        "training_time",
                        0.0
                    )
                )

        print("Model restored: PASSED")
        print("EMA Teacher restored: PASSED")
        print("Optimizer restored: PASSED")

        print("Completed steps:", start_step)
        print("Target steps:", STEPS)
        print("Remaining steps:", STEPS - start_step)

    # ----------------------------------------------
    # Fixed ECG samples and masks
    # ----------------------------------------------

    samples = []
    masks = []

    if checkpoint is not None:

        assert len(checkpoint["masks"]) == NUM_ECG

    for i in range(NUM_ECG):

        x = dataset[i].unsqueeze(0).to(DEVICE)

        assert x.shape == (1, 12, 4096)
        assert torch.isfinite(x).all()

        if checkpoint is not None:

            # Restore original mask
            mask = checkpoint["masks"][i].to(
                device=DEVICE,
                dtype=torch.bool
            )

        else:

            mask = create_mask(
                x,
                MISSING_COUNTS[i]
            )

        assert mask.shape == (1, 12)

        assert (
            mask.sum().item()
            == MISSING_COUNTS[i]
        )

        samples.append(x)
        masks.append(mask)

        observed = [
            LEADS[j]
            for j in range(12)
            if not mask[0, j].item()
        ]

        missing = [
            LEADS[j]
            for j in range(12)
            if mask[0, j].item()
        ]

        print(
            f"\nECG {i + 1:02d} | "
            f"Missing: {len(missing):02d}"
        )

        print("Observed:", observed)
        print("Missing:", missing)

    # ----------------------------------------------
    # Restore history
    # ----------------------------------------------

    if checkpoint is not None:

        history = checkpoint["history"]

        eval_history = checkpoint["eval_history"]

        before = checkpoint["before"]

        zero_baseline = checkpoint["zero_baseline"]

        checkpoint_metrics = checkpoint["after"]

        assert eval_history["step"][-1] == start_step

        assert len(history["total"]) == start_step

        for key in LOSS_WEIGHTS:

            assert len(history[key]) == start_step

            weighted_key = f"weighted_{key}"

            # Compatibility with older histories

            if weighted_key not in history:

                history[weighted_key] = [
                    LOSS_WEIGHTS[key] * value
                    for value in history[key]
                ]

        for key, values in history.items():

            assert len(values) == start_step, key

        print("\nFixed masks restored: PASSED")
        print("Loss history restored: PASSED")
        print("Evaluation history restored: PASSED")

    else:

        zero_baseline = evaluate_zero_baseline(
            samples,
            masks
        )

        before = evaluate(
            model,
            samples,
            masks
        )

        history = {
            "total": []
        }

        for key in LOSS_WEIGHTS:

            history[key] = []
            history[f"weighted_{key}"] = []

        eval_history = {
            "step": [0]
        }

        for key, value in before.items():

            eval_history[key] = [value]

        checkpoint_metrics = None

    # ----------------------------------------------
    # Evaluate current model
    # ----------------------------------------------

    resume_before = evaluate(
        model,
        samples,
        masks,
        verbose=True
    )

    print_metrics(
        "Zero Baseline",
        zero_baseline
    )

    print_metrics(
        "Original Step 0",
        before
    )

    print_metrics(
        f"Current Step {start_step}",
        resume_before
    )

    # ----------------------------------------------
    # Verify checkpoint reconstruction
    # ----------------------------------------------

    if checkpoint_metrics is not None:

        print("\n===== Resume Verification =====")

        for key, expected in checkpoint_metrics.items():

            actual = resume_before[key]

            print(
                f"{key:20s} | "
                f"Saved: {expected:.8f} | "
                f"Loaded: {actual:.8f}"
            )

            if not math.isclose(
                expected,
                actual,
                rel_tol=1e-3,
                abs_tol=1e-5
            ):

                raise RuntimeError(
                    f"Resume verification failed: {key}"
                )

        print("Resume reconstruction: PASSED")

    # ----------------------------------------------
    # Plot before resumed training
    # ----------------------------------------------

    plot_reconstruction(
        model,
        samples[4],
        masks[4],
        "before_training.png",
        title=f"Before training - Step {start_step}"
    )

    plot_reconstruction(
        model,
        samples[4],
        masks[4],
        "before_training_zoom.png",
        duration=2.0,
        title=f"Before training - Step {start_step}"
    )

    # ----------------------------------------------
    # Restore RNG state if available
    # ----------------------------------------------

    if checkpoint is not None:

        if "rng_state" in checkpoint:

            torch.set_rng_state(
                checkpoint["rng_state"].cpu()
            )

            print("CPU RNG restored")

        else:

            print(
                "WARNING: Old checkpoint has no "
                "CPU RNG state"
            )

        if DEVICE == "cuda":

            if "cuda_rng_state" in checkpoint:

                torch.cuda.set_rng_state_all(
                    checkpoint["cuda_rng_state"]
                )

                print("CUDA RNG restored")

            else:

                print(
                    "WARNING: Old checkpoint has no "
                    "CUDA RNG state"
                )

        del checkpoint

    # ----------------------------------------------
    # Training information
    # ----------------------------------------------

    print("\n===== Training Configuration =====")

    print("Device:", DEVICE)
    print("Resume:", RESUME)
    print("Start step:", start_step)
    print("Target step:", STEPS)
    print("Remaining steps:", STEPS - start_step)

    print("\nLoss weights:")

    for key, weight in LOSS_WEIGHTS.items():

        print(f"{key:10s}: {weight}")

    if RESUME:

        assert start_step == EXPECTED_START_STEP
        assert start_step > 0

    # ----------------------------------------------
    # Training
    # ----------------------------------------------

    if DEVICE == "cuda":

        torch.cuda.reset_peak_memory_stats()

    synchronize()

    start = time.perf_counter()

    model.train()

    print("\n===== Training Started =====")

    # IMPORTANT:
    # Resume from start_step, NOT from zero

    for step in range(start_step, STEPS):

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

        # Periodic evaluation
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

    total_training_time = (
        previous_training_time + elapsed
    )

    trained_steps = STEPS - start_step

    throughput = trained_steps / max(
        elapsed,
        1e-8
    )

    # ----------------------------------------------
    # Final evaluation
    # ----------------------------------------------

    print("\n===== Per ECG Evaluation =====")

    after = evaluate(
        model,
        samples,
        masks,
        verbose=True
    )

    print_metrics(
        "Original Step 0",
        before
    )

    print_metrics(
        f"Before Resume - Step {start_step}",
        resume_before
    )

    print_metrics(
        f"After Training - Step {STEPS}",
        after
    )

    # ----------------------------------------------
    # Plot reconstruction
    # ----------------------------------------------

    plot_reconstruction(
        model,
        samples[4],
        masks[4],
        "after_training.png",
        title=f"After training - Step {STEPS}"
    )

    plot_reconstruction(
        model,
        samples[4],
        masks[4],
        "after_training_zoom.png",
        duration=2.0,
        title=f"After training - Step {STEPS}"
    )

    # Save all ECG reconstructions

    for i in range(NUM_ECG):

        plot_reconstruction(
            model,
            samples[i],
            masks[i],
            f"ecg_{i + 1:02d}.png",
            title=(
                f"ECG {i + 1:02d} "
                f"- Step {STEPS}"
            )
        )

    # ----------------------------------------------
    # Plot complete history
    # ----------------------------------------------

    plot_loss_curve(
        history,
        start_step=start_step
    )

    plot_weighted_loss(
        history,
        start_step=start_step
    )

    plot_evaluation_curve(
        eval_history,
        zero_baseline,
        start_step=start_step
    )

    # ----------------------------------------------
    # Improvement from step 0
    # ----------------------------------------------

    original_improvement = {
        key: improvement(
            before[key],
            after[key]
        )

        for key in [
            "mae",
            "rmse",
            "diff_mae"
        ]
    }

    # ----------------------------------------------
    # Improvement from resume step
    # ----------------------------------------------

    resume_improvement = {
        key: improvement(
            resume_before[key],
            after[key]
        )

        for key in [
            "mae",
            "rmse",
            "diff_mae"
        ]
    }

    zero_improvement = {
        key: improvement(
            zero_baseline[key],
            after[key]
        )

        for key in [
            "mae",
            "rmse",
            "diff_mae"
        ]
    }

    print("\n===== Improvement From Step 0 =====")

    for key, value in original_improvement.items():

        print(f"{key:20s}: {value:.2f}%")

    print(
        f"\n===== Improvement From Step "
        f"{start_step} ====="
    )

    for key, value in resume_improvement.items():

        print(f"{key:20s}: {value:.2f}%")

    print(
        f"Pearson: "
        f"{resume_before['pearson']:.6f} -> "
        f"{after['pearson']:.6f}"
    )

    print(
        f"Amplitude ratio: "
        f"{resume_before['amplitude_ratio']:.6f} -> "
        f"{after['amplitude_ratio']:.6f}"
    )

    # ----------------------------------------------
    # Final cycle loss
    # ----------------------------------------------

    print("\n===== Final Cycle Loss =====")

    final_total = sum(
        history["total"][-NUM_ECG:]
    ) / NUM_ECG

    for key, weight in LOSS_WEIGHTS.items():

        raw = sum(
            history[key][-NUM_ECG:]
        ) / NUM_ECG

        weighted = sum(
            history[f"weighted_{key}"][-NUM_ECG:]
        ) / NUM_ECG

        percentage = (
            weighted
            / max(final_total, 1e-8)
            * 100
        )

        print(
            f"{key:10s} | "
            f"Raw: {raw:.8f} | "
            f"Weight: {weight:.2f} | "
            f"Weighted: {weighted:.8f} | "
            f"Ratio: {percentage:.2f}%"
        )

    # ----------------------------------------------
    # GPU memory
    # ----------------------------------------------

    peak_vram = 0.0
    peak_reserved = 0.0

    if DEVICE == "cuda":

        peak_vram = (
            torch.cuda.max_memory_allocated()
            / 1024 ** 2
        )

        peak_reserved = (
            torch.cuda.max_memory_reserved()
            / 1024 ** 2
        )

    print("\n===== Training Summary =====")

    print("Start step:", start_step)
    print("Final step:", STEPS)
    print("New training steps:", trained_steps)

    print(
        f"Session training time: {elapsed:.2f} s"
    )

    print(
        f"Total training time: "
        f"{total_training_time:.2f} s"
    )

    print(
        f"Peak allocated VRAM: "
        f"{peak_vram:.2f} MiB"
    )

    print(
        f"Peak reserved VRAM: "
        f"{peak_reserved:.2f} MiB"
    )

    print(
        f"Throughput: {throughput:.2f} ECG/s"
    )

    # ----------------------------------------------
    # Save metrics
    # ----------------------------------------------

    config = get_config()

    metrics = {
        "config": config,

        "resumed": RESUME,

        "source_checkpoint": (
            str(CHECKPOINT_PATH)
            if RESUME else None
        ),

        "start_step": start_step,
        "final_step": STEPS,
        "trained_steps": trained_steps,

        "zero_baseline": zero_baseline,
        "before": before,
        "resume_before": resume_before,
        "after": after,

        "original_improvement": original_improvement,
        "resume_improvement": resume_improvement,
        "zero_improvement": zero_improvement,

        "training_time": elapsed,
        "previous_training_time": previous_training_time,
        "total_training_time": total_training_time,

        "peak_vram_mib": peak_vram,
        "peak_reserved_mib": peak_reserved,
        "throughput": throughput,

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
            indent=4,
            allow_nan=False
        )

    # ----------------------------------------------
    # Save new checkpoint
    # ----------------------------------------------

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),

        "step": STEPS,
        "config": config,

        "history": history,
        "eval_history": eval_history,

        "before": before,
        "resume_before": resume_before,
        "after": after,
        "zero_baseline": zero_baseline,

        "training_time": elapsed,
        "total_training_time": total_training_time,

        "masks": [
            mask.cpu()
            for mask in masks
        ],

        # Save RNG for future resume
        "rng_state": torch.get_rng_state()
    }

    if DEVICE == "cuda":

        checkpoint["cuda_rng_state"] = (
            torch.cuda.get_rng_state_all()
        )

    # Save to temporary file first

    temporary_path = (
        SAVE_DIR / "checkpoint.tmp"
    )

    final_path = (
        SAVE_DIR / "checkpoint.pt"
    )

    torch.save(
        checkpoint,
        temporary_path
    )

    temporary_path.replace(final_path)

    print("\nCheckpoint saved:", final_path)

    # ----------------------------------------------
    # Final checks
    # ----------------------------------------------

    assert len(history["total"]) == STEPS

    assert eval_history["step"][-1] == STEPS

    if (
        after["mae"] < before["mae"]
        and after["rmse"] < before["rmse"]
        and after["diff_mae"] < before["diff_mae"]
        and after["mae"] < zero_baseline["mae"]
        and after["rmse"] < zero_baseline["rmse"]
    ):

        print("\nOVERFIT TEST: PASSED")

    else:

        print("\nOVERFIT TEST: FAILED")

    if RESUME:

        if (
            after["mae"] < resume_before["mae"]
            and after["rmse"] < resume_before["rmse"]
        ):

            print("RESUME IMPROVEMENT: PASSED")

        else:

            print("RESUME IMPROVEMENT: NOT ACHIEVED")

    print(f"\nResults saved to: {SAVE_DIR}")


# ==================================================
# Main
# ==================================================

if __name__ == "__main__":

    print("Device:", DEVICE)
    print("Resume:", RESUME)

    dataset = test_dataset()

    test_training(dataset)
