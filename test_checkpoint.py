import sys
import json
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import wfdb
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, resample_poly

sys.path.insert(0, "src")

from model.ssl.pretrain_model import ECGPretrainModel


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA = (
    ROOT / "data/ptbxl/ptb-xl-1.0.3"
    / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
)

CHECKPOINT = ROOT / "checkpoints/code15_full_ddp/last.pt"

OUTPUT = ROOT / "results/checkpoint_test"

NUM_SAMPLES = 8

FS = 400
SIGNAL_LENGTH = 4096

LEADS = [
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6"
]

OBSERVED_LEADS = ["I", "II", "V2"]

OBSERVED_INDICES = [
    LEADS.index(lead)
    for lead in OBSERVED_LEADS
]

MISSING_INDICES = [
    i for i in range(12)
    if i not in OBSERVED_INDICES
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

assert CHECKPOINT.is_file(), CHECKPOINT
assert (DATA / "ptbxl_database.csv").is_file(), DATA

OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("PTB-XL ZERO-SHOT CHECKPOINT TEST")
print("=" * 70)
print("Device:", DEVICE)
print("Checkpoint:", CHECKPOINT)
print("Observed leads:", OBSERVED_LEADS)
print("Missing leads:", [LEADS[i] for i in MISSING_INDICES])
print("Test samples:", NUM_SAMPLES)


# ============================================================
# 2. LOAD CHECKPOINT
# ============================================================

print("\nLoading checkpoint...", flush=True)

ckpt = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

STEP = ckpt["global_step"]
EPOCH = ckpt["epoch"]

print("Epoch:", EPOCH)
print("Global step:", STEP)

OUTPUT = OUTPUT / f"step_{STEP}"
OUTPUT.mkdir(parents=True, exist_ok=True)

model = ECGPretrainModel(
    num_leads=12,
    signal_length=4096,
    dim=512,
    predictor_hidden_dim=1024,
    momentum=0.996
)

state_dict = {
    key.removeprefix("module."): value
    for key, value in ckpt["model"].items()
}

model.load_state_dict(
    state_dict,
    strict=True
)

del ckpt
del state_dict

model = model.to(DEVICE)
model.eval()

print("MODEL LOAD SUCCESS", flush=True)


# ============================================================
# 3. LOAD PTB-XL TEST SET
# ============================================================

metadata = pd.read_csv(
    DATA / "ptbxl_database.csv"
)

test_df = metadata[
    metadata["strat_fold"] == 10
].copy()

print("Total PTB-XL test ECGs:", len(test_df))

samples = test_df.sample(
    n=min(NUM_SAMPLES, len(test_df)),
    random_state=42
)

sos = butter(
    4,
    [0.5, 40],
    btype="bandpass",
    fs=FS,
    output="sos"
)


# ============================================================
# 4. PREPROCESSING
# ============================================================

def load_ecg(filename):

    signal, fields = wfdb.rdsamp(
        str(DATA / filename)
    )

    source_fs = int(fields["fs"])

    # Ensure standard lead order
    source_leads = [
        name.upper()
        for name in fields["sig_name"]
    ]

    indices = [
        source_leads.index(name.upper())
        for name in LEADS
    ]

    signal = signal[:, indices]

    # Convert units to mV
    for i, index in enumerate(indices):

        unit = fields["units"][index].lower()

        if unit in ["uv", "µv", "μv"]:
            signal[:, i] /= 1000.0

        elif unit == "v":
            signal[:, i] *= 1000.0

        elif unit != "mv":
            raise ValueError(f"Unknown unit: {unit}")

    if not np.isfinite(signal).all():
        raise ValueError("Non-finite ECG")

    # Resample 500 Hz -> 400 Hz
    if source_fs != FS:

        from math import gcd

        factor = gcd(source_fs, FS)

        signal = resample_poly(
            signal,
            FS // factor,
            source_fs // factor,
            axis=0
        )

    # Bandpass filtering
    signal = sosfiltfilt(
        sos,
        signal,
        axis=0
    )

    signal = signal.T.astype(np.float32)

    # Crop or pad to 4096
    signal = signal[:, :SIGNAL_LENGTH]

    valid_length = signal.shape[-1]

    pad = SIGNAL_LENGTH - valid_length

    if pad > 0:

        left = pad // 2
        right = pad - left

        signal = np.pad(
            signal,
            ((0, 0), (left, right)),
            mode="constant"
        )

    else:
        left = 0

    valid_slice = slice(
        left,
        left + valid_length
    )

    return (
        torch.from_numpy(
            np.ascontiguousarray(signal)
        ),
        valid_slice
    )


# ============================================================
# 5. INFERENCE
# ============================================================

@torch.inference_mode()
def reconstruct(ecg):

    x = ecg.unsqueeze(0).to(DEVICE)

    mask = torch.ones(
        (1, 12),
        dtype=torch.bool,
        device=DEVICE
    )

    mask[:, OBSERVED_INDICES] = False

    x_masked = x.masked_fill(
        mask.unsqueeze(-1),
        0.0
    )

    # Student-only inference
    output = model.student(
        x_masked,
        mask
    )

    pred = output["waveform_pred"]

    expected_shape = (
        len(MISSING_INDICES),
        SIGNAL_LENGTH
    )

    assert tuple(pred.shape) == expected_shape, (
        f"Unexpected prediction shape: {pred.shape}"
    )

    reconstructed = x_masked.clone()

    reconstructed[mask] = pred

    if not torch.isfinite(reconstructed).all():
        raise RuntimeError("Non-finite reconstruction")

    return reconstructed[0].cpu().numpy()


# ============================================================
# 6. METRICS
# ============================================================

def calculate_metrics(target, pred):

    target = target.astype(np.float64)
    pred = pred.astype(np.float64)

    error = pred - target

    mae = np.mean(np.abs(error))

    rmse = np.sqrt(
        np.mean(error ** 2)
    )

    diff_mae = np.mean(
        np.abs(
            np.diff(pred) - np.diff(target)
        )
    )

    if np.std(target) > 1e-8 and np.std(pred) > 1e-8:

        pearson = np.corrcoef(
            target,
            pred
        )[0, 1]

    else:
        pearson = np.nan

    target_amp = np.ptp(target)

    amplitude_ratio = (
        np.ptp(pred) / target_amp
        if target_amp > 1e-8
        else np.nan
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "diff_mae": float(diff_mae),
        "pearson": float(pearson),
        "amplitude_ratio": float(amplitude_ratio),
        "zero_mae": float(np.mean(np.abs(target))),
        "zero_rmse": float(np.sqrt(np.mean(target ** 2))),
    }


# ============================================================
# 7. VISUALIZATION
# ============================================================

def plot_ecg(ecg_id, target, reconstructed, metrics):

    time = np.arange(target.shape[-1]) / FS

    fig, axes = plt.subplots(
        6, 2,
        figsize=(18, 15),
        sharex=True
    )

    axes = axes.flatten()

    for i, ax in enumerate(axes):

        ax.plot(
            time,
            target[i],
            color="black",
            linewidth=0.8,
            label="Ground Truth"
        )

        if i in OBSERVED_INDICES:

            ax.set_title(
                f"{LEADS[i]} - Observed",
                color="green"
            )

        else:

            ax.plot(
                time,
                reconstructed[i],
                color="red",
                linewidth=0.8,
                alpha=0.85,
                label="Reconstructed"
            )

            m = metrics[LEADS[i]]

            ax.set_title(
                f"{LEADS[i]} - Reconstructed | "
                f"MAE={m['mae']:.4f} | "
                f"PCC={m['pearson']:.3f}"
            )

        ax.set_ylabel("mV")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", fontsize=8)

    for ax in axes[-2:]:
        ax.set_xlabel("Time (s)")

    fig.suptitle(
        f"PTB-XL ECG {ecg_id} | "
        f"3-to-12 Lead Reconstruction | "
        f"Step {STEP}",
        fontsize=16
    )

    fig.tight_layout()

    path = OUTPUT / f"ecg_{ecg_id}.png"

    fig.savefig(
        path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", path)


# ============================================================
# 8. RUN TEST
# ============================================================

all_metrics = []

for index, (_, row) in enumerate(
    samples.iterrows(),
    start=1
):

    ecg_id = int(row["ecg_id"])

    print("\n" + "=" * 70)
    print(f"ECG {index}/{len(samples)}")
    print("ECG ID:", ecg_id)

    ecg, valid_slice = load_ecg(
        row["filename_hr"]
    )

    reconstructed = reconstruct(ecg)

    # Exclude artificial zero padding from metrics
    target = ecg.numpy()[:, valid_slice]
    reconstructed = reconstructed[:, valid_slice]

    lead_metrics = {}

    for i in MISSING_INDICES:

        m = calculate_metrics(
            target[i],
            reconstructed[i]
        )

        lead_metrics[LEADS[i]] = m

        all_metrics.append({
            "ecg_id": ecg_id,
            "lead": LEADS[i],
            **m
        })

    df_ecg = pd.DataFrame(
        lead_metrics
    ).T

    print(
        df_ecg[
            ["mae", "rmse", "pearson", "amplitude_ratio"]
        ].round(4)
    )

    print(
        "Mean MAE:",
        round(df_ecg["mae"].mean(), 6)
    )

    print(
        "Mean RMSE:",
        round(df_ecg["rmse"].mean(), 6)
    )

    print(
        "Mean Pearson:",
        round(df_ecg["pearson"].mean(), 6)
    )

    plot_ecg(
        ecg_id,
        target,
        reconstructed,
        lead_metrics
    )


# ============================================================
# 9. SUMMARY
# ============================================================

df = pd.DataFrame(all_metrics)

df.to_csv(
    OUTPUT / "metrics.csv",
    index=False
)

metric_columns = [
    "mae",
    "rmse",
    "diff_mae",
    "pearson",
    "amplitude_ratio",
    "zero_mae",
    "zero_rmse"
]

mean_metrics = df[metric_columns].mean()

per_lead = df.groupby("lead")[
    metric_columns
].mean()

per_lead.to_csv(
    OUTPUT / "per_lead_metrics.csv"
)

summary = {
    "checkpoint": str(CHECKPOINT),
    "global_step": STEP,
    "epoch": EPOCH,
    "dataset": "PTB-XL",
    "strat_fold": 10,
    "num_ecgs": int(df["ecg_id"].nunique()),
    "num_missing_leads": len(df),
    "observed_leads": OBSERVED_LEADS,
    "valid_pearson_count": int(df["pearson"].count()),
    **{
        key: float(value) if np.isfinite(value) else None
        for key, value in mean_metrics.items()
    }
}

for metric in ["mae", "rmse"]:

    baseline = summary[f"zero_{metric}"]

    summary[f"{metric}_improvement_percent"] = (
        100 * (baseline - summary[metric]) / baseline
        if baseline > 0
        else None
    )

with open(OUTPUT / "summary.json", "w") as f:

    json.dump(
        summary,
        f,
        indent=4,
        allow_nan=False
    )

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(json.dumps(summary, indent=4))

print("\nPER-LEAD METRICS")
print(per_lead.round(4))

if DEVICE.type == "cuda":

    print(
        "\nPeak GPU memory:",
        round(
            torch.cuda.max_memory_allocated() / 1024**2,
            2
        ),
        "MiB"
    )

print("\nResults:", OUTPUT)
print("TEST COMPLETED")
