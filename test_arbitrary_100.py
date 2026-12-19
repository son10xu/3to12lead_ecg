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

OUTPUT = ROOT / "results/arbitrary_lead_test_100"

NUM_SAMPLES = 100
TOP_K = 5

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

# ============================================================
# ARBITRARY MISSING-LEAD EVALUATION
# ============================================================

from itertools import combinations

MASKS_PER_K = 5
SEED = 42

rng = np.random.default_rng(SEED)

all_metrics = []

# Generate fixed masks for fair checkpoint comparison
mask_bank = {}

for k in range(1, 12):

    candidates = list(combinations(range(12), k))

    selected = rng.choice(
        len(candidates),
        size=min(MASKS_PER_K, len(candidates)),
        replace=False
    )

    mask_bank[k] = [
        list(candidates[i])
        for i in selected
    ]


@torch.inference_mode()
def reconstruct_arbitrary(ecg, missing_indices):

    x = ecg.unsqueeze(0).to(DEVICE)

    mask = torch.zeros(
        (1, 12),
        dtype=torch.bool,
        device=DEVICE
    )

    mask[:, missing_indices] = True

    x_masked = x.masked_fill(
        mask.unsqueeze(-1),
        0.0
    )

    output = model.student(
        x_masked,
        mask
    )

    pred = output["waveform_pred"]

    assert pred.shape == (
        len(missing_indices),
        SIGNAL_LENGTH
    ), pred.shape

    reconstructed = x_masked.clone()
    reconstructed[mask] = pred

    assert torch.isfinite(reconstructed).all()

    return reconstructed[0].cpu().numpy()


print("=" * 70)
print("ARBITRARY MISSING-LEAD TEST")
print("Missing leads: 1-11")
print("Masks per K:", MASKS_PER_K)
print("ECGs:", len(samples))
print("=" * 70)

# Load each ECG only once
ecg_cache = []

for _, row in samples.iterrows():

    ecg_id = int(row["ecg_id"])

    ecg, valid_slice = load_ecg(
        row["filename_hr"]
    )

    ecg_cache.append(
        (ecg_id, ecg, valid_slice)
    )


for k in range(1, 12):

    print("\n" + "=" * 70)
    print(f"Missing leads: {k}")
    print(f"Observed leads: {12-k}")
    print("=" * 70)

    k_metrics = []
    best_cases = []

    plot_dir = OUTPUT / f"missing_{k:02d}"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for ecg_id, ecg, valid_slice in ecg_cache:

        for mask_id, missing_indices in enumerate(
            mask_bank[k]
        ):

            observed_indices = [
                i for i in range(12)
                if i not in missing_indices
            ]

            reconstructed = reconstruct_arbitrary(
                ecg,
                missing_indices
            )

            target = ecg.numpy()[:, valid_slice]
            reconstructed = reconstructed[:, valid_slice]

            case_metrics = []

            for i in missing_indices:

                m = calculate_metrics(
                    target[i],
                    reconstructed[i]
                )

                record = {
                    "ecg_id": ecg_id,
                    "missing_count": k,
                    "observed_count": 12-k,
                    "mask_id": mask_id,
                    "observed_leads": ",".join(
                        LEADS[j]
                        for j in observed_indices
                    ),
                    "missing_leads": ",".join(
                        LEADS[j]
                        for j in missing_indices
                    ),
                    "lead": LEADS[i],
                    **m
                }

                all_metrics.append(record)
                k_metrics.append(record)
                case_metrics.append(m)

            # Rank complete cases, not individual leads.
            pccs = np.array([m["pearson"] for m in case_metrics])
            mean_rmse = float(np.mean([m["rmse"] for m in case_metrics]))
            if np.isfinite(pccs).all():
                mean_pcc = float(pccs.mean())
                rank_key = (mean_pcc, -mean_rmse, -ecg_id, -mask_id)
                if len(best_cases) < TOP_K or rank_key > best_cases[-1][0]:
                    best_cases.append((rank_key, {
                        "ecg_id": ecg_id, "mask_id": mask_id,
                        "missing_count": k, "observed_count": 12-k,
                        "missing_leads": ",".join(LEADS[i] for i in missing_indices),
                        "observed_leads": ",".join(LEADS[i] for i in observed_indices),
                        "pearson": mean_pcc, "rmse": mean_rmse,
                        "mae": float(np.mean([m["mae"] for m in case_metrics])),
                    }, target.copy(), reconstructed.copy(), list(missing_indices)))
                    best_cases.sort(key=lambda item: item[0], reverse=True)
                    best_cases = best_cases[:TOP_K]

            # Plot one mask per ECG for each K
            if mask_id == 0:

                time = np.arange(
                    target.shape[-1]
                ) / FS

                fig, axes = plt.subplots(
                    6, 2,
                    figsize=(18, 15),
                    sharex=True
                )

                for i, ax in enumerate(axes.flatten()):

                    ax.plot(
                        time,
                        target[i],
                        color="black",
                        linewidth=0.8,
                        label="Ground Truth"
                    )

                    if i in missing_indices:

                        ax.plot(
                            time,
                            reconstructed[i],
                            color="red",
                            linewidth=0.8,
                            label="Reconstructed"
                        )

                        ax.set_title(
                            f"{LEADS[i]} - Missing",
                            color="red"
                        )

                    else:

                        ax.set_title(
                            f"{LEADS[i]} - Observed",
                            color="green"
                        )

                    ax.set_ylabel("mV")
                    ax.grid(alpha=0.2)
                    ax.legend(fontsize=8)

                for ax in axes[-1]:
                    ax.set_xlabel("Time (s)")

                fig.suptitle(
                    f"ECG {ecg_id} | "
                    f"{12-k} observed | "
                    f"{k} missing | "
                    f"Step {STEP}"
                )

                fig.tight_layout()

                fig.savefig(
                    plot_dir / f"ecg_{ecg_id}.png",
                    dpi=120
                )

                plt.close(fig)

        print(f"ECG {ecg_id}: completed", flush=True)

    # Save top cases across every ECG and mask for this K.
    best_dir = OUTPUT / "best_waveforms" / f"missing_{k:02d}"
    best_dir.mkdir(parents=True, exist_ok=True)
    best_rows = []
    for rank, (_, info, target_best, pred_best, missing_best) in enumerate(best_cases, 1):
        time = np.arange(target_best.shape[-1]) / FS
        fig, axes = plt.subplots(6, 2, figsize=(18, 15), sharex=True)
        for i, ax in enumerate(axes.flatten()):
            ax.plot(time, target_best[i], color="black", linewidth=0.8, label="Ground Truth")
            if i in missing_best:
                ax.plot(time, pred_best[i], color="red", linewidth=0.8, label="Reconstructed")
                m = calculate_metrics(target_best[i], pred_best[i])
                ax.set_title(f"{LEADS[i]} - Missing | PCC={m['pearson']:.3f} | RMSE={m['rmse']:.4f}")
            else:
                ax.set_title(f"{LEADS[i]} - Observed", color="green")
            ax.set_ylabel("mV")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel("Time (s)")
        fig.suptitle(f"Rank {rank} | ECG {info['ecg_id']} | Mask {info['mask_id']} | "
                     f"{k} missing | PCC={info['pearson']:.4f} | RMSE={info['rmse']:.4f} | Step {STEP}")
        fig.tight_layout()
        filename = f"rank_{rank:02d}_ecg_{info['ecg_id']}_mask_{info['mask_id']}.png"
        fig.savefig(best_dir / filename, dpi=160)
        plt.close(fig)
        best_rows.append({"rank": rank, **info, "image": filename})
    pd.DataFrame(best_rows).to_csv(best_dir / "ranking.csv", index=False)

    df_k = pd.DataFrame(k_metrics)

    print(f"\nRESULT K={k}")

    for metric in [
        "mae",
        "rmse",
        "pearson",
        "amplitude_ratio"
    ]:

        print(
            f"{metric}: "
            f"{df_k[metric].mean():.6f}"
        )


# ============================================================
# SAVE METRICS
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

summary = df.groupby(
    "missing_count"
)[metric_columns].mean()

summary.insert(
    0,
    "observed_count",
    12 - summary.index
)

summary["evaluated_leads"] = df.groupby(
    "missing_count"
).size()

summary["valid_pearson_count"] = df.groupby(
    "missing_count"
)["pearson"].count()

for metric in ["mae", "rmse"]:

    baseline = summary[f"zero_{metric}"]

    summary[f"{metric}_improvement_percent"] = (
        100 * (baseline - summary[metric])
        / baseline.replace(0, np.nan)
    )

summary.to_csv(
    OUTPUT / "per_missing_count.csv"
)

df.groupby(
    ["missing_count", "lead"]
)[metric_columns].mean().to_csv(
    OUTPUT / "per_lead_metrics.csv"
)

with open(OUTPUT / "mask_bank.json", "w") as f:
    json.dump(mask_bank, f, indent=4)


# ============================================================
# PLOT METRICS VS MISSING COUNT
# ============================================================

for metric in metric_columns[:5]:

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.plot(
        summary.index,
        summary[metric],
        marker="o",
        linewidth=2,
        label="Model"
    )

    baseline = f"zero_{metric}"

    if baseline in summary.columns:

        ax.plot(
            summary.index,
            summary[baseline],
            marker="s",
            linestyle="--",
            label="Zero baseline"
        )

    if metric == "amplitude_ratio":
        ax.axhline(1, linestyle="--", color="gray")

    ax.set_xlabel("Number of missing leads")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"{metric.upper()} - Step {STEP}")
    ax.set_xticks(range(1, 12))
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"{metric}_vs_missing.png",
        dpi=160
    )

    plt.close(fig)


print("\n" + "=" * 70)
print("FINAL RESULTS")
print("=" * 70)

print(summary.round(5).to_string())

print("\nTotal reconstructed leads:", len(df))
print("Results:", OUTPUT)
print("TEST COMPLETED")
