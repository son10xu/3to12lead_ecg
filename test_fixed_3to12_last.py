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

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=ROOT / "checkpoints/code15_full_ddp/last.pt", type=Path)
parser.add_argument("--num-samples", type=int, default=0, help="0 = full test fold")
args = parser.parse_args()
CHECKPOINT = args.checkpoint.resolve()

OUTPUT = ROOT / "results/benchmark_3to12_I_II_V2"

NUM_SAMPLES = args.num_samples
TOP_K = 3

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

samples = test_df if NUM_SAMPLES == 0 else test_df.sample(
    n=min(NUM_SAMPLES, len(test_df)), random_state=42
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



# Fixed I, II, V2 benchmark. Metrics on valid, filtered samples only.
rows = []
for n, (_, row) in enumerate(samples.iterrows(), 1):
    ecg, valid = load_ecg(row["filename_hr"])
    target = ecg.numpy()[:, valid]
    pred = reconstruct(ecg)[:, valid]
    for i, lead in enumerate(LEADS):
        m = calculate_metrics(target[i], pred[i])
        energy = float(np.sum(target[i].astype(np.float64)**2))
        error = float(np.sum((target[i].astype(np.float64)-pred[i])**2))
        m["snr_db"] = 10*np.log10(energy/error) if energy > 0 and error > 0 else (np.inf if energy > 0 else np.nan)
        m["prd_percent"] = 100*np.sqrt(error/energy) if energy > 0 else np.nan
        rows.append(dict(ecg_id=int(row["ecg_id"]), lead=lead, observed=i in OBSERVED_INDICES, **m))
    if n % 50 == 0 or n == len(samples):
        print(f"{n}/{len(samples)} ECGs", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUTPUT / "metrics.csv", index=False)
missing = df[~df.observed]
chest = missing[missing.lead.str.startswith("V")]
cols = ["mae", "rmse", "diff_mae", "pearson", "amplitude_ratio", "snr_db", "prd_percent"]
summary = []
for name, group in [("missing_9", missing), ("missing_chest_5", chest), ("all_12", df)]:
    rec = {"group": name, "n_ecg": group.ecg_id.nunique(), "n_leads": len(group), "valid_pcc": group.pearson.count()}
    for col in cols:
        values = group[col]
        # Infinite SNR for exact copies is retained, not clipped.
        rec[f"mean_{col}"] = values.mean()
        rec[f"median_{col}"] = values.median()
    summary.append(rec)
summary = pd.DataFrame(summary)
summary.to_csv(OUTPUT / "comparison_summary.csv", index=False)
missing.groupby("lead")[cols].agg(["mean", "median", "count"]).to_csv(OUTPUT / "per_lead_metrics.csv")
with open(OUTPUT / "protocol.json", "w") as f:
    json.dump(dict(checkpoint=str(CHECKPOINT), step=int(STEP), epoch=int(EPOCH), observed_leads=OBSERVED_LEADS, fold=10, fs=FS, bandpass=[0.5,40], ecg_ids=[int(x) for x in samples.ecg_id]), f, indent=2)
print(summary.to_string(index=False))
print("Results:", OUTPUT)
