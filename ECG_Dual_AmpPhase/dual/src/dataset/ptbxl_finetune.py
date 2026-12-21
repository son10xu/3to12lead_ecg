from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from scipy import signal as sp_signal


STANDARD_LEADS = (
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6",
)

LEAD_ALIASES = {
    "I": "I", "II": "II", "III": "III",
    "AVR": "aVR", "AVL": "aVL", "AVF": "aVF",
    "V1": "V1", "V2": "V2", "V3": "V3",
    "V4": "V4", "V5": "V5", "V6": "V6",
}


def _canonical_lead_name(name: str) -> str:
    key = name.strip().upper().replace("LEAD", "").strip()
    if key in LEAD_ALIASES:
        return LEAD_ALIASES[key]
    raise ValueError(f"Unrecognized ECG lead name: {name!r}")


def _reorder_and_convert_to_mv(
    sig_l_c: np.ndarray,
    sig_names: list[str],
    units: list[str] | None = None,
) -> np.ndarray:
    """
    Convert (L, C) raw WFDB array to (12, L) in STANDARD_LEADS order
    and convert physical units to mV (matching dataset/ptbxl.py).
    """
    name_to_idx = {_canonical_lead_name(n): i for i, n in enumerate(sig_names)}
    indices = [name_to_idx[lead] for lead in STANDARD_LEADS]
    x = sig_l_c[:, indices].T.astype(np.float32, copy=True)

    if units is not None:
        for i, orig_idx in enumerate(indices):
            unit = str(units[orig_idx]).strip().lower()
            if unit in ("uv", "µv", "μv"):
                x[i] /= 1000.0
            elif unit == "v":
                x[i] *= 1000.0
            elif unit != "mv":
                raise ValueError(f"Unknown ECG unit: {unit!r}")

    return x


def preprocess_ptbxl_signal(
    raw_12_l: np.ndarray,
    orig_fs: int = 500,
    target_fs: int = 400,
    valid_length: int = 4000,
    signal_length: int = 4096,
    bandpass: tuple[float, float] | None = (0.5, 40.0),
) -> np.ndarray:
    """
    Resample PTB-XL (500 Hz, 5000 samples) -> 400 Hz (4000 samples),
    apply zero-phase Butterworth order-4 bandpass filter [0.5, 40.0] Hz
    (matching dataset/ptbxl.py & dataset/code15.py),
    and right-pad 96 zeros -> 4096 samples.
    """
    x = np.asarray(raw_12_l, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    if orig_fs != target_fs:
        g = int(np.gcd(target_fs, orig_fs))
        up = target_fs // g
        down = orig_fs // g
        x = sp_signal.resample_poly(x, up=up, down=down, axis=-1).astype(np.float32)

    cur_len = x.shape[-1]
    if cur_len > valid_length:
        x = x[:, :valid_length]
    elif cur_len < valid_length:
        x = np.pad(x, ((0, 0), (0, valid_length - cur_len)), mode="constant")

    if bandpass is not None:
        low, high = bandpass
        sos = sp_signal.butter(4, [low, high], btype="bandpass", fs=target_fs, output="sos")
        x = sp_signal.sosfiltfilt(sos, x, axis=-1).astype(np.float32)

    pad_len = signal_length - valid_length
    if pad_len > 0:
        x = np.pad(x, ((0, 0), (0, pad_len)), mode="constant", constant_values=0.0)

    return np.ascontiguousarray(x, dtype=np.float32)


def _split_folds(split: str) -> tuple[int, ...]:
    if split == "train":
        return (1, 2, 3, 4, 5, 6, 7, 8)
    if split == "val":
        return (9,)
    if split == "test":
        return (10,)
    raise ValueError(f"Unsupported split: {split!r}. Expected 'train', 'val', or 'test'.")


def build_ptbxl_cache(
    ptbxl_root: str | Path,
    cache_dir: str | Path,
    splits: tuple[str, ...] = ("train", "val", "test"),
    bandpass: tuple[float, float] | None = (0.5, 40.0),
    valid_length: int = 4000,
    signal_length: int = 4096,
    overwrite: bool = False,
):
    """
    Pre-extract PTB-XL WFDB records500 -> 400 Hz (4000 + 96 right-pad) float16 numpy memmap files
    per official patient-stratified fold split (1-8 train, 9 val, 10 test).
    Pre-allocates a single buffer per split to avoid peak RAM spikes.
    """
    ptbxl_root = Path(ptbxl_root)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    meta_path = ptbxl_root / "ptbxl_database.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing ptbxl_database.csv in {ptbxl_root}")

    import wfdb
    df = pd.read_csv(meta_path)

    for split in splits:
        npy_path = cache_dir / f"ptbxl_{split}_400hz.npy"
        ids_path = cache_dir / f"ptbxl_{split}_ids.npy"

        if npy_path.is_file() and ids_path.is_file() and not overwrite:
            arr = np.load(npy_path, mmap_mode="r")
            print(f"[CACHE] Reusing existing {split}: {npy_path} | shape={arr.shape}", flush=True)
            continue

        folds = _split_folds(split)
        sub_df = df[df["strat_fold"].isin(folds)].reset_index(drop=True)
        n_total = len(sub_df)
        print(f"[CACHE] Building {split} split ({n_total} records, folds={folds}, bp={bandpass})...", flush=True)

        buf = np.empty((n_total, 12, signal_length), dtype=np.float16)
        valid_ids = np.empty((n_total,), dtype=np.int64)
        count = 0
        skipped = 0

        for idx, row in sub_df.iterrows():
            rec_rel = str(row["filename_hr"])
            rec_path = ptbxl_root / rec_rel
            try:
                sig, fields = wfdb.rdsamp(str(rec_path))
                if not np.isfinite(sig).all() or not np.any(sig):
                    skipped += 1
                    continue
                sig_12 = _reorder_and_convert_to_mv(sig, fields["sig_name"], fields.get("units"))
                orig_fs = int(round(fields.get("fs", 500)))
                proc = preprocess_ptbxl_signal(
                    sig_12,
                    orig_fs=orig_fs,
                    target_fs=400,
                    valid_length=valid_length,
                    signal_length=signal_length,
                    bandpass=bandpass,
                )
                if not np.isfinite(proc).all():
                    skipped += 1
                    continue
                buf[count] = proc.astype(np.float16)
                valid_ids[count] = int(row["ecg_id"])
                count += 1
            except Exception:
                skipped += 1

            if (idx + 1) % 2000 == 0 or (idx + 1) == n_total:
                print(f"  [{split}] {idx + 1}/{n_total} processed (valid={count}, skipped={skipped})", flush=True)

        if count == 0:
            raise RuntimeError(f"No valid PTB-XL records found for split={split} in {ptbxl_root}")

        np.save(npy_path, buf[:count])
        np.save(ids_path, valid_ids[:count])
        del buf, valid_ids
        print(f"[CACHE] Saved {npy_path} | count={count} | skipped={skipped}", flush=True)


class PTBXL400Dataset(Dataset):
    """
    PTB-XL 400 Hz (4000 valid + 96 zero-pad = 4096) Dataset.
    Supports both fast prebuilt .npy memmap cache and on-the-fly WFDB loading.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        cache_dir: str | Path | None = None,
        valid_length: int = 4000,
        signal_length: int = 4096,
        bandpass: tuple[float, float] | None = (0.5, 40.0),
    ):
        self.root = Path(root)
        self.split = split
        self.valid_length = valid_length
        self.signal_length = signal_length
        self.bandpass = bandpass

        self.cache_arr = None
        self.ecg_ids = None
        self.records = None

        if cache_dir is not None:
            npy_path = Path(cache_dir) / f"ptbxl_{split}_400hz.npy"
            ids_path = Path(cache_dir) / f"ptbxl_{split}_ids.npy"
            if npy_path.is_file() and ids_path.is_file():
                self.cache_arr = np.load(npy_path, mmap_mode="r")
                self.ecg_ids = np.load(ids_path)
                return

        meta_path = self.root / "ptbxl_database.csv"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing ptbxl_database.csv in {self.root}")

        df = pd.read_csv(meta_path)
        folds = _split_folds(split)
        sub_df = df[df["strat_fold"].isin(folds)].reset_index(drop=True)
        self.records = [
            (int(r["ecg_id"]), str(r["filename_hr"]))
            for _, r in sub_df.iterrows()
        ]

    def __len__(self) -> int:
        if self.cache_arr is not None:
            return int(self.cache_arr.shape[0])
        return len(self.records)

    def __getitem__(self, idx: int) -> torch.Tensor:
        if self.cache_arr is not None:
            x = np.array(self.cache_arr[idx], dtype=np.float32, copy=True)
            return torch.from_numpy(x)

        import wfdb
        _, rec_rel = self.records[idx]
        sig, fields = wfdb.rdsamp(str(self.root / rec_rel))
        sig_12 = _reorder_and_convert_to_mv(sig, fields["sig_name"], fields.get("units"))
        orig_fs = int(round(fields.get("fs", 500)))
        proc = preprocess_ptbxl_signal(
            sig_12,
            orig_fs=orig_fs,
            target_fs=400,
            valid_length=self.valid_length,
            signal_length=self.signal_length,
            bandpass=self.bandpass,
        )
        return torch.from_numpy(proc)
