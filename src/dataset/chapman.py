"""Chapman WFDB records adapted to the fine-tuned five-second protocol."""
from pathlib import Path

import numpy as np
import torch
import wfdb
from scipy.signal import butter, resample_poly, sosfiltfilt
from torch.utils.data import Dataset

from .ptbxl_finetune import _reorder_and_convert_to_mv


def protocol_windows(signal, fields):
    """Match bima_protocol.build_protocol: filter 10 s, QC two 5 s windows.

    Returns (window_index, padded_tensor) pairs and explicit QC exclusions.
    Float16 round-trip matches the training cache; no amplitude normalization.
    """
    if fields['fs'] != 500:
        raise ValueError(f"Expected 500 Hz, got {fields['fs']}")
    x = _reorder_and_convert_to_mv(
        signal, fields['sig_name'], fields.get('units')).astype(np.float64)
    if x.shape[1] < 5000 or not np.isfinite(x[:, :5000]).all():
        return [], [{'window': None, 'reason': 'short/nonfinite'}]
    sos = butter(3, [0.5, 40], btype='bandpass', fs=500, output='sos')
    x = sosfiltfilt(sos, x[:, :5000], axis=-1)
    windows, exclusions = [], []
    for w in range(2):
        segment = x[:, w * 2500:(w + 1) * 2500]
        if not np.isfinite(segment).all() or (segment.std(-1) < .005).any():
            exclusions.append({'window': w, 'reason': 'flat/nonfinite'})
            continue
        segment = resample_poly(segment, 4, 5, axis=-1).astype(np.float16)
        if not np.isfinite(segment).all():
            exclusions.append({'window': w, 'reason': 'nonfinite after float16 conversion'})
            continue
        padded = np.zeros((12, 4096), dtype=np.float32)
        padded[:, :2000] = segment
        windows.append((w, torch.from_numpy(padded)))
    return windows, exclusions


class ChapmanDataset(Dataset):
    """Discover nested .hea/.mat files; retain record IDs and all QC failures."""

    def __init__(self, root, samples=None, seed=42):
        self.root = Path(root).resolve()
        self.records = sorted(p.relative_to(self.root).with_suffix('')
                              for p in self.root.rglob('*.hea'))
        self.total_records = len(self.records)
        if not self.records:
            raise FileNotFoundError(f'No WFDB .hea files under {self.root}')
        if samples is not None:
            if samples < 1:
                raise ValueError('samples must be positive')
            indices = np.sort(np.random.default_rng(seed).choice(
                len(self.records), min(samples, len(self.records)), replace=False))
            self.records = [self.records[i] for i in indices]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index].as_posix()
        try:
            signal, fields = wfdb.rdsamp(str(self.root / record))
            windows, exclusions = protocol_windows(signal, fields)
        except (OSError, ValueError, KeyError, IndexError) as error:
            windows = []
            exclusions = [{'window': None, 'reason': f'{type(error).__name__}: {error}'}]
        return {'record_id': record, 'windows': windows, 'exclusions': exclusions}


def collate_records(records):
    # Records can have zero, one, or two valid windows.
    return records
