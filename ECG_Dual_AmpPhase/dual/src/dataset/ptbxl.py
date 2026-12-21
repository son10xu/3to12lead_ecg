from pathlib import Path

import wfdb
import torch
import numpy as np
import pandas as pd

from scipy.signal import (
    butter,
    sosfiltfilt,
    resample_poly
)

from torch.utils.data import Dataset


class PTBXLDataset(Dataset):

    LEADS = [
        "I", "II", "III",
        "AVR", "AVL", "AVF",
        "V1", "V2", "V3",
        "V4", "V5", "V6"
    ]

    def __init__(
        self,
        root,
        split="train",
        signal_length=4096
    ):
        self.root = Path(root)
        self.signal_length = signal_length

        df = pd.read_csv(
            self.root / "ptbxl_database.csv"
        )

        if split == "train":
            df = df[df.strat_fold <= 8]

        elif split == "val":
            df = df[df.strat_fold == 9]

        elif split == "test":
            df = df[df.strat_fold == 10]

        else:
            raise ValueError("Invalid split")

        self.df = df.reset_index(drop=True)

        self.sos = butter(
            4,
            [0.5, 40],
            fs=400,
            btype="bandpass",
            output="sos"
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        path = self.root / row.filename_hr

        record = wfdb.rdrecord(str(path))

        # (5000, 12) -> (12, 5000)
        x = record.p_signal.T

        # Standard lead order
        names = [
            name.upper()
            for name in record.sig_name
        ]

        indices = [
            names.index(lead)
            for lead in self.LEADS
        ]

        x = x[indices]

        # Convert to mV
        for i, original_idx in enumerate(indices):

            unit = record.units[original_idx].lower()

            if unit in ("uv", "µv", "μv"):
                x[i] /= 1000.0

            elif unit == "v":
                x[i] *= 1000.0

            elif unit != "mv":
                raise ValueError(
                    f"Unknown ECG unit: {unit}"
                )

        if not np.isfinite(x).all():
            raise ValueError(
                f"Invalid ECG: {path}"
            )

        assert record.fs == 500

        # 500 Hz -> 400 Hz
        x = resample_poly(
            x,
            up=4,
            down=5,
            axis=-1
        )

        # Bandpass filter
        x = sosfiltfilt(
            self.sos,
            x,
            axis=-1
        )

        # 4000 -> 4096 samples
        length = x.shape[-1]

        if length < self.signal_length:

            x = np.pad(
                x,
                (
                    (0, 0),
                    (0, self.signal_length - length)
                ),
                mode="constant"
            )

        else:
            x = x[:, :self.signal_length]

        x = np.ascontiguousarray(
            x,
            dtype=np.float32
        )

        return torch.from_numpy(x)