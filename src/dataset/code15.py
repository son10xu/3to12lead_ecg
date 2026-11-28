
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from scipy.signal import butter, sosfiltfilt
from torch.utils.data import Dataset


class CODE15Dataset(Dataset):

    LEADS = (
        "I", "II", "III",
        "aVR", "aVL", "aVF",
        "V1", "V2", "V3",
        "V4", "V5", "V6",
    )

    def __init__(
        self,
        root,
        split="train",
        seed=42,
        train_ratio=0.90,
        val_ratio=0.05,
        test_ratio=0.05,
        bandpass=True,
        lowcut=0.5,
        highcut=40.0,
        filter_order=4,
    ):
        super().__init__()

        self.root = Path(root)
        self.split = split
        self.seed = seed

        self.sampling_rate = 400
        self.signal_length = 4096
        self.num_leads = 12

        self.bandpass = bandpass

        self._handles = {}
        self._pid = None

        # Validate configuration
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")

        ratios = (train_ratio, val_ratio, test_ratio)

        if any(r <= 0 for r in ratios):
            raise ValueError("Split ratios must be positive")

        if not np.isclose(sum(ratios), 1.0):
            raise ValueError("Split ratios must sum to 1")

        if not self.root.is_dir():
            raise FileNotFoundError(self.root)

        # Load metadata
        csv_path = self.root / "exams.csv"

        if not csv_path.exists():
            raise FileNotFoundError(csv_path)

        metadata = pd.read_csv(
            csv_path,
            usecols=[
                "exam_id",
                "patient_id",
                "trace_file",
            ],
        )

        metadata = metadata.dropna(
            subset=["exam_id", "patient_id", "trace_file"]
        ).copy()

        metadata["exam_id"] = metadata["exam_id"].astype("int64")
        metadata["patient_id"] = metadata["patient_id"].astype("int64")

        metadata = metadata[metadata["exam_id"] != 0]

        if metadata["exam_id"].duplicated().any():
            raise ValueError("Duplicate exam IDs in metadata")

        # Global patient-level split
        patients = np.sort(
            metadata["patient_id"].unique()
        )

        rng = np.random.default_rng(seed)
        rng.shuffle(patients)

        n_patients = len(patients)

        n_train = int(n_patients * train_ratio)
        n_val = int(n_patients * val_ratio)

        patient_splits = {
            "train": patients[:n_train],
            "val": patients[n_train:n_train + n_val],
            "test": patients[n_train + n_val:],
        }

        selected_patients = patient_splits[split]

        metadata = metadata[
            metadata["patient_id"].isin(selected_patients)
        ].copy()

        metadata = metadata.set_index("exam_id")

        # Discover available HDF5 parts
        self.hdf5_files = sorted(
            self.root.rglob("exams_part*.hdf5")
        )

        if not self.hdf5_files:
            raise FileNotFoundError(
                f"No HDF5 files found in {self.root}"
            )

        filenames = [p.name for p in self.hdf5_files]

        if len(filenames) != len(set(filenames)):
            raise ValueError("Duplicate HDF5 filenames")

        # Build exam index
        self.records = []
        seen_exam_ids = set()

        # Data Quality Control
        invalid_exam_ids = set()

        invalid_path = os.environ.get("CODE15_INVALID_CSV")

        if invalid_path:
            invalid_path = Path(invalid_path)

            if not invalid_path.is_file():
                raise FileNotFoundError(invalid_path)

            invalid_df = pd.read_csv(invalid_path)

            invalid_exam_ids = set(
                invalid_df["exam_id"].astype("int64")
            )

            print(
                f"[QC] Loaded {len(invalid_exam_ids)} "
                "invalid ECG IDs"
            )

        for file_idx, path in enumerate(self.hdf5_files):

            with h5py.File(path, "r") as f:

                if "exam_id" not in f or "tracings" not in f:
                    raise KeyError(
                        f"Missing exam_id or tracings: {path}"
                    )

                exam_ids = f["exam_id"][:]
                tracings = f["tracings"]

                expected_shape = (
                    len(exam_ids),
                    self.signal_length,
                    self.num_leads,
                )

                if tracings.shape != expected_shape:
                    raise ValueError(
                        f"Invalid shape in {path}: "
                        f"{tracings.shape}"
                    )

                # Select metadata corresponding to this part
                part_metadata = metadata[
                    metadata["trace_file"] == path.name
                ]

                patient_map = (
                    part_metadata["patient_id"].to_dict()
                )

                for row_idx, exam_id in enumerate(exam_ids):

                    exam_id = int(exam_id)

                    # Ignore dummy record
                    if exam_id == 0 or exam_id in invalid_exam_ids:
                        continue

                    if exam_id in seen_exam_ids:
                        raise ValueError(
                            f"Duplicate HDF5 exam ID: {exam_id}"
                        )

                    seen_exam_ids.add(exam_id)

                    if exam_id not in patient_map:
                        continue

                    self.records.append(
                        (
                            file_idx,
                            row_idx,
                            exam_id,
                            int(patient_map[exam_id]),
                        )
                    )

        if not self.records:
            raise RuntimeError(
                f"No valid ECG records for split={split}"
            )

        self.patient_ids = np.array(
            sorted({r[3] for r in self.records}),
            dtype=np.int64,
        )

        self.exam_ids = np.array(
            [r[2] for r in self.records],
            dtype=np.int64,
        )

        # Bandpass filter
        self.sos = None

        if self.bandpass:

            if not 0 < lowcut < highcut < self.sampling_rate / 2:
                raise ValueError("Invalid bandpass frequencies")

            self.sos = butter(
                filter_order,
                [lowcut, highcut],
                btype="bandpass",
                fs=self.sampling_rate,
                output="sos",
            )

    def __len__(self):
        return len(self.records)

    def _get_handle(self, file_idx):
        """
        Open HDF5 lazily in each DataLoader worker.
        """

        pid = os.getpid()

        if self._pid != pid:
            self.close()
            self._pid = pid

        if file_idx not in self._handles:

            self._handles[file_idx] = h5py.File(
                self.hdf5_files[file_idx],
                "r",
            )

        return self._handles[file_idx]

    def preprocess(self, ecg):

        ecg = np.asarray(ecg, dtype=np.float32)

        if ecg.shape != (
            self.signal_length,
            self.num_leads,
        ):
            raise ValueError(
                f"Invalid ECG shape: {ecg.shape}"
            )

        if not np.isfinite(ecg).all():
            raise ValueError("ECG contains NaN or Inf")

        # (4096, 12) -> (12, 4096)
        ecg = ecg.T

        if self.sos is not None:

            # Preserve exact zero padding at both ends
            active = np.flatnonzero(
                np.any(ecg != 0, axis=0)
            )

            if len(active) == 0:
                raise ValueError("ECG is entirely zero")

            start = int(active[0])
            end = int(active[-1]) + 1

            segment = ecg[:, start:end]

            filtered = sosfiltfilt(
                self.sos,
                segment,
                axis=-1,
            )

            output = np.zeros_like(ecg)

            output[:, start:end] = filtered

            ecg = output

        ecg = np.ascontiguousarray(
            ecg,
            dtype=np.float32,
        )

        if not np.isfinite(ecg).all():
            raise ValueError(
                "Non-finite ECG after preprocessing"
            )

        return torch.from_numpy(ecg)

    def __getitem__(self, index):

        file_idx, row_idx, exam_id, patient_id = (
            self.records[index]
        )

        handle = self._get_handle(file_idx)

        ecg = handle["tracings"][row_idx]

        return self.preprocess(ecg)

    def get_metadata(self, index):

        file_idx, row_idx, exam_id, patient_id = (
            self.records[index]
        )

        return {
            "exam_id": exam_id,
            "patient_id": patient_id,
            "trace_file": self.hdf5_files[file_idx].name,
            "row_idx": row_idx,
        }

    def close(self):

        for handle in self._handles.values():
            handle.close()

        self._handles.clear()

    def __getstate__(self):

        state = self.__dict__.copy()

        state["_handles"] = {}
        state["_pid"] = None

        return state

    def __del__(self):

        try:
            self.close()
        except Exception:
            pass

    def print_summary(self):

        print("=" * 50)
        print("CODE-15% Dataset")
        print("=" * 50)
        print(f"Root          : {self.root}")
        print(f"Split         : {self.split}")
        print(f"HDF5 files    : {len(self.hdf5_files)}")
        print(f"ECG records   : {len(self)}")
        print(f"Patients      : {len(self.patient_ids)}")
        print(f"Sampling rate : {self.sampling_rate} Hz")
        print(f"Signal length : {self.signal_length}")
        print(f"Leads         : {self.num_leads}")
        print(f"Bandpass      : {self.bandpass}")
        print("=" * 50)
