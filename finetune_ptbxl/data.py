import ast

import numpy as np
import pandas as pd
import torch

from src.dataset.ptbxl import PTBXLDataset

CLASSES = ['NORM', 'MI', 'STTC', 'CD', 'HYP']


class ClassificationDataset(PTBXLDataset):
    """Official folds and the same waveform preprocessing as pretraining."""

    def __init__(self, root, split, signal_length=4096):
        super().__init__(root, split, signal_length)
        statements = pd.read_csv(self.root / 'scp_statements.csv', index_col=0)
        diagnostic = statements[statements.diagnostic == 1]
        mapping = diagnostic.diagnostic_class.dropna().to_dict()
        targets = []
        for raw in self.df.scp_codes:
            # A likelihood of zero is not a negative label; use code presence.
            labels = {mapping[c] for c in ast.literal_eval(raw) if c in mapping}
            targets.append([float(c in labels) for c in CLASSES])
        targets = np.asarray(targets, dtype=np.float32).reshape(-1, len(CLASSES))
        keep = targets.any(axis=1)
        self.df = self.df.loc[keep].reset_index(drop=True)
        self.targets = targets[keep]
        if not len(self.df):
            raise ValueError(f'No diagnostic labels in {split} split')

    def __getitem__(self, index):
        return super().__getitem__(index), torch.from_numpy(self.targets[index])


def check_patient_splits(datasets):
    patients = [set(d.df.patient_id.dropna()) for d in datasets]
    for i in range(len(patients)):
        for j in range(i):
            if patients[i] & patients[j]:
                raise ValueError('Patient overlap between official splits')
