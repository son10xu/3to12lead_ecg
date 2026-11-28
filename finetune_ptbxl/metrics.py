import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .data import CLASSES


def classification_metrics(targets, probabilities):
    per_class = {}
    for i, name in enumerate(CLASSES):
        y, p = targets[:, i], probabilities[:, i]
        valid = len(np.unique(y)) == 2
        per_class[name] = {
            'auroc': float(roc_auc_score(y, p)) if valid else None,
            'average_precision': float(average_precision_score(y, p)) if y.any() else None,
            'f1': float(f1_score(y, p >= 0.5, zero_division=0)),
            'support': int(y.sum()),
        }
    aucs = [m['auroc'] for m in per_class.values() if m['auroc'] is not None]
    aps = [m['average_precision'] for m in per_class.values() if m['average_precision'] is not None]
    return {'macro_auroc': float(np.mean(aucs)) if aucs else None,
            'macro_average_precision': float(np.mean(aps)) if aps else None,
            'macro_f1': float(f1_score(targets, probabilities >= 0.5, average='macro', zero_division=0)),
            'micro_f1': float(f1_score(targets, probabilities >= 0.5, average='micro', zero_division=0)),
            'threshold': 0.5, 'per_class': per_class}
