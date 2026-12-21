"""Amplitude regularizers for valid waveform pairs in mV."""
import torch
from torch import nn


class CenteredRMSAmplitudeLoss(nn.Module):
    """Absolute log centered-RMS ratio on already-sliced waveform pairs.

    Flat targets (SD <= 1e-4 mV) are excluded, not amplified. Epsilon is in mV;
    eps**2 is added to variance. Prediction gradients remain attached.
    This complements, but is not identical to, the legacy peak-to-peak metric.
    """

    def __init__(self, eps=1e-6, flat_threshold=1e-4):
        super().__init__()
        self.eps = eps
        self.flat_threshold = flat_threshold

    def forward(self, pred, target):
        if pred.shape != target.shape or pred.ndim != 2 or pred.shape[-1] < 2:
            raise ValueError('Expected matching [pairs, valid_samples>=2] tensors')
        with torch.autocast(device_type=pred.device.type, enabled=False):
            p, t = pred.float(), target.detach().float()
            if not torch.isfinite(p).all() or not torch.isfinite(t).all():
                raise ValueError('Nonfinite amplitude-loss input')
            pvar = (p - p.mean(-1, keepdim=True)).square().mean(-1)
            tvar = (t - t.mean(-1, keepdim=True)).square().mean(-1)
            keep = tvar > self.flat_threshold ** 2
            if not keep.any():
                return p.sum() * 0.0
            prms = (pvar[keep] + self.eps ** 2).sqrt()
            trms = (tvar[keep] + self.eps ** 2).sqrt()
            return ((prms + self.eps).log() - (trms + self.eps).log()).abs().mean()


class LogStdAmplitudeLoss(nn.Module):
    """Mean absolute log SD ratio, one term per window/lead pair.

    Population SD over time; epsilon is added AFTER SD, exactly as in the
    objective. No flat-target masking or extra variance smoothing. FP32 keeps
    statistics stable under autocast. Waveform losses must retain morphology.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        import math
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("amp_eps must be finite and positive")
        self.eps = eps

    def forward(self, pred, target):
        if pred.shape != target.shape or pred.ndim != 2 or pred.shape[-1] < 2 or pred.shape[0] == 0:
            raise ValueError("Expected matching nonempty [pairs, valid_samples>=2] tensors")
        with torch.autocast(device_type=pred.device.type, enabled=False):
            p = pred.float()
            t = target.detach().float()
            psd = p.std(dim=-1, correction=0)
            tsd = t.std(dim=-1, correction=0)
            return ((psd + self.eps).log() - (tsd + self.eps).log()).abs().mean()
