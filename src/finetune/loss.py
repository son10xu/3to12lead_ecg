import torch
import torch.nn as nn

from model.loss.time_loss import TimeLoss
from model.loss.mse_loss import WaveformMSELoss
from model.loss.derivative_loss import DerivativeLoss
from model.loss.frequency_loss import FrequencyLoss
from .amplitude import LogStdAmplitudeLoss
from .limb_physics import einthoven_goldberger_residual


class PeakWeightedTimeLoss(nn.Module):
    """
    L1 loss weighted by normalized local target magnitude:
      w = 1 + alpha * clamp(|target| / (mean(|target|) + eps), max=6.0)
    Normalized by mean(w) per lead so loss scale stays comparable to Time L1
    while giving extra emphasis to QRS peaks without destabilizing on outliers.
    """

    def __init__(self, alpha: float = 2.0, eps: float = 1e-4):
        super().__init__()
        self.alpha = alpha
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float()
        target = target.detach().float()
        scale = target.abs().mean(dim=-1, keepdim=True).clamp_min(self.eps)
        weights = 1.0 + self.alpha * (target.abs() / scale).clamp_max(6.0)
        weights = weights / weights.mean(dim=-1, keepdim=True)
        return (weights * (pred - target).abs()).mean()


class ECGFinetuneLoss(nn.Module):
    """
    Supervised fine-tuning loss for fixed 3-to-12 lead ECG reconstruction.
    Computed strictly on predicted missing leads (5 chest leads when derive_limb_leads=True)
    and strictly on valid_slice = [valid_start : valid_start + valid_length].
    """

    def __init__(
        self,
        valid_start: int = 0,
        valid_length: int = 4000,
        lambda_time: float = 2.0,
        lambda_peak: float = 0.5,
        peak_alpha: float = 2.0,
        lambda_freq: float = 25.0,
        lambda_diff: float = 5.0,
        lambda_mse: float = 0.5,
        lambda_phys: float = 0.5,
        derive_limb_leads: bool = True,
        n_fft: int = 256,
        win_length: int = 160,
        hop_length: int = 40,
        lambda_amp: float = 0.0,
        amp_eps: float = 1e-6,
    ):
        super().__init__()
        self.valid_slice = slice(valid_start, valid_start + valid_length)
        self.lambda_amp = lambda_amp
        self.amp_loss = LogStdAmplitudeLoss(eps=amp_eps)
        self.lambda_time = lambda_time
        self.lambda_peak = lambda_peak
        self.lambda_freq = lambda_freq
        self.lambda_diff = lambda_diff
        self.lambda_mse = lambda_mse
        self.lambda_phys = 0.0 if derive_limb_leads else lambda_phys

        self.time_loss = TimeLoss()
        self.peak_loss = PeakWeightedTimeLoss(alpha=peak_alpha)
        self.freq_loss = FrequencyLoss(n_fft=n_fft, win_length=win_length, hop_length=hop_length)
        self.diff_loss = DerivativeLoss()
        self.mse_loss = WaveformMSELoss()

    def forward(self, output: dict) -> dict:
        sl = self.valid_slice
        pred = output["waveform_pred"][:, sl]
        target = output["waveform_target"][:, sl]

        loss_amp = self.amp_loss(pred, target) if self.lambda_amp > 0 else pred.new_zeros(())
        loss_time = self.time_loss(pred, target)
        loss_peak = self.peak_loss(pred, target) if self.lambda_peak > 0 else pred.new_zeros(())
        loss_freq = self.freq_loss(pred, target) if self.lambda_freq > 0 else pred.new_zeros(())
        loss_diff = self.diff_loss(pred, target) if self.lambda_diff > 0 else pred.new_zeros(())
        loss_mse = self.mse_loss(pred, target) if self.lambda_mse > 0 else pred.new_zeros(())

        if self.lambda_phys > 0 and "waveform_12_pred" in output:
            loss_phys = einthoven_goldberger_residual(output["waveform_12_pred"][:, :, sl])
        else:
            loss_phys = pred.new_zeros(())

        w_time = self.lambda_time * loss_time
        w_peak = self.lambda_peak * loss_peak
        w_freq = self.lambda_freq * loss_freq
        w_diff = self.lambda_diff * loss_diff
        w_mse = self.lambda_mse * loss_mse
        w_phys = self.lambda_phys * loss_phys

        w_amp = self.lambda_amp * loss_amp
        total = w_time + w_peak + w_freq + w_diff + w_mse + w_phys + w_amp

        return {
            "total": total,
            "amp": loss_amp,
            "weighted_amp": w_amp,
            "time": loss_time,
            "peak": loss_peak,
            "freq": loss_freq,
            "diff": loss_diff,
            "mse": loss_mse,
            "phys": loss_phys,
            "weighted_time": w_time,
            "weighted_peak": w_peak,
            "weighted_freq": w_freq,
            "weighted_diff": w_diff,
            "weighted_mse": w_mse,
            "weighted_phys": w_phys,
        }
