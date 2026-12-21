import torch.nn as nn

from .time_loss import TimeLoss
from .frequency_loss import FrequencyLoss
from .latent_loss import LatentLoss
from .derivative_loss import DerivativeLoss
from .mse_loss import WaveformMSELoss


class ECGTotalLoss(nn.Module):

    def __init__(
        self,
        lambda_time=1.0,
        lambda_freq=5.0,
        lambda_latent=0.1,
        lambda_diff=5.0,
        lambda_mse=2.0
    ):
        super().__init__()

        self.lambda_time = lambda_time
        self.lambda_freq = lambda_freq
        self.lambda_latent = lambda_latent
        self.lambda_diff = lambda_diff
        self.lambda_mse = lambda_mse

        self.time_loss = TimeLoss()
        self.freq_loss = FrequencyLoss()
        self.latent_loss = LatentLoss()
        self.diff_loss = DerivativeLoss()
        self.mse_loss = WaveformMSELoss()

    def forward(self, output):

        waveform_pred = output["waveform_pred"]
        waveform_target = output["waveform_target"]

        latent_pred = output["latent_pred"]
        latent_target = output["latent_target"]

        # Raw losses
        loss_time = self.time_loss(
            waveform_pred,
            waveform_target
        )

        loss_freq = self.freq_loss(
            waveform_pred,
            waveform_target
        )

        loss_latent = self.latent_loss(
            latent_pred,
            latent_target
        )

        loss_diff = self.diff_loss(
            waveform_pred,
            waveform_target
        )

        loss_mse = self.mse_loss(
            waveform_pred,
            waveform_target
        )

        # Weighted losses
        weighted_time = self.lambda_time * loss_time
        weighted_freq = self.lambda_freq * loss_freq
        weighted_latent = self.lambda_latent * loss_latent
        weighted_diff = self.lambda_diff * loss_diff
        weighted_mse = self.lambda_mse * loss_mse

        # Total loss
        loss_total = (
            weighted_time
            + weighted_freq
            + weighted_latent
            + weighted_diff
            + weighted_mse
        )

        return {
            "total": loss_total,

            "time": loss_time,
            "freq": loss_freq,
            "latent": loss_latent,
            "diff": loss_diff,
            "mse": loss_mse,

            "weighted_time": weighted_time,
            "weighted_freq": weighted_freq,
            "weighted_latent": weighted_latent,
            "weighted_diff": weighted_diff,
            "weighted_mse": weighted_mse
        }