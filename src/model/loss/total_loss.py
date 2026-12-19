import torch.nn as nn

from .time_loss import TimeLoss
from .frequency_loss import FrequencyLoss
from .latent_loss import LatentLoss
from .derivative_loss import DerivativeLoss
from .mse_loss import WaveformMSELoss
from .einthoven_loss import EinthovenGoldbergerLoss


class ECGTotalLoss(nn.Module):

    def __init__(
        self,
        lambda_time=2.0,
        lambda_freq=25.0,
        lambda_latent=1.0,
        lambda_diff=5.0,
        lambda_mse=0.5,
        lambda_phys=0.5,
        limb_indices=(0, 1, 2, 3, 4, 5),
        phys_loss_type="l1",
        n_fft=256,
        win_length=160,
        hop_length=40,
    ):
        super().__init__()

        self.lambda_time = lambda_time
        self.lambda_freq = lambda_freq
        self.lambda_latent = lambda_latent
        self.lambda_diff = lambda_diff
        self.lambda_mse = lambda_mse
        self.lambda_phys = lambda_phys

        self.time_loss = TimeLoss()
        self.freq_loss = FrequencyLoss(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
        )
        self.latent_loss = LatentLoss()
        self.diff_loss = DerivativeLoss()
        self.mse_loss = WaveformMSELoss()
        self.phys_loss = EinthovenGoldbergerLoss(
            lead_indices=limb_indices,
            loss_type=phys_loss_type,
        )

    def forward(self, output, phys_scale=1.0):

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

        # Physics constraint loss (tự bỏ qua an toàn nếu output chưa có waveform_12_pred)
        if (
            "waveform_12_pred" in output
            and output["waveform_12_pred"] is not None
            and self.lambda_phys > 0.0
            and phys_scale > 0.0
        ):
            loss_phys = self.phys_loss(
                pred_12=output["waveform_12_pred"],
                target_12=output.get("waveform_12_target"),
                obs_mask=output.get("obs_mask"),
                mean=output.get("lead_mean"),
                std=output.get("lead_std"),
            )
        else:
            loss_phys = waveform_pred.new_zeros(())

        # Weighted losses
        weighted_time = self.lambda_time * loss_time
        weighted_freq = self.lambda_freq * loss_freq
        weighted_latent = self.lambda_latent * loss_latent
        weighted_diff = self.lambda_diff * loss_diff
        weighted_mse = self.lambda_mse * loss_mse
        weighted_phys = (self.lambda_phys * phys_scale) * loss_phys

        # Total loss
        loss_total = (
            weighted_time
            + weighted_freq
            + weighted_latent
            + weighted_diff
            + weighted_mse
            + weighted_phys
        )

        return {
            "total": loss_total,

            "time": loss_time,
            "freq": loss_freq,
            "latent": loss_latent,
            "diff": loss_diff,
            "mse": loss_mse,
            "phys": loss_phys,

            "weighted_time": weighted_time,
            "weighted_freq": weighted_freq,
            "weighted_latent": weighted_latent,
            "weighted_diff": weighted_diff,
            "weighted_mse": weighted_mse,
            "weighted_phys": weighted_phys,
        }
