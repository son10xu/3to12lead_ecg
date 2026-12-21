import torch
import torch.nn as nn

from ..encoder.encoder import ECGEncoder
from ..decoder.decoder import ECGDecoder
from .predictor import LatentPredictor


class ECGStudent(nn.Module):
    def __init__(
        self,
        num_leads=12,
        signal_length=4096,
        dim=512,
        predictor_hidden_dim=1024,
        encoder_kwargs=None,
    ):
        super().__init__()

        encoder_kwargs = dict(encoder_kwargs or {})

        self.encoder = ECGEncoder(
            num_leads=num_leads,
            signal_length=signal_length,
            dim=dim,
            **encoder_kwargs,
        )

        self.decoder = ECGDecoder(
            dim=dim,
            signal_length=signal_length
        )

        self.predictor = LatentPredictor(
            dim=dim,
            hidden_dim=predictor_hidden_dim
        )

    def forward(self, x, mask):
        mask = mask.to(device=x.device, dtype=torch.bool)
        z = self.encoder(x, mask)
        z_missing = z[mask]
        z_pred = self.predictor(z_missing)
        x_pred = self.decoder(z_missing.transpose(1, 2))

        return {
            "latent": z,
            "latent_missing": z_missing,
            "latent_pred": z_pred,
            "waveform_pred": x_pred
        }

    def reconstruct(self, x, mask):
        z = self.encoder(x, mask)
        return self.decoder.reconstruct(z, x, mask)
