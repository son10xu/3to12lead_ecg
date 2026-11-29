import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoder.torch_stft import ECGSTFT


class FrequencyLoss(nn.Module):
    def __init__(
        self,
        n_fft=256,
        win_length=160,
        hop_length=40
    ):
        super().__init__()

        self.stft = ECGSTFT(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length
        )

    def forward(self, pred, target):

        assert pred.shape == target.shape
        assert pred.ndim == 2

        # (N, L) -> (N, 1, L)
        pred = pred.float().unsqueeze(1)

        target = (
            target.detach()
            .float()
            .unsqueeze(1)
        )

        # Differentiable STFT
        s_pred = self.stft(pred)

        # Ground-truth STFT
        with torch.no_grad():
            s_target = self.stft(target)

        # L1 over Real and Imaginary
        loss = F.l1_loss(
            s_pred,
            s_target
        )

        return loss
