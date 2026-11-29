import torch.nn as nn
import torch.nn.functional as F


class WaveformMSELoss(nn.Module):

    def forward(self, pred, target):

        assert pred.shape == target.shape
        assert pred.ndim == 2

        pred = pred.float()
        target = target.detach().float()

        return F.mse_loss(pred, target)
