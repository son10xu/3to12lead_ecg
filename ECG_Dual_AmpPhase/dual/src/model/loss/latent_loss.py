import torch.nn as nn
import torch.nn.functional as F


class LatentLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):

        assert pred.shape == target.shape
        assert pred.ndim == 3

        return F.mse_loss(
            pred.float(),
            target.detach().float()
        )
