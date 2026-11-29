import torch.nn as nn
import torch.nn.functional as F


class TimeLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):

        assert pred.shape == target.shape
        assert pred.ndim == 2

        return F.l1_loss(
            pred.float(),
            target.detach().float()
        )
