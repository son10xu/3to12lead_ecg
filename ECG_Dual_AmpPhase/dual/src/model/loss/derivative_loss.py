import torch
import torch.nn as nn
import torch.nn.functional as F


class DerivativeLoss(nn.Module):

    def forward(self, pred, target):

        pred = pred.float()
        target = target.detach().float()

        diff_pred = torch.diff(pred, dim=-1)
        diff_target = torch.diff(target, dim=-1)

        return F.l1_loss(
            diff_pred,
            diff_target
        )
