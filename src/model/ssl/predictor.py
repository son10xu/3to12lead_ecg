import torch
import torch.nn as nn


class LatentPredictor(nn.Module):
    def __init__(
        self,
        dim=512,
        hidden_dim=1024
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, z):

        # (N_missing, T, D)

        return self.net(z)