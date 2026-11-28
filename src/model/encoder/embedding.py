import torch
import torch.nn as nn


class LeadEmbedding(nn.Module):
    def __init__(self, num_leads=12, dim=512):
        super().__init__()

        self.embedding = nn.Parameter(
            torch.randn(1, num_leads, 1, dim) * 0.02
        )

    def forward(self, x):
        return x + self.embedding


class MaskEmbedding(nn.Module):
    def __init__(self, dim=512):
        super().__init__()

        # Observed and missing states
        self.embedding = nn.Embedding(2, dim)

        # Learnable replacement for missing leads
        self.mask_token = nn.Parameter(
            torch.randn(1, 1, 1, dim) * 0.02
        )

        nn.init.normal_(
            self.embedding.weight,
            mean=0.0,
            std=0.02
        )

    def forward(self, x, mask):
        # mask: (B, C)
        # False = observed
        # True  = missing

        mask = mask.bool()

        # Replace missing lead features
        x = torch.where(
            mask[:, :, None, None],
            self.mask_token.to(x.dtype),
            x
        )

        # (B, C, D)
        mask_emb = self.embedding(mask.long())

        # (B, C, 1, D)
        mask_emb = mask_emb.unsqueeze(2)

        return x + mask_emb


class TemporalPositionalEmbedding(nn.Module):
    def __init__(self, max_tokens=104, dim=512):
        super().__init__()

        self.embedding = nn.Parameter(
            torch.randn(1, 1, max_tokens, dim) * 0.02
        )

    def forward(self, x):
        T = x.shape[2]

        assert T <= self.embedding.shape[2]

        return x + self.embedding[:, :, :T, :]


class ECGEmbedding(nn.Module):
    def __init__(
        self,
        num_leads=12,
        max_tokens=104,
        dim=512
    ):
        super().__init__()

        self.num_leads = num_leads
        self.dim = dim

        self.lead_embedding = LeadEmbedding(
            num_leads=num_leads,
            dim=dim
        )

        self.mask_embedding = MaskEmbedding(
            dim=dim
        )

        self.temporal_embedding = (
            TemporalPositionalEmbedding(
                max_tokens=max_tokens,
                dim=dim
            )
        )

        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask=None):
        B, C, T, D = x.shape

        assert C == self.num_leads
        assert D == self.dim

        # Full ECG for EMA Teacher
        if mask is None:
            mask = torch.zeros(
                B, C,
                dtype=torch.bool,
                device=x.device
            )

        assert mask.shape == (B, C)

        mask = mask.to(
            device=x.device,
            dtype=torch.bool
        )

        # Replace missing features first
        x = self.mask_embedding(x, mask)

        # Add lead identity
        x = self.lead_embedding(x)

        # Add temporal position
        x = self.temporal_embedding(x)

        # Normalization
        x = self.norm(x)

        return x