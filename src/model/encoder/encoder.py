import torch
import torch.nn as nn

from .torch_stft import ECGSTFT
from .cnn1d import CNN1DEncoder
from .cnn2d import CNN2DEncoder
from .fusion import CrossAttentionFusion
from .embedding import ECGEmbedding
from .transformer import CrossLeadTransformer


class ECGEncoder(nn.Module):
    def __init__(
        self,
        num_leads=12,
        signal_length=4096,
        dim=512,
        attn_dim=256,
        num_heads=8,
        hidden_dim=1024,
        depth=4,
        dropout=0.1
    ):
        super().__init__()

        self.num_leads = num_leads
        self.signal_length = signal_length
        self.dim = dim

        self.hop_length = 40

        self.num_tokens = (
            (signal_length + self.hop_length - 1)
            // self.hop_length + 1
        )

        # Frequency transformation
        self.stft = ECGSTFT(
            n_fft=256,
            win_length=160,
            hop_length=self.hop_length
        )

        # Time-domain encoder
        self.cnn1d = CNN1DEncoder(
            feature_dim=dim
        )

        # Frequency-domain encoder
        self.cnn2d = CNN2DEncoder(
            feature_dim=dim
        )

        # Dual-domain fusion
        self.fusion = CrossAttentionFusion(
            dim=dim,
            attn_dim=attn_dim,
            num_heads=num_heads
        )

        # Lead, mask and temporal embeddings
        self.embedding = ECGEmbedding(
            num_leads=num_leads,
            max_tokens=self.num_tokens,
            dim=dim
        )

        # Cross-lead and temporal modeling
        self.transformer = CrossLeadTransformer(
            dim=dim,
            attn_dim=attn_dim,
            num_heads=num_heads,
            hidden_dim=hidden_dim,
            depth=depth,
            dropout=dropout
        )

    def encode_visible(self, x, mask):
        B, C, L = x.shape

        # Select observed leads
        visible = ~mask

        # (B, C, L) -> (N_visible, L)
        x_visible = x[visible]

        # (N_visible, 1, L)
        x_visible = x_visible.unsqueeze(1)

        # Time-domain features
        z_time = self.cnn1d(x_visible)

        # Frequency-domain features
        x_freq = self.stft(x_visible)
        z_freq = self.cnn2d(x_freq)

        # Dual-domain fusion
        z = self.fusion(z_time, z_freq)

        # (N_visible, T, D)
        z = z.squeeze(1)

        N, T, D = z.shape

        assert T == self.num_tokens
        assert D == self.dim

        # Restore all lead positions
        z_full = z.new_zeros(B, C, T, D)

        # Scatter visible features
        z_full[visible] = z

        return z_full

    def forward(self, x, mask=None):
        assert x.ndim == 3

        B, C, L = x.shape

        assert C == self.num_leads
        assert L == self.signal_length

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

        # Each ECG must contain at least one observed lead
        if mask.all(dim=1).any():
            raise ValueError(
                "Each ECG must have at least one observed lead"
            )

        # Encode observed leads only
        z = self.encode_visible(x, mask)

        # Insert missing tokens and embeddings
        z = self.embedding(z, mask)

        # Contextualize all leads
        z = self.transformer(z)

        return z