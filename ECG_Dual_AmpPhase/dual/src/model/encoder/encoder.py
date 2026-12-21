import torch
import torch.nn as nn
import torch.nn.functional as F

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
        dropout=0.1,
        use_cnn1d=True,
        use_cnn2d=True,
        use_fusion=True,
        fusion_mode="add",       # "add" hoặc "concat" khi use_fusion=False
        use_embedding=True,
        use_transformer=True,
    ):
        super().__init__()

        if not (use_cnn1d or use_cnn2d):
            raise ValueError("Phải bật ít nhất một nhánh CNN (use_cnn1d hoặc use_cnn2d).")
        if fusion_mode not in ("add", "concat"):
            raise ValueError(f"fusion_mode không hợp lệ: {fusion_mode}")

        self.num_leads = num_leads
        self.signal_length = signal_length
        self.dim = dim

        self.use_cnn1d = use_cnn1d
        self.use_cnn2d = use_cnn2d
        self.use_fusion = use_fusion
        self.fusion_mode = fusion_mode
        self.use_embedding = use_embedding
        self.use_transformer = use_transformer

        self.hop_length = 40
        self.num_tokens = (
            (signal_length + self.hop_length - 1)
            // self.hop_length + 1
        )

        # Time-domain encoder (CNN1D)
        self.cnn1d = (
            CNN1DEncoder(feature_dim=dim)
            if use_cnn1d else None
        )

        # Frequency transformation + encoder (STFT + CNN2D)
        self.stft = (
            ECGSTFT(
                n_fft=256,
                win_length=160,
                hop_length=self.hop_length
            )
            if use_cnn2d else None
        )
        self.cnn2d = (
            CNN2DEncoder(feature_dim=dim)
            if use_cnn2d else None
        )

        # Dual-domain fusion
        if use_cnn1d and use_cnn2d:
            self.fusion = (
                CrossAttentionFusion(
                    dim=dim,
                    attn_dim=attn_dim,
                    num_heads=num_heads
                )
                if use_fusion else None
            )
            self.concat_proj = (
                nn.Sequential(
                    nn.Linear(dim * 2, dim),
                    nn.LayerNorm(dim)
                )
                if (not use_fusion and fusion_mode == "concat") else None
            )
        else:
            self.fusion = None
            self.concat_proj = None

        # Lead, mask and temporal embeddings
        self.embedding = (
            ECGEmbedding(
                num_leads=num_leads,
                max_tokens=self.num_tokens,
                dim=dim
            )
            if use_embedding else None
        )

        # Cross-lead and temporal modeling
        self.transformer = (
            CrossLeadTransformer(
                dim=dim,
                attn_dim=attn_dim,
                num_heads=num_heads,
                hidden_dim=hidden_dim,
                depth=depth,
                dropout=dropout
            )
            if use_transformer else None
        )

    def _match_tokens(self, z: torch.Tensor) -> torch.Tensor:
        N, T, D = z.shape
        if T == self.num_tokens:
            return z
        z_t = F.interpolate(
            z.transpose(1, 2),
            size=self.num_tokens,
            mode="linear",
            align_corners=False
        )
        return z_t.transpose(1, 2).contiguous()

    def encode_visible(self, x, mask, branches=None):
        B, C, L = x.shape

        visible = ~mask
        x_visible = x[visible].unsqueeze(1)
        n_vis = x_visible.shape[0]

        z_time = None
        z_freq = None

        if self.use_cnn1d and self.cnn1d is not None:
            z_time = self.cnn1d(x_visible)
            if z_time.ndim == 4 and z_time.shape[1] == 1:
                z_time = z_time.squeeze(1)
            z_time = self._match_tokens(z_time)

        if self.use_cnn2d and self.cnn2d is not None:
            x_freq = self.stft(x_visible)
            if x_freq.ndim == 4:
                x_freq = x_freq.unsqueeze(1)
            z_freq = self.cnn2d(x_freq)
            if z_freq.ndim == 4 and z_freq.shape[1] == 1:
                z_freq = z_freq.squeeze(1)
            z_freq = self._match_tokens(z_freq)

        if branches is not None:
            branches.extend((z_time, z_freq))

        if z_time is not None and z_freq is not None:
            if self.use_fusion and self.fusion is not None:
                z = self.fusion(
                    z_time.unsqueeze(1),
                    z_freq.unsqueeze(1)
                ).squeeze(1)
            elif self.fusion_mode == "concat" and self.concat_proj is not None:
                z = self.concat_proj(torch.cat([z_time, z_freq], dim=-1))
            else:
                z = 0.5 * (z_time + z_freq)
        else:
            z = z_time if z_time is not None else z_freq

        N, T, D = z.shape
        assert N == n_vis
        assert T == self.num_tokens
        assert D == self.dim

        z_full = z.new_zeros(B, C, T, D)
        z_full[visible] = z

        return z_full

    def forward(self, x, mask=None, branches=None):
        assert x.ndim == 3
        B, C, L = x.shape
        assert C == self.num_leads
        assert L == self.signal_length

        if mask is None:
            mask = torch.zeros(B, C, dtype=torch.bool, device=x.device)

        assert mask.shape == (B, C)
        mask = mask.to(device=x.device, dtype=torch.bool)

        if mask.all(dim=1).any():
            raise ValueError("Each ECG must have at least one observed lead")

        z = self.encode_visible(x, mask, branches)

        if self.use_embedding and self.embedding is not None:
            z = self.embedding(z, mask)

        if self.use_transformer and self.transformer is not None:
            z = self.transformer(z)

        return z
