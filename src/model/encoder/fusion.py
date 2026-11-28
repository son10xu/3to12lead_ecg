import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim=512, attn_dim=256, num_heads=8):
        super().__init__()

        assert attn_dim % num_heads == 0

        self.attn_dim = attn_dim
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads

        # Query, Key, Value projections
        self.Wq = nn.Linear(dim, attn_dim)
        self.Wk = nn.Linear(dim, attn_dim)
        self.Wv = nn.Linear(dim, attn_dim)

        # Output projection
        self.Wo = nn.Linear(attn_dim, dim)

        self.norm = nn.LayerNorm(dim)

    def forward(self, x, context):
        B, T, D = x.shape
        S = context.shape[1]

        # Query, Key, Value
        Q = self.Wq(x)
        K = self.Wk(context)
        V = self.Wv(context)

        # Split attention heads
        Q = Q.reshape(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.reshape(
            B, S, self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.reshape(
            B, S, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Scaled Dot-Product Attention
        out = F.scaled_dot_product_attention(
            Q, K, V,
            dropout_p=0.0,
            is_causal=False
        )

        # Merge attention heads
        out = out.transpose(1, 2).reshape(
            B, T, self.attn_dim
        )

        # Output projection
        out = self.Wo(out)

        # Residual Connection + LayerNorm
        out = self.norm(x + out)

        return out


class CrossAttentionFusion(nn.Module):
    def __init__(self, dim=512, attn_dim=256, num_heads=8):
        super().__init__()

        # Time queries Frequency
        self.time_attention = CrossAttentionBlock(
            dim=dim,
            attn_dim=attn_dim,
            num_heads=num_heads
        )

        # Frequency queries Time
        self.freq_attention = CrossAttentionBlock(
            dim=dim,
            attn_dim=attn_dim,
            num_heads=num_heads
        )

        # Feature fusion
        self.projection = nn.Linear(dim * 2, dim)

        self.norm = nn.LayerNorm(dim)

    def forward(self, z_time, z_freq):
        assert z_time.shape == z_freq.shape

        B, C, T, D = z_time.shape

        # Process each lead independently
        z_time = z_time.reshape(B * C, T, D)
        z_freq = z_freq.reshape(B * C, T, D)

        # Bidirectional Cross-Attention
        time_out = self.time_attention(
            z_time, z_freq
        )

        freq_out = self.freq_attention(
            z_freq, z_time
        )

        # Concatenation
        z = torch.cat(
            [time_out, freq_out],
            dim=-1
        )

        # Projection + Normalization
        z = self.projection(z)
        z = self.norm(z)

        # Restore lead dimension
        z = z.reshape(B, C, T, D)

        return z