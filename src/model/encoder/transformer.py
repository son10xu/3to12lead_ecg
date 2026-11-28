import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        dim=512,
        attn_dim=256,
        num_heads=8,
        dropout=0.1
    ):
        super().__init__()

        assert attn_dim % num_heads == 0

        self.attn_dim = attn_dim
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.dropout = dropout

        self.Wq = nn.Linear(dim, attn_dim)
        self.Wk = nn.Linear(dim, attn_dim)
        self.Wv = nn.Linear(dim, attn_dim)

        self.Wo = nn.Linear(attn_dim, dim)

    def forward(self, x):
        B, N, D = x.shape

        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        Q = Q.reshape(
            B, N, self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.reshape(
            B, N, self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.reshape(
            B, N, self.num_heads, self.head_dim
        ).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            Q,
            K,
            V,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False
        )

        out = out.transpose(1, 2).reshape(
            B, N, self.attn_dim
        )

        return self.Wo(out)


class CrossLeadAttention(nn.Module):
    def __init__(
        self,
        dim=512,
        attn_dim=256,
        num_heads=8,
        dropout=0.1
    ):
        super().__init__()

        self.attention = MultiHeadSelfAttention(
            dim,
            attn_dim,
            num_heads,
            dropout
        )

    def forward(self, x):
        B, C, T, D = x.shape

        # (B, C, T, D) -> (B, T, C, D)
        x = x.permute(0, 2, 1, 3)

        # Attention across leads
        x = x.reshape(B * T, C, D)

        x = self.attention(x)

        # Restore original dimensions
        x = x.reshape(B, T, C, D)
        x = x.permute(0, 2, 1, 3)

        return x.contiguous()


class TemporalAttention(nn.Module):
    def __init__(
        self,
        dim=512,
        attn_dim=256,
        num_heads=8,
        dropout=0.1
    ):
        super().__init__()

        self.attention = MultiHeadSelfAttention(
            dim,
            attn_dim,
            num_heads,
            dropout
        )

    def forward(self, x):
        B, C, T, D = x.shape

        # Attention across temporal tokens
        x = x.reshape(B * C, T, D)

        x = self.attention(x)

        return x.reshape(B, C, T, D)


class FeedForward(nn.Module):
    def __init__(
        self,
        dim=512,
        hidden_dim=1024,
        dropout=0.1
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x):
        return self.net(x)


class SpatioTemporalBlock(nn.Module):
    def __init__(
        self,
        dim=512,
        attn_dim=256,
        num_heads=8,
        hidden_dim=1024,
        dropout=0.1
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

        self.cross_lead = CrossLeadAttention(
            dim,
            attn_dim,
            num_heads,
            dropout
        )

        self.temporal = TemporalAttention(
            dim,
            attn_dim,
            num_heads,
            dropout
        )

        self.ffn = FeedForward(
            dim,
            hidden_dim,
            dropout
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        # Cross-lead attention + residual
        x = x + self.dropout(
            self.cross_lead(self.norm1(x))
        )

        # Temporal attention + residual
        x = x + self.dropout(
            self.temporal(self.norm2(x))
        )

        # Feed-forward network + residual
        x = x + self.dropout(
            self.ffn(self.norm3(x))
        )

        return x


class CrossLeadTransformer(nn.Module):
    def __init__(
        self,
        dim=512,
        attn_dim=256,
        num_heads=8,
        hidden_dim=1024,
        depth=4,
        dropout=0.1
    ):
        super().__init__()

        self.blocks = nn.ModuleList([
            SpatioTemporalBlock(
                dim=dim,
                attn_dim=attn_dim,
                num_heads=num_heads,
                hidden_dim=hidden_dim,
                dropout=dropout
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)

    def forward(self, x):

        for block in self.blocks:
            x = block(x)

        return self.norm(x)