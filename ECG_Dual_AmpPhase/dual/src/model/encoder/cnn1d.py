import torch
import torch.nn as nn
import torch.nn.functional as F



class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch,
                 kernel=3, stride=1, dilation=1):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel,
                stride=stride,
                padding=dilation * (kernel // 2),
                dilation=dilation,
                bias=False
            ),
            nn.BatchNorm1d(out_ch),
            nn.ReLU()
        )

    def forward(self, x):
        return self.block(x)

class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel=3,
                 dilation=1, reduction=16):
        super().__init__()

        self.conv1 = ConvBlock(
            channels,
            channels,
            kernel=kernel,
            dilation=dilation
        )

        self.conv2 = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel,
                padding=dilation * (kernel // 2),
                dilation=dilation,
                bias=False
            ),
            nn.BatchNorm1d(channels)
        )

        self.se = SEBlock(channels, reduction)
        self.relu = nn.ReLU()

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.conv2(out)
        out = self.se(out)
        out = out + identity
        out = self.relu(out)

        return out



class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden = max(1, channels // reduction)

        # Khởi tạo tham số
        self.W1 = nn.Parameter(
            torch.randn(channels, hidden) * 0.01
        )

        self.W2 = nn.Parameter(
            torch.randn(hidden, channels) * 0.01
        )

        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.b2 = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        B, C, L = x.shape

        # 1. Squeeze
        z = torch.sum(x, dim=-1) / L

        # 2. Excitation
        h = z @ self.W1 + self.b1

        # ReLU
        h = torch.maximum(h, torch.zeros_like(h))

        a = h @ self.W2 + self.b2

        # Sigmoid
        s = torch.sigmoid(a)

        # 3. Scale
        y = x * s.reshape(B, C, 1)

        return y

class MultiScaleBlock(nn.Module):
    def __init__(self, in_ch=1, out_ch=64):
        super().__init__()

        self.conv7 = ConvBlock(in_ch, out_ch, kernel=7)
        self.conv15 = ConvBlock(in_ch, out_ch, kernel=15)
        self.conv31 = ConvBlock(in_ch, out_ch, kernel=31)
        self.conv63 = ConvBlock(in_ch, out_ch, kernel=63)

    def forward(self, x):
        x1 = self.conv7(x)
        x2 = self.conv15(x)
        x3 = self.conv31(x)
        x4 = self.conv63(x)

        out = torch.cat([x1, x2, x3, x4], dim=1)

        return out
class CNN1DEncoder(nn.Module):
    def __init__(
        self,
        feature_dim=512,
        channels=(128, 256, 384, 512),
        depths=(3, 4, 6, 3)
    ):
        super().__init__()

        self.hop_length = 40

        self.stem = MultiScaleBlock(1, 64)

        self.stage1 = self.make_stage(
            256, channels[0], depths[0], stride=5
        )

        self.stage2 = self.make_stage(
            channels[0], channels[1], depths[1], stride=2
        )

        self.stage3 = self.make_stage(
            channels[1], channels[2], depths[2], stride=2
        )

        self.stage4 = self.make_stage(
            channels[2], channels[3], depths[3], stride=2
        )

        self.projection = nn.Conv1d(
            channels[3], feature_dim, kernel_size=1
        )

        self.norm = nn.LayerNorm(feature_dim)

    def make_stage(self, in_ch, out_ch, depth, stride):
        layers = [
            ConvBlock(
                in_ch,
                out_ch,
                kernel=2 * stride + 1,
                stride=stride
            )
        ]

        for i in range(depth):
            layers.append(
                ResidualBlock(
                    out_ch,
                    dilation=2 ** (i % 3)
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x):
        B, C, L = x.shape

        x = x.reshape(B * C, 1, L)

        pad = (-L) % self.hop_length + 1
        x = F.pad(x, (0, pad))

        x = self.stem(x)

        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        x = self.projection(x)

        x = x.transpose(1, 2)
        x = self.norm(x)

        return x.reshape(
            B, C, x.shape[1], x.shape[2]
        )