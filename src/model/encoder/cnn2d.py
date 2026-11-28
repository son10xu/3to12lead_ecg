import torch
import torch.nn as nn


# ==================================================
# 1. Convolution Block
# ==================================================

class ConvBlock2D(nn.Module):
    def __init__(
        self, in_ch, out_ch,
        kernel=(3, 3),
        stride=(1, 1),
        dilation=(1, 1)
    ):
        super().__init__()

        padding = (
            dilation[0] * (kernel[0] // 2),
            dilation[1] * (kernel[1] // 2)
        )

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU()
        )

    def forward(self, x):
        return self.block(x)


# ==================================================
# 2. Squeeze-and-Excitation Block
# ==================================================

class SEBlock2D(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden = max(1, channels // reduction)

        self.W1 = nn.Parameter(
            torch.randn(channels, hidden) * 0.01
        )

        self.W2 = nn.Parameter(
            torch.randn(hidden, channels) * 0.01
        )

        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.b2 = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        B, C, H, W = x.shape

        # 1. Squeeze
        z = x.mean(dim=(2, 3))

        # 2. Excitation
        h = z @ self.W1 + self.b1
        h = torch.relu(h)

        a = h @ self.W2 + self.b2
        s = torch.sigmoid(a)

        # 3. Scale
        y = x * s.reshape(B, C, 1, 1)

        return y


# ==================================================
# 3. Residual Block
# ==================================================

class ResidualBlock2D(nn.Module):
    def __init__(
        self, channels,
        kernel=(3, 3),
        dilation=(1, 1),
        reduction=16
    ):
        super().__init__()

        self.conv1 = ConvBlock2D(
            channels,
            channels,
            kernel=kernel,
            dilation=dilation
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel,
                padding=(
                    dilation[0] * (kernel[0] // 2),
                    dilation[1] * (kernel[1] // 2)
                ),
                dilation=dilation,
                bias=False
            ),
            nn.BatchNorm2d(channels)
        )

        self.se = SEBlock2D(channels, reduction)
        self.relu = nn.ReLU()

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.conv2(out)
        out = self.se(out)

        out = out + identity
        out = self.relu(out)

        return out


# ==================================================
# 4. Multi-Scale Block
# ==================================================

class MultiScaleBlock2D(nn.Module):
    def __init__(self, in_ch=2, out_ch=64):
        super().__init__()

        self.conv1 = ConvBlock2D(
            in_ch, out_ch,
            kernel=(3, 3),
            stride=(2, 1)
        )

        self.conv2 = ConvBlock2D(
            in_ch, out_ch,
            kernel=(3, 7),
            stride=(2, 1)
        )

        self.conv3 = ConvBlock2D(
            in_ch, out_ch,
            kernel=(7, 3),
            stride=(2, 1)
        )

        self.conv4 = ConvBlock2D(
            in_ch, out_ch,
            kernel=(7, 7),
            stride=(2, 1)
        )

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x4 = self.conv4(x)

        out = torch.cat(
            [x1, x2, x3, x4],
            dim=1
        )

        return out


# ==================================================
# 5. CNN2D Encoder
# ==================================================

class CNN2DEncoder(nn.Module):
    def __init__(
        self,
        feature_dim=512,
        channels=(128, 256, 384, 512),
        depths=(3, 4, 6, 3)
    ):
        super().__init__()

        self.stem = MultiScaleBlock2D(
            in_ch=2,
            out_ch=64
        )

        self.stage1 = self.make_stage(
            256, channels[0], depths[0]
        )

        self.stage2 = self.make_stage(
            channels[0], channels[1], depths[1]
        )

        self.stage3 = self.make_stage(
            channels[1], channels[2], depths[2]
        )

        self.stage4 = self.make_stage(
            channels[2], channels[3], depths[3]
        )

        self.projection = nn.Conv1d(
            channels[3],
            feature_dim,
            kernel_size=1
        )

        self.norm = nn.LayerNorm(feature_dim)

    def make_stage(self, in_ch, out_ch, depth):
        layers = [
            ConvBlock2D(
                in_ch,
                out_ch,
                kernel=(3, 3),
                stride=(2, 1)
            )
        ]

        for i in range(depth):
            dilation = 2 ** (i % 3)

            layers.append(
                ResidualBlock2D(
                    out_ch,
                    kernel=(3, 3),
                    dilation=(1, dilation)
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x):
        B, C, D, H, W = x.shape

        # Xử lý độc lập từng chuyển đạo
        x = x.reshape(B * C, D, H, W)

        # Feature extraction
        x = self.stem(x)

        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        # Frequency Mean Pooling
        x = x.mean(dim=2)

        # Feature projection
        x = self.projection(x)

        # (B*C, Feature, Time)
        # -> (B*C, Time, Feature)
        x = x.transpose(1, 2)

        x = self.norm(x)

        # Khôi phục chiều chuyển đạo
        x = x.reshape(
            B, C, x.shape[1], x.shape[2]
        )

        return x