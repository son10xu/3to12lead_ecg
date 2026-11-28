import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoder.cnn1d import ConvBlock, ResidualBlock


class DecoderBlock(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        target_length,
        depth=2
    ):
        super().__init__()

        self.target_length = target_length

        self.conv = ConvBlock(
            in_ch,
            out_ch,
            kernel=3
        )

        self.residual = nn.Sequential(
            *[
                ResidualBlock(
                    out_ch,
                    kernel=3,
                    dilation=2 ** (i % 3)
                )
                for i in range(depth)
            ]
        )

    def forward(self, x):

        # Temporal upsampling
        x = F.interpolate(
            x,
            size=self.target_length,
            mode="linear",
            align_corners=False
        )

        # Channel projection
        x = self.conv(x)

        # Residual feature refinement
        x = self.residual(x)

        return x


class ECGDecoder(nn.Module):
    def __init__(
        self,
        dim=512,
        signal_length=4096,
        channels=(384, 256, 128, 64),
        depths=(2, 2, 2, 2)
    ):
        super().__init__()

        self.dim = dim
        self.signal_length = signal_length

        # Match CNN1D encoder padding
        padded_length = (
            signal_length
            + (-signal_length) % 40
            + 1
        )

        # Encoder temporal sizes
        l1 = (padded_length + 4) // 5
        l2 = (l1 + 1) // 2
        l3 = (l2 + 1) // 2
        l4 = (l3 + 1) // 2

        self.num_tokens = l4

        # Reverse encoder temporal sizes
        self.stage1 = DecoderBlock(
            dim,
            channels[0],
            target_length=l3,
            depth=depths[0]
        )

        self.stage2 = DecoderBlock(
            channels[0],
            channels[1],
            target_length=l2,
            depth=depths[1]
        )

        self.stage3 = DecoderBlock(
            channels[1],
            channels[2],
            target_length=l1,
            depth=depths[2]
        )

        self.stage4 = DecoderBlock(
            channels[2],
            channels[3],
            target_length=padded_length,
            depth=depths[3]
        )

        # Waveform projection
        self.projection = nn.Conv1d(
            channels[3],
            1,
            kernel_size=7,
            padding=3
        )

    def forward(self, z):

        # Input: (N_missing, 512, 104)
        assert z.ndim == 3
        assert z.shape[1] == self.dim
        assert z.shape[2] == self.num_tokens

        # Handle no missing leads
        if z.shape[0] == 0:
            return z.new_empty(
                (0, self.signal_length)
            )

        z = self.stage1(z)
        z = self.stage2(z)
        z = self.stage3(z)
        z = self.stage4(z)

        # (N_missing, 1, 4121)
        x = self.projection(z)

        # Remove padding
        x = x[..., :self.signal_length]

        # (N_missing, 4096)
        return x.squeeze(1)

    def decode_missing(self, z, mask):

        # z: (B, C, T, D)
        # mask: (B, C)
        # True = missing lead

        assert z.ndim == 4
        assert mask.shape == z.shape[:2]

        mask = mask.to(
            device=z.device,
            dtype=torch.bool
        )

        z_missing = z[mask]

        # (N_missing, D, T)
        z_missing = z_missing.transpose(1, 2)

        return self.forward(z_missing)

    def reconstruct(self, z, x, mask):

        assert x.shape == (
            z.shape[0],
            z.shape[1],
            self.signal_length
        )

        mask = mask.to(
            device=z.device,
            dtype=torch.bool
        )

        x_missing = self.decode_missing(z, mask)

        # Preserve observed ECG signals
        x_out = x.clone()

        # Restore missing lead positions
        x_out[mask] = x_missing.to(x_out.dtype)

        return x_out