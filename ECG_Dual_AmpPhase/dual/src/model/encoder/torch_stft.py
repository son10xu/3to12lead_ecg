import torch
import torch.nn as nn
import torch.nn.functional as F


class ECGSTFT(nn.Module):
    def __init__(
        self,
        n_fft=256,
        win_length=160,
        hop_length=40
    ):
        super().__init__()

        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length

        self.register_buffer(
            "window",
            torch.hann_window(win_length)
        )

    def forward(self, x):
        B, C, L = x.shape

        x = x.reshape(B * C, L)

        # Padding to match CNN1D temporal tokens
        pad = (-L) % self.hop_length
        x = F.pad(x, (0, pad))

        # STFT in FP32 for numerical stability
        with torch.autocast(
            device_type=x.device.type,
            enabled=False
        ):
            z = torch.stft(
                x.float(),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.float(),
                center=True,
                pad_mode="constant",
                return_complex=True
            )

            # Match scipy.signal.stft spectrum scaling
            z = z / self.window.float().sum()

        # Preserve real and imaginary components
        z = torch.stack(
            [z.real, z.imag],
            dim=1
        )

        return z.reshape(
            B, C, 2,
            z.shape[-2],
            z.shape[-1]
        )