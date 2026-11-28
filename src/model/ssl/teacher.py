import copy
import torch
import torch.nn as nn


class EMATeacher(nn.Module):
    def __init__(
        self,
        student_encoder,
        momentum=0.996
    ):
        super().__init__()

        self.momentum = momentum

        # Initialize from student
        self.encoder = copy.deepcopy(
            student_encoder
        )

        # Freeze all teacher parameters
        self.encoder.requires_grad_(False)

        self.eval()

    def train(self, mode=True):

        # Always keep teacher in eval mode
        return super().train(False)

    @torch.no_grad()
    def update(
        self,
        student_encoder,
        momentum=None
    ):

        m = (
            self.momentum
            if momentum is None
            else momentum
        )

        if not 0 <= m <= 1:
            raise ValueError(
                "Momentum must be in [0, 1]"
            )

        student_params = dict(
            student_encoder.named_parameters()
        )

        # EMA parameter update
        for name, teacher_param in (
            self.encoder.named_parameters()
        ):

            student_param = student_params[name]

            teacher_param.mul_(m)

            teacher_param.add_(
                student_param.detach(),
                alpha=1.0 - m
            )

        # Synchronize buffers
        student_buffers = dict(
            student_encoder.named_buffers()
        )

        for name, teacher_buffer in (
            self.encoder.named_buffers()
        ):

            teacher_buffer.copy_(
                student_buffers[name]
            )

    @torch.no_grad()
    def forward(self, x):

        # Teacher receives full ECG
        return self.encoder(
            x,
            mask=None
        )