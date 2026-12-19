import torch
import torch.nn as nn

from .student import ECGStudent
from .teacher import EMATeacher


class ECGPretrainModel(nn.Module):
    def __init__(
        self,
        num_leads=12,
        signal_length=4096,
        dim=512,
        predictor_hidden_dim=1024,
        momentum=0.996
    ):
        super().__init__()

        self.student = ECGStudent(
            num_leads=num_leads,
            signal_length=signal_length,
            dim=dim,
            predictor_hidden_dim=predictor_hidden_dim
        )

        self.teacher = EMATeacher(
            student_encoder=self.student.encoder,
            momentum=momentum
        )

    def forward(self, x, mask):

        mask = mask.to(
            device=x.device,
            dtype=torch.bool
        )

        if mask.shape != x.shape[:2]:
            raise ValueError("Invalid mask shape")

        if mask.all(dim=1).any():
            raise ValueError(
                "Each ECG needs an observed lead"
            )

        if not mask.any(dim=1).all():
            raise ValueError(
                "Each ECG needs a missing lead"
            )

        # Teacher: full ECG
        z_teacher = self.teacher(x)

        # Select teacher targets
        z_target = z_teacher[mask]

        # Student: masked ECG
        x_masked = x.masked_fill(
            mask.unsqueeze(-1),
            0.0
        )

        student_output = self.student(
            x_masked,
            mask
        )

        # Ground-truth missing waveforms
        x_target = x[mask].detach()

        # Reassemble 12-lead tensor (B, 12, L) for physical constraints:
        # - Observed leads (~mask): anchored to Ground Truth x
        # - Missing leads (mask): filled with Student predictions (gradient preserved)
        waveform_pred = student_output["waveform_pred"]
        waveform_12_pred = x.detach().float().masked_scatter(
            mask.unsqueeze(-1).expand_as(x),
            waveform_pred.float(),
        )

        return {
            "latent_pred":
                student_output["latent_pred"],

            "latent_target":
                z_target.detach(),

            "waveform_pred":
                waveform_pred,

            "waveform_target":
                x_target,

            "waveform_12_pred":
                waveform_12_pred,

            "mask": mask
        }

    @torch.no_grad()
    def update_teacher(self, momentum=None):

        self.teacher.update(
            self.student.encoder,
            momentum=momentum
        )

    def reconstruct(self, x, mask):

        return self.student.reconstruct(
            x, mask
        )
