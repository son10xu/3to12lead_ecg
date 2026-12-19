import torch
import torch.nn as nn
import torch.nn.functional as F


class EinthovenGoldbergerLoss(nn.Module):
    """
    Ràng buộc vật lý Einthoven-Goldberger cho 6 chuyển đạo chi trên tensor (B, 12, L).
    Thứ tự mặc định của 6 kênh đầu: [0: I, 1: II, 2: III, 3: aVR, 4: aVL, 5: aVF].
    """

    def __init__(self, lead_indices=(0, 1, 2, 3, 4, 5), loss_type="l1"):
        super().__init__()
        if len(lead_indices) != 6:
            raise ValueError(f"Cần đúng 6 chỉ số chuyển đạo chi, nhận được {len(lead_indices)}")
        self.lead_indices = tuple(lead_indices)
        self.loss_fn = F.l1_loss if loss_type == "l1" else F.smooth_l1_loss

    @staticmethod
    def _align_shape(t, ref):
        if t is None:
            return None
        t = t.to(device=ref.device, dtype=ref.dtype)
        if t.ndim == 1:          # (12,) -> (1, 12, 1)
            return t.view(1, -1, 1)
        if t.ndim == 2:          # (B, 12) -> (B, 12, 1)
            return t.unsqueeze(-1)
        return t                 # (B, 12, 1) hoặc (B, 12, L)

    def forward(
        self,
        pred_12,
        target_12=None,
        obs_mask=None,
        mean=None,
        std=None,
    ):
        assert pred_12.ndim == 3 and pred_12.shape[1] == 12, (
            f"pred_12 phải có shape (B, 12, L), nhận được {tuple(pred_12.shape)}"
        )

        x = pred_12.float()

        # Neo các chuyển đạo đã quan sát bằng Ground Truth (obs_mask: 1/True = observed, 0/False = missing)
        if target_12 is not None and obs_mask is not None:
            mask = self._align_shape(obs_mask, x)
            gt = target_12.detach().float()
            x = mask * gt + (1.0 - mask) * x

        # Giải chuẩn hóa về đơn vị vật lý (mV) nếu dữ liệu bị chuẩn hóa riêng từng chuyển đạo
        if std is not None:
            x = x * self._align_shape(std, x)
        if mean is not None:
            x = x + self._align_shape(mean, x)

        i_idx, ii_idx, iii_idx, avr_idx, avl_idx, avf_idx = self.lead_indices
        I = x[:, i_idx, :]
        II = x[:, ii_idx, :]
        III = x[:, iii_idx, :]
        aVR = x[:, avr_idx, :]
        aVL = x[:, avl_idx, :]
        aVF = x[:, avf_idx, :]

        # 4 phương trình ràng buộc đại số độc lập (bằng 0 về mặt vật lý)
        r_einthoven = II - (I + III)
        r_avr = aVR + 0.5 * (I + II)
        r_avl = aVL - 0.5 * (I - III)
        r_avf = aVF - 0.5 * (II + III)

        zeros = torch.zeros_like(I)
        return 0.25 * (
            self.loss_fn(r_einthoven, zeros)
            + self.loss_fn(r_avr, zeros)
            + self.loss_fn(r_avl, zeros)
            + self.loss_fn(r_avf, zeros)
        )


def get_phys_scale(current_step, start_step=22400, warmup_steps=2000):
    """Warm-up tuyến tính từ 0.0 lên 1.0 khi resume từ checkpoint."""
    if warmup_steps <= 0:
        return 1.0
    progress = (current_step - start_step) / float(warmup_steps)
    return max(0.0, min(1.0, progress))
