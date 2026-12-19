import torch
import torch.nn.functional as F


STANDARD_LEADS = (
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6",
)

LEAD_TO_IDX = {name: i for i, name in enumerate(STANDARD_LEADS)}
LIMB_INDICES = (0, 1, 2, 3, 4, 5)
PRECORDIAL_INDICES = (6, 7, 8, 9, 10, 11)


def parse_lead_indices(leads: tuple[str, ...] | list[str]) -> tuple[int, ...]:
    indices = []
    for name in leads:
        if name not in LEAD_TO_IDX:
            raise ValueError(f"Invalid lead name: {name!r}. Valid: {STANDARD_LEADS}")
        indices.append(LEAD_TO_IDX[name])
    if len(set(indices)) != len(indices):
        raise ValueError(f"Duplicate leads specified: {leads}")
    return tuple(indices)


def build_fixed_lead_mask(
    batch_size: int,
    observed_leads: tuple[str, ...] = ("I", "II", "V2"),
    num_leads: int = 12,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """
    Returns boolean mask of shape (B, 12) where:
      True  = MISSING lead (to be reconstructed)
      False = OBSERVED lead (input electrode)
    """
    obs_idx = parse_lead_indices(observed_leads)
    mask = torch.ones((batch_size, num_leads), dtype=torch.bool, device=device)
    for idx in obs_idx:
        mask[:, idx] = False
    return mask


def derive_limb_leads_from_I_II(x: torch.Tensor) -> torch.Tensor:
    """
    Given tensor x of shape (B, 12, L) where channel 0 = I and channel 1 = II,
    analytically computes III, aVR, aVL, aVF via Einthoven & Goldberger equations:
      III = II - I
      aVR = -0.5 * (I + II)
      aVL = I - 0.5 * II
      aVF = II - 0.5 * I
    """
    assert x.ndim == 3 and x.shape[1] == 12, f"Expected (B, 12, L), got {tuple(x.shape)}"
    out = x.clone()
    lead_I = out[:, 0, :]
    lead_II = out[:, 1, :]
    out[:, 2, :] = lead_II - lead_I
    out[:, 3, :] = -0.5 * (lead_I + lead_II)
    out[:, 4, :] = lead_I - 0.5 * lead_II
    out[:, 5, :] = lead_II - 0.5 * lead_I
    return out


def einthoven_goldberger_residual(x_12: torch.Tensor) -> torch.Tensor:
    """Self-contained L1 Einthoven-Goldberger residual on (B, 12, L) in physical mV units."""
    x = x_12.float()
    I, II, III, aVR, aVL, aVF = (x[:, i, :] for i in range(6))
    zeros = torch.zeros_like(I)
    return 0.25 * (
        F.l1_loss(II - (I + III), zeros)
        + F.l1_loss(aVR + 0.5 * (I + II), zeros)
        + F.l1_loss(aVL - 0.5 * (I - III), zeros)
        + F.l1_loss(aVF - 0.5 * (II + III), zeros)
    )
