
import torch

from .config import TrainConfig


class RandomLeadMasking:

    LEADS = (
        "I", "II", "III",
        "aVR", "aVL", "aVF",
        "V1", "V2", "V3",
        "V4", "V5", "V6",
    )

    def __init__(
        self,
        num_leads: int = 12,
        min_missing_leads: int = 1,
        max_missing_leads: int = 11,
        strategy: str = "uniform",
    ):

        if num_leads < 2:
            raise ValueError(
                "num_leads must be >= 2."
            )

        if not (
            1 <= min_missing_leads
            <= max_missing_leads
            < num_leads
        ):
            raise ValueError(
                "Invalid missing-lead range."
            )

        if strategy != "uniform":
            raise ValueError(
                f"Unsupported masking strategy: {strategy}"
            )

        self.num_leads = num_leads

        self.min_missing_leads = min_missing_leads
        self.max_missing_leads = max_missing_leads

        self.strategy = strategy

    # ==================================================
    # 1. Create from TrainConfig
    # ==================================================

    @classmethod
    def from_config(
        cls,
        config: TrainConfig,
    ):

        return cls(
            num_leads=config.num_leads,
            min_missing_leads=config.min_missing_leads,
            max_missing_leads=config.max_missing_leads,
            strategy=config.mask_strategy,
        )

    # ==================================================
    # 2. Internal Mask Generation
    # ==================================================

    @torch.no_grad()
    def _generate_from_counts(
        self,
        missing_counts: torch.Tensor,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:

        batch_size = missing_counts.shape[0]

        # Random score for each lead
        scores = torch.rand(
            batch_size,
            self.num_leads,
            device=device,
            generator=generator,
        )

        # Random permutation of lead indices
        indices = scores.argsort(dim=-1)

        # Position of each lead in the permutation
        ranks = indices.argsort(dim=-1)

        # Select the first K leads in each ECG
        mask = ranks < missing_counts.unsqueeze(-1)

        return mask

    # ==================================================
    # 3. Random Masking for Training
    # ==================================================

    @torch.no_grad()
    def generate(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:

        if batch_size < 1:
            raise ValueError(
                "batch_size must be >= 1."
            )

        device = torch.device(device)

        # Sample missing-lead count independently
        # for each ECG in the batch
        missing_counts = torch.randint(
            low=self.min_missing_leads,
            high=self.max_missing_leads + 1,
            size=(batch_size,),
            device=device,
            generator=generator,
        )

        mask = self._generate_from_counts(
            missing_counts=missing_counts,
            device=device,
            generator=generator,
        )

        return mask

    # ==================================================
    # 4. Fixed Missing-Lead Count
    # ==================================================

    @torch.no_grad()
    def generate_fixed(
        self,
        batch_size: int,
        num_missing: int,
        device: torch.device | str = "cpu",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:

        if batch_size < 1:
            raise ValueError(
                "batch_size must be >= 1."
            )

        if not 1 <= num_missing < self.num_leads:
            raise ValueError(
                "Invalid number of missing leads."
            )

        device = torch.device(device)

        missing_counts = torch.full(
            size=(batch_size,),
            fill_value=num_missing,
            dtype=torch.long,
            device=device,
        )

        mask = self._generate_from_counts(
            missing_counts=missing_counts,
            device=device,
            generator=generator,
        )

        return mask

    # ==================================================
    # 5. Callable Interface
    # ==================================================

    def __call__(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:

        return self.generate(
            batch_size=batch_size,
            device=device,
            generator=generator,
        )

    # ==================================================
    # 6. Mask Validation
    # ==================================================

    def validate_mask(
        self,
        mask: torch.Tensor,
    ) -> None:

        if mask.ndim != 2:
            raise ValueError(
                "Mask must have shape (B, C)."
            )

        if mask.shape[0] < 1:
            raise ValueError(
                "Mask batch cannot be empty."
            )

        if mask.shape[1] != self.num_leads:
            raise ValueError(
                f"Expected {self.num_leads} leads."
            )

        if mask.dtype != torch.bool:
            raise TypeError(
                "Mask must have dtype=torch.bool."
            )

        missing_counts = mask.sum(dim=-1)

        if (missing_counts == 0).any():
            raise ValueError(
                "Each ECG must have at least one missing lead."
            )

        if (missing_counts == self.num_leads).any():
            raise ValueError(
                "Each ECG must have at least one observed lead."
            )

    # ==================================================
    # 7. Count Missing Leads
    # ==================================================

    @staticmethod
    def get_missing_counts(
        mask: torch.Tensor,
    ) -> torch.Tensor:

        return mask.sum(dim=-1)

    # ==================================================
    # 8. Count Observed Leads
    # ==================================================

    @staticmethod
    def get_observed_counts(
        mask: torch.Tensor,
    ) -> torch.Tensor:

        return (~mask).sum(dim=-1)

    # ==================================================
    # 9. Print Mask Information
    # ==================================================

    def print_mask(
        self,
        mask: torch.Tensor,
    ) -> None:

        self.validate_mask(mask)

        mask = mask.detach().cpu()

        if self.num_leads == 12:
            lead_names = self.LEADS
        else:
            lead_names = tuple(
                f"Lead_{i}"
                for i in range(self.num_leads)
            )

        for b in range(mask.shape[0]):

            missing = [
                lead_names[i]
                for i in range(self.num_leads)
                if mask[b, i].item()
            ]

            observed = [
                lead_names[i]
                for i in range(self.num_leads)
                if not mask[b, i].item()
            ]

            print(f"\nECG {b + 1}")

            print(
                f"Observed ({len(observed):02d}): "
                f"{', '.join(observed)}"
            )

            print(
                f"Missing  ({len(missing):02d}): "
                f"{', '.join(missing)}"
            )
