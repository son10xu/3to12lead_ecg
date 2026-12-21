from pathlib import Path
import torch
import torch.nn as nn

from model.encoder.encoder import ECGEncoder
from model.decoder.decoder import ECGDecoder
from .limb_physics import (
    build_fixed_lead_mask,
    derive_limb_leads_from_I_II,
    parse_lead_indices,
)


class ECGFinetune3to12Model(nn.Module):
    """
    Pure Student (ECGEncoder + ECGDecoder) fine-tuning model for fixed 3-to-12 lead
    ECG reconstruction (default observed leads: I, II, V2).
    Matches exact pretrained reconstruction path: encoder(x, mask) -> decoder(z[mask]^T).
    No EMATeacher and no unused LatentPredictor are instantiated.
    """

    def __init__(
        self,
        num_leads: int = 12,
        signal_length: int = 4096,
        dim: int = 512,
        observed_leads: tuple[str, ...] = ("I", "II", "V2"),
        derive_limb_leads: bool = True,
    ):
        super().__init__()
        self.num_leads = num_leads
        self.signal_length = signal_length
        self.observed_leads = tuple(observed_leads)
        self.derive_limb_leads = derive_limb_leads
        self.freeze_encoder = False

        obs_idx = parse_lead_indices(self.observed_leads)
        if self.derive_limb_leads and not (0 in obs_idx and 1 in obs_idx):
            raise ValueError("derive_limb_leads=True requires 'I' and 'II' in observed_leads.")

        self.encoder = ECGEncoder(
            num_leads=num_leads,
            signal_length=signal_length,
            dim=dim,
        )
        self.decoder = ECGDecoder(
            dim=dim,
            signal_length=signal_length,
        )

    def load_pretrained(self, checkpoint_path: str | Path):
        """Load strictly Student encoder & decoder weights from a pretrain or finetune checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Pretrained checkpoint not found: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        raw_state = ckpt["model"] if "model" in ckpt else ckpt

        enc_state = {}
        dec_state = {}
        for k, v in raw_state.items():
            k_clean = k.removeprefix("module.")
            if k_clean.startswith("student.encoder."):
                enc_state[k_clean.removeprefix("student.encoder.")] = v
            elif k_clean.startswith("student.decoder."):
                dec_state[k_clean.removeprefix("student.decoder.")] = v
            elif k_clean.startswith("encoder."):
                enc_state[k_clean.removeprefix("encoder.")] = v
            elif k_clean.startswith("decoder."):
                dec_state[k_clean.removeprefix("decoder.")] = v

        if not enc_state or not dec_state:
            raise ValueError(
                f"Could not find student.encoder and student.decoder weights in {checkpoint_path}"
            )

        self.encoder.load_state_dict(enc_state, strict=True)
        self.decoder.load_state_dict(dec_state, strict=True)

        enc_params = sum(p.numel() for p in self.encoder.parameters())
        dec_params = sum(p.numel() for p in self.decoder.parameters())
        print(
            f"[FINETUNE] Loaded Student ONLY (strict=True) from: {checkpoint_path}\n"
            f"           prev_epoch={ckpt.get('epoch')} | prev_step={ckpt.get('global_step')} | "
            f"encoder={enc_params:,} | decoder={dec_params:,} | total={enc_params + dec_params:,}"
        )

    def set_encoder_frozen(self, frozen: bool):
        """DDP-safe encoder freeze: disables grad graph & locks BN/Dropout cleanly."""
        self.freeze_encoder = frozen
        if frozen:
            self.encoder.eval()
        else:
            self.encoder.train(self.training)

    def _prepare_inputs(self, x: torch.Tensor):
        B = x.shape[0]
        device = x.device

        eval_mask = build_fixed_lead_mask(
            batch_size=B,
            observed_leads=self.observed_leads,
            num_leads=self.num_leads,
            device=device,
        )

        # Strictly zero out all non-observed leads first (zero leakage guarantee)
        x_obs = x.masked_fill(eval_mask.unsqueeze(-1), 0.0)

        if self.derive_limb_leads:
            x_input = derive_limb_leads_from_I_II(x_obs)
            model_mask = eval_mask.clone()
            model_mask[:, 2:6] = False
            x_input = x_input.masked_fill(model_mask.unsqueeze(-1), 0.0)
        else:
            x_input = x_obs
            model_mask = eval_mask

        return x_input, model_mask, eval_mask

    def forward(self, x: torch.Tensor) -> dict:
        x_input, model_mask, eval_mask = self._prepare_inputs(x)

        branches = [] if self.training and hasattr(self, 'aux') else None
        if self.freeze_encoder:
            self.encoder.eval()
            with torch.no_grad():
                z = self.encoder(x_input, model_mask, branches=branches)
            z = z.detach()
        else:
            z = self.encoder(x_input, model_mask, branches=branches)

        extra = self.aux(*branches, x.shape[0]) if branches is not None else {}
        z_missing = z[model_mask]
        x_pred_missing = self.decoder(z_missing.transpose(1, 2))

        waveform_12_pred = x_input.float().masked_scatter(
            model_mask.unsqueeze(-1).expand_as(x_input),
            x_pred_missing.float(),
        )

        x_target_missing = x[model_mask].detach()

        return {
            **extra,
            "waveform_pred": x_pred_missing,
            "waveform_target": x_target_missing,
            "waveform_12_pred": waveform_12_pred,
            "model_mask": model_mask,
            "eval_mask": eval_mask,
        }

    @torch.inference_mode()
    def reconstruct(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.forward(x)
        return out["waveform_12_pred"], out["eval_mask"]
