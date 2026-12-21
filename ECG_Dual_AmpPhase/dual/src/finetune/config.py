from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math
import os
import torch

from .limb_physics import STANDARD_LEADS, parse_lead_indices


@dataclass
class FinetuneConfig:

    # 1. Experiment
    experiment_name: str = "ptbxl_finetune_I_II_V2_student_ddp"
    seed: int = 42
    output_root: str = "/kaggle/working/runs/finetune"

    # 2. Dataset (PTB-XL 400 Hz: 4000 valid + 96 right-pad = 4096, bandpass [0.5, 40.0] Hz)
    data_root: str = "/kaggle/input/ptb-xl-dataset"
    cache_dir: str | None = "/kaggle/working/ptbxl_cache_400hz_bp40"
    sampling_rate: int = 400
    valid_start: int = 0               # 0 for right-padding ([0:4000]); 48 for symmetric padding
    valid_length: int = 4000
    signal_length: int = 4096
    bandpass_low: float = 0.5
    bandpass_high: float = 40.0        # Matches dataset/ptbxl.py & dataset/code15.py
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_test_samples: int | None = None

    num_workers: int = 2
    pin_memory: bool = True

    # 3. Fixed 3-to-12 Lead Configuration (Student Encoder + Decoder ONLY)
    num_leads: int = 12
    dim: int = 512
    observed_leads: tuple[str, ...] = ("I", "II", "V2")

    # True (recommended): analytically derive III, aVR, aVL, aVF from I & II,
    # then focus 100% of Student capacity on the 5 precordial leads (V1, V3, V4, V5, V6).
    # False: pure neural 3->12 reconstruction regularized by Einthoven Loss.
    derive_limb_leads: bool = True

    # 4. Pretrained Student Checkpoint
    init_checkpoint: str | None = None

    # 5. Two-Stage Fine-tuning & Optimization
    epochs: int = 15
    freeze_encoder_epochs: int = 2
    encoder_unfreeze_warmup_epochs: float = 1.0
    batch_size: int = 4
    grad_accum_steps: int = 1
    grad_clip: float = 1.0

    learning_rate: float = 1e-4        # Decoder LR
    encoder_lr_scale: float = 0.1      # Encoder LR = 1e-5 (gentler unfreeze on pretrained backbone)
    weight_decay: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999

    scheduler: str = "cosine"          # cosine or constant
    warmup_ratio: float = 0.08
    min_learning_rate: float = 1e-6

    # 6. Loss Weights (computed strictly on valid_slice = [valid_start : valid_start + valid_length])
    lambda_time: float = 2.0
    lambda_peak: float = 0.5           # Peak-weighted L1 to preserve QRS amplitude
    peak_alpha: float = 2.0            # Balanced so QRS does not overwhelm P & T waves
    lambda_freq: float = 25.0
    lambda_diff: float = 5.0
    lambda_mse: float = 0.5
    lambda_amp: float = 0.0            # Opt-in log SD ratio; old configs remain baseline
    amp_eps: float = 1e-6              # mV; added to population SD
    lambda_phys: float = 0.5           # Active automatically when derive_limb_leads=False
    skip_final_test: bool = False      # Validation-only ablations

    # 7. Runtime & Logging
    device: str = "auto"
    precision: str = "fp16"            # fp32, fp16, bf16
    allow_tf32: bool = False
    log_every_steps: int = 25
    eval_every_epochs: int = 1
    save_every_epochs: int = 1
    monitor_group: str = "precordial_5"  # precordial_5, all_9_missing, or all_12_leads
    monitor_metric: str = "rmse"
    monitor_mode: str = "min"

    resume: bool = False
    checkpoint_path: str | None = None

    @property
    def valid_slice(self) -> slice:
        return slice(self.valid_start, self.valid_start + self.valid_length)

    @property
    def output_dir(self) -> Path:
        return Path(self.output_root) / self.experiment_name

    @property
    def checkpoint_dir(self) -> Path:
        return self.output_dir / "checkpoints"

    @property
    def figure_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def torch_device(self) -> torch.device:
        """Resolves explicit CUDA device index using LOCAL_RANK for safe DDP."""
        if self.device == "auto":
            if torch.cuda.is_available():
                local_rank = int(os.environ.get("LOCAL_RANK", "0"))
                return torch.device("cuda", local_rank)
            return torch.device("cpu")
        dev = torch.device(self.device)
        if dev.type == "cuda" and dev.index is None:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            return torch.device("cuda", local_rank)
        return dev

    @property
    def use_amp(self) -> bool:
        return self.precision in ("fp16", "bf16")

    @property
    def amp_dtype(self) -> torch.dtype:
        if self.precision == "fp16":
            return torch.float16
        if self.precision == "bf16":
            return torch.bfloat16
        return torch.float32

    @property
    def use_grad_scaler(self) -> bool:
        return self.torch_device.type == "cuda" and self.precision == "fp16"

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.grad_accum_steps

    @property
    def missing_leads(self) -> tuple[str, ...]:
        obs = set(self.observed_leads)
        return tuple(lead for lead in STANDARD_LEADS if lead not in obs)

    def validate(self) -> None:
        if not math.isfinite(self.lambda_amp) or self.lambda_amp < 0:
            raise ValueError("lambda_amp must be finite and nonnegative")
        if not math.isfinite(self.amp_eps) or self.amp_eps <= 0:
            raise ValueError("amp_eps must be finite and positive")
        if self.sampling_rate != 400 or self.signal_length != 4096:
            raise ValueError("Model requires 400 Hz and signal_length=4096.")
        if self.valid_start < 0 or self.valid_length < 256 or (self.valid_start + self.valid_length) > self.signal_length:
            raise ValueError(f"Invalid valid_start={self.valid_start}, valid_length={self.valid_length}")
        obs_idx = parse_lead_indices(self.observed_leads)
        if len(obs_idx) < 1 or len(obs_idx) >= self.num_leads:
            raise ValueError("Invalid observed_leads count.")
        if self.derive_limb_leads and not (0 in obs_idx and 1 in obs_idx):
            raise ValueError("derive_limb_leads=True requires both 'I' and 'II' in observed_leads.")
        if self.epochs < 1 or self.freeze_encoder_epochs < 0:
            raise ValueError("Invalid epochs or freeze_encoder_epochs.")
        if self.monitor_group not in ("precordial_5", "all_9_missing", "all_12_leads"):
            raise ValueError("monitor_group must be 'precordial_5', 'all_9_missing', or 'all_12_leads'.")
        if self.monitor_metric not in ("mae", "rmse", "diff_mae", "pearson", "prd"):
            raise ValueError(f"Invalid monitor_metric: {self.monitor_metric}")
        expected_mode = "max" if self.monitor_metric == "pearson" else "min"
        if self.monitor_mode != expected_mode:
            raise ValueError(f"monitor_mode must be {expected_mode} for {self.monitor_metric}")
        if self.resume and (self.checkpoint_path is None or not Path(self.checkpoint_path).is_file()):
            raise FileNotFoundError(f"Resume checkpoint not found: {self.checkpoint_path}")

    def create_directories(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.figure_dir.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["observed_leads"] = list(self.observed_leads)
        return d

    @classmethod
    def from_dict(cls, data: dict):
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        d = {k: v for k, v in data.items() if k in valid_fields}
        if "observed_leads" in d:
            d["observed_leads"] = tuple(d["observed_leads"])
        return cls(**d)

    def save_json(self, path: str | Path | None = None) -> Path:
        path = Path(path) if path is not None else (self.output_dir / "config.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=4), encoding="utf-8")
        return path

    @classmethod
    def load_json(cls, path: str | Path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
