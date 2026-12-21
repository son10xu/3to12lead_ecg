from dataclasses import dataclass, asdict
from pathlib import Path
import json

import torch


ENCODER_ABLATIONS = {
    "full": {
        "use_cnn1d": True,
        "use_cnn2d": True,
        "use_fusion": True,
        "fusion_mode": "add",
        "use_embedding": True,
        "use_transformer": True,
    },
    "no_fusion_add": {
        "use_cnn1d": True,
        "use_cnn2d": True,
        "use_fusion": False,
        "fusion_mode": "add",
        "use_embedding": True,
        "use_transformer": True,
    },
    "no_fusion_concat": {
        "use_cnn1d": True,
        "use_cnn2d": True,
        "use_fusion": False,
        "fusion_mode": "concat",
        "use_embedding": True,
        "use_transformer": True,
    },
    "no_transformer": {
        "use_cnn1d": True,
        "use_cnn2d": True,
        "use_fusion": True,
        "fusion_mode": "add",
        "use_embedding": True,
        "use_transformer": False,
    },
    "no_embedding": {
        "use_cnn1d": True,
        "use_cnn2d": True,
        "use_fusion": True,
        "fusion_mode": "add",
        "use_embedding": False,
        "use_transformer": True,
    },
    "cnn_only": {
        "use_cnn1d": True,
        "use_cnn2d": True,
        "use_fusion": False,
        "fusion_mode": "add",
        "use_embedding": False,
        "use_transformer": False,
    },
    "no_cnn2d": {
        "use_cnn1d": True,
        "use_cnn2d": False,
        "use_fusion": False,
        "fusion_mode": "add",
        "use_embedding": True,
        "use_transformer": True,
    },
    "no_cnn1d": {
        "use_cnn1d": False,
        "use_cnn2d": True,
        "use_fusion": False,
        "fusion_mode": "add",
        "use_embedding": True,
        "use_transformer": True,
    },
}


@dataclass
class TrainConfig:

    # 1. Experiment
    experiment_name: str = "code15_pilot"
    seed: int = 42
    output_root: str = "runs/pretrain"

    # 2. Dataset
    dataset_name: str = "code15"
    data_root: str = "data/code15"
    sampling_rate: int = 400
    signal_length: int = 4096
    max_train_samples: int | None = 1000
    max_val_samples: int | None = 200
    train_ratio: float = 0.90
    val_ratio: float = 0.05
    test_ratio: float = 0.05
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True

    # 3. Model & Encoder Ablation
    num_leads: int = 12
    dim: int = 512
    use_cnn1d: bool = True
    use_cnn2d: bool = True
    use_fusion: bool = True
    fusion_mode: str = "add"
    use_embedding: bool = True
    use_transformer: bool = True

    # 4. Random Lead Masking
    min_missing_leads: int = 1
    max_missing_leads: int = 11
    mask_strategy: str = "uniform"

    # 5. Training
    epochs: int = 10
    batch_size: int = 1
    grad_accum_steps: int = 1
    grad_clip: float = 1.0
    shuffle: bool = True
    drop_last: bool = False

    # 6. Optimizer
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999

    # 7. Learning Rate Scheduler
    scheduler: str = "constant"
    warmup_ratio: float = 0.05
    min_learning_rate: float = 1e-6

    # 8. EMA Teacher
    ema_momentum: float = 0.996

    # 9. Loss Weights
    lambda_time: float = 2.0
    lambda_freq: float = 25.0
    lambda_latent: float = 1.0
    lambda_diff: float = 5.0
    lambda_mse: float = 0.5
    lambda_phys: float = 0.5
    phys_warmup_steps: int = 2000

    # 10. Device and Precision
    device: str = "auto"
    precision: str = "fp32"
    allow_tf32: bool = False

    # 11. Evaluation
    eval_every_epochs: int = 1
    val_seed: int = 2026
    eval_all_missing_counts: bool = True
    monitor_metric: str = "rmse"
    monitor_mode: str = "min"

    # 12. Logging
    log_every_steps: int = 10
    use_tensorboard: bool = True

    # 13. Checkpoint
    save_every_epochs: int = 1
    save_every_steps: int = 500
    resume: bool = False
    checkpoint_path: str | None = None

    def apply_encoder_ablation(self, preset_name: str) -> None:
        if preset_name not in ENCODER_ABLATIONS:
            raise ValueError(
                f"Unknown encoder ablation '{preset_name}'. "
                f"Available: {list(ENCODER_ABLATIONS.keys())}"
            )
        for k, v in ENCODER_ABLATIONS[preset_name].items():
            setattr(self, k, v)

    @property
    def encoder_kwargs(self) -> dict:
        return {
            "use_cnn1d": self.use_cnn1d,
            "use_cnn2d": self.use_cnn2d,
            "use_fusion": self.use_fusion,
            "fusion_mode": self.fusion_mode,
            "use_embedding": self.use_embedding,
            "use_transformer": self.use_transformer,
        }

    @property
    def output_dir(self) -> Path:
        return Path(self.output_root) / self.experiment_name

    @property
    def checkpoint_dir(self) -> Path:
        return self.output_dir / "checkpoints"

    @property
    def log_dir(self) -> Path:
        return self.output_dir / "logs"

    @property
    def figure_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def torch_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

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
    def loss_weights(self) -> dict:
        return {
            "time": self.lambda_time,
            "freq": self.lambda_freq,
            "latent": self.lambda_latent,
            "diff": self.lambda_diff,
            "mse": self.lambda_mse,
            "phys": self.lambda_phys,
        }

    def validate(self) -> None:
        if self.sampling_rate != 400:
            raise ValueError("Current pipeline requires 400 Hz ECG.")
        if self.signal_length != 4096:
            raise ValueError("Current model requires signal_length=4096.")
        if self.num_leads != 12:
            raise ValueError("Current pipeline requires 12 leads.")
        if not (self.use_cnn1d or self.use_cnn2d):
            raise ValueError("At least one CNN branch (use_cnn1d or use_cnn2d) must be enabled.")
        if self.fusion_mode not in ("add", "concat"):
            raise ValueError("fusion_mode must be 'add' or 'concat'.")

        ratios = [self.train_ratio, self.val_ratio, self.test_ratio]
        if any(r <= 0 or r >= 1 for r in ratios):
            raise ValueError("Invalid dataset split ratios.")
        if abs(sum(ratios) - 1.0) > 1e-8:
            raise ValueError("Dataset split ratios must sum to 1.")

        for limit in (self.max_train_samples, self.max_val_samples):
            if limit is not None and limit < 1:
                raise ValueError("Invalid sample limit.")
        if self.num_workers < 0:
            raise ValueError("Invalid num_workers.")
        if self.persistent_workers and self.num_workers == 0:
            raise ValueError("persistent_workers requires num_workers > 0.")
        if self.dim != 512:
            raise ValueError("Current model configuration requires dim=512.")
        if not (1 <= self.min_missing_leads <= self.max_missing_leads < self.num_leads):
            raise ValueError("Invalid missing-lead range.")
        if self.mask_strategy != "uniform":
            raise ValueError("Unsupported mask strategy.")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if self.grad_accum_steps < 1:
            raise ValueError("Invalid grad_accum_steps.")
        if self.grad_clip <= 0:
            raise ValueError("grad_clip must be positive.")
        if self.learning_rate <= 0:
            raise ValueError("Invalid learning rate.")
        if self.weight_decay < 0:
            raise ValueError("Invalid weight decay.")
        if not (0 <= self.beta1 < 1 and 0 <= self.beta2 < 1):
            raise ValueError("Invalid AdamW betas.")
        if self.scheduler not in ("constant", "cosine"):
            raise ValueError("Invalid scheduler.")
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("Invalid warmup_ratio.")
        if not (0 <= self.min_learning_rate <= self.learning_rate):
            raise ValueError("Invalid min_learning_rate.")
        if not 0 <= self.ema_momentum < 1:
            raise ValueError("Invalid EMA momentum.")
        if any(w < 0 for w in self.loss_weights.values()):
            raise ValueError("Loss weights cannot be negative.")
        if sum(self.loss_weights.values()) <= 0:
            raise ValueError("At least one loss weight must be positive.")
        if self.phys_warmup_steps < 0:
            raise ValueError("phys_warmup_steps cannot be negative.")
        if self.device not in ("auto", "cuda", "cpu"):
            raise ValueError("Invalid device.")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("Invalid precision.")
        if self.use_amp and self.torch_device.type != "cuda":
            raise ValueError("Current AMP pipeline requires CUDA.")
        if (
            self.precision == "bf16"
            and self.torch_device.type == "cuda"
            and not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError("GPU does not support BF16.")
        if self.eval_every_epochs < 1:
            raise ValueError("Invalid evaluation interval.")
        if self.monitor_metric not in ("mae", "rmse", "diff_mae", "pearson"):
            raise ValueError("Invalid monitor metric.")
        expected_mode = "max" if self.monitor_metric == "pearson" else "min"
        if self.monitor_mode != expected_mode:
            raise ValueError(f"monitor_mode must be {expected_mode}.")
        if self.log_every_steps < 1:
            raise ValueError("Invalid logging interval.")
        if self.save_every_epochs < 1:
            raise ValueError("Invalid checkpoint interval.")
        if self.save_every_steps < 0:
            raise ValueError("Invalid step checkpoint interval.")
        if self.resume:
            if self.checkpoint_path is None:
                raise ValueError("checkpoint_path is required for resume.")
            if not Path(self.checkpoint_path).is_file():
                raise FileNotFoundError(self.checkpoint_path)

    def create_directories(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.figure_dir.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, config: dict):
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in config.items() if k in valid_fields}
        return cls(**filtered)

    def save_json(self, path: str | Path | None = None) -> Path:
        if path is None:
            path = self.output_dir / "config.json"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=4, allow_nan=False)
        return path

    @classmethod
    def load_json(cls, path: str | Path):
        with Path(path).open("r", encoding="utf-8") as f:
            config = json.load(f)
        return cls.from_dict(config)

    def print_config(self) -> None:
        print("\n===== Training Configuration =====")
        for key, value in self.to_dict().items():
            print(f"{key:25s}: {value}")
        print("\n===== Runtime Configuration =====")
        print(f"{'resolved_device':25s}: {self.torch_device}")
        print(f"{'use_amp':25s}: {self.use_amp}")
        print(f"{'amp_dtype':25s}: {self.amp_dtype}")
        print(f"{'use_grad_scaler':25s}: {self.use_grad_scaler}")
        print(f"{'effective_batch_size':25s}: {self.effective_batch_size}")
        print(f"{'output_dir':25s}: {self.output_dir}")
        if self.torch_device.type == "cuda":
            gpu = torch.cuda.get_device_properties(0)
            print(f"{'gpu_name':25s}: {gpu.name}")
            print(f"{'gpu_memory_gib':25s}: {gpu.total_memory / 1024**3:.2f}")
        print("=" * 50)
