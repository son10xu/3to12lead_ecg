import os
import math
import random
from pathlib import Path

import numpy as np
import torch

from .config import TrainConfig
from .distributed import is_distributed, get_rank, get_world_size, is_main_process, barrier
import torch.distributed as dist


class CheckpointManager:

    def __init__(self, config: TrainConfig):

        self.config = config

        self.checkpoint_dir = config.checkpoint_dir

        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.last_path = (
            self.checkpoint_dir / "last.pt"
        )

        self.best_path = (
            self.checkpoint_dir / "best.pt"
        )

        self.monitor_mode = config.monitor_mode

        self.best_metric = (
            float("inf")
            if self.monitor_mode == "min"
            else float("-inf")
        )

    # ==================================================
    # 1. RNG State
    # ==================================================

    @staticmethod
    def get_rng_state():

        numpy_state = np.random.get_state()

        state = {
            "python": random.getstate(),

            "numpy": {
                "name": numpy_state[0],
                "keys": numpy_state[1].tolist(),
                "position": numpy_state[2],
                "has_gauss": numpy_state[3],
                "cached_gaussian": numpy_state[4],
            },

            "torch": torch.get_rng_state(),

            "cuda": (
                ([torch.cuda.get_rng_state()] if is_distributed() else torch.cuda.get_rng_state_all())
                if torch.cuda.is_available()
                else None
            ),
        }

        return state

    @staticmethod
    def restore_rng_state(state):

        random.setstate(state["python"])

        numpy_state = state["numpy"]

        np.random.set_state((
            numpy_state["name"],
            np.array(
                numpy_state["keys"],
                dtype=np.uint32,
            ),
            numpy_state["position"],
            numpy_state["has_gauss"],
            numpy_state["cached_gaussian"],
        ))

        torch.set_rng_state(
            state["torch"].cpu()
        )

        cuda_state = state.get("cuda")

        if (
            torch.cuda.is_available()
            and cuda_state is not None
        ):

            if is_distributed():
                torch.cuda.set_rng_state(cuda_state[0].cpu())
            elif len(cuda_state) == torch.cuda.device_count():

                torch.cuda.set_rng_state_all([
                    s.cpu() for s in cuda_state
                ])

            else:

                print(
                    "WARNING: CUDA device count changed. "
                    "CUDA RNG state was not restored."
                )

    # ==================================================
    # 2. Atomic Save
    # ==================================================

    @staticmethod
    def atomic_save(state, path):

        path = Path(path)

        temp_path = path.with_suffix(".tmp")

        try:

            with temp_path.open("wb") as f:

                torch.save(state, f)

                f.flush()
                os.fsync(f.fileno())

            os.replace(temp_path, path)

        finally:

            if temp_path.exists():
                temp_path.unlink()

    # ==================================================
    # 3. Check Best Metric
    # ==================================================

    def is_better(self, metric):

        if metric is None:
            return False

        metric = float(metric)

        if not math.isfinite(metric):
            return False

        if self.monitor_mode == "min":

            return metric < self.best_metric

        return metric > self.best_metric

    # ==================================================
    # 4. Save Checkpoint
    # ==================================================

    def save(
        self,
        model,
        optimizer,
        epoch: int,
        global_step: int,
        batch_idx: int = 0,
        scheduler=None,
        scaler=None,
        metric=None,
        history=None,
        mask_generator=None,
        data_generator=None,
    ):

        improved = self.is_better(metric)

        new_best_metric = (
            float(metric)
            if improved
            else self.best_metric
        )

        rank_states = None
        if is_distributed():
            local = {
                "rng_state": self.get_rng_state(),
                "mask_generator": mask_generator.get_state() if mask_generator is not None else None,
                "data_generator": data_generator.get_state() if data_generator is not None else None,
            }
            rank_states = [None] * get_world_size()
            dist.all_gather_object(rank_states, local)
            self.best_metric = new_best_metric
            if not is_main_process():
                barrier()
                return improved

        state = {

            "version": 2,
            "world_size": get_world_size(),
            "rank_states": rank_states,

            # Training progress
            "epoch": epoch,
            "batch_idx": batch_idx,
            "global_step": global_step,

            # Model
            # Includes Student and EMA Teacher
            "model": model.state_dict(),

            # Optimizer
            "optimizer": optimizer.state_dict(),

            # Scheduler
            "scheduler": (
                scheduler.state_dict()
                if scheduler is not None
                else None
            ),

            # AMP GradScaler
            "scaler": (
                scaler.state_dict()
                if scaler is not None
                else None
            ),

            # Evaluation
            "best_metric": new_best_metric,
            "metric": metric,
            "monitor_metric": self.config.monitor_metric,
            "monitor_mode": self.monitor_mode,

            # Training history
            "history": (
                history if history is not None
                else {}
            ),

            # Configuration
            "config": self.config.to_dict(),

            # Random states
            "rng_state": self.get_rng_state(),

            "mask_generator": (
                mask_generator.get_state()
                if mask_generator is not None
                else None
            ),

            "data_generator": (
                data_generator.get_state()
                if data_generator is not None
                else None
            ),
        }

        # Save best checkpoint when validation improves
        if improved:

            self.atomic_save(
                state,
                self.best_path,
            )

            self.best_metric = new_best_metric

            print(
                f"[CHECKPOINT] Best saved | "
                f"{self.config.monitor_metric}: "
                f"{self.best_metric:.8f}"
            )

        # Always overwrite last checkpoint
        self.atomic_save(
            state,
            self.last_path,
        )

        print(
            f"[CHECKPOINT] Last saved | "
            f"Epoch: {epoch} | "
            f"Step: {global_step}"
        )

        barrier()
        return improved

    # ==================================================
    # 5. Validate Configuration
    # ==================================================

    def validate_config(self, saved_config):

        required_keys = (

            # Dataset and model
            "dataset_name",
            "sampling_rate",
            "signal_length",
            "num_leads",
            "dim",
            "use_cnn1d",
            "use_cnn2d",
            "use_fusion",
            "fusion_mode",
            "use_embedding",
            "use_transformer",
            "seed",
            "train_ratio",
            "val_ratio",
            "test_ratio",
            "max_train_samples",
            "max_val_samples",

            # Training
            "batch_size",
            "grad_accum_steps",
            "learning_rate",
            "weight_decay",
            "beta1",
            "beta2",
            "grad_clip",
            "shuffle",
            "drop_last",

            # Scheduler
            "scheduler",
            "warmup_ratio",
            "min_learning_rate",

            # Masking
            "min_missing_leads",
            "max_missing_leads",
            "mask_strategy",

            # EMA
            "ema_momentum",

            # Evaluation
            "val_seed",
            "eval_all_missing_counts",
            "monitor_metric",
            "monitor_mode",
        )

        current_config = self.config.to_dict()

        for key in required_keys:

            if key not in saved_config:

                raise ValueError(
                    f"Missing checkpoint config: {key}"
                )

            if saved_config[key] != current_config[key]:

                raise ValueError(
                    f"Checkpoint config mismatch: {key}\n"
                    f"Saved: {saved_config[key]}\n"
                    f"Current: {current_config[key]}"
                )

        # Allow updating loss weights / physics warm-up when resuming
        loss_keys = (
            "lambda_time",
            "lambda_freq",
            "lambda_latent",
            "lambda_diff",
            "lambda_mse",
            "lambda_phys",
            "phys_warmup_steps",
        )
        for key in loss_keys:
            old_val = saved_config.get(key, None)
            new_val = current_config.get(key, None)
            if old_val != new_val:
                print(
                    f"[CHECKPOINT] Loss config updated: {key} "
                    f"({old_val} -> {new_val})"
                )

        if (
            self.config.scheduler == "cosine"
            and saved_config["epochs"] != self.config.epochs
        ):

            raise ValueError(
                "Changing epochs with cosine scheduling "
                "requires an explicit scheduler adjustment."
            )

    # ==================================================
    # 6. Resume Training
    # ==================================================

    def load(
        self,
        model,
        optimizer,
        path=None,
        scheduler=None,
        scaler=None,
        mask_generator=None,
        data_generator=None,
        restore_rng=True,
    ):

        path = (
            self.last_path
            if path is None
            else Path(path)
        )

        if not path.is_file():

            raise FileNotFoundError(path)

        print(
            f"[CHECKPOINT] Loading: {path}"
        )

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        self.validate_config(checkpoint["config"])
        if checkpoint.get("world_size", 1) != get_world_size():
            raise ValueError("Resume requires same world size")
        if checkpoint["config"].get("precision") != self.config.precision:
            raise ValueError("Resume requires same precision")
        if is_distributed():
            checkpoint.update(checkpoint["rank_states"][get_rank()])

        # Restore Student and Teacher
        model.load_state_dict(
            checkpoint["model"],
            strict=True,
        )

        # Restore AdamW
        optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        # Restore scheduler
        saved_scheduler = checkpoint.get("scheduler")

        if (scheduler is None) != (saved_scheduler is None):

            raise ValueError(
                "Scheduler configuration mismatch."
            )

        if scheduler is not None:

            scheduler.load_state_dict(
                saved_scheduler
            )

        # Restore AMP scaler
        if (
            scaler is not None
            and checkpoint.get("scaler") is not None
        ):

            scaler.load_state_dict(
                checkpoint["scaler"]
            )

        # Restore mask generator
        if (
            mask_generator is not None
            and checkpoint.get("mask_generator") is not None
        ):

            mask_generator.set_state(
                checkpoint["mask_generator"].cpu()
            )

        # Restore data generator
        if (
            data_generator is not None
            and checkpoint.get("data_generator") is not None
        ):

            data_generator.set_state(
                checkpoint["data_generator"].cpu()
            )

        # Restore random states
        if restore_rng:

            self.restore_rng_state(
                checkpoint["rng_state"]
            )

        self.best_metric = checkpoint["best_metric"]

        progress = {

            "epoch": checkpoint["epoch"],

            "batch_idx": checkpoint["batch_idx"],

            "global_step": checkpoint["global_step"],

            "best_metric": self.best_metric,

            "history": checkpoint["history"],
        }

        print("\n===== Checkpoint Restored =====")

        print(f"Epoch:       {progress['epoch']}")
        print(f"Batch index: {progress['batch_idx']}")
        print(f"Global step: {progress['global_step']}")
        print(f"Best metric: {self.best_metric:.8f}")

        return progress

    # ==================================================
    # 7. Load Best Model for Evaluation
    # ==================================================

    def load_best(self, model, path=None):

        path = (
            self.best_path
            if path is None
            else Path(path)
        )

        if not path.is_file():

            raise FileNotFoundError(path)

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        model.load_state_dict(
            checkpoint["model"],
            strict=True,
        )

        model.eval()

        print(
            f"[CHECKPOINT] Best model loaded: {path}"
        )

        print(
            f"Best metric: "
            f"{checkpoint['best_metric']:.8f}"
        )

        return checkpoint["best_metric"]
