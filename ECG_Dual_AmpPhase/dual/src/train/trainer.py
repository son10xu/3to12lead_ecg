import math
import time
import random
from contextlib import nullcontext

import numpy as np
import torch

from .config import TrainConfig
from .distributed import is_distributed, get_rank, get_world_size, is_main_process, reduce_sum, barrier
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from .masking import RandomLeadMasking
from .checkpoint import CheckpointManager


class ECGTrainer:

    LOSS_KEYS = (
        "total",
        "time",
        "freq",
        "latent",
        "diff",
        "mse",
        "phys",
        "weighted_time",
        "weighted_freq",
        "weighted_latent",
        "weighted_diff",
        "weighted_mse",
        "weighted_phys",
    )

    def __init__(
        self,
        config: TrainConfig,
        model,
        criterion,
        train_loader,
    ):

        config.validate()
        config.create_directories()

        self.config = config
        self.device = config.torch_device

        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.forward_model = DDP(self.model, device_ids=[self.device.index], output_device=self.device.index) if is_distributed() else self.model

        self.train_loader = train_loader

        if len(train_loader) == 0:
            raise ValueError("Empty training DataLoader.")

        # ==============================================
        # Random Lead Masking
        # ==============================================

        self.masker = RandomLeadMasking.from_config(
            config
        )

        self.mask_generator = torch.Generator(
            device=self.device
        ).manual_seed(config.seed + 1 + 100003 * get_rank())

        self.data_generator = getattr(
            train_loader,
            "generator",
            None,
        )

        # ==============================================
        # Optimizer
        # ==============================================

        self.parameters = [
            p
            for p in self.model.student.parameters()
            if p.requires_grad
        ]

        self.optimizer = torch.optim.AdamW(
            self.parameters,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(
                config.beta1,
                config.beta2,
            ),
        )

        # ==============================================
        # Scheduler
        # ==============================================

        self.steps_per_epoch = math.ceil(
            len(train_loader)
            / config.grad_accum_steps
        )

        self.total_steps = (
            self.steps_per_epoch * config.epochs
        )

        self.scheduler = self.build_scheduler()

        # ==============================================
        # Mixed Precision
        # ==============================================
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=config.use_grad_scaler,
            init_scale=4096.0,
            growth_factor=2.0,
            backoff_factor=0.5,
            growth_interval=2000,
        )
        if self.device.type == "cuda":

            torch.backends.cuda.matmul.allow_tf32 = (
                config.allow_tf32
            )

            torch.backends.cudnn.allow_tf32 = (
                config.allow_tf32
            )

        # ==============================================
        # Checkpoint
        # ==============================================

        self.checkpoint = CheckpointManager(
            config
        )

        # Epoch and batch cursor are zero-based.
        # batch_idx points to the NEXT batch to process.

        self.epoch = 0
        self.batch_idx = 0
        self.global_step = 0

        self.skipped_steps = 0

        # Physics loss warm-up state
        self.phys_start_step = 0
        self.phys_warmup_steps = getattr(
            config,
            "phys_warmup_steps",
            2000,
        )

        # ==============================================
        # Training History
        # ==============================================

        self.history = {
            "train": [],
            "val": [],
        }

        self.epoch_state = self.empty_epoch_state()

        # ==============================================
        # TensorBoard
        # ==============================================

        self.writer = None

        if config.use_tensorboard and is_main_process():

            try:

                from torch.utils.tensorboard import (
                    SummaryWriter,
                )

                self.writer = SummaryWriter(
                    log_dir=str(config.log_dir)
                )

            except ImportError:

                print(
                    "WARNING: TensorBoard is not installed."
                )

        # ==============================================
        # Resume
        # ==============================================

        if is_distributed():
            self.set_seed(config.seed + 100003 * get_rank())

        if config.resume:

            self.resume_training(
                config.checkpoint_path
            )

    # ==================================================
    # 1. Random Seed
    # ==================================================

    @staticmethod
    def set_seed(seed: int):

        random.seed(seed)
        np.random.seed(seed)

        torch.manual_seed(seed)

        if torch.cuda.is_available():

            torch.cuda.manual_seed_all(seed)

    # ==================================================
    # 2. Learning Rate Scheduler
    # ==================================================

    def build_scheduler(self):

        if self.config.scheduler == "constant":

            return None

        warmup_steps = int(
            self.total_steps
            * self.config.warmup_ratio
        )

        min_ratio = (
            self.config.min_learning_rate
            / self.config.learning_rate
        )

        def lr_lambda(step):

            if (
                warmup_steps > 0
                and step < warmup_steps
            ):

                return max(
                    (step + 1) / warmup_steps,
                    min_ratio,
                )

            progress = (
                (step - warmup_steps)
                / max(
                    1,
                    self.total_steps - warmup_steps - 1,
                )
            )

            progress = min(
                max(progress, 0.0),
                1.0,
            )

            cosine = 0.5 * (
                1.0 + math.cos(math.pi * progress)
            )

            return (
                min_ratio
                + (1.0 - min_ratio) * cosine
            )

        return torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lr_lambda,
        )

    # ==================================================
    # 3. Runtime Utilities
    # ==================================================

    def synchronize(self):

        if self.device.type == "cuda":

            torch.cuda.synchronize(self.device)

    def autocast_context(self):

        if not self.config.use_amp:

            return nullcontext()

        return torch.autocast(
            device_type=self.device.type,
            dtype=self.config.amp_dtype,
        )

    def get_learning_rate(self):

        return self.optimizer.param_groups[0]["lr"]

    def get_phys_scale(self):

        if getattr(self.config, "lambda_phys", 0.0) <= 0.0:
            return 0.0

        if self.phys_warmup_steps <= 0:
            return 1.0

        progress = (
            (self.global_step - self.phys_start_step)
            / float(self.phys_warmup_steps)
        )

        return max(0.0, min(1.0, progress))

    def get_peak_memory(self):

        if self.device.type != "cuda":

            return 0.0

        return (
            torch.cuda.max_memory_allocated(
                self.device
            )
            / 1024**2
        )

    # ==================================================
    # 4. Extract ECG from DataLoader
    # ==================================================

    def prepare_batch(self, batch):

        if isinstance(batch, torch.Tensor):

            x = batch

        elif isinstance(batch, (tuple, list)):

            x = batch[0]

        elif isinstance(batch, dict):

            x = batch["ecg"]

        else:

            raise TypeError(
                f"Unsupported batch type: {type(batch)}"
            )

        if x.ndim != 3:

            raise ValueError(
                f"Expected ECG shape (B, C, L), "
                f"received {x.shape}"
            )

        if x.shape[1:] != (
            self.config.num_leads,
            self.config.signal_length,
        ):

            raise ValueError(
                f"Invalid ECG shape: {x.shape}"
            )

        return x.to(
            self.device,
            dtype=torch.float32,
            non_blocking=True,
        )

    # ==================================================
    # 5. Forward Pass
    # ==================================================

    def forward_batch(self, x):

        mask = self.masker(
            batch_size=x.shape[0],
            device=x.device,
            generator=self.mask_generator,
        )

        # Model forward can use mixed precision.
        with self.autocast_context():

            output = self.forward_model(x, mask)

        # All losses are computed outside autocast.
        # Existing loss modules cast inputs to FP32.
        phys_scale = self.get_phys_scale()

        with torch.autocast(
            device_type=self.device.type,
            enabled=False,
        ):

            losses = self.criterion(
                output,
                phys_scale=phys_scale,
            )

        bad = (~torch.isfinite(losses["total"])).to(torch.int32)
        reduce_sum(bad)
        if bad.item():

            raise FloatingPointError(
                f"Non-finite loss at "
                f"global step {self.global_step}"
            )

        return losses, mask

    # ==================================================
    # 6. Backward
    # ==================================================

    def backward(self, loss, num_missing):

        # Current criterion averages over missing leads.
        # Multiply by the number of missing leads so that
        # gradient accumulation preserves lead weighting.

        weighted_loss = loss * num_missing

        self.scaler.scale(
            weighted_loss
        ).backward()

    # ==================================================
    # 7. Optimizer Step
    # ==================================================

    def optimizer_step(self, total_missing):

        if total_missing <= 0:

            raise ValueError(
                "No missing leads in accumulation window."
            )

        if is_distributed():
            count = torch.tensor(total_missing, device=self.device, dtype=torch.float64)
            reduce_sum(count)
            total_missing = count.item() / get_world_size()

        # Unscale gradients before normalization
        # and gradient clipping.

        self.scaler.unscale_(
            self.optimizer
        )

        # Normalize by all missing leads across
        # the accumulation window.

        for param in self.parameters:

            if param.grad is not None:

                param.grad.div_(total_missing)

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.parameters,
            max_norm=self.config.grad_clip,
            error_if_nonfinite=(
                not self.scaler.is_enabled()
            ),
        )

        grad_norm = float(grad_norm.item())

        # FP16 GradScaler may skip optimizer updates.

        if self.scaler.is_enabled():

            old_scale = self.scaler.get_scale()

            self.scaler.step(
                self.optimizer
            )

            self.scaler.update()

            new_scale = self.scaler.get_scale()

            step_success = new_scale >= old_scale

        else:

            self.optimizer.step()

            step_success = True

        self.optimizer.zero_grad(
            set_to_none=True
        )

        # EMA and scheduler advance only when
        # the optimizer update succeeds.

        if step_success:

            if is_distributed():
                # Rank 0 BatchNorm buffers are authoritative.
                for buffer in self.model.student.buffers():
                    dist.broadcast(buffer, src=0)
            self.model.update_teacher()

            if self.scheduler is not None:

                self.scheduler.step()

            self.global_step += 1

        else:

            self.skipped_steps += 1

            print(
                "[AMP] Optimizer step skipped."
            )

        return grad_norm, step_success

    # ==================================================
    # 8. Epoch Statistics
    # ==================================================

    def empty_epoch_state(self):

        return {
            "loss_sums": {
                key: 0.0
                for key in self.LOSS_KEYS
            },

            "num_missing": 0,
            "num_samples": 0,
            "num_batches": 0,

            "grad_sum": 0.0,
            "optimizer_steps": 0,

            "missing_histogram": [
                0
                for _ in range(
                    self.config.num_leads + 1
                )
            ],
        }

    def update_epoch_state(
        self,
        losses,
        mask,
        num_missing,
    ):

        state = self.epoch_state
        counts = mask.sum(dim=-1)
        histogram = torch.bincount(counts, minlength=self.config.num_leads + 1)
        values = torch.stack([losses[key].detach().double() * num_missing for key in self.LOSS_KEYS])
        packed = torch.cat([values, torch.tensor([num_missing, mask.shape[0]], device=self.device, dtype=torch.float64), histogram.double()])
        reduce_sum(packed)
        values = packed.tolist()
        n = len(self.LOSS_KEYS)
        for i, key in enumerate(self.LOSS_KEYS):
            state["loss_sums"][key] += values[i]
        state["num_missing"] += int(values[n])
        state["num_samples"] += int(values[n + 1])
        state["num_batches"] += 1
        for k, count in enumerate(values[n + 2:]):
            state["missing_histogram"][k] += int(count)

    def get_epoch_metrics(self):

        state = self.epoch_state

        denominator = max(
            state["num_missing"],
            1,
        )

        metrics = {
            key: value / denominator
            for key, value
            in state["loss_sums"].items()
        }

        metrics["num_samples"] = (
            state["num_samples"]
        )

        metrics["num_batches"] = (
            state["num_batches"]
        )

        metrics["optimizer_steps"] = (
            state["optimizer_steps"]
        )

        metrics["grad_norm"] = (
            state["grad_sum"]
            / max(state["optimizer_steps"], 1)
        )

        metrics["mean_missing"] = (
            state["num_missing"]
            / max(state["num_samples"], 1)
        )

        metrics["missing_histogram"] = (
            state["missing_histogram"].copy()
        )

        return metrics

    # ==================================================
    # 9. TensorBoard and Logging
    # ==================================================

    def log_step(
        self,
        losses,
        grad_norm,
        mask,
    ):

        values = {
            key: losses[key].detach().item()
            for key in self.LOSS_KEYS
        }

        mean_missing = (
            mask.sum(dim=-1)
            .float()
            .mean()
            .item()
        )

        lr = self.get_learning_rate()
        phys_scale = self.get_phys_scale()

        memory = self.get_peak_memory()

        print(
            f"Epoch {self.epoch + 1:02d}/"
            f"{self.config.epochs:02d} | "
            f"Batch {self.batch_idx:05d}/"
            f"{len(self.train_loader):05d} | "
            f"Step {self.global_step:06d} | "
            f"Missing {mean_missing:.2f} | "
            f"Total {values['total']:.6f} | "
            f"Time {values['time']:.6f} | "
            f"Freq {values['freq']:.6f} | "
            f"Latent {values['latent']:.6f} | "
            f"Diff {values['diff']:.6f} | "
            f"MSE {values['mse']:.6f} | "
            f"Phys {values['phys']:.6f} ({phys_scale:.2f}) | "
            f"Grad {grad_norm:.4f} | "
            f"LR {lr:.2e} | "
            f"VRAM {memory:.1f} MiB",
            flush=True,
        )

        if self.writer is None:

            return

        for key, value in values.items():

            self.writer.add_scalar(
                f"train_step/{key}",
                value,
                self.global_step,
            )

        self.writer.add_scalar(
            "loss/phys_scale",
            phys_scale,
            self.global_step,
        )

        self.writer.add_scalar(
            "optimizer/learning_rate",
            lr,
            self.global_step,
        )

        self.writer.add_scalar(
            "optimizer/grad_norm",
            grad_norm,
            self.global_step,
        )

        self.writer.add_scalar(
            "masking/mean_missing",
            mean_missing,
            self.global_step,
        )

        self.writer.add_scalar(
            "system/peak_vram_mib",
            memory,
            self.global_step,
        )

    # ==================================================
    # 10. Save Checkpoint
    # ==================================================

    def save_checkpoint(self, metric=None):

        # Keep partial epoch statistics for resume.

        self.history["_epoch_state"] = (
            self.epoch_state
        )

        self.history["_skipped_steps"] = (
            self.skipped_steps
        )

        self.history["_phys_start_step"] = (
            self.phys_start_step
        )

        scaler = (
            self.scaler
            if self.scaler.is_enabled()
            else None
        )

        self.checkpoint.save(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=scaler,

            epoch=self.epoch,
            batch_idx=self.batch_idx,
            global_step=self.global_step,

            metric=metric,
            history=self.history,

            mask_generator=self.mask_generator,
            data_generator=self.data_generator,
        )

        if self.writer is not None:

            self.writer.flush()

    # ==================================================
    # 11. Resume Training
    # ==================================================

    def resume_training(self, path):

        scaler = (
            self.scaler
            if self.scaler.is_enabled()
            else None
        )

        progress = self.checkpoint.load(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=scaler,

            path=path,

            mask_generator=self.mask_generator,
            data_generator=self.data_generator,

            restore_rng=True,
        )

        self.epoch = progress["epoch"]

        self.batch_idx = progress["batch_idx"]

        self.global_step = progress["global_step"]

        self.history = progress["history"]

        self.epoch_state = self.history.pop(
            "_epoch_state",
            self.empty_epoch_state(),
        )

        # Backward compatibility with older checkpoints lacking phys/weighted_phys
        for key in self.LOSS_KEYS:
            self.epoch_state["loss_sums"].setdefault(key, 0.0)

        self.skipped_steps = self.history.pop(
            "_skipped_steps",
            0,
        )

        # When resuming from an older checkpoint, start physics warm-up from current global_step
        self.phys_start_step = self.history.pop(
            "_phys_start_step",
            self.global_step,
        )

        if not (
            0 <= self.batch_idx
            <= len(self.train_loader)
        ):

            raise ValueError(
                "Invalid checkpoint batch cursor."
            )

        if self.epoch >= self.config.epochs:

            raise ValueError(
                "Checkpoint has already reached "
                "the requested number of epochs."
            )

        if (
            self.batch_idx != 0
            and self.data_generator is None
        ):

            raise RuntimeError(
                "Mid-epoch resume requires "
                "an explicit DataLoader generator."
            )

        print(
            f"[RESUME] Epoch: {self.epoch + 1} | "
            f"Next batch: {self.batch_idx} | "
            f"Global step: {self.global_step} | "
            f"Phys warm-up start: {self.phys_start_step}"
        )

    # ==================================================
    # 12. Train One Epoch
    # ==================================================

    def train_one_epoch(self):

        self.model.train()

        self.optimizer.zero_grad(
            set_to_none=True
        )

        num_batches = len(self.train_loader)

        accum_steps = self.config.grad_accum_steps

        start_batch = self.batch_idx

        if start_batch == 0:

            self.epoch_state = (
                self.empty_epoch_state()
            )

        # Recreate the same sample order for this epoch.
        # DataLoader must use this explicit generator.

        if self.data_generator is not None:

            self.data_generator.manual_seed(
                self.config.seed + 1000 + self.epoch
            )

        sampler = self.train_loader.sampler

        if hasattr(sampler, "set_epoch"):

            sampler.set_epoch(self.epoch)

        if self.device.type == "cuda":

            torch.cuda.reset_peak_memory_stats(
                self.device
            )

        self.synchronize()

        start_time = time.perf_counter()

        initial_samples = (
            self.epoch_state["num_samples"]
        )

        accumulated_missing = 0

        accumulated_batches = 0

        for batch_idx, batch in enumerate(
            self.train_loader
        ):

            # Skip batches already completed
            # before the checkpoint was saved.

            if batch_idx < start_batch:

                continue

            x = self.prepare_batch(batch)

            losses, mask = self.forward_batch(x)

            num_missing = int(
                mask.sum().item()
            )

            # Backward pass
            self.backward(
                losses["total"],
                num_missing,
            )

            accumulated_missing += num_missing

            accumulated_batches += 1

            self.update_epoch_state(
                losses,
                mask,
                num_missing,
            )

            # Cursor always points to the next batch.
            self.batch_idx = batch_idx + 1

            is_last_batch = (
                self.batch_idx == num_batches
            )

            should_step = (
                accumulated_batches >= accum_steps
                or is_last_batch
            )

            if not should_step:

                continue

            # Optimizer + EMA
            grad_norm, step_success = (
                self.optimizer_step(
                    accumulated_missing
                )
            )

            accumulated_missing = 0

            accumulated_batches = 0

            if not step_success:

                continue

            self.epoch_state["grad_sum"] += (
                grad_norm
            )

            self.epoch_state["optimizer_steps"] += 1

            # Logging
            if (
                self.global_step
                % self.config.log_every_steps == 0
                or is_last_batch
            ):

                self.log_step(
                    losses,
                    grad_norm,
                    mask,
                )

            # Periodic checkpoint
            save_interval = (
                self.config.save_every_steps
            )

            if (
                save_interval > 0
                and self.global_step
                % save_interval == 0
            ):

                self.save_checkpoint()

        self.synchronize()

        elapsed = (
            time.perf_counter() - start_time
        )

        if is_distributed():
            duration = torch.tensor(elapsed, device=self.device, dtype=torch.float64)
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
            elapsed = duration.item()
        metrics = self.get_epoch_metrics()

        session_samples = (
            metrics["num_samples"]
            - initial_samples
        )

        metrics["epoch"] = self.epoch + 1

        metrics["global_step"] = self.global_step

        metrics["elapsed_seconds"] = elapsed

        metrics["throughput"] = (
            session_samples / max(elapsed, 1e-8)
        )

        metrics["peak_vram_mib"] = (
            self.get_peak_memory()
        )

        if is_distributed():
            peak = torch.tensor(metrics["peak_vram_mib"], device=self.device, dtype=torch.float64)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            metrics["peak_vram_mib"] = peak.item()

        metrics["learning_rate"] = (
            self.get_learning_rate()
        )

        return metrics

    # ==================================================
    # 13. Print Epoch Summary
    # ==================================================

    def print_epoch_summary(self, metrics):

        print("\n" + "=" * 60)

        print(
            f"Epoch {metrics['epoch']} Summary"
        )

        print("=" * 60)

        for key in self.LOSS_KEYS:

            print(
                f"{key:25s}: "
                f"{metrics[key]:.8f}"
            )

        print(
            f"{'Samples':25s}: "
            f"{metrics['num_samples']}"
        )

        print(
            f"{'Optimizer steps':25s}: "
            f"{metrics['optimizer_steps']}"
        )

        print(
            f"{'Mean missing leads':25s}: "
            f"{metrics['mean_missing']:.4f}"
        )

        print(
            f"{'Mean grad norm':25s}: "
            f"{metrics['grad_norm']:.4f}"
        )

        print(
            f"{'Session time':25s}: "
            f"{metrics['elapsed_seconds']:.2f} s"
        )

        print(
            f"{'Throughput':25s}: "
            f"{metrics['throughput']:.2f} ECG/s"
        )

        print(
            f"{'Peak VRAM':25s}: "
            f"{metrics['peak_vram_mib']:.2f} MiB"
        )

        print("\nMissing-lead distribution:")

        histogram = metrics["missing_histogram"]

        for k in range(
            1,
            self.config.num_leads,
        ):

            print(
                f"Missing {k:02d}: "
                f"{histogram[k]}"
            )

        print("=" * 60)

    # ==================================================
    # 14. Full Training Loop
    # ==================================================

    def fit(self, evaluator=None):

        print("\n===== Pretraining Started =====")

        print(f"Device: {self.device}")

        print(
            f"Precision: {self.config.precision}"
        )

        print(
            f"Epochs: {self.config.epochs}"
        )

        print(
            f"Steps per epoch: "
            f"{self.steps_per_epoch}"
        )

        print(
            f"Planned optimizer steps: "
            f"{self.total_steps}"
        )

        print(
            f"Effective batch size: "
            f"{self.config.effective_batch_size}"
        )

        try:

            while self.epoch < self.config.epochs:

                train_metrics = (
                    self.train_one_epoch()
                )

                self.print_epoch_summary(
                    train_metrics
                )

                self.history["train"].append(
                    train_metrics
                )

                completed_epoch = self.epoch + 1

                metric = None

                # ======================================
                # Validation
                # ======================================

                should_evaluate = (
                    completed_epoch
                    % self.config.eval_every_epochs == 0
                    or completed_epoch
                    == self.config.epochs
                )

                if (
                    evaluator is not None
                    and should_evaluate
                ):

                    val_metrics = evaluator.evaluate(self.model) if is_main_process() else None
                    if is_distributed():
                        payload = [val_metrics]
                        dist.broadcast_object_list(payload, src=0)
                        val_metrics = payload[0]

                    val_metrics["epoch"] = (
                        completed_epoch
                    )

                    val_metrics["global_step"] = (
                        self.global_step
                    )

                    self.history["val"].append(
                        val_metrics
                    )

                    metric = val_metrics[
                        self.config.monitor_metric
                    ]

                    print(
                        f"[VALIDATION] "
                        f"Epoch {completed_epoch} | "
                        f"{self.config.monitor_metric}: "
                        f"{metric:.8f}"
                    )

                    if self.writer is not None:

                        for key, value in (
                            val_metrics.items()
                        ):

                            if isinstance(
                                value,
                                (int, float),
                            ):

                                self.writer.add_scalar(
                                    f"validation/{key}",
                                    value,
                                    completed_epoch,
                                )

                # ======================================
                # Epoch TensorBoard
                # ======================================

                if self.writer is not None:

                    for key, value in (
                        train_metrics.items()
                    ):

                        if isinstance(
                            value,
                            (int, float),
                        ):

                            self.writer.add_scalar(
                                f"train_epoch/{key}",
                                value,
                                completed_epoch,
                            )

                # Advance cursor BEFORE saving.
                # Resume starts from the next epoch.

                self.epoch += 1

                self.batch_idx = 0

                self.epoch_state = (
                    self.empty_epoch_state()
                )

                should_save = (
                    completed_epoch
                    % self.config.save_every_epochs == 0
                    or completed_epoch
                    == self.config.epochs
                    or self.checkpoint.is_better(metric)
                )

                if should_save:

                    self.save_checkpoint(
                        metric=metric
                    )

            print(
                "\n===== Pretraining Completed ====="
            )

            print(
                f"Optimizer steps: {self.global_step}"
            )

            print(
                f"Skipped steps: {self.skipped_steps}"
            )

            print(
                f"Best metric: "
                f"{self.checkpoint.best_metric:.8f}"
            )

            print(
                f"Last checkpoint: "
                f"{self.checkpoint.last_path}"
            )

            if self.checkpoint.best_path.exists():

                print(
                    f"Best checkpoint: "
                    f"{self.checkpoint.best_path}"
                )

        finally:

            if self.writer is not None:

                self.writer.flush()
                self.writer.close()

        return self.history
