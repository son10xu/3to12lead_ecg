import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from train.distributed import (
    is_distributed,
    get_rank,
    is_main_process,
    reduce_sum,
    barrier,
)


class FinetuneTrainer:

    LOSS_KEYS = (
        "total", "time", "peak", "freq", "diff", "mse", "phys", "amp",
        "weighted_time", "weighted_peak", "weighted_freq",
        "weighted_diff", "weighted_mse", "weighted_phys", "weighted_amp",
    )

    def __init__(self, config, model, criterion, train_loader):
        config.validate()
        config.create_directories()

        self.config = config
        self.device = config.torch_device
        self.train_loader = train_loader
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)

        encoder_params = [p for p in self.model.encoder.parameters() if p.requires_grad]
        decoder_params = [p for p in self.model.decoder.parameters() if p.requires_grad]
        if hasattr(self.model, 'aux'):
            decoder_params.extend(self.model.aux.parameters())
        self.trainable_params = encoder_params + decoder_params

        self.optimizer = torch.optim.AdamW(
            [
                {"params": encoder_params, "lr": config.learning_rate * config.encoder_lr_scale, "weight_decay": config.weight_decay, "name": "encoder"},
                {"params": decoder_params, "lr": config.learning_rate, "weight_decay": config.weight_decay, "name": "decoder"},
            ],
            betas=(config.beta1, config.beta2),
        )

        self.steps_per_epoch = math.ceil(len(train_loader) / config.grad_accum_steps)
        self.total_steps = self.steps_per_epoch * config.epochs
        self.scheduler = self._build_scheduler()

        if hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler(
                "cuda",
                enabled=config.use_grad_scaler,
                init_scale=4096.0,
                growth_factor=2.0,
                backoff_factor=0.5,
                growth_interval=2000,
            )
        else:
            self.scaler = torch.cuda.amp.GradScaler(
                enabled=config.use_grad_scaler,
                init_scale=4096.0,
                growth_factor=2.0,
                backoff_factor=0.5,
                growth_interval=2000,
            )

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
            torch.backends.cudnn.allow_tf32 = config.allow_tf32

        if is_distributed():
            dev_idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
            self.forward_model = DDP(
                self.model,
                device_ids=[dev_idx],
                output_device=dev_idx,
                find_unused_parameters=(config.freeze_encoder_epochs > 0),
            )
        else:
            self.forward_model = self.model

        self.epoch = 0
        self.global_step = 0
        self.skipped_steps = 0
        self.best_metric = float("inf") if config.monitor_mode == "min" else float("-inf")
        self.history = {"train": [], "val": []}

        self.last_path = config.checkpoint_dir / "last.pt"
        self.best_path = config.checkpoint_dir / "best.pt"

        if is_distributed():
            self.set_seed(config.seed + 100003 * get_rank())

        if config.resume:
            self.load_checkpoint(config.checkpoint_path)

    @staticmethod
    def set_seed(seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _build_scheduler(self):
        if self.config.scheduler == "constant":
            return None

        total = max(1, self.total_steps)
        dec_warmup = int(total * self.config.warmup_ratio)
        freeze_steps = self.steps_per_epoch * self.config.freeze_encoder_epochs
        enc_warmup = max(1, int(self.steps_per_epoch * self.config.encoder_unfreeze_warmup_epochs))
        min_ratio = self.config.min_learning_rate / self.config.learning_rate

        def dec_lambda(step: int) -> float:
            if dec_warmup > 0 and step < dec_warmup:
                return max((step + 1) / dec_warmup, min_ratio)
            progress = (step - dec_warmup) / max(1, total - dec_warmup - 1)
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        def enc_lambda(step: int) -> float:
            if step < freeze_steps:
                return 0.0
            s = step - freeze_steps
            rem = max(1, total - freeze_steps)
            w = min(enc_warmup, rem)
            if s < w:
                return max((s + 1) / w, min_ratio)
            progress = (s - w) / max(1, rem - w - 1)
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=[enc_lambda, dec_lambda],
        )

    def autocast_context(self):
        if not self.config.use_amp:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.config.amp_dtype)

    def _is_better(self, metric: float | None) -> bool:
        if metric is None or not math.isfinite(metric):
            return False
        return metric < self.best_metric if self.config.monitor_mode == "min" else metric > self.best_metric

    @staticmethod
    def _atomic_save(state: dict, path: Path):
        tmp = path.with_suffix(".tmp")
        try:
            with tmp.open("wb") as f:
                torch.save(state, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()

    def save_checkpoint(self, metric: float | None = None):
        improved = self._is_better(metric)
        if improved:
            self.best_metric = float(metric)

        if is_main_process():
            state = {
                "epoch": self.epoch,
                "global_step": self.global_step,
                "skipped_steps": self.skipped_steps,
                "best_metric": self.best_metric,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
                "scaler": self.scaler.state_dict() if self.scaler.is_enabled() else None,
                "history": self.history,
                "config": self.config.to_dict(),
            }
            if improved:
                self._atomic_save(state, self.best_path)
                print(
                    f"[CHECKPOINT] Best saved | "
                    f"{self.config.monitor_group}/{self.config.monitor_metric}: {self.best_metric:.6f}",
                    flush=True,
                )
            self._atomic_save(state, self.last_path)
            print(f"[CHECKPOINT] Last saved | Epoch: {self.epoch} | Step: {self.global_step}", flush=True)
        barrier()

    def load_checkpoint(self, path: str | Path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(ckpt["model"], strict=True)
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if self.scheduler is not None and ckpt.get("scheduler") is not None:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        if self.scaler.is_enabled() and ckpt.get("scaler") is not None:
            self.scaler.load_state_dict(ckpt["scaler"])
        self.epoch = ckpt["epoch"]
        self.global_step = ckpt["global_step"]
        self.skipped_steps = ckpt.get("skipped_steps", 0)
        self.best_metric = ckpt.get("best_metric", self.best_metric)
        self.history = ckpt.get("history", self.history)
        print(f"[RESUME] Loaded {path} | next_epoch={self.epoch + 1} | step={self.global_step}")

    def load_best(self):
        ckpt = torch.load(self.best_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(ckpt["model"], strict=True)
        self.model.eval()
        print(f"[CHECKPOINT] Best loaded: {self.best_path} | best={ckpt['best_metric']:.6f}")
        return ckpt["best_metric"]

    def train_one_epoch(self) -> dict:
        encoder_frozen = self.epoch < self.config.freeze_encoder_epochs
        self.model.train()
        self.model.set_encoder_frozen(encoder_frozen)

        self.optimizer.param_groups[0]["weight_decay"] = 0.0 if encoder_frozen else self.config.weight_decay

        stage_label = "WARMUP (Decoder only, Encoder frozen)" if encoder_frozen else "FULL (Student Encoder + Decoder)"
        print(f"\n--- Epoch {self.epoch + 1:02d}/{self.config.epochs:02d} | Stage: {stage_label} ---", flush=True)

        sampler = self.train_loader.sampler
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(self.epoch)

        self.optimizer.zero_grad(set_to_none=True)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        if not hasattr(self, "session_started"):
            self.session_started = t0
        loss_sums = {k: 0.0 for k in self.LOSS_KEYS}
        total_samples = 0
        grad_sum = 0.0
        opt_steps = 0
        accum = 0
        num_batches = len(self.train_loader)
        accum_steps = self.config.grad_accum_steps

        for batch_idx, batch in enumerate(self.train_loader):
            x = batch["ecg"] if isinstance(batch, dict) else (batch[0] if isinstance(batch, (tuple, list)) else batch)
            x = x.to(self.device, dtype=torch.float32, non_blocking=True)
            bsz = x.shape[0]

            with self.autocast_context():
                output = self.forward_model(x)

            with torch.autocast(device_type=self.device.type, enabled=False):
                losses = self.criterion(output)

            remaining = num_batches - (batch_idx - accum)
            window_size = min(accum_steps, remaining)
            scaled_loss = losses["total"] / float(window_size)
            self.scaler.scale(scaled_loss).backward()

            packed = torch.tensor(
                [losses[k].detach().double().item() * bsz for k in self.LOSS_KEYS] + [float(bsz)],
                device=self.device,
                dtype=torch.float64,
            )
            reduce_sum(packed)
            vals = packed.tolist()
            for i, k in enumerate(self.LOSS_KEYS):
                loss_sums[k] += vals[i]
            total_samples += int(vals[-1])

            accum += 1
            is_last = (batch_idx + 1) == num_batches
            if accum < accum_steps and not is_last:
                continue

            self.scaler.unscale_(self.optimizer)
            active_params = [p for p in self.trainable_params if p.grad is not None]
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    active_params,
                    max_norm=self.config.grad_clip,
                    error_if_nonfinite=(not self.scaler.is_enabled()),
                ).item()
            )

            if self.scaler.is_enabled():
                old_scale = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                step_ok = self.scaler.get_scale() >= old_scale
            else:
                self.optimizer.step()
                step_ok = True

            self.optimizer.zero_grad(set_to_none=True)
            accum = 0

            if step_ok:
                if self.scheduler is not None:
                    self.scheduler.step()
                self.global_step += 1
                opt_steps += 1
                grad_sum += grad_norm
            else:
                self.skipped_steps += 1
                continue

            if self.global_step % self.config.log_every_steps == 0 or is_last:
                lr_enc = 0.0 if encoder_frozen else self.optimizer.param_groups[0]["lr"]
                lr_dec = self.optimizer.param_groups[1]["lr"]
                vram = torch.cuda.max_memory_allocated(self.device) / 1024**2 if self.device.type == "cuda" else 0.0
                elapsed_now = time.perf_counter() - t0
                seconds_per_batch = elapsed_now / (batch_idx + 1)
                eta_epoch = seconds_per_batch * (num_batches - batch_idx - 1)
                session_elapsed = time.perf_counter() - self.session_started
                def clock_text(seconds):
                    seconds = max(0, int(seconds))
                    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
                # Frozen encoder speed cannot predict the full-backpropagation stage.
                eta_run = "pending-unfreeze" if encoder_frozen and self.config.epochs > self.config.freeze_encoder_epochs else clock_text(eta_epoch + seconds_per_batch * num_batches * (self.config.epochs-self.epoch-1))
                print(
                    f"Epoch {self.epoch + 1:02d}/{self.config.epochs:02d} | "
                    f"Batch {batch_idx + 1:04d}/{num_batches:04d} | Step {self.global_step:05d} | "
                    f"Total {losses['total'].item():.5f} | Time {losses['time'].item():.5f} | "
                    f"Peak {losses['peak'].item():.5f} | Freq {losses['freq'].item():.5f} | "
                    f"Diff {losses['diff'].item():.5f} | MSE {losses['mse'].item():.5f} | "
                    f"Amp {losses['amp'].item():.5f} (weighted {losses['weighted_amp'].item():.5f}) | "
                    f"Grad {grad_norm:.3f} | LR(e/d) {lr_enc:.1e}/{lr_dec:.1e} | VRAM {vram:.0f} MiB | "
                    f"Elapsed {clock_text(session_elapsed)} | {seconds_per_batch:.3f}s/batch | "
                    f"ETA epoch {clock_text(eta_epoch)} | ETA train~ {eta_run} (excl. eval/upload)",
                    flush=True,
                )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0

        denom = max(total_samples, 1)
        metrics = {k: loss_sums[k] / denom for k in self.LOSS_KEYS}
        metrics["epoch"] = self.epoch + 1
        metrics["global_step"] = self.global_step
        metrics["samples"] = total_samples
        metrics["grad_norm"] = grad_sum / max(opt_steps, 1)
        metrics["elapsed_seconds"] = elapsed
        return metrics

    def fit(self, val_evaluator=None) -> dict:
        self.session_started = time.perf_counter()
        while self.epoch < self.config.epochs:
            train_m = self.train_one_epoch()
            self.history["train"].append(train_m)

            print(
                f"\n[EPOCH {train_m['epoch']:02d} SUMMARY] "
                f"Total={train_m['total']:.5f} | Time={train_m['time']:.5f} | "
                f"Peak={train_m['peak']:.5f} | Freq={train_m['freq']:.5f} | "
                f"Diff={train_m['diff']:.5f} | MSE={train_m['mse']:.5f} | "
                f"Phys={train_m['phys']:.5f} | Elapsed={train_m['elapsed_seconds']:.1f}s",
                flush=True,
            )

            completed = self.epoch + 1
            metric = None

            if val_evaluator is not None and (
                completed % self.config.eval_every_epochs == 0 or completed == self.config.epochs
            ):
                val_res = val_evaluator.evaluate(self.model, split_name="VAL") if is_main_process() else None
                if is_distributed():
                    payload = [val_res]
                    dist.broadcast_object_list(payload, src=0)
                    val_res = payload[0]

                val_res["epoch"] = completed
                val_res["global_step"] = self.global_step
                self.history["val"].append(val_res)
                metric = val_res[self.config.monitor_group][self.config.monitor_metric]

            self.epoch += 1
            if completed % self.config.save_every_epochs == 0 or completed == self.config.epochs or self._is_better(metric):
                self.save_checkpoint(metric=metric)

        return self.history
