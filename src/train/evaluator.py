
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from .config import TrainConfig
from .masking import RandomLeadMasking


# ======================================================
# 1. Metric Accumulator
# ======================================================

class MetricAccumulator:

    METRIC_KEYS = (
        "mae",
        "rmse",
        "diff_mae",
        "pearson",
        "amplitude_ratio",
    )

    def __init__(self):

        self.sums = {
            key: 0.0
            for key in self.METRIC_KEYS
        }

        self.counts = {
            key: 0
            for key in self.METRIC_KEYS
        }

    def update(self, metrics):

        for key in self.METRIC_KEYS:

            values = metrics[key].detach()

            valid = torch.isfinite(values)

            self.sums[key] += (
                values[valid].double().sum().item()
            )

            self.counts[key] += (
                valid.sum().item()
            )

    def compute(self):

        results = {}

        for key in self.METRIC_KEYS:

            count = self.counts[key]

            results[key] = (
                self.sums[key] / count
                if count > 0
                else None
            )

        results["num_missing_leads"] = (
            self.counts["mae"]
        )

        results["num_valid_pearson"] = (
            self.counts["pearson"]
        )

        results["num_valid_amplitude"] = (
            self.counts["amplitude_ratio"]
        )

        return results


# ======================================================
# 2. ECG Evaluator
# ======================================================

class ECGEvaluator:

    LEADS = (
        "I", "II", "III",
        "aVR", "aVL", "aVF",
        "V1", "V2", "V3",
        "V4", "V5", "V6",
    )

    def __init__(
        self,
        config: TrainConfig,
        val_loader,
        valid_length: int | None = None,
    ):

        self.config = config

        self.device = config.torch_device

        self.val_loader = val_loader

        self.masker = RandomLeadMasking.from_config(
            config
        )

        if len(val_loader) == 0:

            raise ValueError(
                "Empty validation DataLoader."
            )

        # CODE-15%: 4096 samples
        # PTB-XL: 4000 valid samples + 96 padding

        self.valid_length = (
            config.signal_length
            if valid_length is None
            else valid_length
        )

        if not (
            2 <= self.valid_length
            <= config.signal_length
        ):

            raise ValueError(
                "Invalid valid_length."
            )

    # ==================================================
    # 3. Runtime Utilities
    # ==================================================

    def synchronize(self):

        if self.device.type == "cuda":

            torch.cuda.synchronize(
                self.device
            )

    def autocast_context(self):

        if not self.config.use_amp:

            return nullcontext()

        return torch.autocast(
            device_type=self.device.type,
            dtype=self.config.amp_dtype,
        )

    # ==================================================
    # 4. Prepare ECG Batch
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
                f"Expected (B, C, L), got {x.shape}"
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
    # 5. Compute Metrics for Each Missing Lead
    # ==================================================

    @staticmethod
    def compute_metrics(
        pred: torch.Tensor,
        target: torch.Tensor,
        eps: float = 1e-8,
    ):

        if pred.shape != target.shape:

            raise ValueError(
                "Prediction and target shapes differ."
            )

        if pred.ndim != 2:

            raise ValueError(
                "Expected shape (N, L)."
            )

        pred = pred.float()
        target = target.float()

        if not torch.isfinite(pred).all():

            raise FloatingPointError(
                "Non-finite prediction."
            )

        if not torch.isfinite(target).all():

            raise FloatingPointError(
                "Non-finite target."
            )

        error = pred - target

        # MAE
        mae = error.abs().mean(dim=-1)

        # RMSE
        rmse = error.square().mean(
            dim=-1
        ).sqrt()

        # First derivative MAE
        pred_diff = torch.diff(
            pred,
            dim=-1,
        )

        target_diff = torch.diff(
            target,
            dim=-1,
        )

        diff_mae = (
            pred_diff - target_diff
        ).abs().mean(dim=-1)

        # Pearson correlation
        pred_centered = (
            pred
            - pred.mean(dim=-1, keepdim=True)
        )

        target_centered = (
            target
            - target.mean(dim=-1, keepdim=True)
        )

        numerator = (
            pred_centered * target_centered
        ).sum(dim=-1)

        denominator = (
            pred_centered.square().sum(dim=-1)
            * target_centered.square().sum(dim=-1)
        ).sqrt()

        pearson = torch.full_like(
            numerator,
            float("nan"),
        )

        valid_pearson = denominator > eps

        pearson[valid_pearson] = (
            numerator[valid_pearson]
            / denominator[valid_pearson]
        ).clamp(-1.0, 1.0)

        # Peak-to-peak amplitude ratio
        pred_amplitude = (
            pred.amax(dim=-1)
            - pred.amin(dim=-1)
        )

        target_amplitude = (
            target.amax(dim=-1)
            - target.amin(dim=-1)
        )

        amplitude_ratio = torch.full_like(
            pred_amplitude,
            float("nan"),
        )

        valid_amplitude = (
            target_amplitude > eps
        )

        amplitude_ratio[valid_amplitude] = (
            pred_amplitude[valid_amplitude]
            / target_amplitude[valid_amplitude]
        )

        return {
            "mae": mae,
            "rmse": rmse,
            "diff_mae": diff_mae,
            "pearson": pearson,
            "amplitude_ratio": amplitude_ratio,
        }

    # ==================================================
    # 6. Reconstruct ECG
    # ==================================================

    def reconstruct(self, model, x, mask):

        # Explicitly remove missing waveform values
        # before passing input to the Student.

        x_masked = x.masked_fill(
            mask.unsqueeze(-1),
            0.0,
        )

        with self.autocast_context():

            reconstructed = model.reconstruct(
                x_masked,
                mask,
            )

        reconstructed = reconstructed.float()

        if reconstructed.shape != x.shape:

            raise ValueError(
                "Invalid reconstructed ECG shape."
            )

        # Observed leads must remain unchanged.

        if not torch.equal(
            reconstructed[~mask],
            x[~mask],
        ):

            raise RuntimeError(
                "Observed leads were modified."
            )

        return reconstructed

    # ==================================================
    # 7. Evaluate Full Validation Dataset
    # ==================================================

    @torch.inference_mode()
    def evaluate(self, model):

        was_training = model.training

        model.eval()

        overall = MetricAccumulator()

        zero_baseline = MetricAccumulator()

        per_count = {
            k: MetricAccumulator()
            for k in range(
                1,
                self.config.num_leads,
            )
        }

        per_lead = {
            lead: MetricAccumulator()
            for lead in self.LEADS
        }

        # Independent validation RNG.
        # Reset every evaluation to reuse the same masks.

        generator = torch.Generator(
            device=self.device
        ).manual_seed(
            self.config.val_seed
        )

        num_ecgs = 0
        num_cases = 0

        self.synchronize()

        start_time = time.perf_counter()

        try:

            for batch_idx, batch in enumerate(
                self.val_loader
            ):

                x = self.prepare_batch(batch)

                batch_size = x.shape[0]

                num_ecgs += batch_size

                if self.config.eval_all_missing_counts:

                    missing_counts = range(
                        1,
                        self.config.num_leads,
                    )

                else:

                    missing_counts = [None]

                for k in missing_counts:

                    # Fixed number of missing leads
                    if k is not None:

                        mask = self.masker.generate_fixed(
                            batch_size=batch_size,
                            num_missing=k,
                            device=self.device,
                            generator=generator,
                        )

                    # Random number of missing leads
                    else:

                        mask = self.masker(
                            batch_size=batch_size,
                            device=self.device,
                            generator=generator,
                        )

                    reconstructed = self.reconstruct(
                        model,
                        x,
                        mask,
                    )

                    # Only evaluate missing leads.
                    # Remove padding when required.

                    pred = reconstructed[mask][
                        :, :self.valid_length
                    ]

                    target = x[mask][
                        :, :self.valid_length
                    ]

                    metrics = self.compute_metrics(
                        pred,
                        target,
                    )

                    baseline_metrics = (
                        self.compute_metrics(
                            torch.zeros_like(target),
                            target,
                        )
                    )

                    overall.update(metrics)

                    zero_baseline.update(
                        baseline_metrics
                    )

                    # Identify ECG and lead indices
                    # corresponding to each missing lead.

                    ecg_indices, lead_indices = (
                        mask.nonzero(as_tuple=True)
                    )

                    counts = mask.sum(dim=-1)

                    missing_count_per_lead = (
                        counts[ecg_indices]
                    )

                    # ==============================
                    # Per Missing Count
                    # ==============================

                    for count in range(
                        1,
                        self.config.num_leads,
                    ):

                        selected = (
                            missing_count_per_lead
                            == count
                        )

                        if not selected.any():

                            continue

                        subset = {
                            key: value[selected]
                            for key, value
                            in metrics.items()
                        }

                        per_count[count].update(
                            subset
                        )

                    # ==============================
                    # Per Lead
                    # ==============================

                    for lead_idx, lead_name in enumerate(
                        self.LEADS
                    ):

                        selected = (
                            lead_indices == lead_idx
                        )

                        if not selected.any():

                            continue

                        subset = {
                            key: value[selected]
                            for key, value
                            in metrics.items()
                        }

                        per_lead[lead_name].update(
                            subset
                        )

                    num_cases += batch_size

                if (
                    (batch_idx + 1) % 50 == 0
                    or batch_idx + 1
                    == len(self.val_loader)
                ):

                    print(
                        f"[EVAL] "
                        f"Batch {batch_idx + 1}/"
                        f"{len(self.val_loader)} | "
                        f"Cases: {num_cases}",
                        flush=True,
                    )

        finally:

            # Restore previous model mode.
            model.train(was_training)

        self.synchronize()

        elapsed = (
            time.perf_counter()
            - start_time
        )

        # ==================================================
        # 8. Aggregate Results
        # ==================================================

        overall_results = overall.compute()

        baseline_results = (
            zero_baseline.compute()
        )

        count_results = {
            str(k): accumulator.compute()
            for k, accumulator
            in per_count.items()
        }

        lead_results = {
            lead: accumulator.compute()
            for lead, accumulator
            in per_lead.items()
        }

        # Equal weight for each missing-count category.
        # This avoids giving more weight to difficult masks
        # simply because they contain more missing leads.

        macro_results = {}

        for key in MetricAccumulator.METRIC_KEYS:

            values = [
                result[key]
                for result in count_results.values()
                if result[key] is not None
            ]

            macro_results[key] = (
                sum(values) / len(values)
                if values
                else None
            )

        # Improvement over zero baseline

        improvement = {}

        for key in (
            "mae",
            "rmse",
            "diff_mae",
        ):

            baseline = baseline_results[key]

            current = overall_results[key]

            improvement[key] = (
                100.0 * (baseline - current) / baseline
                if (
                    baseline is not None
                    and current is not None
                    and baseline > 0
                )
                else None
            )

        results = {

            # Top-level metrics used by Trainer
            # and CheckpointManager.

            **overall_results,

            "macro_by_missing_count": macro_results,

            "zero_baseline": baseline_results,

            "improvement_vs_zero": improvement,

            "per_missing_count": count_results,

            "per_lead": lead_results,

            "num_ecgs": num_ecgs,

            "num_cases": num_cases,

            "elapsed_seconds": elapsed,

            "throughput": (
                num_cases / max(elapsed, 1e-8)
            ),

            "valid_length": self.valid_length,

            "val_seed": self.config.val_seed,
        }

        monitor_value = results[
            self.config.monitor_metric
        ]

        if monitor_value is None:

            raise RuntimeError(
                "Validation monitor metric is undefined."
            )

        self.print_results(results)

        return results

    # ==================================================
    # 9. Print Results
    # ==================================================

    @staticmethod
    def format_metric(value):

        return (
            f"{value:.6f}"
            if value is not None
            else "N/A"
        )

    def print_results(self, results):

        print("\n" + "=" * 70)

        print("VALIDATION RESULTS")

        print("=" * 70)

        for key in MetricAccumulator.METRIC_KEYS:

            value = self.format_metric(
                results[key]
            )

            print(f"{key:25s}: {value}")

        print("\nMacro average by missing count:")

        for key, value in results[
            "macro_by_missing_count"
        ].items():

            print(
                f"{key:25s}: "
                f"{self.format_metric(value)}"
            )

        print("\nImprovement over zero baseline:")

        for key, value in results[
            "improvement_vs_zero"
        ].items():

            if value is not None:

                print(
                    f"{key:25s}: "
                    f"{value:.2f}%"
                )

        print("\n===== Per Missing Count =====")

        header = (
            f"{'Missing':>8s} "
            f"{'Observed':>8s} "
            f"{'MAE':>10s} "
            f"{'RMSE':>10s} "
            f"{'Pearson':>10s} "
            f"{'Amp':>10s}"
        )

        print(header)

        for k, metrics in results[
            "per_missing_count"
        ].items():

            print(
                f"{int(k):8d} "
                f"{12 - int(k):8d} "
                f"{self.format_metric(metrics['mae']):>10s} "
                f"{self.format_metric(metrics['rmse']):>10s} "
                f"{self.format_metric(metrics['pearson']):>10s} "
                f"{self.format_metric(metrics['amplitude_ratio']):>10s}"
            )

        print("\n===== Per Lead =====")

        for lead, metrics in results[
            "per_lead"
        ].items():

            print(
                f"{lead:4s} | "
                f"MAE: {self.format_metric(metrics['mae'])} | "
                f"RMSE: {self.format_metric(metrics['rmse'])} | "
                f"PCC: {self.format_metric(metrics['pearson'])} | "
                f"Amp: {self.format_metric(metrics['amplitude_ratio'])}"
            )

        print("\n===== Evaluation Runtime =====")

        print(
            f"Unique ECGs: "
            f"{results['num_ecgs']}"
        )

        print(
            f"Reconstruction cases: "
            f"{results['num_cases']}"
        )

        print(
            f"Missing leads: "
            f"{results['num_missing_leads']}"
        )

        print(
            f"Time: "
            f"{results['elapsed_seconds']:.2f} s"
        )

        print(
            f"Throughput: "
            f"{results['throughput']:.2f} cases/s"
        )

        print("=" * 70)

    # ==================================================
    # 10. Save Evaluation Results
    # ==================================================

    @staticmethod
    def save_results(
        results,
        path: str | Path,
    ):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                results,
                f,
                indent=4,
                allow_nan=False,
            )

        print(
            f"[EVAL] Results saved: {path}"
        )
