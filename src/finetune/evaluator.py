import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .limb_physics import STANDARD_LEADS, PRECORDIAL_INDICES, parse_lead_indices


class MetricAccumulator:
    KEYS = ("mae", "rmse", "diff_mae", "pearson", "amplitude_ratio", "prd")

    def __init__(self):
        self.sums = {k: 0.0 for k in self.KEYS}
        self.counts = {k: 0 for k in self.KEYS}

    def update(self, metrics: dict):
        for k in self.KEYS:
            vals = metrics[k].detach()
            valid = torch.isfinite(vals)
            self.sums[k] += vals[valid].double().sum().item()
            self.counts[k] += int(valid.sum().item())

    def compute(self) -> dict:
        out = {
            k: (self.sums[k] / self.counts[k] if self.counts[k] > 0 else None)
            for k in self.KEYS
        }
        out["count"] = self.counts["mae"]
        return out


class FinetuneEvaluator:
    """
    Evaluates fixed 3-to-12 lead ECG reconstruction strictly on config.valid_slice.
    Reports all 3 fair reporting groups for paper tables:
      - precordial_5 : 5 missing precordial leads (V1, V3, V4, V5, V6) — pure DL capability
      - all_9_missing: all 9 target leads (4 limb + 5 precordial) — full system reconstruction
      - all_12_leads : all 12 output leads (3 observed + 9 reconstructed) — end-to-end 12-lead quality
      - per_lead     : breakdown for each of the 9 missing leads
    """

    def __init__(self, config, loader):
        self.config = config
        self.loader = loader
        self.device = config.torch_device
        self.valid_slice = config.valid_slice
        self.valid_length = config.valid_length
        self.observed_idx = set(parse_lead_indices(config.observed_leads))
        self.precordial_missing_idx = set(PRECORDIAL_INDICES) - self.observed_idx

    def autocast_context(self):
        if not self.config.use_amp:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.config.amp_dtype)

    @staticmethod
    def compute_metrics(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> dict:
        pred = pred.float()
        target = target.float()
        err = pred - target

        mae = err.abs().mean(dim=-1)
        rmse = err.square().mean(dim=-1).sqrt()
        diff_mae = (torch.diff(pred, dim=-1) - torch.diff(target, dim=-1)).abs().mean(dim=-1)

        pc = pred - pred.mean(dim=-1, keepdim=True)
        tc = target - target.mean(dim=-1, keepdim=True)
        num = (pc * tc).sum(dim=-1)
        den = (pc.square().sum(dim=-1) * tc.square().sum(dim=-1)).sqrt()
        pearson = torch.full_like(num, float("nan"))
        vp = den > eps
        pearson[vp] = (num[vp] / den[vp]).clamp(-1.0, 1.0)

        p_amp = pred.amax(dim=-1) - pred.amin(dim=-1)
        t_amp = target.amax(dim=-1) - target.amin(dim=-1)
        amp_ratio = torch.full_like(p_amp, float("nan"))
        va = t_amp > eps
        amp_ratio[va] = p_amp[va] / t_amp[va]

        t_norm = target.square().sum(dim=-1).sqrt()
        e_norm = err.square().sum(dim=-1).sqrt()
        prd = torch.full_like(t_norm, float("nan"))
        vprd = t_norm > eps
        prd[vprd] = 100.0 * (e_norm[vprd] / t_norm[vprd])

        return {
            "mae": mae,
            "rmse": rmse,
            "diff_mae": diff_mae,
            "pearson": pearson,
            "amplitude_ratio": amp_ratio,
            "prd": prd,
        }

    @torch.inference_mode()
    def evaluate(self, model, split_name: str = "VAL") -> dict:
        was_training = model.training
        model.eval()

        precordial_5 = MetricAccumulator()
        all_9 = MetricAccumulator()
        all_12 = MetricAccumulator()
        per_lead = {lead: MetricAccumulator() for lead in self.config.missing_leads}

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        num_ecgs = 0
        sl = self.valid_slice

        try:
            for batch_idx, batch in enumerate(self.loader):
                x = batch["ecg"] if isinstance(batch, dict) else (batch[0] if isinstance(batch, (tuple, list)) else batch)
                x = x.to(self.device, dtype=torch.float32, non_blocking=True)
                B = x.shape[0]
                num_ecgs += B

                with self.autocast_context():
                    recon_12, eval_mask = model.reconstruct(x)

                recon_12 = recon_12.float()

                if not torch.allclose(recon_12[~eval_mask], x[~eval_mask], atol=1e-5):
                    raise RuntimeError("Observed leads were modified during reconstruction!")

                # Group 1 & 2: Missing leads (9 missing + 5 precordial)
                pred_9 = recon_12[eval_mask][:, sl]
                target_9 = x[eval_mask][:, sl]
                metrics_9 = self.compute_metrics(pred_9, target_9)
                all_9.update(metrics_9)

                # Group 3: All 12 leads
                pred_12 = recon_12[:, :, sl].reshape(B * 12, self.valid_length)
                target_12 = x[:, :, sl].reshape(B * 12, self.valid_length)
                metrics_12 = self.compute_metrics(pred_12, target_12)
                all_12.update(metrics_12)

                _, lead_indices = eval_mask.nonzero(as_tuple=True)

                prec_sel = torch.zeros_like(lead_indices, dtype=torch.bool)
                for p_idx in self.precordial_missing_idx:
                    prec_sel |= (lead_indices == p_idx)
                if prec_sel.any():
                    precordial_5.update({k: v[prec_sel] for k, v in metrics_9.items()})

                for lead_name in self.config.missing_leads:
                    l_idx = STANDARD_LEADS.index(lead_name)
                    sel = lead_indices == l_idx
                    if sel.any():
                        per_lead[lead_name].update({k: v[sel] for k, v in metrics_9.items()})

                if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == len(self.loader):
                    print(f"[{split_name}] Batch {batch_idx + 1}/{len(self.loader)} | ECGs: {num_ecgs}", flush=True)
        finally:
            model.train(was_training)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0

        results = {
            "split": split_name,
            "observed_leads": list(self.config.observed_leads),
            "derive_limb_leads": self.config.derive_limb_leads,
            "valid_start": self.config.valid_start,
            "valid_length": self.valid_length,
            "num_ecgs": num_ecgs,
            "elapsed_seconds": elapsed,
            "precordial_5": precordial_5.compute(),
            "all_9_missing": all_9.compute(),
            "all_12_leads": all_12.compute(),
            "per_lead": {lead: acc.compute() for lead, acc in per_lead.items()},
        }
        self.print_results(results)
        return results

    @staticmethod
    def _fmt(v):
        return f"{v:.6f}" if v is not None else "N/A"

    def print_results(self, res: dict):
        print("\n" + "=" * 78)
        print(f"{res['split']} RESULTS | Observed: {res['observed_leads']} | derive_limb_leads={res['derive_limb_leads']}")
        print("=" * 78)
        for group_name in ("precordial_5", "all_9_missing", "all_12_leads"):
            g = res[group_name]
            prd_str = f"{g['prd']:.2f}" if g["prd"] is not None else "N/A"
            print(
                f"{group_name:15s} | MAE: {self._fmt(g['mae'])} | RMSE: {self._fmt(g['rmse'])} | "
                f"PCC: {self._fmt(g['pearson'])} | Amp: {self._fmt(g['amplitude_ratio'])} | PRD%: {prd_str}"
            )
        print("-" * 78)
        for lead, m in res["per_lead"].items():
            prd_str = f"{m['prd']:6.2f}%" if m["prd"] is not None else "   N/A"
            print(
                f"{lead:4s} | MAE: {self._fmt(m['mae'])} | RMSE: {self._fmt(m['rmse'])} | "
                f"PCC: {self._fmt(m['pearson'])} | Amp: {self._fmt(m['amplitude_ratio'])} | PRD: {prd_str}"
            )
        print(f"ECGs: {res['num_ecgs']} | Time: {res['elapsed_seconds']:.2f} s")
        print("=" * 78)

    @staticmethod
    def save_results(results: dict, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=4), encoding="utf-8")
        print(f"[EVAL] Saved: {path}")

    @torch.inference_mode()
    def save_sample_plots(self, model, figure_dir: str | Path, num_samples: int = 4):
        """Plot 12-lead Ground Truth vs Reconstructed ECG on test samples."""
        figure_dir = Path(figure_dir)
        figure_dir.mkdir(parents=True, exist_ok=True)
        was_training = model.training
        model.eval()

        batch = next(iter(self.loader))
        x = batch["ecg"] if isinstance(batch, dict) else (batch[0] if isinstance(batch, (tuple, list)) else batch)
        x = x[:num_samples].to(self.device, dtype=torch.float32)

        with self.autocast_context():
            recon_12, eval_mask = model.reconstruct(x)

        sl = self.valid_slice
        x_np = x[:, :, sl].cpu().numpy()
        r_np = recon_12[:, :, sl].float().cpu().numpy()
        mask_np = eval_mask.cpu().numpy()
        t = np.arange(self.valid_length) / float(self.config.sampling_rate)

        for b in range(x_np.shape[0]):
            fig, axes = plt.subplots(6, 2, figsize=(16, 14), sharex=True)
            for idx, lead in enumerate(STANDARD_LEADS):
                ax = axes[idx // 2, idx % 2]
                is_missing = bool(mask_np[b, idx])
                ax.plot(t, x_np[b, idx], color="black", linewidth=0.9, label="Ground Truth")
                if is_missing:
                    ax.plot(t, r_np[b, idx], color="#d62728", linewidth=0.9, alpha=0.88, label="Reconstructed")
                    ax.set_title(f"{lead} - Reconstructed", color="#d62728", fontsize=10)
                else:
                    ax.set_title(f"{lead} - Observed", color="#2ca02c", fontsize=10)
                ax.set_ylabel("mV", fontsize=8)
                ax.grid(alpha=0.25)
                ax.legend(loc="upper right", fontsize=7)

            axes[-1, 0].set_xlabel("Time (s)")
            axes[-1, 1].set_xlabel("Time (s)")
            fig.suptitle(
                f"PTB-XL Test Sample #{b} | Observed: {', '.join(self.config.observed_leads)} | "
                f"derive_limb_leads={self.config.derive_limb_leads}",
                fontsize=12,
            )
            fig.tight_layout()
            out_path = figure_dir / f"test_reconstruction_{b:02d}.png"
            fig.savefig(out_path, dpi=160)
            plt.close(fig)
            print(f"[PLOT] Saved: {out_path}")

        model.train(was_training)
