"""External reconstruction evaluation for the PTB-XL 5 s protocol checkpoint."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from dataset.chapman import ChapmanDataset, collate_records
from finetune.bima_protocol import summarize
from finetune.config import FinetuneConfig
from finetune.evaluator import FinetuneEvaluator, MetricAccumulator
from finetune.limb_physics import STANDARD_LEADS
from finetune.model import ECGFinetune3to12Model


def create_output_directory(path):
    """Atomically reserve a fresh directory, preserving previous runs."""
    path = Path(path)
    candidate = path
    index = 0
    while True:
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            index += 1
            candidate = path.with_name(f'{path.name}_{index:03d}')


def select_plot_samples(ids, windows, pcc, count):
    """Rank distinct records by mean PCC across their valid windows and missing chest leads."""
    ranked = []
    for record_id in np.unique(ids):
        indices = np.flatnonzero(ids == record_id)
        scores = pcc[indices][:, [6, 8, 9, 10, 11]].mean(axis=1)
        if np.isfinite(scores).all():
            ranked.append((float(scores.mean()), str(record_id), indices, scores))
    ranked.sort(key=lambda item: (item[0], item[1]))
    n = min(count, len(ranked) // 2)
    selected = []
    for group, records in [('best', ranked[::-1][:n]), ('worst', ranked[:n])]:
        for rank, (score, record_id, indices, scores) in enumerate(records, 1):
            # Show the strongest/weakest window of the corresponding record.
            j = int(np.argmax(scores) if group == 'best' else np.argmin(scores))
            index = indices[j]
            selected.append(dict(group=group, rank=rank, record_id=record_id,
                                 window=int(windows[index]), record_mean_pcc=score,
                                 window_mean_pcc=float(scores[j])))
    return selected


def save_ranked_plots(model, evaluator, dataset, selected, output):
    import matplotlib.pyplot as plt

    lookup = {p.as_posix(): i for i, p in enumerate(dataset.records)}
    rows = []
    for item in selected:
        record = dataset[lookup[item['record_id']]]
        windows = dict(record['windows'])
        x = windows[item['window']].unsqueeze(0).to(evaluator.device)
        with evaluator.autocast_context():
            prediction, _ = model.reconstruct(x)
        sl = evaluator.valid_slice
        target = x[0, :, sl].cpu().numpy()
        prediction = prediction[0, :, sl].float().cpu().numpy()
        times = np.arange(target.shape[-1]) / evaluator.config.sampling_rate
        fig, axes = plt.subplots(6, 2, figsize=(16, 14), sharex=True)
        for j, (lead, ax) in enumerate(zip(STANDARD_LEADS, axes.flat)):
            observed = lead in evaluator.config.observed_leads
            derived = evaluator.config.derive_limb_leads and j in (2, 3, 4, 5)
            kind = 'observed' if observed else ('derived' if derived else 'reconstructed')
            ax.plot(times, target[j], color='black', lw=.9, label='Original')
            ax.plot(times, prediction[j], color='tab:red', lw=.8, alpha=.8,
                    linestyle='--', label='Model output')
            ax.set_title(f'{lead} ({kind})')
            ax.set_ylabel('mV')
            ax.grid(alpha=.25)
        axes[0, 0].legend(loc='upper right')
        for ax in axes[-1]:
            ax.set_xlabel('Time within window (s)')
        fig.suptitle(f"{item['group'].upper()} #{item['rank']} | {Path(item['record_id']).name} | "
                     f"window {item['window']} ({item['window'] * 5}–{(item['window'] + 1) * 5} s)\n"
                     f"Missing chest mean PCC: record={item['record_mean_pcc']:.4f}, "
                     f"window={item['window_mean_pcc']:.4f}")
        fig.tight_layout(rect=(0, 0, 1, .96))
        relative = Path('plots') / item['group'] / (
            f"{item['rank']:02d}_{Path(item['record_id']).name}_w{item['window']}.png")
        (output / relative).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / relative, dpi=150)
        plt.close(fig)
        rows.append({**item, 'image': relative.as_posix()})
        print(f"[PLOT] {relative}", flush=True)
    with (output / 'plot_selection.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            'group', 'rank', 'record_id', 'window', 'record_mean_pcc', 'window_mean_pcc', 'image'])
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/finetune_ptbxl',
                        help='Checkpoint file or directory containing best.pt')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/chapman_ecg')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/chapman_finetune')
    parser.add_argument('--batch-size', type=int, default=4, help='Maximum windows per forward pass')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, cuda:0, ...')
    parser.add_argument('--precision', choices=['fp32', 'fp16', 'bf16'], default='fp32')
    parser.add_argument('--samples', type=int, default=500,
                        help='Number of randomly selected records before QC (default: 500)')
    parser.add_argument('--plots-per-group', type=int, default=10,
                        help='Number of best and worst distinct records to plot (default: 10 each; 0 disables)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error('batch-size must be positive and num-workers nonnegative')
    if args.samples < 1 or args.plots_per_group < 0:
        parser.error('samples must be positive and plots-per-group nonnegative')
    return args


@torch.inference_mode()
def main():
    args = parse_args()
    checkpoint_path = args.checkpoint.resolve()
    if checkpoint_path.is_dir():
        checkpoint_path /= 'best.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    cfg = FinetuneConfig.from_dict(checkpoint['config'])
    if (cfg.sampling_rate, cfg.valid_start, cfg.valid_length, cfg.signal_length,
            cfg.bandpass_low, cfg.bandpass_high, cfg.num_leads) != (400, 0, 2000, 4096, .5, 40, 12):
        raise ValueError('This evaluator requires the 5 s / 400 Hz / 4096-sample protocol checkpoint')
    if tuple(cfg.observed_leads) != ('I', 'II', 'V2'):
        raise ValueError('Expected observed leads I, II, V2 for the reporting groups')
    cfg.device, cfg.precision = args.device, args.precision
    device = cfg.torch_device
    if device.type == 'cpu' and cfg.precision == 'fp16':
        raise ValueError('Use --precision fp32 on CPU')
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = ECGFinetune3to12Model(cfg.num_leads, cfg.signal_length, cfg.dim,
                                 cfg.observed_leads, cfg.derive_limb_leads)
    model.load_state_dict({k.removeprefix('module.'): v
                           for k, v in checkpoint['model'].items()}, strict=True)
    epoch, step = checkpoint.get('epoch'), checkpoint.get('global_step')
    del checkpoint
    model.to(device).eval()
    dataset = ChapmanDataset(args.data_root, args.samples, args.seed)
    loader = DataLoader(dataset, batch_size=max(1, args.batch_size // 2),
                        num_workers=args.num_workers, collate_fn=collate_records, shuffle=False)
    evaluator = FinetuneEvaluator(cfg, loader)
    args.output = create_output_directory(args.output)
    print(f'Results directory: {args.output.resolve()}', flush=True)
    (args.output / 'selected_records.txt').write_text(
        '\n'.join(p.as_posix() for p in dataset.records) + '\n')
    groups = {'precordial_5': [6, 8, 9, 10, 11],
              'all_9_missing': [2, 3, 4, 5, 6, 8, 9, 10, 11],
              'all_12_leads': list(range(12))}
    accumulators = {name: MetricAccumulator() for name in groups}
    per_lead = {lead: MetricAccumulator() for lead in STANDARD_LEADS}
    pair_ids, pair_windows, pccs, maes, rmses = [], [], [], [], []
    excluded_count = 0
    start = time.perf_counter()
    print(f'{len(dataset)}/{dataset.total_records} records | {device} | {cfg.precision}', flush=True)
    with (args.output / 'per_window_lead_metrics.csv').open('w', newline='') as metric_file, \
            (args.output / 'exclusions.csv').open('w', newline='') as exclusion_file:
        writer = csv.DictWriter(metric_file, fieldnames=[
            'record_id', 'window', 'lead', 'observed', *MetricAccumulator.KEYS])
        writer.writeheader()
        exclusions = csv.DictWriter(exclusion_file, fieldnames=['record_id', 'window', 'reason'])
        exclusions.writeheader()
        processed = 0
        for records in loader:
            pending = []
            for record in records:
                for exclusion in record['exclusions']:
                    exclusions.writerow({'record_id': record['record_id'], **exclusion})
                    excluded_count += 1
                pending.extend((record['record_id'], w, x) for w, x in record['windows'])
            for offset in range(0, len(pending), args.batch_size):
                batch = pending[offset:offset + args.batch_size]
                x = torch.stack([item[2] for item in batch]).to(device)
                with evaluator.autocast_context():
                    pred, mask = model.reconstruct(x)
                pred = pred.float()
                if not torch.isfinite(pred).all():
                    raise RuntimeError('Nonfinite model output')
                if not torch.allclose(pred[~mask], x[~mask], atol=1e-5):
                    raise RuntimeError('Observed leads changed')
                target, pred = x[:, :, cfg.valid_slice], pred[:, :, cfg.valid_slice]
                metrics = evaluator.compute_metrics(pred, target)
                for name, indices in groups.items():
                    accumulators[name].update({k: v[:, indices] for k, v in metrics.items()})
                for j, lead in enumerate(STANDARD_LEADS):
                    per_lead[lead].update({k: v[:, j] for k, v in metrics.items()})
                values = {k: v.cpu().numpy() for k, v in metrics.items()}
                for b, (record_id, window, _) in enumerate(batch):
                    for j, lead in enumerate(STANDARD_LEADS):
                        writer.writerow(dict(record_id=record_id, window=window, lead=lead,
                                             observed=lead in cfg.observed_leads,
                                             **{k: float(v[b, j]) for k, v in values.items()}))
                # Match ProtocolEvaluator: target-affine errors and pooled median PCC.
                y, p = target.cpu().numpy().astype(np.float64), pred.cpu().numpy().astype(np.float64)
                mu, sd = y.mean(-1, keepdims=True), y.std(-1, keepdims=True)
                if (sd <= 0).any():
                    raise RuntimeError('Zero variance after preprocessing')
                p, y = (p - mu) / sd, (y - mu) / sd
                zp = (p - p.mean(-1, keepdims=True)) / (p.std(-1, keepdims=True) + 1e-8)
                zy = (y - y.mean(-1, keepdims=True)) / (y.std(-1, keepdims=True) + 1e-8)
                pccs.append((zp * zy).mean(-1))
                maes.append(np.abs(p - y).mean(-1))
                rmses.append(np.sqrt(((p - y) ** 2).mean(-1)))
                pair_ids.extend(item[0] for item in batch)
                pair_windows.extend(item[1] for item in batch)
            processed += len(records)
            if processed % 100 < len(records) or processed == len(dataset):
                print(f'{processed}/{len(dataset)} records | {len(pair_ids)} valid windows', flush=True)
    if not pair_ids:
        raise RuntimeError(f'No valid windows; inspect {args.output / "exclusions.csv"}')
    pcc, mae, rmse = map(np.concatenate, (pccs, maes, rmses))
    ids = np.asarray(pair_ids)
    np.savez_compressed(args.output / 'protocol_pairs.npz', pcc=pcc, mae=mae, rmse=rmse,
                        record_id=ids, window=np.asarray(pair_windows), leads=STANDARD_LEADS)
    selected = select_plot_samples(ids, pair_windows, pcc, args.plots_per_group)
    save_ranked_plots(model, evaluator, dataset, selected, args.output)
    summary = {
        'checkpoint': str(checkpoint_path), 'epoch': epoch, 'global_step': step,
        'data_root': str(dataset.root), 'device': str(device), 'precision': cfg.precision,
        'seed': args.seed, 'subset': args.samples is not None,
        'discovered_records': dataset.total_records, 'selected_records': len(dataset),
        'evaluated_records': len(np.unique(ids)), 'evaluated_windows': len(ids),
        'plots': {'count': len(selected), 'requested_per_group': args.plots_per_group,
                  'ranking': 'record mean PCC across valid windows and V1,V3,V4,V5,V6; distinct records in each group',
                  'selection_file': 'plot_selection.csv'},
        'exclusion_entries': excluded_count, 'elapsed_seconds': time.perf_counter() - start,
        'observed_leads': list(cfg.observed_leads), 'derive_limb_leads': cfg.derive_limb_leads,
        'preprocessing': 'first 10 s; 500 Hz order-3 zero-phase 0.5–40 Hz filter; two 5 s windows; '
                         'reject any lead SD <0.005 mV; resample to 400 Hz; float16 cache round-trip; right-pad to 4096',
        'evaluation_scope': 'All selected local Chapman records after QC; no PTB-XL fold split',
        'raw_metrics': {'aggregation': 'mean over window-lead pairs; undefined values excluded',
                        'error_units': 'mV (PRD in percent)',
                        **{name: acc.compute() for name, acc in accumulators.items()},
                        'per_lead': {name: acc.compute() for name, acc in per_lead.items()}},
        'protocol_metrics': {
            'aggregation': 'pooled median PCC; mean target-standardized MAE/RMSE (dimensionless)',
            **{name: summarize(pcc[:, ix], mae[:, ix], rmse[:, ix], ids)
               for name, ix in groups.items()}},
    }
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary['protocol_metrics'], indent=2))
    print(f'Results: {args.output.resolve()}')


if __name__ == '__main__':
    main()
