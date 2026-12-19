"""Paired external amplitude audit; no training, calibration, or checkpoint selection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from contextlib import nullcontext

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from dataset.chapman import ChapmanDataset
from finetune.amplitude_metrics import amplitude_metrics, cluster_summary
from finetune.model import ECGFinetune3to12Model
from finetune.limb_physics import STANDARD_LEADS, derive_limb_leads_from_I_II
from evaluate_chapman import create_output_directory

CHEST = [6, 8, 9, 10, 11]
GROUPS = {'precordial_5': CHEST, 'all_9_missing': [2, 3, 4, 5, *CHEST],
          'all_12_leads': list(range(12))}


def file_hash(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load_model(path, device, pretrained=False, native=False):
    path = Path(path).resolve()
    if path.is_dir():
        path /= 'best.pt'
    ck = torch.load(path, map_location='cpu', weights_only=True)
    cfg = ck['config']
    if (cfg.get('sampling_rate'), cfg.get('signal_length'), cfg.get('num_leads')) != (400, 4096, 12):
        raise ValueError('Only 400 Hz / 4096 samples / 12 leads checkpoints supported')
    if not pretrained:
        if (cfg.get('valid_start'), cfg.get('valid_length'), tuple(cfg.get('observed_leads', [])),
                cfg.get('derive_limb_leads'), cfg.get('bandpass_low'), cfg.get('bandpass_high')) != (
                0, 2000, ('I', 'II', 'V2'), True, .5, 40.):
            raise ValueError('Fine-tuned checkpoint does not match the audited 5 s protocol')
    for flag in ('use_cnn1d', 'use_cnn2d', 'use_fusion', 'use_embedding', 'use_transformer'):
        if cfg.get(flag, True) is not True:
            raise ValueError(f'Unsupported encoder ablation: {flag}')
    model = ECGFinetune3to12Model(dim=cfg['dim'], derive_limb_leads=not native)
    state = {k.removeprefix('module.'): v for k, v in ck['model'].items()}
    if pretrained:
        state = {k.removeprefix('student.'): v for k, v in state.items()
                 if k.startswith(('student.encoder.', 'student.decoder.'))}
    model.load_state_dict(state, strict=True)
    metadata = {'path': str(path), 'sha256': file_hash(path), 'epoch': ck.get('epoch'),
                'global_step': ck.get('global_step'), 'config': cfg,
                'role': 'pretrained_student' if pretrained else 'finetuned_student',
                'encoder_context': 'I,II,V2 only' if native else 'I,II,V2 plus analytic limb leads',
                'provenance_note': 'Part 17 provenance must be verified from training manifests; filename is not proof.' if pretrained else 'Epoch checked from checkpoint metadata',
                'preprocessing_note': 'Common 5 s challenge protocol, NOT native CODE15 protocol (400 Hz order-4 filtering, variable centered padding, random lead masks).' if pretrained else 'Matches bima_protocol.WindowDataset and checkpoint 5 s configuration.'}
    return model.to(device).eval(), metadata


def prepare_cohort(args, out):
    dataset = ChapmanDataset(args.data_root, None if args.records_file or args.reference_pairs else args.samples, args.seed)
    expected_pairs = None
    if args.reference_pairs:
        with np.load(args.reference_pairs, allow_pickle=False) as reference:
            expected_pairs = [(str(r), int(w)) for r, w in zip(reference['record_id'], reference['window'])]
        if len(set(expected_pairs)) != len(expected_pairs):
            raise ValueError('Duplicate record/window pairs in reference')
        records = list(dict.fromkeys(r for r, _ in expected_pairs))
    elif args.records_file:
        records = [s.strip() for s in args.records_file.read_text().splitlines() if s.strip()]
    else:
        records = [p.as_posix() for p in dataset.records]
    if len(set(records)) != len(records):
        raise ValueError('Duplicate record IDs')
    available = set(dataset.records)
    if any(Path(r) not in available for r in records):
        raise ValueError('Record list contains paths not discovered under data-root')
    dataset.records = [Path(r) for r in records]
    (out / 'selected_records.txt').write_text('\n'.join(records) + '\n')
    wanted = set(expected_pairs) if expected_pairs is not None else None
    waves, pairs, exclusions = [], [], []
    for i in range(len(dataset)):
        item = dataset[i]
        exclusions.extend({'record_id': item['record_id'], **x} for x in item['exclusions'])
        for w, x in item['windows']:
            key = (item['record_id'], w)
            if wanted is None or key in wanted:
                waves.append(x.numpy())
                pairs.append(key)
    with (out / 'exclusions.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['record_id', 'window', 'reason'])
        writer.writeheader()
        writer.writerows(exclusions)
    if expected_pairs is not None:
        if set(pairs) != wanted:
            raise ValueError('Reference cohort cannot be reproduced after QC; inspect exclusions.csv')
        lookup = {key: i for i, key in enumerate(pairs)}
        waves = [waves[lookup[key]] for key in expected_pairs]
        pairs = expected_pairs
    if not waves:
        raise ValueError('No valid windows')
    x = np.stack(waves)
    ids = np.array([r for r, _ in pairs])
    windows = np.array([w for _, w in pairs])
    np.savez_compressed(out / 'cohort.npz', record_id=ids, window=windows)
    return x, ids, windows, {'selected_records': len(records), 'valid_records': len(np.unique(ids)),
                              'valid_windows': len(ids), 'exclusion_entries': len(exclusions),
                              'reference_pairs': str(args.reference_pairs) if args.reference_pairs else None}


@torch.inference_mode()
def evaluate(path, x, args, pretrained=False, native=False):
    model, metadata = load_model(path, args.device, pretrained, native)
    dtype = torch.float16 if args.precision == 'fp16' else torch.bfloat16
    def amp():
        return torch.autocast(device_type=args.device.type, dtype=dtype) if args.precision != 'fp32' else nullcontext()
    pieces, examples = {}, []
    for start in range(0, len(x), args.batch_size):
        batch = torch.from_numpy(x[start:start + args.batch_size]).to(args.device)
        with amp():
            pred, mask = model.reconstruct(batch)
        if start == 0:
            # Same observed inputs, completely different hidden waveforms.
            changed = batch.clone()
            changed[mask] = 17.0
            with amp():
                changed_pred, _ = model.reconstruct(changed)
            if not torch.equal(pred, changed_pred):
                raise RuntimeError('Missing-ground-truth leakage check failed')
            metadata['missing_target_perturbation_test'] = 'passed, bitwise identical outputs'
        if native:
            # Neural path saw exactly 3 inputs; report derived limb leads consistently.
            pred = derive_limb_leads_from_I_II(pred)
        if not torch.allclose(pred[~mask], batch[~mask], atol=1e-5):
            raise RuntimeError('Observed leads changed')
        p = pred.float().cpu().numpy()
        values = amplitude_metrics(p, x[start:start + len(p)])
        for key, value in values.items():
            pieces.setdefault(key, []).append(value)
        for j in range(min(len(p), max(0, 3 - start))):
            examples.append(p[j, :, :2000].copy())
        if start % (args.batch_size * 50) == 0 or start + len(p) == len(x):
            print(f'{metadata["role"]}: {start + len(p)}/{len(x)} windows', flush=True)
    del model
    if args.device.type == 'cuda':
        torch.cuda.empty_cache()
    return {k: np.concatenate(v) for k, v in pieces.items()}, metadata, np.stack(examples)


def make_plots(results, example_predictions, targets, ids, windows, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, metrics in results.items():
        for ax, key in zip(axes, ['amplitude_ratio', 'std_ratio']):
            values = metrics[key][:, CHEST].ravel()
            values = values[np.isfinite(values)]
            ax.hist(values, bins=60, histtype='step', density=True, label=name)
            ax.set_xlabel(key)
            ax.set_ylabel('Density')
    for ax in axes:
        ax.axvline(1, color='black', ls='--')
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'amplitude_distribution.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5), squeeze=False)
    for ax, (name, metrics) in zip(axes.flat, results.items()):
        for j in CHEST:
            ax.scatter(metrics['target_ptp_mv'][:, j], metrics['pred_ptp_mv'][:, j],
                       s=5, alpha=.3, label=STANDARD_LEADS[j])
        upper = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, upper], [0, upper], 'k--')
        ax.set(xlabel='Target peak-to-peak (mV)', ylabel='Prediction peak-to-peak (mV)', title=name)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'amplitude_scatter.png', dpi=160)
    plt.close(fig)
    n = min(3, len(ids))
    fig, axes = plt.subplots(5, n, figsize=(7 * n, 13), squeeze=False)
    t = np.arange(2000) / 400
    for column in range(n):
        for row, j in enumerate(CHEST):
            ax = axes[row, column]
            ax.plot(t, targets[column, j, :2000], color='black', lw=1, label='Ground truth')
            for name, predictions in example_predictions.items():
                ax.plot(t, predictions[column, j], lw=.75, alpha=.8, label=name)
            ax.set_title(f'{Path(ids[column]).name} w{windows[column]} / {STANDARD_LEADS[j]}')
            ax.set_ylabel('mV')
            ax.grid(alpha=.2)
            if row == 4:
                ax.set_xlabel('Time (s)')
    axes[0, 0].legend(fontsize=7)
    fig.suptitle('First three cohort windows, fixed before comparing models; no amplitude rescaling')
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(out / 'waveform_comparison.png', dpi=150)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pretrained', type=Path, required=True, help='Best Part17 Student checkpoint; provenance recorded, not inferred')
    p.add_argument('--finetuned', type=Path, default=ROOT / 'checkpoints/finetune_ptbxl/best.pt')
    p.add_argument('--data-root', type=Path, default=ROOT / 'data/chapman_ecg')
    cohort = p.add_mutually_exclusive_group()
    cohort.add_argument('--records-file', type=Path, help='Freeze ECG list from selected_records.txt')
    cohort.add_argument('--reference-pairs', type=Path, help='Freeze exact record/window cohort from protocol_pairs.npz')
    p.add_argument('--samples', type=int, default=500)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--device', default='auto')
    p.add_argument('--precision', choices=['fp32', 'fp16', 'bf16'], default='fp32')
    p.add_argument('--include-native-pretrained', action='store_true', help='Additional A_native: encode 3 leads only, same 5 s challenge waveform')
    p.add_argument('--output', type=Path, default=ROOT / 'results/amplitude_diagnostics')
    args = p.parse_args()
    if min(args.samples, args.batch_size) < 1 or args.bootstrap < 0:
        p.error('samples/batch-size must be positive; bootstrap nonnegative')
    args.device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if args.device.type == 'cpu' and args.precision != 'fp32':
        p.error('Use FP32 for CPU diagnostics')
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Validate paths before creating output or reading a large cohort.
    for path in [args.pretrained, args.finetuned]:
        if not (path / 'best.pt' if path.is_dir() else path).is_file():
            raise FileNotFoundError(path)
    out = create_output_directory(args.output)
    x, ids, windows, cohort = prepare_cohort(args, out)
    print(f'Cohort: {cohort}; output: {out}', flush=True)
    specifications = [('A_pretrained_common', args.pretrained, True, False),
                      ('B_finetuned', args.finetuned, False, False)]
    if args.include_native_pretrained:
        specifications.append(('A_pretrained_native_context', args.pretrained, True, True))
    results, metadata, examples = {}, {}, {}
    summaries = {}
    for name, path, pretrained, native in specifications:
        results[name], metadata[name], examples[name] = evaluate(path, x, args, pretrained, native)
        summaries[name] = {}
        for group, ix in {**GROUPS, **{lead: [i] for i, lead in enumerate(STANDARD_LEADS)}}.items():
            summaries[name][group] = cluster_summary({k: v[:, ix] for k, v in results[name].items()},
                                                     ids, args.bootstrap, args.seed)
        print(name, 'chest amplitude ratio:', summaries[name]['precordial_5']['amplitude_ratio'], flush=True)
    with (out / 'per_window_lead_metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['variant', 'record_id', 'window', 'lead', *next(iter(results.values()))])
        writer.writeheader()
        for name, metrics in results.items():
            for i, (record_id, window) in enumerate(zip(ids, windows)):
                for j, lead in enumerate(STANDARD_LEADS):
                    writer.writerow(dict(variant=name, record_id=record_id, window=int(window), lead=lead,
                                         **{k: float(v[i, j]) for k, v in metrics.items()}))
    with (out / 'per_lead_summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['variant', 'group_or_lead', 'metric', 'value', 'ci95_low',
                                                   'ci95_high', 'finite_pairs', 'undefined_pairs',
                                                   'positive_infinite_pairs', 'negative_infinite_pairs'])
        writer.writeheader()
        for name, groups in summaries.items():
            for group, metrics in groups.items():
                for metric, stats in metrics.items():
                    ci = stats['ci95'] or [None, None]
                    writer.writerow(dict(variant=name, group_or_lead=group, metric=metric,
                                         ci95_low=ci[0], ci95_high=ci[1], **{k: v for k, v in stats.items() if k != 'ci95'}))
    audit = {'cohort': cohort, 'cohort_sha256': file_hash(out / 'cohort.npz'),
             'input_tensor_sha256': hashlib.sha256(x.tobytes()).hexdigest(),
             'precision': args.precision, 'device': str(args.device), 'seed': args.seed,
             'bootstrap': {'replicates': args.bootstrap, 'unit': 'ECG', 'interval': '95% percentile',
                           'note': 'Same seed and cohort across variants; CIs conditional on QC, not patient-cluster CIs.'},
             'checkpoints': metadata, 'metrics': summaries,
             'C_corrected_preprocessing': {'status': 'not applicable', 'reason': 'No verified scale/normalization error in the 5 s Chapman path; do not invent an output correction.'},
             'metric_notes': {'pearson': 'Legacy FP32 mean PCC; pooled_median_pcc is its pooled median.',
                              'protocol_pcc': 'Existing float64 target-affine protocol PCC; pooled_median_protocol_pcc matches prior report.',
                              'amplitude_ratio': 'Legacy peak-to-peak(pred)/peak-to-peak(target), unchanged.',
                              'std_ratio': 'Centered RMS ratio (population SD), distinct from amplitude_ratio.',
                              'rms_ratio': 'Uncentered RMS(pred)/RMS(target).',
                              'standardized_errors': 'Evaluation only: divide raw physical error by target population SD.',
                              'mean_amplitude_bias': 'Signed mean(pred-target) mV; this measures DC bias, not gain.',
                              'snr_db': '20 log10(RMS(target)/RMSE); perfect +inf counted separately; finite-only mean/CI.',
                              'diff_mae': 'Mean absolute first-difference error, not divided by dt.',
                              'amplitude_ratio_below_one': 'Fraction in [0,1], undefined amplitude pairs excluded.'}}
    (out / 'amplitude_diagnostics.json').write_text(json.dumps(audit, indent=2, allow_nan=False))
    make_plots(results, examples, x, ids, windows, out)
    observed = x[:, [0, 1, 7], :2000].astype(np.float64)
    padded = x[:, [0, 1, 7]].astype(np.float64)
    padding_stats = {'valid_samples': 2000, 'total_samples': 4096,
                     'observed_mean_valid': float(observed.mean()), 'observed_mean_padded': float(padded.mean()),
                     'observed_rms_valid': float(np.sqrt(np.mean(observed ** 2))),
                     'observed_rms_padded': float(np.sqrt(np.mean(padded ** 2)))}
    report = '# Preprocessing audit for this run\n\n'
    report += 'Same frozen record/window list and exact same waveform tensors for every variant. No calibration.\n\n'
    report += '500 Hz WFDB physical mV → order-3 zero-phase Butterworth 0.5–40 Hz on first 10 s → two 5 s windows → QC SD ≥0.005 mV on all leads → resample 4/5 → float16 round-trip → 2000 samples + 2096 right zeros.\n\n'
    report += 'No per-lead or global waveform z-score, no target-derived inference scaling, no oracle denormalization. Full-target QC affects cohort selection only. All metrics slice valid samples. Target SD is used only for evaluation errors.\n\n'
    report += 'Encoder STFT/CNN/SE/BN/attention and decoder still see padding; no temporal mask exists. Changing this at inference would change the checkpoint distribution. Statistics below are diagnostic only and use observed I,II,V2.\n\n'
    report += '```json\n' + json.dumps(padding_stats, indent=2) + '\n```\n\n'
    report += 'A uses the fine-tuned deployment adapter (analytic limb context); CODE15-native preprocessing/mask distribution differs, so A vs B is a controlled common-protocol weight comparison, not proof that fine-tuning caused the original cross-dataset difference. Optional A_native_context isolates analytic-limb context, but still uses the common 5 s waveform.\n\n'
    report += 'C omitted: no verified Chapman preprocessing defect. Pretrained Part17 provenance remains the responsibility of the training manifest; full checkpoint metadata and SHA256 are saved.\n\n'
    report += 'See AMPLITUDE_AUDIT.md in the repository for code references, findings, loss definitions, and limitations.\n'
    (out / 'preprocessing_audit.md').write_text(report)
    print(f'Completed: {out}', flush=True)


if __name__ == '__main__':
    main()
