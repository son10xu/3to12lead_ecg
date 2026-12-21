"""Evaluation-only statistics. Never return scaling factors to the model."""
import numpy as np
import torch

from .evaluator import FinetuneEvaluator


def safe_ratio(numerator, denominator, eps=1e-8):
    result = np.full_like(numerator, np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=result, where=denominator > eps)
    return result


def amplitude_metrics(pred, target, valid_start=0, valid_length=2000):
    """Arrays [windows, leads, samples]; all statistics use ONLY valid samples.

    Legacy keys call the existing FP32 evaluator verbatim. `protocol_pcc`
    separately preserves the slightly epsilon-biased protocol evaluator PCC.
    Standardized errors use target SD only AFTER inference, not denormalization.
    Undefined ratios are NaN; aggregate reports finite counts and nulls in JSON.
    Perfect reconstruction SNR is +inf, separately counted by the summarizer.
    """
    p, t = np.asarray(pred), np.asarray(target)
    if p.shape != t.shape or p.ndim != 3:
        raise ValueError('Expected equal [windows, leads, samples] arrays')
    stop = valid_start + valid_length
    if valid_start < 0 or valid_length < 2 or stop > p.shape[-1]:
        raise ValueError('Invalid valid sample range')
    p, t = p[..., valid_start:stop], t[..., valid_start:stop]
    if not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError('Nonfinite valid waveform')
    legacy = FinetuneEvaluator.compute_metrics(torch.as_tensor(p.copy()), torch.as_tensor(t.copy()))
    out = {k: v.numpy().astype(np.float64) for k, v in legacy.items()}
    p, t = p.astype(np.float64), t.astype(np.float64)
    pc, tc = p - p.mean(-1, keepdims=True), t - t.mean(-1, keepdims=True)
    psd, tsd = pc.std(-1), tc.std(-1)
    prms, trms = np.sqrt(np.mean(p * p, -1)), np.sqrt(np.mean(t * t, -1))
    err = p - t
    rmse = np.sqrt(np.mean(err * err, -1))
    out['standardized_mae'] = safe_ratio(np.abs(err).mean(-1), tsd)
    out['standardized_rmse'] = safe_ratio(rmse, tsd)
    out['rms_ratio'] = safe_ratio(prms, trms)
    out['std_ratio'] = safe_ratio(psd, tsd)
    out['peak_to_peak_ratio'] = out['amplitude_ratio'].copy()
    out['absolute_amplitude_ratio_error'] = np.abs(out['amplitude_ratio'] - 1)
    out['amplitude_ratio_below_one'] = np.where(np.isfinite(out['amplitude_ratio']),
                                               (out['amplitude_ratio'] < 1).astype(float), np.nan)
    out['mean_amplitude_bias'] = err.mean(-1)  # signed DC bias in mV, not gain bias
    snr = np.full_like(trms, np.nan)
    good = trms > 1e-8
    with np.errstate(divide='ignore', invalid='ignore'):
        snr[good] = 20 * np.log10(trms[good] / rmse[good])
    out['snr_db'] = snr
    out['target_ptp_mv'], out['pred_ptp_mv'] = np.ptp(t, -1), np.ptp(p, -1)
    out['target_rms_mv'], out['pred_rms_mv'] = trms, prms
    # Existing protocol's per-lead target-affine standardization, for comparability.
    scale = np.where(tsd > 1e-8, tsd, np.nan)[..., None]
    pn, tn = pc / scale, tc / scale
    out['protocol_pcc'] = ((pn / (pn.std(-1, keepdims=True) + 1e-8)) *
                           (tn / (tn.std(-1, keepdims=True) + 1e-8))).mean(-1)
    return out


def _finite_stat(values, median=False):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return float(np.median(finite) if median else finite.mean()) if finite.size else None


def cluster_summary(metrics, record_ids, bootstrap=1000, seed=42):
    """Pooled pair statistics; resample ECG IDs, retaining all their windows/leads.

    CIs are percentile 95% intervals conditional on the selected/QC-passing cohort.
    Same seed/IDs across variants gives paired resamples. No pair-independent CI.
    """
    ids = np.asarray(record_ids)
    if not len(ids) or bootstrap < 0:
        raise ValueError('Need records and nonnegative bootstrap count')
    arrays = {k: np.asarray(v).reshape(len(ids), -1) for k, v in metrics.items()}
    arrays['pooled_median_pcc'] = arrays['pearson']
    arrays['pooled_median_protocol_pcc'] = arrays['protocol_pcc']
    result = {}
    for name, values in arrays.items():
        result[name] = {'value': _finite_stat(values, name.startswith('pooled_median')),
                        'finite_pairs': int(np.isfinite(values).sum()),
                        'undefined_pairs': int(np.isnan(values).sum()),
                        'positive_infinite_pairs': int(np.isposinf(values).sum()),
                        'negative_infinite_pairs': int(np.isneginf(values).sum()),
                        'ci95': None}
    unique = np.unique(ids)
    if bootstrap and len(unique) >= 2:
        clusters = [np.flatnonzero(ids == record) for record in unique]
        rng = np.random.default_rng(seed)
        samples = {k: [] for k in arrays}
        for _ in range(bootstrap):
            ix = np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))])
            for name, values in arrays.items():
                value = _finite_stat(values[ix], name.startswith('pooled_median'))
                if value is not None:
                    samples[name].append(value)
        for name, values in samples.items():
            if values:
                result[name]['ci95'] = np.percentile(values, [2.5, 97.5]).tolist()
    return result
