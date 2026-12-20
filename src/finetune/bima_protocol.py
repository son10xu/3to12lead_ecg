"""Five-second comparison protocol. 400 Hz model adapter is NOT exact BiMa replication."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt, resample_poly
from torch.utils.data import Dataset
from dataset.ptbxl_finetune import _reorder_and_convert_to_mv
from .evaluator import FinetuneEvaluator
from .amplitude_metrics import amplitude_metrics, cluster_summary
from .limb_physics import STANDARD_LEADS


def build_protocol(root, cache):
    """Filter at 500 Hz before windowing; save QC, IDs and patient-disjoint splits."""
    import wfdb
    root, cache = Path(root), Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(root / 'ptbxl_database.csv').sort_values('ecg_id')
    groups = {'train': range(1, 9), 'val': [9], 'test': [10]}
    patients = {k: set(meta.loc[meta.strat_fold.isin(v), 'patient_id']) for k,v in groups.items()}
    assert not any(patients[a] & patients[b] for a,b in [('train','val'),('train','test'),('val','test')])
    sos = butter(3, [0.5, 40], btype='bandpass', fs=500, output='sos')
    for split, folds in groups.items():
        if (cache / f'{split}.done').exists():
            continue
        rows, excluded, signals = [], [], []
        for r in meta[meta.strat_fold.isin(folds)].itertuples():
            if split == 'train' and r.ecg_id == 10565:
                excluded.append({'ecg_id':r.ecg_id, 'reason':'BiMa training exclusion: ADC saturation'})
                continue
            sig, fields = wfdb.rdsamp(str(root / r.filename_hr))
            x = _reorder_and_convert_to_mv(sig, fields['sig_name'], fields.get('units')).astype(np.float64)
            # Fail on unexpected source format rather than silently changing the cohort.
            assert fields['fs'] == 500 and x.shape[0] == 12
            if x.shape[1] < 5000 or not np.isfinite(x[:,:5000]).all():
                excluded.append({'ecg_id':r.ecg_id, 'reason':'short/nonfinite'})
                continue
            x = sosfiltfilt(sos, x[:,:5000], axis=-1)
            for w in range(2):
                window = x[:, w*2500:(w+1)*2500]
                if not np.isfinite(window).all() or (window.std(-1) < .005).any():
                    excluded.append({'ecg_id':r.ecg_id, 'window':w, 'reason':'flat/nonfinite'})
                    continue
                signals.append(resample_poly(window, 4, 5, axis=-1).astype(np.float16))
                rows.append({'ecg_id':r.ecg_id,'patient_id':r.patient_id,'window':w,'strat_fold':r.strat_fold})
        np.save(cache / f'{split}.npy', np.stack(signals))
        pd.DataFrame(rows).to_csv(cache / f'{split}_windows.csv', index=False)
        pd.DataFrame(excluded).to_csv(cache / f'{split}_exclusions.csv', index=False)
        (cache / f'{split}.done').touch()
        print(split, len(rows), 'windows', flush=True)
    val = pd.read_csv(cache / 'val_windows.csv')
    selected = np.sort(np.random.default_rng(0).choice(len(val), min(1024,len(val)), replace=False))
    np.save(cache / 'val_select_1024.npy', selected)
    for split, expected in [('val',4366),('test',4396)]:
        assert len(pd.read_csv(cache / f'{split}_windows.csv')) == expected, f'{split} QC count differs from BiMa; inspect manifest.'


class WindowDataset(Dataset):
    def __init__(self, root, split='train', cache_dir=None, *args, **kwargs):
        self.x = np.load(Path(cache_dir) / f'{split}.npy', mmap_mode='r')
        self.manifest = pd.read_csv(Path(cache_dir) / f'{split}_windows.csv')
        self.indices = np.load(Path(cache_dir) / 'val_select_1024.npy') if split == 'val' else np.arange(len(self.x))
        self.manifest = self.manifest.iloc[self.indices].reset_index(drop=True)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        x = np.zeros((12,4096),dtype=np.float32)
        x[:,:2000] = self.x[self.indices[i]]
        return torch.from_numpy(x)


def summarize(pcc, mae, rmse, ids, bootstrap=0):
    """Pooled window×lead median; cluster bootstrap keeps record windows together."""
    result = {'pearson':float(np.median(pcc)), 'mae':float(mae.mean()), 'rmse':float(rmse.mean()),
              'diff_mae':None,'amplitude_ratio':None,'prd':None,'count':int(pcc.size)}
    if bootstrap:
        unique = np.unique(ids)
        rows = [np.flatnonzero(ids == i) for i in unique]
        rng = np.random.default_rng(0)
        stats = []
        for _ in range(bootstrap):
            ix = np.concatenate([rows[j] for j in rng.integers(len(rows),size=len(rows))])
            stats.append([np.median(pcc[ix]),mae[ix].mean(),rmse[ix].mean()])
        ci = np.percentile(stats,[2.5,97.5],axis=0)
        for j,name in enumerate(('pearson','mae','rmse')): result[name+'_ci95'] = ci[:,j].tolist()
    return result


class ProtocolEvaluator(FinetuneEvaluator):
    @torch.inference_mode()
    def evaluate(self, model, split_name='VAL'):
        was_training = model.training
        model.eval()
        ps, aas, rs = [], [], []
        raw_values = {}
        try:
            for x in self.loader:
                x = x.to(self.device)
                with self.autocast_context():
                    pred, _ = model.reconstruct(x)
                y = x[:,:,:2000].cpu().numpy().astype(np.float64)
                p = pred[:,:,:2000].float().cpu().numpy().astype(np.float64)
                for key, values in amplitude_metrics(p, y).items():
                    raw_values.setdefault(key, []).append(values)
                # Same target-derived affine map for prediction and truth: preserves amplitude error.
                # Never standardize prediction by its own SD for MAE/RMSE.
                mu, sd = y.mean(-1,keepdims=True), y.std(-1,keepdims=True)
                assert np.isfinite(p).all() and (sd > 0).all()
                p, y = (p-mu)/sd, (y-mu)/sd
                zp = (p-p.mean(-1,keepdims=True))/(p.std(-1,keepdims=True)+1e-8)
                zy = (y-y.mean(-1,keepdims=True))/(y.std(-1,keepdims=True)+1e-8)
                ps.append((zp*zy).mean(-1)); aas.append(np.abs(p-y).mean(-1)); rs.append(np.sqrt(((p-y)**2).mean(-1)))
        finally:
            model.train(was_training)
        p,a,r = map(np.concatenate,(ps,aas,rs))
        manifest = self.loader.dataset.manifest
        assert len(manifest) == len(p)
        ids = manifest.ecg_id.to_numpy()
        is_test = 'TEST' in split_name.upper()
        groups = {'all_9_missing':[i for i in range(12) if i not in self.observed_idx],
                  'precordial_5':sorted(self.precordial_missing_idx), 'all_12_leads':list(range(12))}
        result = {'split':split_name,'observed_leads':list(self.config.observed_leads),
                  'derive_limb_leads':self.config.derive_limb_leads, 'num_ecgs':len(np.unique(ids)),
                  'num_windows':len(p),'elapsed_seconds':0,
                  'protocol':'5s-independent / 500Hz filter+QC / 400Hz adapter / pooled median PCC',
                  'mae_units':'target-standardized units at 400 Hz',
                  'limitations':['Not exact BiMa: model/sample grid at 400 Hz, mV input, target-affine scaling for errors.',
                  'Validation subset regenerated from sorted IDs; author original indices unavailable.',
                  'Pretraining and analytic limb derivation differ; compare rerun baselines under this same adapter.']}
        for name, ix in groups.items():
            result[name] = summarize(p[:,ix],a[:,ix],r[:,ix],ids,1000 if is_test and name!='all_12_leads' else 0)
        result['per_lead'] = {self.config.missing_leads[j]: summarize(p[:,[i]],a[:,[i]],r[:,[i]],ids) for j,i in enumerate(groups['all_9_missing'])}
        # Physical-mV diagnostics; preserve protocol MAE/RMSE/PCC.
        raw_values = {k: np.concatenate(v) for k, v in raw_values.items()}
        result['raw_metrics'] = {
            name: cluster_summary({k: v[:, ix] for k, v in raw_values.items()}, ids, bootstrap=0)
            for name, ix in {**groups, **{lead: [STANDARD_LEADS.index(lead)]
                                         for lead in self.config.missing_leads}}.items()
        }
        # The shared printer/plots read these top-level fields. Previously they
        # stayed None even though the raw evaluator had already computed them.
        # Use unscaled valid waveforms: PRD depends on the target's raw energy.
        for name in groups:
            for key in ("amplitude_ratio", "prd"):
                result[name][key] = result['raw_metrics'][name][key]['value']
        for lead, metrics in result['per_lead'].items():
            for key in ("amplitude_ratio", "prd"):
                metrics[key] = result['raw_metrics'][lead][key]['value']
        result['amplitude_ratio_definition'] = 'Mean per-window peak-to-peak prediction/target ratio on valid raw mV waveforms'
        result['prd_definition'] = 'Mean per-window 100 * ||prediction-target||_2 / ||target||_2 on valid raw mV waveforms'
        if is_test:
            out = self.config.output_dir
            np.savez_compressed(out/'protocol_test_pairs.npz',pcc=p,mae=a,rmse=r,record_id=ids,window=manifest.window.to_numpy())
            manifest.to_csv(out/'protocol_test_windows.csv',index=False)
        self.print_results(result)
        return result


def main():
    import finetune.run_finetune as runner
    runner.PTBXL400Dataset = WindowDataset
    runner.FinetuneEvaluator = ProtocolEvaluator
    runner.build_ptbxl_cache = lambda **kwargs: None  # Explicit cache creation before torchrun.
    runner.setup_distributed()
    if not runner.is_main_process():
        import sys, os
        sys.stdout = open(os.devnull, 'w')
    try:
        runner.main()
    finally:
        runner.cleanup_distributed()

if __name__ == '__main__':
    main()
