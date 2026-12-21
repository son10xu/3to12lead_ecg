"""Patient split precedes windows. No QC-based removal and no legacy cache lookup."""
import json
import os
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt, resample_poly
from torch.utils.data import Dataset
from .splits import load_manifest, sha256


def native_windows(raw, fs=500):
    """Filter and resample one continuous 10s ECG.

    Return one window shaped [1,12,4000] before right padding.
    No z-score or target-dependent affine transformation occurs here.
    """
    raw = np.asarray(raw,dtype=np.float64)
    if fs != 500 or raw.shape != (12,5000) or not np.isfinite(raw).all():
        raise ValueError(f'Expected finite 12x5000 at 500Hz, got {raw.shape} @ {fs}')
    sos = butter(3,[.5,40],btype='bandpass',fs=500,output='sos')
    x = sosfiltfilt(sos,raw,axis=-1)
    return resample_poly(x,4,5,axis=-1)[None].astype(np.float32)


def cache_spec(cfg, split):
    return {'dataset_version':cfg.dataset_version, 'protocol':'lext-10s-v2', 'fold':cfg.fold,
            'split':split,'manifest_hash':cfg.manifest_hash,'sampling_rate':400,
            'filter':{'kind':'butter-sosfiltfilt','order':3,'low':.5,'high':40,'fs':500,'scope':'10s'},
            'window_length':4000,'window_seconds':10,'signal_length':4096,'dtype':'float32'}


class ManifestDataset(Dataset):
    def __init__(self,cfg,split,build=True):
        if split not in ('train','inner_train','val','test'): raise ValueError(split)
        frames,digest = load_manifest(cfg.splits_dir)
        if cfg.manifest_hash != digest: raise ValueError('Config manifest hash mismatch')
        summary = json.loads((Path(cfg.splits_dir)/'split_summary.json').read_text())
        if cfg.dataset_version != summary['dataset_version']: raise ValueError('Dataset version mismatch')
        self.records = frames[f'fold{cfg.fold}/{split}.csv']
        metadata_path = Path(cfg.data_root)/'ptbxl_database.csv'
        if sha256(metadata_path) != summary['metadata_sha256']: raise ValueError('PTB-XL metadata differs from manifest')
        self.cfg,self.split = cfg,split
        self.spec = cache_spec(cfg,split)
        import hashlib
        key = hashlib.sha256(json.dumps(self.spec,sort_keys=True).encode()).hexdigest()
        self.folder = Path(cfg.cache_dir)/f'lext_fold{cfg.fold}_{split}_{key}'
        self.folder.mkdir(parents=True,exist_ok=True)
        dest = self.folder/'windows.npy'
        marker = self.folder/'complete.json'
        if not marker.exists():
            if not build: raise FileNotFoundError(f'Build cache on rank 0 first: {dest}')
            self._build(dest,marker)
        saved = json.loads(marker.read_text())
        if saved != self.spec: raise ValueError('Cache provenance mismatch')
        self.x = np.load(dest,mmap_mode='r')
        if self.x.shape != (len(self.records),12,4000): raise ValueError('Incomplete cache')
        print(f'[{split}] ECG={len(self.records)} patients={self.records.patient_id.nunique()} windows={len(self)}',flush=True)

    def _build(self,dest,marker):
        import wfdb
        from dataset.ptbxl_finetune import _reorder_and_convert_to_mv
        n = len(self.records)
        if shutil.disk_usage(self.folder).free < n*12*4000*4+512*1024**2:
            raise OSError('Insufficient disk for cache plus reserve')
        temp = dest.with_suffix('.partial.npy')
        buf = np.lib.format.open_memmap(temp,mode='w+',dtype='float32',shape=(n,12,4000))
        errors = []
        for i,r in enumerate(self.records.itertuples()):
            try:
                sig,fields = wfdb.rdsamp(str(Path(self.cfg.data_root)/r.filename_hr))
                x = _reorder_and_convert_to_mv(sig,fields['sig_name'],fields.get('units'))
                buf[i:i+1] = native_windows(x,fields['fs'])
            except Exception as exc:
                errors.append({'ecg_id':r.ecg_id,'patient_id':r.patient_id,'reason':str(exc),'split':self.split})
            if (i+1)%1000 == 0: print(f'cache {self.split}: {i+1}/{len(self.records)}',flush=True)
        buf.flush()
        del buf
        pd.DataFrame(errors,columns=['ecg_id','patient_id','reason','split']).to_csv(self.folder/'exclusions.csv',index=False)
        if errors:
            temp.unlink(missing_ok=True)
            raise RuntimeError(f'{len(errors)} data errors; no records silently removed. See {self.folder}/exclusions.csv. Repair data before paired evaluation.')
        os.replace(temp,dest)
        tmp = marker.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.spec,indent=2)); os.replace(tmp,marker)

    def __len__(self): return len(self.x)

    def __getitem__(self,i):
        x = np.zeros((12,4096),dtype=np.float32)
        x[:,:4000] = self.x[i]
        return {'ecg':torch.from_numpy(x),'index':i}


def join_windows(predictions):
    """[ECG,12,4096 or 4000] -> [ECG,1000,12], anti-aliased on whole 10s."""
    p = np.asarray(predictions)
    if p.ndim != 3 or p.shape[1] != 12 or p.shape[-1] not in (4000,4096): raise ValueError(p.shape)
    full = p[:,:,:4000]
    return resample_poly(full,1,4,axis=-1).transpose(0,2,1).astype(np.float32)


def reference100(root,records):
    import wfdb
    from src.datasets import _ensure_10s, _resample_to_target
    refs = []
    for r in records.itertuples():
        sig,head = wfdb.rdsamp(str(Path(root)/r.filename_lr))
        x = _ensure_10s(_resample_to_target(sig[:,:12].astype(np.float32),head['fs']),str(r.ecg_id))
        if x is None or x.shape != (1000,12) or not np.isfinite(x).all():
            raise ValueError(f'Invalid reference ECG {r.ecg_id}; paired evaluation halted')
        refs.append(x)
    return np.stack(refs)
