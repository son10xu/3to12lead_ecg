"""Run from repository root; uses the original fine-tuning implementation."""
import argparse, sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'src'))
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Subset
from finetune.config import FinetuneConfig
from finetune.model import ECGFinetune3to12Model
from finetune.evaluator import FinetuneEvaluator, MetricAccumulator
from finetune.limb_physics import STANDARD_LEADS
from dataset.ptbxl_finetune import PTBXL400Dataset, build_ptbxl_cache
import matplotlib.pyplot as plt

@torch.inference_mode()
def run(path, cfg, ds, ids, out, batch_size):
    out.mkdir(parents=True, exist_ok=True)
    model = ECGFinetune3to12Model(num_leads=cfg.num_leads, signal_length=cfg.signal_length, dim=cfg.dim, observed_leads=cfg.observed_leads, derive_limb_leads=cfg.derive_limb_leads)
    model.load_pretrained(path)
    device = cfg.torch_device
    model.to(device).eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    ev = FinetuneEvaluator(cfg, loader)
    sync = lambda: torch.cuda.synchronize(device) if device.type == 'cuda' else None
    warm = next(iter(loader)).to(device)
    for _ in range(5):
        with ev.autocast_context(): model.reconstruct(warm)
    sync()
    if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
    rows, times, samples = [], [], []
    groups = {k: MetricAccumulator() for k in ('precordial_5','all_9_missing','all_12_leads')}
    chest = [STANDARD_LEADS.index(k) for k in ('V1','V3','V4','V5','V6')]
    offset = 0
    for batch in loader:
        x = batch.to(device, dtype=torch.float32)
        sync(); t = time.perf_counter()
        with ev.autocast_context(): y, mask = model.reconstruct(x)
        sync(); times.append((time.perf_counter()-t, len(x)))
        assert torch.allclose(y[~mask], x[~mask], atol=1e-5)
        sl = cfg.valid_slice
        m = ev.compute_metrics(y[:,:,sl], x[:,:,sl])
        groups['precordial_5'].update({k:v[:,chest] for k,v in m.items()})
        groups['all_9_missing'].update({k:v[mask] for k,v in m.items()})
        groups['all_12_leads'].update(m)
        vals = {k:v.cpu().numpy() for k,v in m.items()}
        for i in range(len(x)):
            for j, lead in enumerate(STANDARD_LEADS):
                rows.append(dict(ecg_id=int(ids[offset+i]), lead=lead, observed=lead in cfg.observed_leads, **{k:float(v[i,j]) for k,v in vals.items()}))
        offset += len(x)
        if offset % (batch_size*50)==0 or offset==len(ds): print(f'{offset}/{len(ds)} ECGs', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out/'per_lead_metrics.csv', index=False)
    missing = df[~df.observed]
    missing.groupby('lead')[list(MetricAccumulator.KEYS)].mean().to_csv(out/'per_lead_summary.csv')
    ecg = df[df.lead.isin([STANDARD_LEADS[j] for j in chest])].groupby('ecg_id')[list(MetricAccumulator.KEYS)].mean()
    ecg.to_csv(out/'metrics.csv')
    summary = {k:v.compute() for k,v in groups.items()}
    summary.update(num_ecgs=len(ds), checkpoint=str(path), precision=cfg.precision, derive_limb_leads=cfg.derive_limb_leads)
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    latency = np.array([t*1000 for t,n in times])
    speed = dict(batch_size=batch_size, mean_batch_ms=float(latency.mean()), p50_batch_ms=float(np.percentile(latency,50)), p95_batch_ms=float(np.percentile(latency,95)), ecgs_per_second=len(ds)/sum(t for t,n in times), peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None, scope='forward only; excludes data transfer and metrics; includes final partial batch')
    (out/'inference_speed.json').write_text(json.dumps(speed, indent=2))
    lookup = {int(v):i for i,v in enumerate(ids)}
    for label, selected in [('top3',ecg.pearson.nlargest(3)),('bottom3',ecg.pearson.nsmallest(3))]:
        folder=out/label; folder.mkdir(exist_ok=True)
        for eid,pcc in selected.items():
            x=ds[lookup[eid]].unsqueeze(0).to(device)
            with ev.autocast_context(): y,_=model.reconstruct(x)
            a=x[0,:,cfg.valid_slice].cpu().numpy(); b=y[0,:,cfg.valid_slice].cpu().numpy()
            t=np.arange(a.shape[-1])/cfg.sampling_rate
            fig,axes=plt.subplots(6,2,figsize=(15,12),sharex=True)
            for j,ax in enumerate(axes.flat):
                ax.plot(t,a[j],label='Original',lw=.8); ax.plot(t,b[j],label='Reconstructed',lw=.8,alpha=.8); ax.set_title(STANDARD_LEADS[j]); ax.set_ylabel('mV')
            axes.flat[0].legend(); fig.suptitle(f'ECG {eid} | Chest PCC {pcc:.4f}'); fig.tight_layout(); fig.savefig(folder/f'{eid}.png',dpi=150); plt.close(fig)
    print(json.dumps(summary,indent=2)); print(json.dumps(speed,indent=2))
    return summary

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--baseline'); p.add_argument('--data-root',required=True); p.add_argument('--cache-dir',default='data/ptbxl_cache_400hz_bp40'); p.add_argument('--output',default='results/finetune_inference'); p.add_argument('--batch-size',type=int,default=4); p.add_argument('--precision',choices=['fp16','fp32'],default='fp16'); p.add_argument('--samples',type=int); p.add_argument('--ecg-id',type=int); a=p.parse_args()
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True); cfg=FinetuneConfig.from_dict(ck['config']); del ck
    if cfg.valid_length == 2000:
        raise ValueError('This legacy script uses the 10 s PTBXL preprocessing. For 5 s checkpoints use '
                         'PYTHONPATH=src python -m finetune.bima_protocol --eval-only with the original '
                         'protocol cache/config; for Chapman use evaluate_chapman.py or diagnose_amplitude.py.')
    cfg.precision=a.precision; cfg.device='auto'; cfg.batch_size=a.batch_size
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    bp=(cfg.bandpass_low,cfg.bandpass_high)
    build_ptbxl_cache(a.data_root,a.cache_dir,splits=('test',),bandpass=bp,valid_length=cfg.valid_length,signal_length=cfg.signal_length)
    ds=PTBXL400Dataset(a.data_root,'test',a.cache_dir,cfg.valid_length,cfg.signal_length,bp)
    ids=np.asarray(ds.ecg_ids)
    if a.ecg_id is not None:
        idx=np.flatnonzero(ids==a.ecg_id); assert len(idx)==1,'ECG ID not in test fold'
    elif a.samples is not None:
        assert a.samples>0; idx=np.random.default_rng(cfg.seed).choice(len(ds),min(a.samples,len(ds)),replace=False)
    else: idx=np.arange(len(ds))
    ds=Subset(ds,idx.tolist()); ids=ids[idx]; out=Path(a.output)
    after=run(a.checkpoint,cfg,ds,ids,out/'finetuned',a.batch_size)
    if a.baseline:
        before=run(a.baseline,cfg,ds,ids,out/'pretrained',a.batch_size)
        rows=[]
        for group in ('precordial_5','all_9_missing','all_12_leads'):
            for metric in MetricAccumulator.KEYS:
                b,f=before[group][metric],after[group][metric]; rows.append(dict(group=group,metric=metric,before=b,after=f,delta=f-b if b is not None and f is not None else None))
        pd.DataFrame(rows).to_csv(out/'comparison_summary.csv',index=False)
if __name__=='__main__': main()
