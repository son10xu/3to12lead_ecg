"""Same per-record/per-lead metrics for both models; undefined values remain NaN."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

LEADS = ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
GROUPS = {'precordial_5':['V1','V3','V4','V5','V6'],
          'all_9_missing':[x for x in LEADS if x not in ('I','II','V2')], 'all_12_leads':LEADS}
METRICS = ['pcc','standardized_mae','standardized_rmse','mae','rmse',
           'amplitude_ratio','absolute_amplitude_ratio_error','rms_ratio','prd','snr']


def pair_metrics(reference,prediction,amplitude=False):
    """Arrays [N,T,12]. Population SD; no cross-record flattening.

    PRD uses uncentered reference energy; SNR=10log10(sum(y²)/sum(error²)).
    Constant signals and zero denominators are explicitly undefined.
    """
    y,p = np.asarray(reference,dtype=np.float64),np.asarray(prediction,dtype=np.float64)
    if y.shape != p.shape or y.ndim != 3 or y.shape[2]!=12: raise ValueError('Alignment/shape mismatch')
    finite = np.isfinite(y).all(1)&np.isfinite(p).all(1)
    with np.errstate(divide='ignore',invalid='ignore'):
        ys,ps = y.std(1),p.std(1)
        zy = (y-y.mean(1,keepdims=True))/ys[:,None,:]
        zp = (p-p.mean(1,keepdims=True))/ps[:,None,:]
        good = finite & (ys>1e-12)&(ps>1e-12)
        result = {'pcc':np.where(good,np.clip((zy*zp).mean(1),-1,1),np.nan),
                  'standardized_mae':np.where(good,np.abs(zp-zy).mean(1),np.nan),
                  'standardized_rmse':np.where(good,np.sqrt(((zp-zy)**2).mean(1)),np.nan)}
        if amplitude:
            error = p-y
            mse = (error**2).mean(1)
            energy = (y*y).mean(1)
            ptp = np.ptp(y,axis=1)
            ratio = np.where(ptp>1e-12,np.ptp(p,axis=1)/ptp,np.nan)
            result.update(mae=np.abs(error).mean(1),rmse=np.sqrt(mse),amplitude_ratio=ratio,
                absolute_amplitude_ratio_error=np.abs(ratio-1),
                rms_ratio=np.where(energy>1e-24,np.sqrt((p*p).mean(1)/energy),np.nan),
                prd=np.where(energy>1e-24,100*np.sqrt(mse/energy),np.nan),
                snr=np.where((energy>1e-24)&(mse>0),10*np.log10(energy/mse),np.nan))
    return {k:np.where(finite & np.isfinite(v),v,np.nan) for k,v in result.items()}


def metric_frame(records,ref,pred,model,protocol):
    values = pair_metrics(ref,pred,amplitude=protocol!='A_MORPHOLOGY')
    rows = []
    for i,r in enumerate(records.itertuples()):
        for j,lead in enumerate(LEADS):
            row = dict(ecg_id=r.ecg_id,patient_id=r.patient_id,lead=lead,model=model,protocol=protocol)
            row.update({k:float(v[i,j]) for k,v in values.items()})
            row['undefined_metrics'] = '|'.join(k for k in values if not np.isfinite(row[k]))
            rows.append(row)
    return pd.DataFrame(rows)


def summaries(frame):
    rows=[]
    for (model,protocol),f in frame.groupby(['model','protocol']):
        for group,leads in GROUPS.items():
            g=f[f.lead.isin(leads)]
            for metric in METRICS:
                if metric not in g or g[metric].notna().sum()==0: continue
                per_record=g.groupby('ecg_id')[metric].mean()
                per_patient=g.groupby(['patient_id','ecg_id'])[metric].mean().groupby('patient_id').mean()
                rows.append(dict(model=model,protocol=protocol,group=group,metric=metric,
                    mean_per_record=per_record.mean(),pooled_median=g[metric].median(),
                    macro_lead_mean=g.groupby('lead')[metric].mean().mean(),patient_level_mean=per_patient.mean(),
                    defined_pairs=int(g[metric].notna().sum()),undefined_pairs=int(g[metric].isna().sum())))
    return pd.DataFrame(rows)


def bootstrap(frame,n=5000,seed=2026):
    """Paired patient cluster percentile CI. Primary estimator: equal-patient mean.

    Same patient draw for every model/metric; every ECG of sampled patient retained.
    Also CI for pooled median PCC, with multiplicity of patient clusters preserved.
    No deployable-vs-retrospective amplitude difference is computed.
    """
    rows=[]
    for protocol,f in frame.groupby('protocol'):
        for group,leads in GROUPS.items():
            g=f[f.lead.isin(leads)]
            models=sorted(g.model.unique())
            patients=sorted(g.patient_id.unique())
            for metric in METRICS:
                if metric not in g or not g[metric].notna().any(): continue
                tables={}
                for model in models:
                    v=g[g.model==model].groupby(['patient_id','ecg_id'])[metric].mean().groupby('patient_id').mean()
                    tables[model]=v.reindex(patients).to_numpy()
                rng=np.random.default_rng(seed)
                boot={m:np.empty(n) for m in models}
                for start in range(0,n,32):
                    ix=rng.integers(len(patients),size=(min(32,n-start),len(patients)))
                    for model,v in tables.items():
                        with np.errstate(invalid='ignore'):
                            boot[model][start:start+len(ix)]=np.nanmean(v[ix],axis=1)
                def emit(label,draws,estimate,estimator):
                    good=draws[np.isfinite(draws)]
                    lo,hi=np.percentile(good,[2.5,97.5]) if len(good) else (np.nan,np.nan)
                    rows.append(dict(protocol=protocol,group=group,metric=metric,model=label,
                        estimator=estimator,estimate=estimate,ci95_low=lo,ci95_high=hi,
                        bootstrap=n,defined_replicates=len(good),seed=seed))
                for model,v in tables.items(): emit(model,boot[model],np.nanmean(v),'patient_level_mean')
                if set(models)=={'ECG Dual','LeXT-Net'}:
                    # Paired difference uses only patients with both values defined.
                    a,b=tables['ECG Dual'],tables['LeXT-Net']
                    diff=a-b; rng=np.random.default_rng(seed); draws=[]
                    for start in range(0,n,32):
                        ix=rng.integers(len(patients),size=(min(32,n-start),len(patients)))
                        draws.extend(np.nanmean(diff[ix],axis=1))
                    emit('ECG Dual - LeXT-Net',np.asarray(draws),np.nanmean(diff),'paired_patient_mean_difference')
                if metric=='pcc':
                    median_draws={}
                    for model in models:
                        sub=g[g.model==model]
                        clusters=[sub.loc[sub.patient_id==pid,metric].to_numpy() for pid in patients]
                        rng=np.random.default_rng(seed); draws=np.empty(n)
                        for i in range(n):
                            ix=rng.integers(len(patients),size=len(patients))
                            draws[i]=np.nanmedian(np.concatenate([clusters[j] for j in ix]))
                        median_draws[model]=draws
                        emit(model,draws,sub[metric].median(),'pooled_median_patient_cluster_bootstrap')
                    if set(models)=={'ECG Dual','LeXT-Net'}:
                        estimate=g[g.model=='ECG Dual'][metric].median()-g[g.model=='LeXT-Net'][metric].median()
                        emit('ECG Dual - LeXT-Net',median_draws['ECG Dual']-median_draws['LeXT-Net'],estimate,'paired_pooled_median_difference')
    return pd.DataFrame(rows)


def save_reports(frame,out,n=5000):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/'per_record_lead_metrics.csv',index=False)
    frame[frame.undefined_metrics.ne('')].to_csv(out/'undefined_metrics.csv',index=False)
    available=[k for k in METRICS if k in frame]
    frame.groupby(['model','protocol','lead'])[available].agg(['mean','median','count']).to_csv(out/'per_lead_summary.csv')
    summary=summaries(frame); summary.to_csv(out/'summary.csv',index=False)
    bootstrap(frame,n).to_csv(out/'bootstrap_ci.csv',index=False)
    summary.pivot(index=['protocol','group','metric'],columns='model',values='patient_level_mean').to_csv(out/'comparison_table.csv')
    content={'primary':'A_MORPHOLOGY / precordial_5',
        'aggregation':'Mean per-record: mean leads then ECGs; pooled median: ECG x lead pairs; macro: equal leads; patient: mean ECG then equal patients.',
        'ci':f'{n} paired patient cluster draws, seed=2026; equal-patient means and pooled median PCC. Undefined denominators recorded, never zero-filled.',
        'amplitude':'LeXT-Net has no deployable missing-lead mV scale. Retrospective target-scaled results are separate; no mixed-protocol amplitude delta.',
        'temporal_context':'LeXT-Net: 100Hz/10s, per-observed-lead zscore. Dual: mV, 500Hz order3 0.5-40Hz full-record filter then one continuous 10s window at 400Hz. Inputs are not identical conditions.',
        'author_manifest_verified':False,'rows':json.loads(summary.to_json(orient='records'))}
    (out/'summary.json').write_text(json.dumps(content,indent=2,allow_nan=False))
