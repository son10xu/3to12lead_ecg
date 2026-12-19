import sys
import json
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import wfdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time
import csv
import argparse

from scipy.signal import butter, sosfiltfilt, resample_poly

sys.path.insert(0, "src")

from model.ssl.pretrain_model import ECGPretrainModel


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA = (
    ROOT / "data/ptbxl/ptb-xl-1.0.3"
    / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
)

CHECKPOINT = ROOT / "checkpoints/code15_full_ddp/last.pt"

OUTPUT = ROOT / "results/arbitrary_lead_full_test"

parser = argparse.ArgumentParser()
parser.add_argument("--fold", type=int, choices=[9,10], default=10)
parser.add_argument("--batch-size", type=int, default=4)
args = parser.parse_args()
assert args.batch_size > 0

FS = 400
SIGNAL_LENGTH = 4096

LEADS = [
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6"
]

OBSERVED_LEADS = ["I", "II", "V2"]

OBSERVED_INDICES = [
    LEADS.index(lead)
    for lead in OBSERVED_LEADS
]

MISSING_INDICES = [
    i for i in range(12)
    if i not in OBSERVED_INDICES
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

assert CHECKPOINT.is_file(), CHECKPOINT
assert (DATA / "ptbxl_database.csv").is_file(), DATA

OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("PTB-XL ZERO-SHOT CHECKPOINT TEST")
print("=" * 70)
print("Device:", DEVICE)
print("Checkpoint:", CHECKPOINT)
print("Arbitrary missing leads: 1-11")
print("Fold:", args.fold)


# ============================================================
# 2. LOAD CHECKPOINT
# ============================================================

print("\nLoading checkpoint...", flush=True)

ckpt = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

STEP = ckpt["global_step"]
EPOCH = ckpt["epoch"]

print("Epoch:", EPOCH)
print("Global step:", STEP)

OUTPUT = OUTPUT / f"step_{STEP}" / f"fold_{args.fold}"
OUTPUT.mkdir(parents=True, exist_ok=True)

model = ECGPretrainModel(
    num_leads=12,
    signal_length=4096,
    dim=512,
    predictor_hidden_dim=1024,
    momentum=0.996
)

state_dict = {
    key.removeprefix("module."): value
    for key, value in ckpt["model"].items()
}

model.load_state_dict(
    state_dict,
    strict=True
)

del ckpt
del state_dict

model = model.to(DEVICE)
model.eval()

print("MODEL LOAD SUCCESS", flush=True)


# ============================================================
# 3. LOAD PTB-XL TEST SET
# ============================================================

metadata = pd.read_csv(
    DATA / "ptbxl_database.csv"
)

test_df = metadata[
    metadata["strat_fold"] == args.fold
].copy()

print("Total PTB-XL test ECGs:", len(test_df))

samples = test_df.reset_index(drop=True)

sos = butter(
    4,
    [0.5, 40],
    btype="bandpass",
    fs=FS,
    output="sos"
)


# ============================================================
# 4. PREPROCESSING
# ============================================================

def load_ecg(filename):

    signal, fields = wfdb.rdsamp(
        str(DATA / filename)
    )

    source_fs = int(fields["fs"])

    # Ensure standard lead order
    source_leads = [
        name.upper()
        for name in fields["sig_name"]
    ]

    indices = [
        source_leads.index(name.upper())
        for name in LEADS
    ]

    signal = signal[:, indices]

    # Convert units to mV
    for i, index in enumerate(indices):

        unit = fields["units"][index].lower()

        if unit in ["uv", "µv", "μv"]:
            signal[:, i] /= 1000.0

        elif unit == "v":
            signal[:, i] *= 1000.0

        elif unit != "mv":
            raise ValueError(f"Unknown unit: {unit}")

    if not np.isfinite(signal).all():
        raise ValueError("Non-finite ECG")

    # Resample 500 Hz -> 400 Hz
    if source_fs != FS:

        from math import gcd

        factor = gcd(source_fs, FS)

        signal = resample_poly(
            signal,
            FS // factor,
            source_fs // factor,
            axis=0
        )

    # Bandpass filtering
    signal = sosfiltfilt(
        sos,
        signal,
        axis=0
    )

    signal = signal.T.astype(np.float32)

    # Crop or pad to 4096
    signal = signal[:, :SIGNAL_LENGTH]

    valid_length = signal.shape[-1]

    pad = SIGNAL_LENGTH - valid_length

    if pad > 0:

        left = pad // 2
        right = pad - left

        signal = np.pad(
            signal,
            ((0, 0), (left, right)),
            mode="constant"
        )

    else:
        left = 0

    valid_slice = slice(
        left,
        left + valid_length
    )

    return (
        torch.from_numpy(
            np.ascontiguousarray(signal)
        ),
        valid_slice
    )



# Balanced cyclic masks: each lead occurs exactly k times per level.
rng = np.random.default_rng(42)
mask_bank = {}
for k in range(1, 12):
    order = rng.permutation(12).tolist()
    mask_bank[k] = [sorted(order[(j+i)%12] for i in range(k)) for j in range(12)]
    assert len({tuple(m) for m in mask_bank[k]}) == 12
    assert np.bincount(np.array(mask_bank[k]).ravel(), minlength=12).tolist() == [k]*12
(OUTPUT / 'mask_bank.json').write_text(json.dumps(mask_bank, indent=2))

@torch.inference_mode()
def predict(x, missing):
    x = x.to(DEVICE)
    mask = torch.zeros((len(x),12), dtype=torch.bool, device=DEVICE)
    mask[:, missing] = True
    pred = model.student(x.masked_fill(mask.unsqueeze(-1),0), mask)['waveform_pred']
    assert tuple(pred.shape) == (len(x)*len(missing), SIGNAL_LENGTH), pred.shape
    if not torch.isfinite(pred).all():
        raise RuntimeError('Non-finite prediction')
    return pred.reshape(len(x),len(missing),SIGNAL_LENGTH).cpu().numpy()

def metrics(t,p):
    t,p = t.astype(np.float64),p.astype(np.float64)
    e = p-t
    tc,pc = t-t.mean(-1,keepdims=True),p-p.mean(-1,keepdims=True)
    den = np.sqrt((tc**2).sum(-1)*(pc**2).sum(-1))
    valid = (t.std(-1)>1e-8)&(p.std(-1)>1e-8)
    amp = np.ptp(t,axis=-1)
    return dict(mae=np.abs(e).mean(-1),rmse=np.sqrt((e**2).mean(-1)),
        diff_mae=np.abs(np.diff(e,axis=-1)).mean(-1),
        pearson=np.clip(np.divide((tc*pc).sum(-1),den,out=np.full(den.shape,np.nan),where=valid),-1,1),
        amplitude_ratio=np.divide(np.ptp(p,axis=-1),amp,out=np.full(amp.shape,np.nan),where=amp>1e-8),
        zero_mae=np.abs(t).mean(-1),zero_rmse=np.sqrt((t**2).mean(-1)))

cols=['mae','rmse','diff_mae','pearson','amplitude_ratio','zero_mae','zero_rmse']
fields=['ecg_id','missing_count','observed_count','mask_id','observed_leads','missing_leads','lead']+cols
best={}
failed=[]
cache=[]
for row in samples.itertuples():
    try:
        x,sl=load_ecg(row.filename_hr)
        cache.append((int(row.ecg_id),x,sl))
    except Exception as exc:
        failed.append({'ecg_id':int(row.ecg_id),'error':str(exc)})
pd.DataFrame(failed,columns=['ecg_id','error']).to_csv(OUTPUT/'failed_ecgs.csv',index=False)
assert cache, 'No valid ECGs'
print(f'Loaded {len(cache)}/{len(samples)} ECGs; failed {len(failed)}',flush=True)
# Group equal valid slices to preserve exact padding exclusion.
groups={}
for item in cache:
    groups.setdefault((item[2].start,item[2].stop),[]).append(item)
bs=args.batch_size
start=time.monotonic(); done=0; total=len(cache)*132
with (OUTPUT/'metrics.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
    for k,masks in mask_bank.items():
        for mid,missing in enumerate(masks):
            observed=','.join(LEADS[j] for j in range(12) if j not in missing)
            missing_names=','.join(LEADS[j] for j in missing)
            for (a,b),items in groups.items():
                pos=0
                while pos<len(items):
                    batch=items[pos:pos+bs]
                    x=torch.stack([item[1] for item in batch])
                    oom=False
                    try:
                        pred=predict(x,missing)
                    except torch.cuda.OutOfMemoryError:
                        if bs==1: raise
                        oom=True
                    if oom:
                        bs=max(1,bs//2);torch.cuda.empty_cache()
                        print('OOM: batch size reduced to',bs,flush=True);continue
                    target=x.numpy()[:,missing,a:b];pred=pred[:,:,a:b]
                    values=metrics(target,pred)
                    for i,item in enumerate(batch):
                        for j,lead_idx in enumerate(missing):
                            lead=LEADS[lead_idx]
                            record=dict(ecg_id=item[0],missing_count=k,observed_count=12-k,mask_id=mid,observed_leads=observed,missing_leads=missing_names,lead=lead)
                            record.update({c:float(values[c][i,j]) for c in cols})
                            writer.writerow(record)
                            if np.isfinite(record['pearson']):
                                score=(record['pearson'],-record['rmse'])
                                if lead not in best or score>best[lead][0]:
                                    best[lead]=(score,record.copy(),target[i,j].copy(),pred[i,j].copy())
                    pos+=len(batch);done+=len(batch)
                    if done%1000<len(batch) or done==total:
                        elapsed=time.monotonic()-start;rate=done/max(elapsed,1e-9)
                        print(f'{done}/{total} ({100*done/total:.2f}%) | {rate:.2f} ECG-mask/s | ETA {(total-done)/rate/60:.1f} min',flush=True)
            f.flush()
        print(f'Completed missing count {k}',flush=True)

df=pd.read_csv(OUTPUT/'metrics.csv')
assert len(df)==len(cache)*792
by=df.groupby('missing_count'); summary=by[cols].mean()
summary.insert(0,'observed_count',12-summary.index)
summary['evaluated_leads']=by.size();summary['valid_pearson_count']=by.pearson.count()
for c in ['mae','rmse']:
    summary[c+'_improvement_percent']=100*(1-summary[c]/summary['zero_'+c].replace(0,np.nan))
summary.to_csv(OUTPUT/'per_missing_count.csv')
g=df.groupby(['missing_count','lead']); per=g[cols].mean();per['evaluated_leads']=g.size();per['valid_pearson_count']=g.pearson.count();per.to_csv(OUTPUT/'per_lead_metrics.csv')
matdir=OUTPUT/'matrices';matdir.mkdir(exist_ok=True)
for c in cols[:5]+['evaluated_leads','valid_pearson_count']:
    matrix=per[c].unstack().reindex(index=range(1,12),columns=LEADS)
    matrix.to_csv(matdir/f'{c}_matrix.csv')
    if c not in cols[:5]: continue
    fig,ax=plt.subplots(figsize=(14,9)); arr=matrix.to_numpy()
    kwargs={'vmin':-1,'vmax':1} if c=='pearson' else {}
    im=ax.imshow(arr,aspect='auto',cmap='RdYlGn' if c=='pearson' else 'viridis_r',**kwargs)
    ax.set_xticks(range(12),LEADS);ax.set_yticks(range(11),range(1,12));ax.set_ylabel('Missing lead count');ax.set_xlabel('Reconstructed lead');ax.set_title(f'{c} | step {STEP} | fold {args.fold}')
    for i in range(11):
        for j in range(12):
            v=arr[i,j]; ax.text(j,i,f'{v:.3f}' if np.isfinite(v) else 'N/A',ha='center',va='center',fontsize=8,bbox=dict(facecolor='white',alpha=.75,edgecolor='none',pad=1))
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(matdir/f'{c}_matrix.png',dpi=160);plt.close(fig)

wave=OUTPUT/'best_waveforms';wave.mkdir(exist_ok=True)
for lead,(_,r,t,p) in best.items():
    fig,ax=plt.subplots(figsize=(15,4));tt=np.arange(len(t))/FS
    ax.plot(tt,t,color='black',label='Ground truth',lw=1);ax.plot(tt,p,color='red',label='Reconstruction',lw=.9)
    ax.set(title=f'{lead} | ECG {r["ecg_id"]} | missing {r["missing_count"]} | PCC {r["pearson"]:.4f} | MAE {r["mae"]:.4f} | RMSE {r["rmse"]:.4f} | amp {r["amplitude_ratio"]:.3f}\nObserved: {r["observed_leads"]} | Missing: {r["missing_leads"]}',xlabel='Time (s)',ylabel='mV');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(wave/f'best_{lead}.png',dpi=160);plt.close(fig)
pd.DataFrame([v[1] for v in best.values()]).to_csv(OUTPUT/'best_cases.csv',index=False)
report=dict(step=int(STEP),epoch=int(EPOCH),fold=args.fold,requested_ecgs=len(samples),evaluated_ecgs=len(cache),failed_ecgs=len(failed),inferences=done,evaluated_leads=len(df),valid_pearson_count=int(df.pearson.count()),elapsed_seconds=time.monotonic()-start,metrics={c:float(df[c].mean()) if pd.notna(df[c].mean()) else None for c in cols})
(OUTPUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
print(summary.to_string());print('Results:',OUTPUT);print('TEST COMPLETED')
