#!/usr/bin/env python3
"""Evaluate only a completed FINAL_REFIT last checkpoint against same-fold EGV2."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ecg_comparison.dual import import_dual,make_config,make_model
from ecg_comparison.data import ManifestDataset,join_windows,reference100
from ecg_comparison.inference import make_lext,lext_predict,assert_invariant,benchmark
from ecg_comparison.metrics import metric_frame,save_reports
from ecg_comparison.splits import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dual-root',required=True);p.add_argument('--config',required=True)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--lext-root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--retrospective',action='store_true')
    a=p.parse_args();import_dual(a.dual_root)
    cfg=make_config(json.loads(Path(a.config).read_text()))
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    if cfg.phase!='FINAL_REFIT' or ck.get('config',{}).get('phase')!='FINAL_REFIT':
        raise ValueError('Test evaluation forbidden for TUNING; refit from pretrained first')
    if ck.get('comparison_version')!=1 or ck['epoch']!=cfg.epochs or ck['next_batch']!=0:
        raise ValueError('Only completed fixed-epoch FINAL_REFIT checkpoints may evaluate test')
    for k in ('fold','manifest_hash','train_mode','epochs','pretrained_sha256','dataset_version','valid_length','observed_leads'):
        if cfg.to_dict()[k]!=ck['config'].get(k):raise ValueError(f'Checkpoint/config mismatch: {k}')
    if a.checkpoint.name!='last.pt':raise ValueError('Use final last.pt, not a selected checkpoint')
    device=torch.device(a.device);out=cfg.output_dir;out.mkdir(parents=True,exist_ok=True)
    ds=ManifestDataset(cfg,'test');records=ds.records
    records.to_csv(out/'test_records.csv',index=False)
    try:ref=reference100(cfg.data_root,records)
    except Exception as exc:
        pd.DataFrame([{'reason':str(exc),'scope':'paired reference evaluation halted'}]).to_csv(out/'exclusions.csv',index=False)
        raise
    dual=make_model(cfg);dual.load_state_dict(ck['model'],strict=True);del ck
    dual=dual.to(device).eval()
    @torch.inference_mode()
    def dual_forward(x):
        # FP32 inference for both models, independent of training precision.
        return dual.reconstruct(torch.as_tensor(x,device=device,dtype=torch.float32))[0].cpu().numpy()
    x=ds[0]['ecg'].numpy()[None]
    dual_leak=assert_invariant(dual_forward,x,lead_axis=1)
    # Full preprocessing perturbation: missing channels cannot alter observed channels.
    from ecg_comparison.data import native_windows
    import wfdb
    from dataset.ptbxl_finetune import _reorder_and_convert_to_mv
    sig,head=wfdb.rdsamp(str(Path(cfg.data_root)/records.iloc[0].filename_hr))
    raw500=_reorder_and_convert_to_mv(sig,head['sig_name'],head.get('units'))
    def dual_pipeline(raw):
        w=native_windows(raw)
        padded=np.pad(w,((0,0),(0,0),(0,96)))
        return dual_forward(padded)
    dual_pipeline_leak=assert_invariant(dual_pipeline,raw500,lead_axis=0)
    dual_stats=benchmark(dual,lambda:dual_forward(ds[0]['ecg'].numpy()[None]),device,1)
    predictions=[];indices=[]
    for batch in DataLoader(ds,batch_size=cfg.batch_size,shuffle=False,num_workers=cfg.num_workers):
        predictions.append(dual_forward(batch['ecg'].numpy())[:,:,:4000]);indices.extend(batch['index'].tolist())
    assert indices==list(range(len(records)))
    dual_pred=join_windows(np.concatenate(predictions))
    del dual
    if device.type=='cuda':torch.cuda.empty_cache()
    lext_path=a.lext_root/'results/weights/ptbxl/EGV2/leXT-netv2'/f'fold{cfg.fold}.pth'
    lext=make_lext(lext_path,device)
    lext_leak=assert_invariant(lambda x:lext_predict(lext,x,device),ref[:1])
    lext_stats=benchmark(lext,lambda:lext_predict(lext,ref[:1],device),device,1)
    lext_pred=lext_predict(lext,ref,device)
    assert ref.shape==dual_pred.shape==lext_pred.shape==(len(records),1000,12)
    frames=[metric_frame(records,ref,dual_pred,'ECG Dual','A_MORPHOLOGY'),
            metric_frame(records,ref,lext_pred,'LeXT-Net','A_MORPHOLOGY'),
            metric_frame(records,ref,dual_pred,'ECG Dual','B_DEPLOYABLE_MV')]
    if a.retrospective:
        scaled=lext_pred*(ref.std(1,keepdims=True)+1e-8)+ref.mean(1,keepdims=True)
        frames.append(metric_frame(records,ref,scaled,'LeXT-Net','RETROSPECTIVE_TARGET_SCALED'))
    np.savez_compressed(out/'predictions_100hz.npz',ecg_id=records.ecg_id.to_numpy(),patient_id=records.patient_id.to_numpy(),
        reference_mv=ref,dual_mv=dual_pred,lext_normalized=lext_pred,sampling_rate=100)
    save_reports(pd.concat(frames,ignore_index=True),out,n=5000)
    pd.read_csv(ds.folder/'exclusions.csv').to_csv(out/'exclusions.csv',index=False)
    resources=[dict(model='ECG Dual',**dual_stats),dict(model='LeXT-Net',**lext_stats)]
    pd.DataFrame(resources).to_csv(out/'resources.csv',index=False)
    summary=json.loads((out/'summary.json').read_text())
    summary['resources']=resources
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    (out/'evaluation_provenance.json').write_text(json.dumps({'fold':cfg.fold,'manifest_hash':cfg.manifest_hash,
        'dual_checkpoint_sha256':sha256(a.checkpoint),'lext_checkpoint_sha256':sha256(lext_path),
        'reference_sha256':sha256(out/'predictions_100hz.npz'),
        'leakage_max_abs':{'dual':dual_leak,'dual_full_preprocessing':dual_pipeline_leak,'lext':lext_leak},
        'author_original_split_manifest_available':False,'inference_precision':'float32'},indent=2))
    print('Paired evaluation saved:',out)

if __name__=='__main__':main()
