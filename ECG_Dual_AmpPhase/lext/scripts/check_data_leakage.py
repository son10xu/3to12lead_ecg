#!/usr/bin/env python3
"""Check all split manifests, and optionally real model invariance on synthetic input."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ecg_comparison.splits import load_manifest
from ecg_comparison.inference import assert_invariant,make_lext,lext_predict


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--splits',required=True);p.add_argument('--lext-checkpoint')
    p.add_argument('--dual-root');p.add_argument('--dual-checkpoint');p.add_argument('--config')
    p.add_argument('--device',default='cpu')
    a=p.parse_args();frames,digest=load_manifest(a.splits)
    report={'all_five_folds_patient_disjoint':True,'manifest_hash':digest}
    rng=np.random.default_rng(2026);device=torch.device(a.device)
    if a.lext_checkpoint:
        model=make_lext(a.lext_checkpoint,device)
        report['lext_max_abs_change']=assert_invariant(lambda x:lext_predict(model,x,device),rng.normal(size=(1,1000,12)).astype('float32'))
        del model
    if a.dual_checkpoint:
        from ecg_comparison.dual import import_dual,make_config,make_model,load_student
        import_dual(a.dual_root);cfg=make_config(json.loads(Path(a.config).read_text()))
        model=make_model(cfg);ck=torch.load(a.dual_checkpoint,map_location='cpu',weights_only=True,mmap=True)
        if any(k.removeprefix('module.').startswith('student.') for k in ck['model']):load_student(model,ck)
        else:model.load_state_dict(ck['model'],strict=True)
        model=model.to(device).eval()
        x=rng.normal(size=(1,12,4096)).astype('float32');x[:,:,4000:]=0
        def infer(x):return model.reconstruct(torch.from_numpy(x).to(device))[0].cpu().numpy()
        report['dual_max_abs_change']=assert_invariant(infer,x,lead_axis=1)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
