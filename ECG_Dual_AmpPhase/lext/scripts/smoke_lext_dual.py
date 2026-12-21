#!/usr/bin/env python3
"""Real ECG forward/backward without optimizer updates or experimental scoring."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ecg_comparison.dual import import_dual,make_config,make_model,make_loss,inspect_pretrained,load_student
from ecg_comparison.data import native_windows
from ecg_comparison.splits import load_manifest
from ecg_comparison.inference import assert_invariant


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dual-root',required=True);p.add_argument('--config',required=True)
    p.add_argument('--structure-checkpoint',help='Local structure-only audit; bypass Part17 guard, NEVER trains or saves')
    a=p.parse_args();import_dual(a.dual_root)
    from dataset.ptbxl_finetune import _reorder_and_convert_to_mv
    import wfdb
    cfg=make_config(json.loads(Path(a.config).read_text()));device=cfg.torch_device
    torch.set_num_threads(2);torch.manual_seed(2026)
    m=make_model(cfg)
    if a.structure_checkpoint:
        ck=torch.load(a.structure_checkpoint,map_location='cpu',weights_only=True,mmap=True)
        load_student(m,ck);del ck
        print('STRUCTURE CHECK ONLY: checkpoint is not certified Part17; no training or saving')
    elif cfg.resume:
        ck=torch.load(cfg.checkpoint_path,map_location='cpu',weights_only=True,mmap=True)
        m.load_state_dict(ck['model'],strict=True);del ck
    elif cfg.train_mode=='pretrained':
        ck,_=inspect_pretrained(cfg.init_checkpoint,cfg.pretrained_sha256,cfg.pretrained_provenance)
        load_student(m,ck);del ck
    frames,_=load_manifest(cfg.splits_dir)
    r=frames[f'fold{cfg.fold}/inner_train.csv'].iloc[0]
    sig,head=wfdb.rdsamp(str(Path(cfg.data_root)/r.filename_hr))
    w=native_windows(_reorder_and_convert_to_mv(sig,head['sig_name'],head.get('units')),head['fs'])
    x=np.pad(w[:1],((0,0),(0,0),(0,96)))
    m=m.to(device).eval()
    def infer(x):return m.reconstruct(torch.from_numpy(x).to(device))[0].cpu().numpy()
    change=assert_invariant(infer,x,lead_axis=1)
    m.train();m.set_encoder_frozen(False)
    with torch.autocast(device_type=device.type,dtype=cfg.amp_dtype,enabled=device.type=='cuda' and cfg.use_amp):
        output=m(torch.from_numpy(x).to(device))
    criterion=make_loss(cfg).to(device)
    losses=criterion(output)
    amp_grad=torch.autograd.grad(losses['weighted_amp'],output['waveform_pred'],retain_graph=True)[0]
    assert amp_grad[:,:4000].abs().sum()>0 and torch.isfinite(amp_grad).all()
    assert amp_grad[:,4000:].abs().sum()==0
    losses['total'].backward()
    for module in (m.encoder,m.decoder):
        grads=[p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum()>0 for g in grads)
    print(json.dumps({'smoke_only':True,'ecg_id':int(r.ecg_id),'device':str(device),
        'leakage_max_abs_change':change,'losses':{k:float(v.detach()) for k,v in losses.items()},
        'encoder_decoder_gradients_finite_nonzero':True,'amplitude_gradient_nonzero':True},indent=2))

if __name__=='__main__':main()
