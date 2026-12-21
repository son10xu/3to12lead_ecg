"""Exercise real training orchestration on a small surrogate; not an ECG benchmark."""
import sys
import os
import tempfile
from pathlib import Path
from unittest import TestCase,main
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ecg_comparison.dual import import_dual,make_config
import_dual(os.environ.get('ECG_DUAL_ROOT',str(Path(__file__).resolve().parents[2]/'3to12lead_ecg')))
from ecg_comparison.train import run


class SmallModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.encoder=torch.nn.Linear(12,12);self.decoder=torch.nn.Linear(12,12);self.frozen=False
    def set_encoder_frozen(self,frozen):self.frozen=frozen
    def forward(self,x):
        z=self.encoder(x.transpose(1,2));y=self.decoder(z).transpose(1,2)
        return {'waveform_pred':y[:,[6,8,9,10,11]].reshape(-1,4096),
                'waveform_target':x[:,[6,8,9,10,11]].reshape(-1,4096)}


class ResumeTest(TestCase):
    def test_optimizer_boundary_resume_matches_uninterrupted(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);folder=root/'cache';folder.mkdir()
            pd.DataFrame(columns=['ecg_id','patient_id','reason','split']).to_csv(folder/'exclusions.csv',index=False)
            class DS(torch.utils.data.Dataset):
                def __init__(self,*args,**kwargs):self.folder=folder
                def __len__(self):return 6
                def __getitem__(self,i):
                    x=torch.randn(12,4096,generator=torch.Generator().manual_seed(i));x[:,4000:]=0
                    return {'ecg':x,'index':i}
            records=pd.DataFrame({'ecg_id':[1,2,3],'patient_id':[1,2,3]})
            frames={'fold1/inner_train.csv':records,'fold1/val.csv':records}
            base=dict(train_mode='FROM_SCRATCH',phase='TUNING',output_root=str(root),
                device='cpu',precision='fp32',num_workers=0,epochs=2,freeze_encoder_epochs=0,
                manifest_hash='test',max_session_seconds=1000,batch_size=2,grad_accum_steps=2)
            with patch('ecg_comparison.train.load_manifest',return_value=(frames,'test')), \
                 patch('ecg_comparison.train.ManifestDataset',DS), \
                 patch('ecg_comparison.train.make_model',side_effect=lambda cfg:SmallModel()), \
                 patch('ecg_comparison.train.evaluate',return_value={'pcc':.5}):
                cfg=make_config(dict(base,experiment_name='baseline'));run(cfg)
                cfg=make_config(dict(base,experiment_name='resume',max_session_seconds=1e-9));run(cfg)
                path=root/'resume/checkpoints/last.pt'
                early=torch.load(path,weights_only=True)
                self.assertEqual(early['epoch'],0);self.assertEqual(early['next_batch'],2)
                cfg=make_config(dict(base,experiment_name='resume',resume=True,checkpoint_path=str(path)));run(cfg)
            expected=torch.load(root/'baseline/checkpoints/last.pt',weights_only=True)
            actual=torch.load(path,weights_only=True)
            self.assertEqual(actual['epoch'],2);self.assertEqual(actual['next_batch'],0)
            self.assertEqual(expected['global_step'],actual['global_step'])
            self.assertEqual(expected['scheduler'],actual['scheduler'])
            for k in expected['model']:torch.testing.assert_close(expected['model'][k],actual['model'][k],rtol=0,atol=0)
            for k,state in expected['optimizer']['state'].items():
                for field,value in state.items():torch.testing.assert_close(value,actual['optimizer']['state'][k][field],rtol=0,atol=0)
            self.assertEqual(expected['history'],actual['history'])

if __name__=='__main__':main()
