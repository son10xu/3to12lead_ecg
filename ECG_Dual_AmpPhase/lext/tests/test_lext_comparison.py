import json
import os
import sys
from pathlib import Path
import unittest
import tempfile
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ecg_comparison.dual import import_dual,make_config,make_loss,ORIGINAL_LOSSES,load_student,inspect_pretrained
import_dual(os.environ.get('ECG_DUAL_ROOT',str(ROOT.parent/'3to12lead_ecg')))
from ecg_comparison.splits import create_frames,validate_frames,load_manifest
from ecg_comparison.data import join_windows,native_windows,cache_spec
from ecg_comparison.metrics import pair_metrics,metric_frame,bootstrap
from ecg_comparison.inference import lext_inputs,assert_invariant


class ProtocolTests(unittest.TestCase):
    def test_original_fold_equivalence_and_remainder(self):
        from src.crossval import sequential_patient_folds
        meta=pd.DataFrame({'ecg_id':range(1,28),'patient_id':[i//2 for i in range(27)],
            'filename_lr':['lr']*27,'filename_hr':['hr']*27}).set_index('ecg_id')
        frames=create_frames(meta,list(map(str,meta.index)))
        expected=sequential_patient_folds(list(map(str,meta.index)),meta.patient_id.astype(str).tolist(),5)
        for k,(tr,te) in enumerate(expected,1):
            self.assertEqual(frames[f'fold{k}/test.csv'].ecg_id.tolist(),meta.iloc[te].index.tolist())
            self.assertEqual(frames[f'fold{k}/train.csv'].ecg_id.tolist(),meta.iloc[tr].index.tolist())
        self.assertEqual(frames['fold5/test.csv'].patient_id.nunique(),6)
        meta.loc[1,'patient_id']=np.nan
        with self.assertRaises(AssertionError):create_frames(meta,list(map(str,meta.index)))

    def test_actual_all_five_manifests(self):
        directory = Path(os.getenv('ECG_SPLITS', ROOT/'lext_splits'))
        if not directory.exists():self.skipTest('real manifests not installed')
        frames,_=load_manifest(directory);validate_frames(frames)

    def test_amp_gradient_and_padding(self):
        cfg=make_config({})
        self.assertEqual({k:getattr(cfg,k) for k in ORIGINAL_LOSSES},ORIGINAL_LOSSES)
        target=torch.randn(5,4096,generator=torch.Generator().manual_seed(2026))
        pred=(target*.5).requires_grad_()
        criterion=make_loss(cfg)
        out={'waveform_pred':pred,'waveform_target':target}
        losses=criterion(out)
        expected=(torch.log((target[:,:4000].std(-1,correction=0)+1e-6)/
                           (pred[:,:4000].std(-1,correction=0)+1e-6))).mean()
        torch.testing.assert_close(losses['amp'],expected)
        grad=torch.autograd.grad(losses['total'],pred,retain_graph=True)[0]
        ampgrad=torch.autograd.grad(losses['weighted_amp'],pred,retain_graph=True)[0]
        self.assertTrue(torch.isfinite(ampgrad).all() and ampgrad[:,:4000].abs().sum()>0)
        criterion.lambda_amp=0
        basegrad=torch.autograd.grad(criterion(out)['total'],pred)[0]
        torch.testing.assert_close(grad-basegrad,ampgrad,atol=1e-7,rtol=1e-3)
        self.assertEqual(grad[:,4000:].abs().sum().item(),0)
        changed=pred.detach().clone();changed[:,4000:]=1e5
        other=target.clone();other[:,4000:]=-1e5
        criterion.lambda_amp=.05
        mutated=criterion({'waveform_pred':changed,'waveform_target':other})
        for key in losses:torch.testing.assert_close(losses[key],mutated[key])
        self.assertEqual(criterion.lambda_phys,0.) # preserved original derive-limb rule

    def test_alignment_padding_antialias(self):
        full=np.sin(2*np.pi*3*np.arange(4000)/400).astype('float32')
        p=np.zeros((1,12,4096),dtype='float32')
        p[:,:,:4000]=full;p[:,:,4000:]=999
        out=join_windows(p)
        from scipy.signal import resample_poly
        expected=resample_poly(full,1,4)
        np.testing.assert_allclose(out[0,:,0],expected)
        self.assertEqual(out.shape,(1,1000,12))
        with self.assertRaises(ValueError): join_windows(p[:,:,:2000])
        p[:,:,:2000]=1;p[:,:,2000:4000]=2
        self.assertLess(join_windows(p)[0,100,0],join_windows(p)[0,800,0])

    def test_input_independence_preprocessing(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(1,1000,12)).astype('float32')
        self.assertEqual(assert_invariant(lext_inputs,x),0.)
        raw=rng.normal(size=(12,5000))
        w=native_windows(raw)
        self.assertEqual(w.shape,(1,12,4000))
        from scipy.signal import butter,sosfiltfilt,resample_poly
        filtered=sosfiltfilt(butter(3,[.5,40],fs=500,btype="bandpass",output="sos"),raw)
        np.testing.assert_array_equal(w[0],resample_poly(filtered,4,5,axis=-1).astype("float32"))
        raw[[2,3,4,5,6,8,9,10,11]]=1000
        changed=native_windows(raw)
        np.testing.assert_array_equal(w[:,[0,1,7]],changed[:,[0,1,7]])

    def test_metrics_independent_standardization(self):
        rng=np.random.default_rng(2026);y=rng.normal(size=(3,1000,12))
        m=pair_metrics(y,3*y+20,True)
        np.testing.assert_allclose(m['pcc'],1,atol=1e-12)
        np.testing.assert_allclose(m['standardized_rmse'],0,atol=1e-12)
        np.testing.assert_allclose(m['amplitude_ratio'],3,atol=1e-12)
        self.assertGreater(m['mae'].mean(),10)
        bad=pair_metrics(np.zeros_like(y),y,True)
        self.assertTrue(np.isnan(bad['pcc']).all() and np.isnan(bad['prd']).all())
        with self.assertRaises(ValueError):pair_metrics(y,y[:2])

    def test_paired_bootstrap_identity(self):
        y=np.random.default_rng(0).normal(size=(4,1000,12));p=y+.2
        records=pd.DataFrame({'ecg_id':[1,2,3,4],'patient_id':[1,1,2,3]})
        a=metric_frame(records,y,p,'ECG Dual','A_MORPHOLOGY')
        b=metric_frame(records,y,p,'LeXT-Net','A_MORPHOLOGY')
        ci=bootstrap(pd.concat([a,b]),n=50)
        diff=ci[ci.model=='ECG Dual - LeXT-Net']
        np.testing.assert_allclose(diff[['estimate','ci95_low','ci95_high']],0,atol=1e-12)

    def test_strict_student_prefix_and_wrong_part(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__();self.encoder=torch.nn.Linear(3,2);self.decoder=torch.nn.Linear(2,3)
        m=Tiny();state={'module.student.'+k:v for k,v in m.state_dict().items()}
        load_student(m,{'model':state})
        state.pop(next(iter(state)))
        with self.assertRaises(ValueError):load_student(m,{'model':state})
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'part17.pt'
            torch.save({'model':{'student.encoder.x':torch.zeros(1),'student.decoder.x':torch.zeros(1)},
                'config':{'dataset_name':'code15','sampling_rate':400,'signal_length':4096,'num_leads':12,'dim':512,'experiment_name':'code15_part06'}},path)
            with self.assertRaisesRegex(ValueError,'wrong CODE part'):inspect_pretrained(path)

    def test_cache_key_contains_protocol(self):
        cfg=make_config({'manifest_hash':'test'})
        spec=cache_spec(cfg,'inner_train')
        for key in ('dataset_version','fold','split','manifest_hash','sampling_rate','filter','window_length'):
            self.assertIn(key,spec)

if __name__=='__main__':unittest.main()
