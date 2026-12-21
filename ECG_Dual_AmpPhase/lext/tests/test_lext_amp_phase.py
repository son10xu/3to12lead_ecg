import os
import unittest
import torch
from ecg_comparison.dual import import_dual,make_model,make_config,make_loss,load_student
import_dual(os.environ["ECG_DUAL_ROOT"])
from finetune.amp_phase import spectral_terms


class BranchTests(unittest.TestCase):
    def test_phase_wrap_and_silence(self):
        def phasor(angle):
            a = torch.deg2rad(torch.tensor(float(angle)))
            return torch.stack([a.cos(),a.sin()]).reshape(1,2,1,1)
        x = phasor(179)
        self.assertLess(spectral_terms(x,phasor(-179))[1].item(),.001)
        self.assertAlmostEqual(spectral_terms(x,-x)[1].item(),2.,places=5)
        self.assertEqual(spectral_terms(x,x*0)[1].item(),0.)

    def test_supervision(self):
        torch.manual_seed(2026)
        cfg = make_config({})
        model = make_model(cfg)
        weights = {'student.'+k:v for k,v in model.state_dict().items() if not k.startswith('aux.')}
        load_student(model,{'model':weights})
        criterion = make_loss(cfg)
        x = torch.randn(1,12,4096)*.1
        x[:,:,4000:] = 0
        model.train()
        model.set_encoder_frozen(True)
        out = model(x)
        self.assertEqual(out['log_stats'].shape,(5,3))
        self.assertEqual(out['spectrum'].shape,(5,2,129,101))
        criterion(out)['total'].backward()
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.aux.parameters()))
        model.zero_grad(set_to_none=True)
        model.set_encoder_frozen(False)
        losses = criterion(model(x))
        a = next(model.encoder.cnn1d.parameters())
        b = next(model.encoder.cnn2d.parameters())
        for name,branch,other in [('aux_amp',a,b),('aux_mag',b,a),('aux_phase',b,a)]:
            grad,unused = torch.autograd.grad(losses[name],(branch,other),allow_unused=True,retain_graph=True)
            self.assertIsNone(unused)
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum()>0)
        model.eval()
        with torch.inference_mode():
            output = model(x)
            self.assertNotIn('spectrum',output)
            self.assertNotIn('log_stats',output)
