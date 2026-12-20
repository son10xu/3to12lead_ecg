import math
import contextlib
import io
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.amplitude import CenteredRMSAmplitudeLoss, LogStdAmplitudeLoss
from finetune.amplitude_metrics import amplitude_metrics, cluster_summary
from finetune.loss import ECGFinetuneLoss
from finetune.evaluator import FinetuneEvaluator
from model.encoder.torch_stft import ECGSTFT
from finetune.config import FinetuneConfig
from finetune.bima_protocol import ProtocolEvaluator


class AmplitudeLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.target = torch.randn(9, 400)
        self.mask = torch.ones(1, 12, dtype=torch.bool)
        self.mask[:, [0, 1, 7]] = False

    def output(self, pred, target=None):
        return {'waveform_pred': pred, 'waveform_target': self.target if target is None else target,
                'model_mask': self.mask, 'eval_mask': self.mask}

    def test_scale_and_gradient(self):
        pred = (.5 * self.target).requires_grad_()
        loss = CenteredRMSAmplitudeLoss()(pred, self.target)
        self.assertAlmostEqual(loss.item(), math.log(2), places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(pred.grad.abs().sum().item(), 0)
        self.assertLess((pred.grad * self.target).sum().item(), 0)  # descent increases gain

    def test_flat_amp_precision_and_nonfinite(self):
        for dtype in (torch.float32, torch.float16):
            pred = torch.zeros(2, 100, dtype=dtype, requires_grad=True)
            loss = CenteredRMSAmplitudeLoss()(pred, torch.zeros_like(pred))
            self.assertEqual(loss.dtype, torch.float32)
            self.assertEqual(loss.item(), 0)
            loss.backward()
            self.assertTrue(torch.isfinite(pred.grad).all())
        with torch.autocast('cpu', dtype=torch.bfloat16):
            pred = (.4 * self.target).requires_grad_()
            loss = CenteredRMSAmplitudeLoss()(pred, self.target)
        loss.backward()
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(pred.grad).all())
        with self.assertRaises(ValueError):
            CenteredRMSAmplitudeLoss()(torch.full((1, 20), float('nan')), torch.ones(1, 20))

    def test_original_loss_exact_arithmetic_and_gradient(self):
        pred = (.8 * self.target).requires_grad_()
        criterion = ECGFinetuneLoss(valid_start=10, valid_length=300)
        actual = criterion(self.output(pred))['total']
        p, t = pred[:, 10:310], self.target[:, 10:310]
        expected = (2 * criterion.time_loss(p,t) + .5 * criterion.peak_loss(p,t) +
                    25 * criterion.freq_loss(p,t) + 5 * criterion.diff_loss(p,t) +
                    .5 * criterion.mse_loss(p,t) + p.new_zeros(()))
        self.assertTrue(torch.equal(actual, expected))
        a = torch.autograd.grad(actual, pred, retain_graph=True)[0]
        b = torch.autograd.grad(expected, pred)[0]
        self.assertTrue(torch.equal(a, b))

    def test_amplitude_config_roundtrip(self):
        cfg = FinetuneConfig.from_dict({'lambda_amp': .05, 'amp_eps': 1e-5})
        cfg.validate()
        self.assertEqual(FinetuneConfig.from_dict(cfg.to_dict()).lambda_amp, .05)
        self.assertEqual(FinetuneConfig.from_dict({}).lambda_amp, 0)
        for key, value in [('lambda_amp', -1), ('lambda_amp', float('nan')),
                           ('amp_eps', 0), ('amp_eps', float('inf'))]:
            with self.assertRaises(ValueError):
                FinetuneConfig.from_dict({key: value}).validate()

    def test_log_std_formula_and_gradient(self):
        for gain in (.5, 1., 2., -1.):
            pred = (gain * self.target + 3).requires_grad_()
            loss = LogStdAmplitudeLoss()(pred, self.target)
            expected = torch.log((pred.std(-1, correction=0) + 1e-6) /
                                 (self.target.std(-1, correction=0) + 1e-6)).abs().mean()
            torch.testing.assert_close(loss, expected)
            loss.backward()
            self.assertTrue(torch.isfinite(pred.grad).all())
            if gain == .5:
                self.assertLess((pred.grad * self.target).sum().item(), 0)
            if gain == 2.:
                self.assertGreater((pred.grad * self.target).sum().item(), 0)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            pred = torch.zeros(2, 100, dtype=dtype, requires_grad=True)
            for target in (torch.zeros_like(pred), torch.ones_like(pred),
                           torch.linspace(-1, 1, 100).repeat(2, 1)):
                loss = LogStdAmplitudeLoss()(pred, target)
                loss.backward()
                self.assertEqual(loss.dtype, torch.float32)
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(pred.grad).all())

    def test_amp_integration_and_padding(self):
        pred = (.5 * self.target).requires_grad_()
        base = ECGFinetuneLoss(valid_start=10, valid_length=300)(self.output(pred))
        criterion = ECGFinetuneLoss(valid_start=10, valid_length=300, lambda_amp=.05)
        losses = criterion(self.output(pred))
        expected = LogStdAmplitudeLoss()(pred[:, 10:310], self.target[:, 10:310])
        torch.testing.assert_close(losses['amp'], expected)
        torch.testing.assert_close(losses['total'], base['total'] + .05 * expected)
        losses['weighted_amp'].backward()
        self.assertFalse(pred.grad[:, :10].any())
        self.assertFalse(pred.grad[:, 310:].any())
        self.assertTrue(torch.isfinite(pred.grad).all())
        changed = pred.detach().clone()
        changed[:, :10] = 100
        changed[:, 310:] = -100
        torch.testing.assert_close(criterion(self.output(changed))['amp'], expected)

    def test_original_loss_valid_samples_only(self):
        pred = (.5 * self.target).requires_grad_()
        criterion = ECGFinetuneLoss(valid_start=10, valid_length=300)
        loss = criterion(self.output(pred))['total']
        loss.backward()
        self.assertFalse(pred.grad[:, :10].any())
        self.assertFalse(pred.grad[:, 310:].any())
        self.assertGreater(pred.grad[4:, 10:310].abs().sum().item(), 0)
        changed = pred.detach().clone()
        changed[:, :10] = 100
        changed[:, 310:] = -100
        self.assertTrue(torch.equal(criterion(self.output(changed))['total'], loss))


class MetricTests(unittest.TestCase):
    def setUp(self):
        t = np.sin(np.arange(2000) * 2 * np.pi / 100).astype(np.float32)
        self.t = np.tile(t, (2, 12, 1))

    def test_old_metrics_and_known_ratios(self):
        p = .5 * self.t
        metrics = amplitude_metrics(p, self.t)
        legacy = FinetuneEvaluator.compute_metrics(torch.from_numpy(p), torch.from_numpy(self.t))
        for key in legacy:
            np.testing.assert_array_equal(metrics[key], legacy[key].numpy())
        for key in ['amplitude_ratio', 'std_ratio', 'rms_ratio', 'peak_to_peak_ratio']:
            np.testing.assert_allclose(metrics[key], .5, atol=1e-6)
        np.testing.assert_allclose(metrics['pearson'], 1, atol=1e-6)
        np.testing.assert_allclose(metrics['snr_db'], 20 * np.log10(2), atol=1e-6)
        np.testing.assert_allclose(metrics['prd'], 50, atol=1e-5)
        np.testing.assert_allclose(metrics['standardized_rmse'], .5, atol=1e-6)
        np.testing.assert_allclose(metrics['amplitude_ratio_below_one'], 1)

    def test_padding_and_dc_bias(self):
        p = .5 * self.t + 2
        baseline = amplitude_metrics(p, self.t)
        pp = np.pad(p, ((0,0),(0,0),(0,2096)), constant_values=999)
        tt = np.pad(self.t, ((0,0),(0,0),(0,2096)), constant_values=-999)
        padded = amplitude_metrics(pp, tt)
        for key in baseline:
            np.testing.assert_array_equal(baseline[key], padded[key])
        np.testing.assert_allclose(baseline['std_ratio'], .5, atol=1e-6)
        np.testing.assert_allclose(baseline['mean_amplitude_bias'], 2, atol=1e-6)
        self.assertTrue((baseline['rms_ratio'] > 1).all())
        with self.assertRaises(ValueError):
            amplitude_metrics(p, self.t, valid_start=-1)

    def test_flat_and_perfect(self):
        flat = amplitude_metrics(np.zeros_like(self.t), np.zeros_like(self.t))
        self.assertTrue(np.isnan(flat['amplitude_ratio']).all())
        perfect = amplitude_metrics(self.t, self.t)
        self.assertTrue(np.isposinf(perfect['snr_db']).all())
        summary = cluster_summary(perfect, ['a','b'], bootstrap=5)
        self.assertEqual(summary['snr_db']['positive_infinite_pairs'], 24)
        self.assertIsNone(summary['snr_db']['value'])

    def test_cluster_ci_does_not_resample_individual_windows(self):
        # One ECG -> CI deliberately undefined, even with many windows/leads.
        metrics = amplitude_metrics(.5*self.t, self.t)
        summary = cluster_summary(metrics, ['same','same'], bootstrap=20)
        self.assertIsNone(summary['amplitude_ratio']['ci95'])
        a = cluster_summary(metrics, ['a','b'], bootstrap=20, seed=42)
        b = cluster_summary(metrics, ['a','b'], bootstrap=20, seed=42)
        self.assertEqual(a, b)
        self.assertEqual(a['amplitude_ratio']['ci95'], [.5,.5])

    def test_stft_linear_amplitude_not_zscore(self):
        stft = ECGSTFT()
        x = torch.from_numpy(self.t[:1,:1])
        torch.testing.assert_close(stft(2*x), 2*stft(x))

    def test_protocol_evaluator_preserves_legacy_and_adds_physical_metrics(self):
        import pandas as pd
        from torch.utils.data import Dataset, DataLoader

        class Samples(Dataset):
            manifest = pd.DataFrame({'ecg_id': [1, 2], 'window': [0, 1]})
            def __len__(self):
                return 2
            def __getitem__(self, i):
                t = torch.sin(torch.arange(2000) * 2 * torch.pi / 100)
                return torch.nn.functional.pad(t.repeat(12, 1), (0, 2096))

        class ScaledModel(torch.nn.Module):
            def reconstruct(self, x):
                p = .8 * x
                p[:, [0, 1, 7]] = x[:, [0, 1, 7]]
                return p, None

        cfg = FinetuneConfig(valid_length=2000, device='cpu', precision='fp32')
        model = ScaledModel().train()
        console = io.StringIO()
        with contextlib.redirect_stdout(console):
            result = ProtocolEvaluator(cfg, DataLoader(Samples(), batch_size=2)).evaluate(model)
        self.assertTrue(model.training)
        self.assertAlmostEqual(result['precordial_5']['pearson'], 1, places=6)
        self.assertAlmostEqual(result['precordial_5']['rmse'], .2, places=6)
        for group in ('precordial_5', 'all_9_missing'):
            self.assertAlmostEqual(result[group]['amplitude_ratio'], .8, places=6)
            self.assertAlmostEqual(result[group]['prd'], 20, places=4)
        for lead, metrics in result['per_lead'].items():
            self.assertAlmostEqual(metrics['amplitude_ratio'], .8, places=6, msg=lead)
            self.assertAlmostEqual(metrics['prd'], 20, places=4, msg=lead)
        self.assertAlmostEqual(result['all_12_leads']['amplitude_ratio'], .85, places=6)
        self.assertAlmostEqual(result['all_12_leads']['prd'], 15, places=4)
        avr_line = next(line for line in console.getvalue().splitlines() if line.startswith('aVR '))
        self.assertIn('Amp: 0.800000', avr_line)
        self.assertIn('20.00%', avr_line)
        self.assertNotIn('N/A', avr_line)
        raw = result['raw_metrics']['precordial_5']
        self.assertAlmostEqual(raw['amplitude_ratio']['value'], .8, places=6)
        self.assertAlmostEqual(raw['rmse']['value'], .2 / math.sqrt(2), places=6)


if __name__ == '__main__':
    unittest.main()
