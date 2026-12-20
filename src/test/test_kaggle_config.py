"""Exercise the actual notebook config cell with small synthetic checkpoints."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.config import FinetuneConfig


class KaggleConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        notebook = Path(__file__).resolve().parents[2] / 'notebooks/Kaggle_Finetune_3to12_DDP2_Drive.ipynb'
        cells = json.loads(notebook.read_text())['cells']
        self.code = next(''.join(c['source']) for c in cells
                         if c['cell_type'] == 'code' and 'BASE_LOSSES =' in ''.join(c['source']))
        self.saved = FinetuneConfig(valid_length=2000, batch_size=2, grad_accum_steps=2,
                                   lambda_time=1., lambda_peak=5., lambda_freq=.1,
                                   lambda_diff=5., lambda_mse=2.).to_dict()

    def run_config(self, mode='continue_finetuned', resume=False, epoch=3, amp=.05):
        checkpoint = self.root / 'input.pt'
        torch.save({'model': {'encoder.example': torch.zeros(1)},
                    'config': self.saved, 'epoch': epoch}, checkpoint)
        scope = dict(Path=Path, torch=torch, json=json, RUN_MODE=mode, CHECKPOINT=checkpoint,
                     RESUME_CHECKPOINT=str(checkpoint) if resume else '',
                     EPOCHS=6 if resume else 3, BATCH_PER_GPU=2, GRAD_ACCUM=2,
                     LAMBDA_AMP=amp, AMP_EPS=1e-6, EXPERIMENT='test', DATA_ROOT=self.root,
                     PROTOCOL_CACHE=str(self.root / 'cache'), OUTPUT_ROOT=str(self.root / 'runs'),
                     RUN_FINAL_TEST=False, SPLITS={}, COMMIT='test', SOURCE_HASHES={}, NUM_GPUS=2)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(self.code, 'notebook_config', 'exec'), scope)
        return scope

    def test_continuation_preserves_nonbaseline_losses(self):
        scope = self.run_config()
        cfg = scope['cfg']
        for key in scope['ORIGINAL_LOSSES']:
            self.assertEqual(getattr(cfg, key), self.saved[key])
        self.assertEqual(cfg.lambda_amp, .05)
        self.assertFalse(cfg.resume)
        metadata = json.loads((cfg.output_dir / 'environment.json').read_text())
        self.assertEqual(metadata['original_losses'], scope['BASE_LOSSES'])
        self.assertEqual(metadata['checkpoint_loss_config']['lambda_freq'], .1)

    def test_resume_preserves_losses_and_checks_amplitude(self):
        self.saved['lambda_amp'] = .05
        scope = self.run_config(resume=True)
        self.assertTrue(scope['cfg'].resume)
        self.assertEqual(scope['cfg'].lambda_peak, 5.)
        with self.assertRaisesRegex(AssertionError, 'lambda_amp'):
            self.run_config(resume=True, amp=.1)

    def test_audited_epoch9_still_requires_baseline(self):
        with self.assertRaisesRegex(AssertionError, 'baseline Epoch9'):
            self.run_config(mode='continue_epoch9', epoch=9)

    def test_missing_legacy_field_uses_explicit_default(self):
        del self.saved['lambda_phys']
        scope = self.run_config()
        self.assertEqual(scope['defaulted_loss_fields'], ['lambda_phys'])
        self.assertEqual(scope['cfg'].lambda_phys, .5)


if __name__ == '__main__':
    unittest.main()
