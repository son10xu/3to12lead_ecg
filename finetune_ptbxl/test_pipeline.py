"""Small integration checks, including loading the real pretrained checkpoint."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import ClassificationDataset
from .metrics import classification_metrics
from .model import from_pretrained, load_classifier


class PipelineTests(unittest.TestCase):
    def test_labels_and_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame({'ecg_id': [1, 2, 3, 4], 'patient_id': [1, 2, 3, 4],
                          'strat_fold': [1, 9, 10, 1],
                          'scp_codes': ["{'N': 0, 'M': 100}", "{'N': 100}",
                                        "{'M': 100}", "{'OTHER': 100}"]}).to_csv(root / 'ptbxl_database.csv', index=False)
            pd.DataFrame({'diagnostic': [1, 1], 'diagnostic_class': ['NORM', 'MI']},
                         index=['N', 'M']).to_csv(root / 'scp_statements.csv')
            train = ClassificationDataset(root, 'train')
            self.assertEqual(len(train), 1)
            np.testing.assert_array_equal(train.targets[0], [1, 1, 0, 0, 0])
            self.assertEqual(ClassificationDataset(root, 'val').df.ecg_id.tolist(), [2])
            self.assertEqual(ClassificationDataset(root, 'test').df.ecg_id.tolist(), [3])

    def test_metrics_missing_classes(self):
        y = np.array([[0, 0, 0, 0, 0], [1, 0, 0, 0, 0]])
        metrics = classification_metrics(y, y * .8 + .1)
        self.assertEqual(metrics['macro_auroc'], 1.0)
        self.assertIsNone(metrics['per_class']['MI']['auroc'])

    def test_real_checkpoint_gradient_and_reload(self):
        torch.set_num_threads(2)
        model = from_pretrained('checkpoints/code15_full_ddp/best.pt', leads=['I', 'II', 'V2'])
        model.freeze_encoder(True)
        model.train()
        self.assertFalse(model.encoder.training)
        x = torch.randn(1, 12, 4096)
        y = torch.tensor([[1., 0., 1., 0., 0.]])
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (1, 5))
        torch.nn.functional.binary_cross_entropy_with_logits(logits, y).backward()
        self.assertIsNotNone(model.head[-1].weight.grad)
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))
        model.zero_grad(set_to_none=True)
        model.freeze_encoder(False)
        model.train()
        torch.nn.functional.binary_cross_entropy_with_logits(model(x), y).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters()))
        model.eval()
        with torch.no_grad():
            expected = model(x)
            changed = x.clone()
            changed[:, [2, 3, 4, 5, 6, 8, 9, 10, 11]] += 100
            torch.testing.assert_close(model(changed), expected)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            torch.save({'encoder_config': model.encoder_config, 'leads': model.leads,
                        'dropout': .2, 'model': model.state_dict()}, path)
            restored, _ = load_classifier(path)
            with torch.no_grad():
                torch.testing.assert_close(restored(x), expected)


if __name__ == '__main__':
    unittest.main()
