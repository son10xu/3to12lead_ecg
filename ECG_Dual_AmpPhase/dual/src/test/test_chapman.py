"""Checks for lead/unit handling, window boundaries, padding, and QC."""
import unittest

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from src.dataset.chapman import protocol_windows
from src.dataset.ptbxl_finetune import STANDARD_LEADS


class ChapmanPreprocessingTest(unittest.TestCase):
    def setUp(self):
        t = np.arange(5000) / 500
        self.signal = np.stack([(.1 + i / 100) * np.sin(2 * np.pi * (i + 2) * t)
                                for i in range(12)], axis=1)
        self.fields = dict(fs=500, sig_name=list(STANDARD_LEADS), units=['mV'] * 12)

    def test_protocol_and_padding(self):
        windows, excluded = protocol_windows(self.signal, self.fields)
        self.assertFalse(excluded)
        self.assertEqual([w for w, _ in windows], [0, 1])
        filtered = sosfiltfilt(butter(3, [.5, 40], btype='bandpass', fs=500, output='sos'),
                                 self.signal.T.astype(np.float32).astype(np.float64), axis=-1)
        for w, tensor in windows:
            expected = resample_poly(filtered[:, w * 2500:(w + 1) * 2500], 4, 5, axis=-1)
            np.testing.assert_array_equal(tensor[:, :2000], expected.astype(np.float16).astype(np.float32))
            self.assertEqual(tuple(tensor.shape), (12, 4096))
            self.assertFalse(tensor[:, 2000:].any())

    def test_units_and_lead_order(self):
        expected, _ = protocol_windows(self.signal, self.fields)
        fields = dict(fs=500, sig_name=list(STANDARD_LEADS)[::-1], units=['uV'] * 12)
        actual, _ = protocol_windows(self.signal[:, ::-1] * 1000, fields)
        for (_, a), (_, b) in zip(expected, actual):
            np.testing.assert_allclose(a, b, atol=2e-4)

    def test_qc_and_sample_rate(self):
        for signal in (self.signal[:100], np.full_like(self.signal, np.nan),
                       np.zeros_like(self.signal)):
            windows, excluded = protocol_windows(signal, self.fields)
            self.assertFalse(windows)
            self.assertTrue(excluded)
        with self.assertRaisesRegex(ValueError, '500 Hz'):
            protocol_windows(self.signal, {**self.fields, 'fs': 400})


if __name__ == '__main__':
    unittest.main()
