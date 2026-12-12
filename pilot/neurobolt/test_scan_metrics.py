import unittest
import numpy as np
from scan_metrics import ScanAccumulator


def metric(pred, truth, metrics, is_binary):
    assert metrics == ['mse', 'corr'] and is_binary
    return {'mse': np.mean((pred - truth)**2), 'corr': np.corrcoef(pred[:, 0], truth[:, 0])[0, 1]}


class ScanMetricsTest(unittest.TestCase):
    def test_unequal_scans_participant_weighting_and_last_batch(self):
        a = ScanAccumulator()
        for scan, length, sign in [('a-1', 205, 1), ('a-2', 31, 1), ('b-1', 70, -1)]:
            x = np.arange(length, dtype=float)[:, None]
            for start in range(0, length, 64):
                a.add(scan, sign*x[start:start+64], x[start:start+64])
        out = a.summarize(metric)
        self.assertAlmostEqual(out['scan_macro']['corr'], 1/3)
        self.assertAlmostEqual(out['participant_macro']['corr'], 0)
        self.assertAlmostEqual(out['per_scan']['b-1']['mse'], np.mean((2*np.arange(70))**2))

    def test_invalid_shapes_rejected(self):
        with self.assertRaises(ValueError):
            ScanAccumulator().add('a-1', np.zeros((5, 1)), np.zeros((4, 1)))


if __name__ == '__main__':
    unittest.main()
