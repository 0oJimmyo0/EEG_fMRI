import unittest

import numpy as np

from verify_results import independent_scan


class IndependentMetricTests(unittest.TestCase):
    def test_perfect_prediction_known_metrics(self):
        time = np.arange(12, dtype=float)
        target = np.stack([time * (i + 1) for i in range(64)], axis=1)
        result = independent_scan(target, target.copy(), target.mean(0))
        self.assertAlmostEqual(result["roi_r"], 1.)
        self.assertAlmostEqual(result["r2_eval"], 1.)
        self.assertAlmostEqual(result["r2_train"], 1.)
        self.assertAlmostEqual(result["mse"], 0.)
        self.assertAlmostEqual(result["edge_mse"], 0.)

    def test_constant_prediction_correlation_is_defined_as_zero(self):
        target = np.tile(np.arange(8, dtype=float)[:, None], (1, 64))
        prediction = np.broadcast_to(np.ones(64), target.shape)
        result = independent_scan(prediction, target, target.mean(0))
        self.assertEqual(result["roi_r"], 0.)
        self.assertEqual(result["constant_prediction_rois"], 64)


if __name__ == "__main__":
    unittest.main()
