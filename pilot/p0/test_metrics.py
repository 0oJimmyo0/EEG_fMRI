import unittest

import numpy as np

from metrics import aggregate, complete_scan


class MetricTests(unittest.TestCase):
    def test_perfect_prediction_has_known_values(self):
        t = np.arange(20, dtype=np.float64)[:, None]
        y = np.concatenate([np.sin(t / 3 + i) for i in range(64)], axis=1)
        row = complete_scan(y, y, y.mean(0))
        self.assertAlmostEqual(row["roi_r"], 1.)
        self.assertAlmostEqual(row["mse"], 0.)
        self.assertAlmostEqual(row["r2_eval"], 1.)
        self.assertAlmostEqual(row["r2_train"], 1.)

    def test_constant_roi_correlation_is_zero(self):
        y = np.tile(np.arange(10.)[:, None], (1, 64))
        y[:, 0] = 2.
        p = y.copy(); p[:, 1] += np.arange(10.)
        row = complete_scan(p, y, y.mean(0))
        self.assertEqual(row["constant_target_rois"], 1)
        self.assertEqual(row["roi_r"], 63 / 64)

    def test_participant_aggregation_weights_scans_within_person(self):
        rows = {
            "sub01-scan01": {"mse": 1.}, "sub01-scan02": {"mse": 3.},
            "sub02-scan01": {"mse": 5.},
        }
        result = aggregate(list(rows), rows)
        self.assertEqual(result["scan_average"]["mse"], 3.)
        self.assertEqual(result["participant_average"]["mse"], 3.5)


if __name__ == "__main__":
    unittest.main()
