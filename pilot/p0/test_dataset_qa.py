import unittest

import numpy as np

from dataset_qa import eeg_quality, target_quality


class QATests(unittest.TestCase):
    def test_basic_eeg_qc_on_finite_uvolt_data(self):
        rng = np.random.default_rng(7)
        signal = rng.normal(size=(26, 4000)).astype(np.float32)
        result = eeg_quality(signal)
        self.assertEqual(result["flat_one_second_channel_fraction"], 0.)
        self.assertEqual(set(result["log10_band_power_by_channel"]),
                         {"0.5-4Hz", "4-8Hz", "8-13Hz", "13-30Hz", "30-45Hz"})

    def test_nonfinite_and_roi_axis_rejected(self):
        signal = np.ones((26, 4000), dtype=np.float32)
        signal[0, 0] = np.nan
        with self.assertRaises(ValueError):
            eeg_quality(signal)
        with self.assertRaises(ValueError):
            target_quality(np.zeros((10, 63)))

    def test_target_summary_counts_constant_rois(self):
        target = np.arange(20 * 64, dtype=np.float32).reshape(20, 64)
        target[:, 3] = 1.
        result = target_quality(target)
        self.assertEqual(result["shape"], [20, 64])
        self.assertEqual(result["constant_or_near_constant_roi_count"], 1)


if __name__ == "__main__":
    unittest.main()
