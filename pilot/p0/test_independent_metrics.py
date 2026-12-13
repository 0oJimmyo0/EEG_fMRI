import unittest

import numpy as np

from verify_results import (independent_scan, macro, matched_shift_scores,
                            participant_macro_mse, aggregate_control_rows,
                            static_fc_reference, static_fc_scores)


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

    def test_roi_temporal_variance_is_per_roi_not_flattened(self):
        t = np.arange(10, dtype=float)
        pred = np.stack([t, 3 * t + 4], axis=1)
        pred = np.pad(pred, ((0, 0), (0, 62)))
        target = pred.copy()
        result = independent_scan(pred, target, target.mean(0))
        self.assertEqual(len(result["prediction_roi_temporal_variance"]), 64)
        self.assertAlmostEqual(result["prediction_roi_temporal_variance"][1],
                               9 * result["prediction_roi_temporal_variance"][0])

    def test_nonwrapping_shift_uses_equal_sample_count_and_expected_alignment(self):
        time = np.arange(300, dtype=float)
        value = np.stack([np.sin(time / (i + 1)) for i in range(64)], axis=1)
        delayed_target = np.zeros_like(value)
        delayed_target[120:] = value[:-120]
        shifted = matched_shift_scores(value, delayed_target, 120)
        self.assertEqual(shifted["matched_frames"], 180)
        self.assertAlmostEqual(shifted["roi_r"], 1.)
        with self.assertRaises(ValueError):
            matched_shift_scores(value, value, 0)

    def test_static_training_fc_reference_is_mean_scanwise_connectivity(self):
        rng = np.random.default_rng(21)
        a = rng.normal(size=(40, 64))
        b = rng.normal(size=(40, 64))
        ref = static_fc_reference([a, b])
        self.assertEqual(ref.shape, (64, 64))
        score = static_fc_scores(a, a, ref)
        self.assertAlmostEqual(score["model_edge_mse"], 0.)

    def test_sklearn_fold_selection_uses_participant_macro_not_scan_weighting(self):
        rows = {"sub01-scan01": {"mse": 1.}, "sub01-scan02": {"mse": 3.},
                "sub02-scan01": {"mse": 5.}}
        aggregate, _ = macro(rows, tuple(rows))
        self.assertAlmostEqual(aggregate["participant_average"]["mse"], 3.5)
        self.assertAlmostEqual(participant_macro_mse(rows, tuple(rows)), 3.5)

    def test_control_summary_aggregates_without_scan_keys(self):
        rows = {"sub01-scan01": {"roi_r": .1}, "sub01-scan02": {"roi_r": .3},
                "sub02-scan01": {"roi_r": .5}}
        result = aggregate_control_rows(rows, tuple(rows), ("roi_r",))
        self.assertAlmostEqual(result["scan_average"]["roi_r"], .3)
        self.assertAlmostEqual(result["participant_average"]["roi_r"], .35)
        self.assertNotIn("scan_results", result)
        self.assertEqual(result["participant_count"], 2)


if __name__ == "__main__":
    unittest.main()
