"""Synthetic grouped ridge evaluation, including rejected participant leakage."""
import unittest
import numpy as np
from scaling_ridge import evaluate

class ScalingRidgeTest(unittest.TestCase):
    def test_selection_and_group_separation(self):
        rng = np.random.default_rng(91)
        fit = [f'p{i}-1' for i in range(4)]
        dev = ['q-1']
        features = {s: rng.normal(size=(30, 3)) for s in fit + dev}
        targets = {s: (features[s][:, :1] * 2 + .01 * rng.normal(size=(30, 1))) for s in fit + dev}
        folds = [([s for s in fit if s != held], [held]) for held in fit]
        result, pred = evaluate(features, targets, fit, dev, folds)
        self.assertGreater(result['mse']['average']['roi_r'], .99)
        self.assertEqual(pred['mse']['q-1'].shape, (30, 1))
        with self.assertRaises(ValueError):
            evaluate(features, targets, fit, ['p0-1'], folds)
        with self.assertRaises(ValueError):
            evaluate(features, targets, fit, dev, [(fit, [fit[0]])] * 4)
