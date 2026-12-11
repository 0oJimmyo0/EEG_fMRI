"""Synthetic regression checks for Stage D. No data or checkpoint access."""
import unittest

import numpy as np
from sklearn.linear_model import Ridge as SkRidge
from sklearn.preprocessing import StandardScaler

from extract import FS, HISTORY
from readouts import Ridge
from residual import splits
from tokens import REGION_PICKS, bins, pooling, waveforms


class StageDTests(unittest.TestCase):
    def test_primal_and_dual(self):
        rng = np.random.default_rng(20)
        for n, d in ((50, 8), (12, 21)):
            x, y = rng.normal(size=(n, d)), rng.normal(size=(n, 5))
            x[:, 0] = 2
            dev = rng.normal(size=(9, d))
            dev[:, 0] = 2
            weights = np.geomspace(.5, 2., d)
            model = Ridge(x, weights)
            scaler = StandardScaler().fit(x)
            for alpha in (1e-7, .02, 100.):
                reference = SkRidge(alpha=alpha * n).fit(scaler.transform(x) * weights, y)
                actual = model.prediction(model.project(dev), model.response(y), alpha)
                np.testing.assert_allclose(actual, reference.predict(scaler.transform(dev) * weights), atol=2e-8)

    def test_pooling_keeps_channel_and_time_order(self):
        data = np.arange(26 * HISTORY).reshape(1, 26, HISTORY, 1).astype(np.float32)
        pooled = pooling(bins(data))
        self.assertEqual(set(sum(REGION_PICKS, [])), set(range(26)))
        self.assertEqual(pooled["channels"].shape, (1, 26))
        self.assertEqual(pooled["regions_time"].shape, (1, 20))
        np.testing.assert_array_equal(pooled["channels"][0], np.arange(26) * HISTORY + 7.5)
        np.testing.assert_array_equal(pooled["regions_time"][0, :4],
                                      1.5 + np.arange(4) * 4 + np.mean(REGION_PICKS[0]) * HISTORY)

    def test_upstream_baseline_includes_trigger_sample(self):
        sample = HISTORY * FS
        e = np.zeros((1, sample + 1), np.float32)
        e[0, sample] = sample + 1
        ends = np.array([sample])
        self.assertTrue((waveforms(e, ends, "release") == 0.).all())
        self.assertTrue((waveforms(e, ends, "upstream") == -1.).all())

    def test_residual_folds_hold_out_all_runs(self):
        scans = ["a-1", "a-2", "b-1", "c-1", "c-2", "d-1"]
        folds = list(splits(scans))
        self.assertEqual(len(folds), 4)
        self.assertEqual(sorted(s for _, held in folds for s in held), sorted(scans))
        for train, held in folds:
            self.assertTrue({s[0] for s in train}.isdisjoint({s[0] for s in held}))
            for inner, val in splits(train):
                self.assertTrue(set(held).isdisjoint(inner + val))


if __name__ == "__main__":
    unittest.main(verbosity=2)
