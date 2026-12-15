import unittest

import numpy as np
import torch

from pilot.icml_privileged.s2.s2d_isruc_features import (
    S2DFeatureError,
    bandpower_features,
    covariance_features,
    epoch_to_cbramod_input,
    expected_cache_bytes,
    pool_sleep_tokens,
)


class ISRUCFeatureTests(unittest.TestCase):
    def test_official_cache_division_occurs_exactly_once(self):
        raw = np.full((6, 6000), 200.0, dtype=np.float64)
        result = epoch_to_cbramod_input(raw)
        self.assertEqual(result.shape, (6, 30, 200))
        np.testing.assert_array_equal(result, np.full((6, 30, 200), 2.0, np.float32))

    def test_pool_preserves_six_ordered_five_second_bins(self):
        values = torch.empty((1, 6, 30, 200))
        for patch in range(30):
            values[:, :, patch, :] = float(patch)
        pooled = pool_sleep_tokens(values)
        self.assertEqual(tuple(pooled.shape), (1, 1200))
        means = pooled.reshape(1, 6, 200)[0, :, 0].numpy()
        np.testing.assert_allclose(means, [2, 7, 12, 17, 22, 27])

    def test_pool_fails_closed_on_wrong_token_axes(self):
        with self.assertRaises(S2DFeatureError):
            pool_sleep_tokens(torch.zeros(2, 6, 20, 200))

    def test_handcrafted_features_are_finite_and_dimensioned(self):
        rng = np.random.default_rng(22)
        time = np.arange(6000, dtype=np.float64) / 200
        epoch = np.stack([np.sin(2 * np.pi * (2 + i) * time) + .05 * rng.normal(size=6000)
                          for i in range(6)]).astype(np.float32).reshape(6, 30, 200)
        bp = bandpower_features(epoch)
        cov = covariance_features(epoch)
        self.assertEqual(bp.shape, (30,))
        self.assertEqual(cov.shape, (21,))
        self.assertTrue(np.isfinite(bp).all())
        self.assertTrue(np.isfinite(cov).all())

    def test_cache_size_estimate_is_exact_for_fixed_arrays(self):
        self.assertEqual(expected_cache_bytes(1), 9_940)
        self.assertEqual(expected_cache_bytes(0), 0)
        with self.assertRaises(S2DFeatureError):
            expected_cache_bytes(-1)


if __name__ == "__main__":
    unittest.main()
