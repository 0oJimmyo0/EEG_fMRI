import unittest

import numpy as np
from scipy.linalg import logm
from sklearn.covariance import LedoitWolf
from scipy.signal import welch

from pilot.icml_privileged.s2.s2d_isruc_classical import BANDS, band_power, log_covariance
from pilot.icml_privileged.s2.s2d_isruc_fit import _expected_feature_shape


class ISRUCConventionalFeatureTests(unittest.TestCase):
    def test_fit_shapes_are_fixed_by_role_and_readout(self):
        self.assertEqual(_expected_feature_shape("train", "pretrained"), (60340, 1200))
        self.assertEqual(_expected_feature_shape("val", "band_power"), (14760, 30))
        self.assertEqual(_expected_feature_shape("val", "labels"), (14760,))
        with self.assertRaises(ValueError):
            _expected_feature_shape("test", "pretrained")
        with self.assertRaises(ValueError):
            _expected_feature_shape("train", "eog")

    def test_log_covariance_matches_independent_scipy_matrix_log(self):
        rng = np.random.default_rng(20261214)
        epoch = rng.normal(size=(6, 6000))
        epoch[1] += 0.3 * epoch[0]
        observed = log_covariance(epoch)
        covariance = LedoitWolf().fit(epoch.T).covariance_
        reference = np.real(logm(covariance))[np.triu_indices(6)]
        np.testing.assert_allclose(observed, reference, rtol=1e-8, atol=1e-8)
        self.assertEqual(observed.shape, (21,))

    def test_bandpower_matches_independent_fixed_welch_reference(self):
        rng = np.random.default_rng(19)
        epoch = rng.normal(size=(6, 6000))
        observed = band_power(epoch)
        f, pxx = welch(epoch, fs=200.0, nperseg=1000, noverlap=500,
                        detrend="constant", scaling="density", axis=-1)
        reference = np.concatenate([
            np.log10(np.maximum(
                np.trapezoid(pxx[:, (f >= lo) & (f <= hi)], f[(f >= lo) & (f <= hi)], axis=-1),
                1e-12,
            ))
            for lo, hi in BANDS
        ])
        np.testing.assert_allclose(observed, reference, rtol=0, atol=0)
        self.assertEqual(observed.shape, (30,))

    def test_zero_power_uses_sealed_log_floor(self):
        result = band_power(np.zeros((6, 6000)))
        np.testing.assert_array_equal(result, np.full((30,), -12.0))

    def test_covariance_rejects_wrong_shape_and_nonfinite_input(self):
        with self.assertRaisesRegex(ValueError, "expected finite"):
            log_covariance(np.zeros((6, 5999)))
        bad = np.zeros((6, 6000)); bad[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "expected finite"):
            log_covariance(bad)


if __name__ == "__main__":
    unittest.main()
