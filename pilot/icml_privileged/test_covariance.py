"""Synthetic tests for the preregistered log-Euclidean covariance feature."""

import unittest

import numpy as np
from scipy.linalg import logm
from sklearn.covariance import LedoitWolf

from covariance import (
    covariance_log_matrix,
    covariance_log_vector,
    extract_covariance_features,
)
from extract_covariance import validate_smoke_manifest


def numpy_ledoit_wolf_reference(samples):
    """Direct O(n p^2) reference for the Ledoit-Wolf shrinkage formula."""
    x = np.asarray(samples, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    n_samples, n_features = x.shape
    empirical = x.T @ x / n_samples
    mu = np.trace(empirical) / n_features
    delta = np.sum((empirical - mu * np.eye(n_features)) ** 2)
    beta = sum(
        np.sum((np.outer(row, row) - empirical) ** 2) for row in x
    ) / (n_samples**2)
    shrinkage = np.clip(beta / delta, 0.0, 1.0) if delta > 0 else 0.0
    return (1.0 - shrinkage) * empirical + shrinkage * mu * np.eye(n_features)


class CovarianceFeatureTests(unittest.TestCase):
    def test_smoke_manifest_requires_the_sealed_configuration_field(self):
        manifest = {"status": "passed", "configuration_sha256": "abc",
                    "feature_shape_per_scan": [567, 1404]}
        self.assertTrue(validate_smoke_manifest(manifest, "abc"))
        with self.assertRaises(ValueError):
            validate_smoke_manifest({"status": "passed", "config_sha256": "abc",
                                     "feature_shape": [567, 1404]}, "abc")

    def test_ledoit_wolf_matches_independent_numpy_formula(self):
        rng = np.random.default_rng(402)
        samples = rng.normal(size=(800, 26)) @ np.diag(np.linspace(0.5, 2.0, 26))
        expected = numpy_ledoit_wolf_reference(samples)
        actual = LedoitWolf(assume_centered=False).fit(samples).covariance_
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)

    def test_log_matrix_matches_scipy_reference(self):
        rng = np.random.default_rng(403)
        samples = rng.normal(size=(800, 26))
        actual = covariance_log_matrix(samples)
        covariance = LedoitWolf(assume_centered=False).fit(samples).covariance_
        expected = np.real_if_close(logm(covariance), tol=1000).real
        np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-10)
        np.testing.assert_allclose(actual, actual.T, rtol=0, atol=1e-12)

    def test_symmetric_vectorization_is_isometric_and_row_major(self):
        matrix = np.arange(26 * 26, dtype=np.float64).reshape(26, 26)
        matrix = (matrix + matrix.T) / 2
        vector = covariance_log_vector(matrix)
        self.assertEqual(vector.shape, (351,))
        np.testing.assert_allclose(np.dot(vector, vector), np.sum(matrix * matrix))
        np.testing.assert_allclose(vector[:4], [matrix[0, 0], np.sqrt(2) * matrix[0, 1],
                                                np.sqrt(2) * matrix[0, 2], np.sqrt(2) * matrix[0, 3]])

    def test_four_bin_features_preserve_chronological_order(self):
        rng = np.random.default_rng(404)
        segments = [rng.normal(scale=0.5 + i, size=(800, 26)) for i in range(4)]
        window = np.concatenate([x.T for x in segments], axis=1)
        features = extract_covariance_features(window)
        expected = np.concatenate([covariance_log_vector(covariance_log_matrix(x)) for x in segments])
        self.assertEqual(features.shape, (1404,))
        np.testing.assert_allclose(features, expected, rtol=0, atol=0)

    def test_channel_permutation_is_equivariant(self):
        rng = np.random.default_rng(405)
        samples = rng.normal(size=(800, 26))
        permutation = rng.permutation(26)
        expected = covariance_log_matrix(samples)[:, :]
        actual = covariance_log_matrix(samples[:, permutation])
        np.testing.assert_allclose(actual, expected[np.ix_(permutation, permutation)], rtol=1e-12, atol=1e-12)

    def test_constant_channel_is_floored_and_fully_constant_window_rejected(self):
        rng = np.random.default_rng(406)
        samples = rng.normal(size=(800, 26))
        samples[:, 7] = 3.0
        matrix = covariance_log_matrix(samples)
        self.assertTrue(np.isfinite(matrix).all())
        self.assertTrue(np.isfinite(covariance_log_vector(matrix)).all())
        with self.assertRaises(ValueError):
            covariance_log_matrix(np.ones((800, 26)))

    def test_invalid_dimensions_and_nonfinite_input_are_rejected(self):
        with self.assertRaises(ValueError):
            extract_covariance_features(np.zeros((26, 3199)))
        bad = np.zeros((800, 26))
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            covariance_log_matrix(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
