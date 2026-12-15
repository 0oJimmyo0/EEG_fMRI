import unittest

import numpy as np

from acmmm.qa.mm3a_alignment import (
    fit_standardizer,
    reduced_rank_ridge_scores,
    regularized_cca_scores,
    ridge_scores,
    score_directions,
    transform_standardizer,
)


class MM3AAlignmentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261215)
        latent = rng.normal(size=(12, 5))
        self.x = latent @ rng.normal(size=(5, 9)) + 2.0
        self.y = latent @ rng.normal(size=(5, 7)) - 1.0
        self.train = slice(0, 8)
        self.evaluate = slice(8, 12)

    def test_standardizer_uses_only_training_rows_and_drops_train_constants(self):
        train = np.column_stack([self.x[self.train], np.ones(8)])
        fitted = fit_standardizer(train)
        transformed = transform_standardizer(np.column_stack([self.x[self.evaluate], np.full(4, 999.0)]), fitted)
        self.assertEqual(transformed.shape, (4, 9))
        np.testing.assert_allclose(fitted[0], train[:, :9].mean(axis=0))
        self.assertFalse(np.any(fitted[2][-1:]))

    def test_fixed_ridge_returns_two_independent_direction_matrices(self):
        xy, yx = ridge_scores(self.x[self.train], self.y[self.train], self.x[self.evaluate], self.y[self.evaluate])
        self.assertEqual(xy.shape, (4, 4))
        self.assertEqual(yx.shape, (4, 4))
        self.assertTrue(np.isfinite(xy).all() and np.isfinite(yx).all())

    def test_reduced_rank_ridge_is_finite_and_fixed(self):
        xy, yx = reduced_rank_ridge_scores(self.x[self.train], self.y[self.train], self.x[self.evaluate], self.y[self.evaluate])
        self.assertEqual(xy.shape, (4, 4))
        self.assertTrue(np.isfinite(xy).all() and np.isfinite(yx).all())

    def test_regularized_cca_is_finite_under_high_dimensional_small_sample(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(8, 120))
        shared = x[:, :5] @ rng.normal(size=(5, 80))
        y = shared + 0.05 * rng.normal(size=(8, 80))
        ex = rng.normal(size=(5, 120))
        ey = ex[:, :5] @ rng.normal(size=(5, 80)) + 0.05 * rng.normal(size=(5, 80))
        xy, yx = regularized_cca_scores(x, y, ex, ey)
        self.assertEqual(xy.shape, (5, 5))
        self.assertTrue(np.isfinite(xy).all() and np.isfinite(yx).all())

    def test_directional_mrr_uses_each_fitted_direction(self):
        xy = np.eye(4)
        yx = np.fliplr(np.eye(4))
        result = score_directions(xy, yx)
        self.assertEqual(result["query_to_gallery_mrr"], 1.0)
        self.assertLess(result["gallery_to_query_mrr"], 1.0)
        self.assertEqual(len(result["query_to_gallery_reciprocal_ranks"]), 4)

    def test_invalid_inputs_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            ridge_scores(self.x[self.train], self.y[self.train], self.x[self.evaluate], np.full_like(self.y[self.evaluate], np.nan))
        with self.assertRaisesRegex(ValueError, "zero-norm"):
            from acmmm.qa.mm3a_alignment import cosine_score_matrix
            cosine_score_matrix(np.zeros((2, 3)), np.ones((2, 3)))


if __name__ == "__main__":
    unittest.main()
