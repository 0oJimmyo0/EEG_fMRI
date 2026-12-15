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
from acmmm.qa.mm3a_independent_verify import verify_diagnostics
from acmmm.qa.run_mm3a_diagnostics import run_diagnostics, validate_scoring_preflight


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

    def test_frozen_diagnostic_matrix_reports_c0_c5_and_both_lopo_folds(self):
        rng = np.random.default_rng(22)
        cache = {}
        for role, count in (("dev0", 8), ("dev1", 9)):
            cache[f"{role}_candidate_indices"] = np.arange(count)
            for name, dim in (("ROI_450_mean20", 6), ("SwiFT_pretrained_global288", 5), ("SwiFT_random_global288", 5)):
                cache[f"{role}_{name}"] = rng.normal(size=(count, dim))
            for scenario in ("C0", "C5"):
                for name, dim in (
                    ("log_band_power", 5),
                    ("log_covariance", 8),
                    ("log_band_power_plus_covariance", 13),
                    ("CBraMod_pretrained_centered", 7),
                    ("CBraMod_pretrained_multi42", 7),
                    ("CBraMod_random_centered", 7),
                    ("CBraMod_random_multi42", 7),
                ):
                    cache[f"{role}_{scenario}_{name}"] = rng.normal(size=(count, dim))
        result = run_diagnostics(cache)
        self.assertEqual(result["roles"], {"DEV-0": 8, "DEV-1": 9})
        self.assertEqual(len(result["d1_geometry"]), 2 * 2 * 7 * 3)
        self.assertEqual(len(result["d2_temporal_geometry"]), 2 * 2 * 2)
        self.assertEqual(len(result["d2_ridge_view_comparison"]), 2 * 2 * 2 * 2)
        self.assertEqual(len(result["d3_conventional_alignment"]), 2 * 2 * 3 * 2 * 3)
        self.assertTrue(all(row["selection_on_evaluation_role"] is False for row in result["d3_conventional_alignment"]))
        self.assertFalse(result["reserved_roles_accessed"])
        self.assertFalse(result["population_inference"])
        audit = verify_diagnostics(cache, result)
        self.assertEqual(audit["status"], "PASS_INDEPENDENT_NUMERICAL_REPLAY")
        self.assertGreater(audit["numeric_check_count"], 1000)
        self.assertLessEqual(audit["maximum_absolute_difference"], 1e-9)

    def test_scoring_preflight_binds_receipt_inputs_and_denials(self):
        receipt = {
            "status": "PRELAUNCH_MM3A_D1_D3_AUTHORIZED",
            "feature_cache_sha256": "cache",
            "feature_cache_receipt_sha256": "cache-receipt",
            "protocol_freeze_sha256": "protocol",
            "scope_receipt_sha256": "scope",
            "repository_revision": "commit",
            "reserved_roles_access": "DENIED",
            "locked_data_access": "DENIED",
            "scientific_scoring_authorized": True,
            "training_authorized": False,
        }
        validate_scoring_preflight(
            receipt,
            supplied_receipt_sha256="receipt",
            actual_receipt_sha256="receipt",
            cache_sha256="cache",
            cache_receipt_sha256="cache-receipt",
            protocol_sha256="protocol",
            scope_sha256="scope",
            repository_revision="commit",
            worktree_clean=True,
        )
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            validate_scoring_preflight(
                receipt,
                supplied_receipt_sha256="receipt",
                actual_receipt_sha256="receipt",
                cache_sha256="wrong-cache",
                cache_receipt_sha256="cache-receipt",
                protocol_sha256="protocol",
                scope_sha256="scope",
                repository_revision="commit",
                worktree_clean=True,
            )
        with self.assertRaisesRegex(ValueError, "locked-data guard"):
            validate_scoring_preflight(
                {**receipt, "reserved_roles_access": "ALLOWED"},
                supplied_receipt_sha256="receipt",
                actual_receipt_sha256="receipt",
                cache_sha256="cache",
                cache_receipt_sha256="cache-receipt",
                protocol_sha256="protocol",
                scope_sha256="scope",
                repository_revision="commit",
                worktree_clean=True,
            )


if __name__ == "__main__":
    unittest.main()
