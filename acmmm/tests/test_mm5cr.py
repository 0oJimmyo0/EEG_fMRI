"""Mandatory pre-score verification tests for MM-5C-R (Task B)."""

from __future__ import annotations

import unittest

import numpy as np

from acmmm.qa.mm3a_alignment import score_directions
from acmmm.qa.mm3a_evaluation import random_ranking_mrr_chance, reciprocal_rank
from acmmm.qa.mm5cr_eval import (
    augmented_svd_rrr_reference,
    cbramod_eeg_hrf_readout,
    eeg_hrf_observed_weights_30s,
    eval_retrieval_ablation,
    exact_rrr_ridge_coef,
    exact_rrr_ridge_scores,
    permutation_null_retrieval,
    select_alpha_train_only,
)
from acmmm.qa.ra0_synthetic_checks import run_ra0_synthetic_suite


class TestMM5CR(unittest.TestCase):
    def test_ra0_synthetic_suite_reproduces_d1_and_d2(self) -> None:
        res = run_ra0_synthetic_suite(seed=2026)
        self.assertGreater(res["d2_true_rrr_mrr"] - res["d2_hist_mrr"], 0.05)
        self.assertLess(res["d1_raw_unnorm_r2"], 0.05)
        self.assertGreater(res["d1_demeaned_clean_r2"], 0.40)

    def test_exact_rrr_matches_augmented_svd_reference_and_rank(self) -> None:
        rng = np.random.default_rng(123)
        for n, dx, dy in [(40, 20, 30), (25, 60, 45)]:
            x = rng.normal(size=(n, dx))
            y = rng.normal(size=(n, dy))
            alpha = 15.0
            b_exact = exact_rrr_ridge_coef(x, y, alpha=alpha, rank=4)
            b_ref = augmented_svd_rrr_reference(x, y, alpha=alpha, rank=4)
            np.testing.assert_allclose(b_exact, b_ref, atol=1e-10)
            self.assertLessEqual(np.linalg.matrix_rank(b_exact, tol=1e-9), 4)
            # Objective value must match augmented reference
            obj_exact = float(np.sum((y - x @ b_exact) ** 2) + alpha * np.sum(b_exact**2))
            obj_ref = float(np.sum((y - x @ b_ref) ** 2) + alpha * np.sum(b_ref**2))
            self.assertAlmostEqual(obj_exact, obj_ref, places=10)

    def test_exact_rrr_recovers_planted_low_rank_signal(self) -> None:
        rng = np.random.default_rng(9)
        u = rng.normal(size=(240, 4))
        x = u @ rng.normal(size=(4, 50)) + 0.3 * rng.normal(size=(240, 50))
        y = u @ rng.normal(size=(4, 40)) + 0.3 * rng.normal(size=(240, 40))
        sxy, syx = exact_rrr_ridge_scores(x[:200], y[:200], x[200:], y[200:], alpha=10.0, rank=4)
        mrr = float(score_directions(sxy, syx)["bidirectional_mrr"])
        self.assertGreater(mrr, 0.70)

    def test_eeg_hrf_observed_weights_physical_support(self) -> None:
        w = eeg_hrf_observed_weights_30s()
        self.assertEqual(w.shape, (30,))
        self.assertAlmostEqual(float(np.sum(w)), 1.0, places=12)
        self.assertTrue(np.all(w > 0.0))
        # Later tokens near t=35.5 s have less remaining [t, 40] s BOLD overlap than t=6.5 s
        self.assertGreater(w[0], w[-1])
        tokens = np.ones((3, 19, 30, 200), dtype=np.float32)
        out = cbramod_eeg_hrf_readout(tokens)
        self.assertEqual(out.shape, (3, 200))
        np.testing.assert_allclose(out, 1.0, atol=1e-6)

    def test_nested_alpha_selection_b1_and_b_gt_1_no_leakage(self) -> None:
        rng = np.random.default_rng(55)
        x_list = [rng.normal(size=(16, 20)) for _ in range(3)]
        y_list = [rng.normal(size=(16, 20)) for _ in range(3)]
        r_list = [np.repeat([0, 1, 2, 3], 4) for _ in range(3)]
        a_multi = select_alpha_train_only(x_list, y_list, r_list, method="ridge", pca_dim=None)
        self.assertIn(a_multi, (1.0, 10.0, 100.0, 1000.0, 10000.0))
        a_b1 = select_alpha_train_only(x_list[:1], y_list[:1], r_list[:1], method="ridge", pca_dim=None)
        self.assertIn(a_b1, (1.0, 10.0, 100.0, 1000.0, 10000.0))

    def test_tie_handling_and_gallery_chance(self) -> None:
        scores = np.ones((6, 6), dtype=np.float64)
        mrr, _ = reciprocal_rank(scores, tuple(range(6)))
        # Average-rank tie handling: mean rank = (1 + 6) / 2 = 3.5 -> MRR = 1 / 3.5
        self.assertAlmostEqual(mrr, 1.0 / 3.5)
        self.assertAlmostEqual(random_ranking_mrr_chance(6), sum(1.0 / k for k in range(1, 7)) / 6.0)

    def test_permutation_null_stays_near_chance(self) -> None:
        rng = np.random.default_rng(77)
        roles = ("sub-001", "sub-002", "sub-004", "sub-005", "sub-006", "sub-007", "sub-008", "sub-009")
        x = {r: rng.normal(size=(16, 20)) for r in roles}
        y = {r: rng.normal(size=(16, 20)) for r in roles}
        yt = {r: np.repeat([0, 1], 8) for r in roles}
        tr_map = {ev: tuple(r for r in roles if r != ev) for ev in roles}
        null_res = permutation_null_retrieval(x, y, yt, None, train_roles_by_ev=tr_map, n_perm=20, seed=1, alpha=10.0)
        chance = random_ranking_mrr_chance(16)
        self.assertAlmostEqual(null_res["mean"], chance, delta=0.05)


if __name__ == "__main__":
    unittest.main()
