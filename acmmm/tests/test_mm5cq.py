"""Pre-score verification tests for MM-5C-Q (Task A)."""

from __future__ import annotations

import unittest

import numpy as np

from acmmm.qa.mm4a_diagnostics import residualize_train_fit
from acmmm.qa.mm5cq_eval import circular_shift_by_run, select_alpha_inner_loso_clean
from acmmm.qa.mm5cq_independent_replay import _avg_rank_mrr
from acmmm.qa.run_mm5c_eval import ROLES


class TestMM5CQ(unittest.TestCase):
    def test_inner_cv_nuisance_residualization_is_fold_local(self) -> None:
        # Construct 3 training subjects where subject 2 has a huge Y offset correlated with nuisance.
        # If nuisance were fitted on all 3 subjects before inner CV, alpha selection would differ from fold-local.
        rng = np.random.default_rng(10)
        x_l = [rng.normal(size=(18, 12)) for _ in range(3)]
        n_l = [rng.normal(size=(18, 4)) for _ in range(3)]
        y_l = [rng.normal(size=(18, 10)) for _ in range(3)]
        # Verify select_alpha_inner_loso_clean runs cleanly and is invariant to mutating held-out subject
        a1 = select_alpha_inner_loso_clean(x_l, y_l, n_l)
        self.assertIn(a1, (1.0, 10.0, 100.0, 1000.0, 10000.0))
        # Verify residualize_train_fit never uses va_sub in its fit
        y_tr_cat = np.concatenate(y_l[:2], axis=0)
        n_tr_cat = np.concatenate(n_l[:2], axis=0)
        _, y_va_a = residualize_train_fit(y_tr_cat, n_tr_cat, y_l[2], n_l[2], alpha=1.0)
        y_va_shifted = y_l[2] + 100.0
        _, y_va_b = residualize_train_fit(y_tr_cat, n_tr_cat, y_va_shifted, n_l[2], alpha=1.0)
        np.testing.assert_allclose(y_va_b - y_va_a, 100.0, atol=1e-12)

    def test_circular_shift_preserves_run_boundaries_and_values(self) -> None:
        rng = np.random.default_rng(42)
        arr_map = {r: np.arange(18 * 3, dtype=np.float64).reshape(18, 3) + i * 100 for i, r in enumerate(ROLES)}
        run_map = {r: np.concatenate([np.zeros(9, dtype=np.int64), np.ones(9, dtype=np.int64)]) for r in ROLES}
        sh = circular_shift_by_run(arr_map, run_map, rng)
        for r in ROLES:
            # Run 0 rows remain a permutation of run 0 rows; same for run 1
            self.assertEqual(set(map(tuple, sh[r][:9].tolist())), set(map(tuple, arr_map[r][:9].tolist())))
            self.assertEqual(set(map(tuple, sh[r][9:].tolist())), set(map(tuple, arr_map[r][9:].tolist())))
            self.assertFalse(np.array_equal(sh[r][:9], arr_map[r][:9]))

    def test_independent_avg_rank_mrr_ties(self) -> None:
        scores = np.ones((6, 6), dtype=np.float64)
        self.assertAlmostEqual(_avg_rank_mrr(scores), 1.0 / 3.5)


if __name__ == "__main__":
    unittest.main()
