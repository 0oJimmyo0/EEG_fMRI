"""Targeted unit tests for MM-5C protocol, splits, calibration budgets, and null controls."""

from __future__ import annotations

import unittest

import numpy as np

from acmmm.qa.mm3a_evaluation import random_ranking_mrr_chance, require_disjoint_roles
from acmmm.qa.mm4a_diagnostics import residualize_train_fit
from acmmm.qa.mm4b_diagnostics import fit_apply_train_pca
from acmmm.qa.mm4c_diagnostics import multi_positive_map_and_pk
from acmmm.qa.run_mm5c_eval import ROLES, _eval_c1_cls, _eval_retrieval_subset, uniform_random_task_map_p5


class MM5CDiagnosticsTests(unittest.TestCase):
    def test_roles_and_complete_run_disjoint_p1(self) -> None:
        self.assertEqual(len(ROLES), 8)
        rng = np.random.default_rng(7)
        # Planted run-level signal: task 0 vs 1 separable across run-1 {0,2} and run-2 {1,3}
        x_by_role, y_by_role, run_by_role = {}, {}, {}
        for r in ROLES:
            y = np.array([0] * 18 + [1] * 18, dtype=np.int64)
            rid = np.repeat(np.arange(4, dtype=np.int64), 9)
            x = rng.normal(0.0, 0.2, size=(36, 8))
            x[y == 1, 0] += 2.0
            x_by_role[r], y_by_role[r], run_by_role[r] = x, y, rid
        out = _eval_c1_cls(x_by_role, y_by_role, run_by_role)
        self.assertGreater(out["p1_run_disjoint"]["mean"], 0.95)
        self.assertGreater(out["p2_loso"]["mean"], 0.95)
        self.assertEqual(len(out["p1_run_disjoint"]["per_subject"]), 8)

    def test_nested_calibration_budgets_and_disjointness(self) -> None:
        for ev in ROLES:
            others = [r for r in ROLES if r != ev]
            for ord_idx in (0, 1):
                rotated = others[ord_idx:] + others[:ord_idx]
                prev: tuple[str, ...] = ()
                for b in (1, 2, 4, 7):
                    sub = tuple(rotated[:b])
                    require_disjoint_roles(sub, (ev,))
                    self.assertTrue(set(prev).issubset(set(sub)))
                    prev = sub

    def test_train_only_pca_and_multi_positive_chance(self) -> None:
        rng = np.random.default_rng(11)
        xtr = rng.normal(size=(50, 40))
        xev = rng.normal(size=(18, 40))
        ztr, zev = fit_apply_train_pca(xtr, xev, 16)
        self.assertEqual(ztr.shape, (50, 16))
        self.assertEqual(zev.shape, (18, 16))
        ref = uniform_random_task_map_p5(n_gallery=36, n_pos=18, k_top=5, n_draws=100, seed=11)
        self.assertGreater(ref["chance_task_map"], 0.48)
        self.assertLess(ref["chance_task_map"], 0.56)
        self.assertAlmostEqual(random_ranking_mrr_chance(36), sum(1.0 / i for i in range(1, 37)) / 36.0)
        self.assertAlmostEqual(random_ranking_mrr_chance(18), sum(1.0 / i for i in range(1, 19)) / 18.0)

    def test_full_pipeline_y_only_null_near_chance(self) -> None:
        rng = np.random.default_rng(42)
        x = {r: rng.standard_normal((36, 20)) for r in ROLES}
        y = {r: rng.standard_normal((36, 20)) for r in ROLES}
        nuis = {r: rng.standard_normal((36, 10)) for r in ROLES}
        y_task = {r: np.array([0] * 18 + [1] * 18, dtype=np.int64) for r in ROLES}
        tr_map = {ev: tuple(r for r in ROLES if r != ev) for ev in ROLES}
        res = _eval_retrieval_subset(x, y, y_task, train_roles_by_ev=tr_map, nuis_by_role=nuis, subset_cond=None)
        self.assertLess(abs(res["mrr"]["mean"] - random_ranking_mrr_chance(36)), 0.05)


if __name__ == "__main__":
    unittest.main()
