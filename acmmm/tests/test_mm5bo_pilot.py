"""Regression tests for MM-5B-O ds006040 classification, run-disjoint splits, and retrieval."""

from __future__ import annotations

import unittest
import numpy as np

from acmmm.qa.run_mm5bo_eval import _eval_cls, _eval_retrieval, balanced_accuracy


class MM5BOPilotTests(unittest.TestCase):
    def test_run_disjoint_and_loso_bacc_planted_vs_null(self) -> None:
        rng = np.random.default_rng(6040)
        x_d, y_d, r_d = {}, {}, {}
        w = rng.standard_normal(16)
        for sub in ("sub-001", "sub-002"):
            y = np.array([0] * 18 + [1] * 18, dtype=np.int64)
            rid = np.repeat(np.arange(4, dtype=np.int64), 9)
            x_d[sub] = np.outer(y * 2.0 - 1.0, w) + 0.1 * rng.standard_normal((36, 16))
            y_d[sub] = y
            r_d[sub] = rid
        res = _eval_cls(x_d, y_d, r_d)
        self.assertGreater(res["within_run_disjoint_bacc"], 0.95)
        self.assertGreater(res["loso_bacc"], 0.95)
        self.assertAlmostEqual(balanced_accuracy(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])), 0.5)

    def test_within_condition_and_pooled_retrieval(self) -> None:
        rng = np.random.default_rng(6041)
        x_d, y_d, r_d, t_d = {}, {}, {}, {}
        wx = rng.standard_normal((3, 12))
        wy = rng.standard_normal((3, 16))
        for sub in ("sub-001", "sub-002"):
            z = rng.standard_normal((36, 3))
            x_d[sub] = z @ wx + 0.05 * rng.standard_normal((36, 12))
            y_d[sub] = z @ wy + 0.05 * rng.standard_normal((36, 16))
            r_d[sub] = np.repeat(np.arange(4, dtype=np.int64), 9)
            t_d[sub] = np.array([0] * 18 + [1] * 18, dtype=np.int64)
        p_res = _eval_retrieval(x_d, y_d, r_d, t_d, subset_cond=None)
        w_res = _eval_retrieval(x_d, y_d, r_d, t_d, subset_cond=0)
        self.assertGreater(p_res["loso_macro_mrr"], 0.90)
        self.assertGreater(w_res["loso_macro_mrr"], 0.90)
        self.assertEqual(p_res["K"], 36)
        self.assertEqual(w_res["K"], 18)


if __name__ == "__main__":
    unittest.main()
