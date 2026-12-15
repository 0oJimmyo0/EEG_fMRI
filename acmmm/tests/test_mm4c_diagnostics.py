"""Regression tests for MM-4C functional observability, affect mAP/P@5, and N1 block-aware ridge."""

from __future__ import annotations

import unittest
import numpy as np

from acmmm.qa.mm4c_diagnostics import (
    block_aware_ridge_roi_prediction,
    build_affect_relevance,
    evaluate_functional_correspondence,
    evaluate_functional_observability,
    multi_positive_map_and_pk,
)


class MM4CDiagnosticsTests(unittest.TestCase):
    def test_functional_observability_recovers_planted_signal(self) -> None:
        rng = np.random.default_rng(101)
        w = rng.standard_normal(20)
        x_d, y_d = {}, {}
        for role in ("sub-01", "sub-02", "sub-04"):
            t = rng.standard_normal(44)
            x_d[role] = np.outer(t, w) + 0.1 * rng.standard_normal((44, 20))
            y_d[role] = t
        res = evaluate_functional_observability(x_d, y_d, alpha=10.0)
        self.assertGreater(res["loso_macro_r"], 0.90)
        self.assertLess(res["loso_macro_mse"], 0.25)
        self.assertGreater(res["within_macro_r"], 0.85)

    def test_multi_positive_map_and_affect_correspondence(self) -> None:
        scores = np.eye(8)
        rel = np.eye(8, dtype=bool)
        rel[0, 1] = True
        m, p = multi_positive_map_and_pk(scores, rel, k_top=4)
        self.assertGreater(m, 0.90)
        self.assertGreater(p, 0.25)

        rng = np.random.default_rng(202)
        x_d, y_d, aff_d = {}, {}, {}
        wx = rng.standard_normal((2, 16))
        wy = rng.standard_normal((2, 20))
        for role in ("sub-01", "sub-02", "sub-04"):
            z = rng.standard_normal((44, 2))
            aff_d[role] = z
            x_d[role] = z @ wx + 0.05 * rng.standard_normal((44, 16))
            y_d[role] = z @ wy + 0.05 * rng.standard_normal((44, 20))
        res = evaluate_functional_correspondence(x_d, y_d, aff_d)
        self.assertGreater(res["macro_map"], 0.70)
        self.assertGreater(res["macro_p5"], 0.70)
        self.assertAlmostEqual(res["chance_p5"], 0.25, places=6)

    def test_block_aware_ridge_incremental_eeg_prediction(self) -> None:
        rng = np.random.default_rng(303)
        n_tr = rng.standard_normal((60, 10))
        e_tr = rng.standard_normal((60, 30))
        y_tr = n_tr[:, :4] @ rng.standard_normal((4, 25)) + e_tr[:, :4] @ rng.standard_normal((4, 25)) + 0.05 * rng.standard_normal((60, 25))
        n_ev = rng.standard_normal((30, 10))
        e_ev = rng.standard_normal((30, 30))
        y_ev = n_ev[:, :4] @ np.ones((4, 25)) * 0.0 + 0.05 * rng.standard_normal((30, 25))
        # Use same true mapping for eval
        w_n = rng.standard_normal((4, 25))
        w_e = rng.standard_normal((4, 25))
        y_tr = n_tr[:, :4] @ w_n + e_tr[:, :4] @ w_e + 0.05 * rng.standard_normal((60, 25))
        y_ev = n_ev[:, :4] @ w_n + e_ev[:, :4] @ w_e + 0.05 * rng.standard_normal((30, 25))

        r_n = block_aware_ridge_roi_prediction(n_tr, None, y_tr, n_ev, None, y_ev, alpha_nuis=10.0, alpha_eeg=1e9)
        r_b = block_aware_ridge_roi_prediction(n_tr, e_tr, y_tr, n_ev, e_ev, y_ev, alpha_nuis=10.0, alpha_eeg=50.0)
        self.assertGreater(r_b["mean_roi_r"] - r_n["mean_roi_r"], 0.15)
        self.assertLess(r_b["mean_roi_mse"], r_n["mean_roi_mse"])


if __name__ == "__main__":
    unittest.main()
