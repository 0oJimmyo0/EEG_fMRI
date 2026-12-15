"""Regression tests for MM-4B nuisance decomposition, purging, temporal readouts, and PCA."""

from __future__ import annotations

import unittest
import numpy as np

from acmmm.qa.mm3a_evaluation import random_ranking_mrr_chance
from acmmm.qa.mm4b_diagnostics import (
    canonical_hrf_weights_20frames,
    continuous_ridge_prediction,
    evaluate_half_gallery_comparison,
    extract_eeg_temporal_readouts,
    extract_roi_temporal_readouts,
    fit_apply_train_pca,
    hamming_weights_20frames,
    residualize_fold,
    within_subject_blocked_splits,
)


class MM4BDiagnosticsTests(unittest.TestCase):
    def test_four_synthetic_residualization_regimes_and_eval_invariance(self) -> None:
        rng = np.random.default_rng(123)
        n = 40
        # 1) Shared signal only -> xy_both preserves signal
        s = rng.standard_normal((n, 3))
        z = rng.standard_normal((n, 4))
        x1 = s @ rng.standard_normal((3, 12)) + 0.05 * rng.standard_normal((n, 12))
        y1 = s @ rng.standard_normal((3, 15)) + 0.05 * rng.standard_normal((n, 15))
        xr_tr, yr_tr, xr_ev, yr_ev = residualize_fold(x1[:25], y1[:25], x1[25:], y1[25:], z[:25], z[25:], mode="xy_both")
        self.assertGreater(continuous_ridge_prediction(xr_tr, yr_tr, xr_ev, yr_ev, alpha=1.0)["mean_roi_r"], 0.85)

        # 2) Shared nuisance only -> xy_both removes confound
        x2 = z @ rng.standard_normal((4, 12)) + 0.05 * rng.standard_normal((n, 12))
        y2 = z @ rng.standard_normal((4, 15)) + 0.05 * rng.standard_normal((n, 15))
        xr2_tr, yr2_tr, xr2_ev, yr2_ev = residualize_fold(
            x2[:25], y2[:25], x2[25:], y2[25:], z[:25], z[25:], mode="xy_both", alpha=1e-4
        )
        self.assertLess(continuous_ridge_prediction(xr2_tr, yr2_tr, xr2_ev, yr2_ev, alpha=1.0)["mean_roi_r"], 0.25)

        # 3) Both shared signal and nuisance -> incremental EEG beyond nuisance is positive
        x3 = s @ rng.standard_normal((3, 12)) + z @ rng.standard_normal((4, 12)) + 0.05 * rng.standard_normal((n, 12))
        y3 = s @ rng.standard_normal((3, 15)) + z @ rng.standard_normal((4, 15)) + 0.05 * rng.standard_normal((n, 15))
        r_nuis = continuous_ridge_prediction(z[:25], y3[:25], z[25:], y3[25:], alpha=1.0)["mean_roi_r"]
        r_both = continuous_ridge_prediction(
            np.concatenate([z[:25], x3[:25]], 1), y3[:25], np.concatenate([z[25:], x3[25:]], 1), y3[25:], alpha=1.0
        )["mean_roi_r"]
        self.assertGreater(r_both - r_nuis, 0.25)

        # 4) Correlated signal and nuisance -> eval nuisance permutation does not alter train residuals
        s4 = 0.6 * z[:, :3] + 0.8 * rng.standard_normal((n, 3))
        x4 = s4 @ rng.standard_normal((3, 12))
        y4 = s4 @ rng.standard_normal((3, 15))
        tx1, ty1, _, _ = residualize_fold(x4[:25], y4[:25], x4[25:], y4[25:], z[:25], z[25:], mode="xy_both")
        tx2, ty2, _, _ = residualize_fold(x4[:25], y4[:25], x4[25:], y4[25:], z[:25], z[25:][::-1], mode="xy_both")
        self.assertTrue(np.allclose(tx1, tx2))
        self.assertTrue(np.allclose(ty1, ty2))

    def test_train_only_pca_and_blocked_purged_splits(self) -> None:
        rng = np.random.default_rng(7)
        x_tr = rng.standard_normal((20, 40))
        x_ev = rng.standard_normal((22, 40))
        p_tr1, p_ev1 = fit_apply_train_pca(x_tr, x_ev, 8)
        p_tr2, _ = fit_apply_train_pca(x_tr, x_ev[::-1], 8)
        self.assertEqual(p_tr1.shape, (20, 8))
        self.assertEqual(p_ev1.shape, (22, 8))
        self.assertTrue(np.allclose(p_tr1, p_tr2))

        splits = within_subject_blocked_splits(44, purge_windows=2)
        for tr, pu, ev in splits:
            self.assertEqual(tr.size, 20)
            self.assertEqual(pu.size, 2)
            self.assertEqual(ev.size, 22)
            self.assertTrue(set(tr.tolist()).isdisjoint(pu.tolist()))
            self.assertTrue(set(tr.tolist()).isdisjoint(ev.tolist()))
            self.assertGreaterEqual(min(abs(int(a) - int(b)) for a in tr for b in ev), 3)

    def test_within_vs_loso_matched_budget_and_chance(self) -> None:
        rng = np.random.default_rng(55)
        x_d, y_d = {}, {}
        for i, role in enumerate(("sub-01", "sub-02", "sub-04")):
            # Planted subject-specific mapping (works within-subject, fails LOSO)
            z = rng.standard_normal((44, 4))
            w = rng.standard_normal((4, 16))
            x_d[role] = z @ rng.standard_normal((4, 12)) + 0.05 * rng.standard_normal((44, 12))
            y_d[role] = z @ w + 0.05 * rng.standard_normal((44, 16))
        w_res = evaluate_half_gallery_comparison(x_d, y_d, mode="within_22", method="ridge")
        l_res = evaluate_half_gallery_comparison(x_d, y_d, mode="loso_matched_22", method="ridge")
        self.assertAlmostEqual(w_res["macro_chance"], random_ranking_mrr_chance(22), places=12)
        self.assertGreater(w_res["macro_mrr"], 0.85)
        self.assertLess(l_res["macro_mrr"], 0.35)

    def test_cached_temporal_readout_semantics(self) -> None:
        self.assertAlmostEqual(float(np.sum(canonical_hrf_weights_20frames(2.0))), 1.0, places=12)
        self.assertAlmostEqual(float(np.sum(hamming_weights_20frames())), 1.0, places=12)
        rng = np.random.default_rng(9)
        roi_ts = rng.standard_normal((450, 930))
        r_out = extract_roi_temporal_readouts(roi_ts, [20, 40, 60])
        self.assertEqual(r_out["roi_global_mean"].shape, (3, 450))
        self.assertEqual(r_out["roi_4bins_raw"].shape, (3, 1800))
        self.assertEqual(r_out["roi_hrf_weighted"].shape, (3, 450))
        self.assertEqual(r_out["roi_hamming_control"].shape, (3, 450))
        self.assertEqual(r_out["roi_10s_lag4s"].shape, (3, 450))

        patches = rng.standard_normal((3, 19, 30, 200)).astype(np.float32)
        e_out = extract_eeg_temporal_readouts(patches)
        self.assertEqual(e_out["eeg_30s_bp"].shape, (3, 95))
        self.assertEqual(e_out["eeg_3x10s_bp_raw"].shape, (3, 285))
        self.assertEqual(e_out["eeg_10s_center"].shape, (3, 95))

    def test_y_only_does_not_inject_shared_nuisance_on_pure_noise(self) -> None:
        rng = np.random.default_rng(77)
        x_d, y_d, z_d = {}, {}, {}
        for i, role in enumerate(("sub-01", "sub-02", "sub-04")):
            x_d[role] = rng.standard_normal((44, 30))
            y_d[role] = rng.standard_normal((44, 40))
            # Non-IID shifted nuisance across subjects/blocks
            z_d[role] = rng.standard_normal((44, 25)) + (i + 1) * 2.0
        res = evaluate_half_gallery_comparison(
            x_d, y_d, mode="within_22", nuis_by_role=z_d, residualize_mode="y_only", method="ridge"
        )
        self.assertLess(res["macro_mrr"], 0.25)


if __name__ == "__main__":
    unittest.main()
