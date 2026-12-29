#!/usr/bin/env python3
"""Synthetic tests for P6-B0-R review utilities (public-safe, no real data)."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import p6b0r_audit_core as core

HERE = Path(__file__).resolve().parent
RESULTS = json.loads((HERE / "P6B0R_SYNTHETIC_AUDIT_RESULTS.json").read_text())


class TestSignFlipSimulation(unittest.TestCase):
    def test_sign_matrix_and_enumeration_counts(self):
        self.assertEqual(core.sign_matrix(5).shape, (32, 5))
        self.assertEqual(core.sign_matrix(12).shape, (4096, 12))
        self.assertTrue(np.all(core.sign_matrix(5) ** 2 == 1.0))
        x = np.array([-0.04, -0.03, -0.02, -0.01, -0.015])[:, None]
        p = core.exact_signflip_one_sided_matrix(x, core.sign_matrix(5))[0]
        self.assertAlmostEqual(p, 1.0 / 32.0, places=12)
        x12 = np.full((12, 1), -0.02)
        p12 = core.exact_signflip_one_sided_matrix(x12, core.sign_matrix(12))[0]
        self.assertAlmostEqual(p12, 1.0 / 4096.0, places=12)
        # observed positive/null-like symmetry guard
        z = np.zeros((12, 1))
        self.assertAlmostEqual(core.exact_signflip_one_sided_matrix(z, core.sign_matrix(12))[0], 1.0)

    def test_holm_golden_and_failure(self):
        rej = core.holm_reject_scalar([0.005, 0.04, 0.03, 0.01], alpha=0.05)
        self.assertEqual(rej.tolist(), [True, False, False, True])
        with self.assertRaises(ValueError):
            core.simulate_correlated_null(1.5, n_sims=2)
        self.assertEqual(core.analytical_signflip_limit(1.0)["probability_all12_negative"], 1 / 16)

    def test_simulation_smoke_bounded(self):
        r = core.simulate_correlated_null(0.8, n_sims=25, seed=core.SIGN_SEED)
        self.assertEqual(r["n_sims"], 25)
        self.assertEqual(r["sign_patterns_per_hypothesis"], 4096)
        self.assertTrue(0.0 <= r["holm_fwer_rejection_rate"] <= 1.0)
        self.assertTrue(0.0 <= r["single_test_rejection_rate_mean_across_hypotheses"] <= 1.0)
        self.assertIn("not", r["interpretation_caveat"].lower())


class TestCalibrationSupport(unittest.TestCase):
    def test_64_proposed_overlap_and_52_disjoint(self):
        for step in (False, True):
            c = core.calibration_support_analysis(one_adjacent_step=step)
            self.assertEqual(c["aligned_frames"], 567)
            self.assertEqual(c["support_frames"], 501)
            self.assertEqual(c["support_frame_labels_first_last"], [41, 541])
            self.assertEqual(c["proposed_calibration_count"], 64)
            self.assertEqual(c["proposed_overlapping_frame_count"], 13)
            self.assertEqual(c["proposed_overlapping_frame_count_pre"], 6)
            self.assertEqual(c["proposed_overlapping_frame_count_post"], 7)
            self.assertEqual(c["proposed_raw_window_disjoint_count"], 51)
            self.assertEqual(c["all_off_support_raw_window_disjoint_count"], 52)
            self.assertEqual(c["all_off_support_optional_52_choice"], list(range(8, 34)) + list(range(549, 575)))
            self.assertTrue(8 in c["proposed_raw_window_disjoint_labels"])
            self.assertTrue(39 not in c["proposed_raw_window_disjoint_labels"])
            self.assertTrue(542 not in c["proposed_raw_window_disjoint_labels"])

    def test_overlap_helper_and_invalid_labels(self):
        self.assertEqual(core.interval_overlap_len(0, 10, 5, 15), 6)
        self.assertEqual(core.interval_overlap_len(0, 4, 5, 15), 0)
        with self.assertRaises(ValueError):
            core.synthetic_triggers([-1])
        with self.assertRaises(ValueError):
            core.synthetic_triggers([575])


class TestMatrixAndResourceAudit(unittest.TestCase):
    def test_bridge_inclusive_counts(self):
        m = core.matrix_resource_audit()
        self.assertEqual(m["base"]["outer_fits"], 17280)
        self.assertEqual(m["base"]["inner_partitions"], 29808)
        self.assertEqual(m["base"]["ridge_solves_or_equivalent"], 404784)
        self.assertEqual(m["bridge"]["outer_fits"], 3456)
        self.assertEqual(m["bridge"]["inner_partitions"], 5184)
        self.assertEqual(m["bridge"]["ridge_solves_or_equivalent"], 70848)
        self.assertEqual(m["bridge_inclusive"]["outer_fits"], 20736)
        self.assertEqual(m["bridge_inclusive"]["inner_partitions"], 34992)
        self.assertEqual(m["bridge_inclusive"]["ridge_solves_or_equivalent"], 475632)

    def test_storage_arithmetic_and_bridge_correction(self):
        m = core.matrix_resource_audit()["storage"]
        self.assertEqual(m["feature_cache_total_bytes"], 315750240)
        self.assertEqual(m["base_pred_bytes"], 8310988800)
        self.assertEqual(m["bridge_pred_bytes"], 1662197760)
        self.assertEqual(m["bridge_fit_bytes_refined"], 1905776640)
        self.assertGreater(m["bridge_fit_underestimate_bytes"], 0)
        self.assertEqual(m["bridge_fit_underestimate_bytes"], 308219904)
        self.assertEqual(m["bridge_inclusive_raw_bytes_refined"], 20109934944)
        self.assertGreater(m["p6b0_proposed_storage_cap"], m["bridge_inclusive_raw_bytes_refined"])
        self.assertGreater(m["headroom_under_p6b0_cap_bytes"], 0)

    def test_p6b0_config_base_scope_and_integrity(self):
        cfg = json.loads((core.P6B0_DIR / "P6B0_FROZEN_CONFIG.json").read_text())
        proj = cfg["planned_stage_resource_projections"]["P6_B1"]
        self.assertEqual(proj["outer_fit_configurations"], 17280)
        self.assertEqual(proj["inner_fit_partitions"], 29808)
        self.assertEqual(proj["estimated_ridge_solves_or_equivalent"], 404784)
        # Review detects base-only config projection vs bridge-inclusive audit total.
        m = core.matrix_resource_audit()
        self.assertNotEqual(proj["outer_fit_configurations"], m["bridge_inclusive"]["outer_fits"])
        self.assertEqual(core.sha256_file(core.P6B0_DIR / "P6B0_FROZEN_CONFIG.json"), "3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92")
        self.assertEqual(core.sha256_file(core.P6B0_DIR / "P6B0_ALLOCATION_MANIFEST.json"), "692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b")


class TestReadoutProfileAndStability(unittest.TestCase):
    def test_efficient_path_parity_and_historical_style(self):
        rng = np.random.default_rng(7)
        n, d = 90, 40
        X = rng.normal(size=(n, d)); X[:, 0] = 2.0
        Y = rng.normal(size=(n, 5))
        path = core.ridge_efficient_path(X, Y, [1e-7, 1.0, 1e5])
        scaler = StandardScaler(); Xs = scaler.fit_transform(X)
        Xtest = rng.normal(size=(30, d))
        for a in (1e-7, 1.0, 1e5):
            coef, intercept, _ = path["params"][a]
            sk = Ridge(alpha=a * n, fit_intercept=True, solver="svd").fit(Xs, Y)
            pred = ((Xtest - path["feature_mean"]) / path["feature_scale"]) @ coef + intercept
            pred_sk = sk.predict(scaler.transform(Xtest))
            self.assertLessEqual(float(np.max(np.abs(pred - pred_sk))), 1e-8)
            self.assertLessEqual(float(np.max(np.abs(coef - sk.coef_.T))), 1e-8)
        hcoef, hinter, hmean, hscale, _ = core.historical_uncentered_path(X, Y, 1.0)
        sk1 = Ridge(alpha=n, fit_intercept=True, solver="svd").fit(Xs, Y)
        pred_h = ((Xtest - hmean) / hscale) @ hcoef + hinter
        self.assertLessEqual(float(np.max(np.abs(pred_h - sk1.predict(scaler.transform(Xtest))))), 1e-8)

    def test_fixed_df_stability_small(self):
        rng = np.random.default_rng(8)
        X = rng.normal(size=(120, 60)); X[:, 0] = 1.0; X[:, 1] = X[:, 2]
        Y = rng.normal(size=(120, 2))
        fit = core.b0ref.ridge_fit_standardized(X, Y, 1.0)
        s = fit["singular_values"]
        for target in (0.01 * 120, 0.01 * 360 / 3.0):
            if target >= np.sum(s > 0):
                continue
            res = core.b0ref.solve_alpha_for_target_df(s, target)
            self.assertLessEqual(abs(res["achieved_df"] - target) / target, 1e-10)
            self.assertTrue(np.isfinite(res["alpha_actual"]) and res["alpha_actual"] > 0)
        with self.assertRaises(ValueError):
            core.b0ref.solve_alpha_for_target_df(s, 0.0)
        with self.assertRaises(ValueError):
            core.b0ref.solve_alpha_for_target_df(s, len(s))

    def test_pca_and_reference_invariance(self):
        out = core.pca_and_reference_leakage_checks()
        self.assertTrue(out["pca_validation_perturbation_state_unchanged"])
        self.assertTrue(out["pca_k128_feasible_at_innerfit240_rows"])
        self.assertLessEqual(out["max_abs_reference_ratio_error"], 1e-10)
        rng = np.random.default_rng(9)
        X = rng.normal(size=(60, 20))
        sc = StandardScaler(); Xs = sc.fit_transform(X)
        skp = PCA(n_components=8, svd_solver="full").fit(Xs)
        p = core.b0ref.pca_fit_standardized(X, 8)
        self.assertLessEqual(float(np.max(np.abs(p["explained_variance_ratio"] - skp.explained_variance_ratio_))), 1e-10)
        with self.assertRaises(ValueError):
            core.b0ref.pca_fit_standardized(X, 1000)

    def test_results_json_consistent(self):
        self.assertTrue(RESULTS["synthetic_only_no_participant_data"])
        stats = {r["rho_within_fold"]: r for r in RESULTS["statistical_correlated_null_simulation"]}
        self.assertEqual(sorted(stats), [0.0, 0.5, 0.8, 0.95])
        self.assertAlmostEqual(stats[0.0]["single_test_rejection_rate_mean_across_hypotheses"], 0.0494, places=4)
        self.assertAlmostEqual(stats[0.8]["holm_fwer_rejection_rate"], 0.4824, places=4)
        self.assertEqual(RESULTS["calibration_support_geometry"]["False"]["proposed_overlapping_frame_count"], 13)
        self.assertEqual(RESULTS["matrix_resource_audit"]["bridge_inclusive"]["outer_fits"], 20736)
        self.assertGreater(RESULTS["fixed_df_stability"]["max_achieved_rel_error"], 0.0)
        self.assertLess(RESULTS["fixed_df_stability"]["max_achieved_rel_error"], 1e-10)
        self.assertTrue(RESULTS["ridge_profile_and_parity"]["cases"][0]["max_abs_pred_diff_overall"] <= 1e-10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
