"""Regression and unit tests for NC-0 / NC-0R behavioral parsing, ridge, and CV."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from acmmm.qa.nc0_complementarity import (
    _contiguous_blocked_splits,
    block_ridge_predict,
    compute_run_trial_vtc,
    evaluate_loso_models,
    evaluate_within_subject_run_disjoint,
    parse_gradcpt_beh_tsv,
    select_lambdas_inner_cv,
    standardize_train_test,
    summarize_window_behavior,
)


def _write_fixture_tsv(path: Path, custom_rows: list[str]) -> None:
    header = "SubjectNum\tAge\tGender\tPressedTask\tBlock Type\tBlock Repeat Num\tResponse Rate\tOnset\tBlock\tTrial\tImgType\tImgNum\tRT\tPressedC\tFrameC"
    lines = [header] + custom_rows
    for t in range(len(custom_rows) + 1, 451):
        lines.append(f"1\t24\t9\t6\t4\t1\t75\t10\t1\t{t}\t6\t1\t600.0\t49\t12")
    path.write_text("\n".join(lines) + "\n")


class TestNC0Complementarity(unittest.TestCase):
    def test_matlab_rt_assignment_comment_320_vs_literal_1120(self) -> None:
        # Trial 1: Go, no press (RT=0)
        # Trial 2: Go, RT=200ms (<320ms -> unambiguously Trial 1: 1000ms)
        # Trial 3: Go, no press (RT=0)
        # Trial 4: Go, RT=400ms (in [320, 560]: comment_320 assigns to Trial 3 as 1200ms; literal_1120 assigns to Trial 3 too via <1120)
        # Trial 5: Go, RT=790ms (>560ms -> Trial 5: 790ms)
        # Trial 6: Go, bounce RT=10ms + repeat RT=620ms (10ms ignored since Trial 5 has 790ms; repeat 620ms -> Trial 6)
        rows = [
            "1\t24\t9\t6\t4\t1\t75\t10\t1\t1\t6\t1\t0.0\t-1\t16",
            "1\t24\t9\t6\t4\t1\t75\t10\t1\t2\t6\t2\t200.0\t49\t4",
            "1\t24\t9\t6\t4\t1\t75\t10\t1\t3\t6\t3\t0.0\t-1\t16",
            "1\t24\t9\t6\t4\t1\t75\t10\t1\t4\t6\t4\t400.0\t49\t8",
            "1\t24\t9\t6\t4\t1\t75\t10\t1\t5\t6\t5\t790.0\t49\t16",
            "1\t24\t9\t6\t4\t1\t75\t10\t1\t6\t6\t6\t10.0\t49\t1",
            "1\t24\t9\t6\t4\t1\t75\t10\t1\t6\t6\t6\t620.0\t49\t13",
        ]
        # Note: custom_rows has 7 rows covering 6 trials; pad from trial 7
        header = "SubjectNum\tAge\tGender\tPressedTask\tBlock Type\tBlock Repeat Num\tResponse Rate\tOnset\tBlock\tTrial\tImgType\tImgNum\tRT\tPressedC\tFrameC"
        all_lines = [header] + rows + [
            f"1\t24\t9\t6\t4\t1\t75\t10\t1\t{t}\t6\t1\t600.0\t49\t12" for t in range(7, 451)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "beh.tsv"
            p.write_text("\n".join(all_lines) + "\n")
            img, rt320 = parse_gradcpt_beh_tsv(p, cutoff_mode="comment_320")
            _, rt1120 = parse_gradcpt_beh_tsv(p, cutoff_mode="literal_1120")

        self.assertEqual(img.shape, (450,))
        self.assertAlmostEqual(rt320[0], 1000.0)
        self.assertAlmostEqual(rt320[2], 1200.0)
        self.assertAlmostEqual(rt320[4], 790.0)
        self.assertAlmostEqual(rt320[5], 620.0)  # 10ms bounce ignored, repeat 620ms assigned
        self.assertTrue(np.isnan(rt320[1]))
        self.assertAlmostEqual(rt1120[0], 1000.0)

        vtc_unsmoothed = compute_run_trial_vtc(img, rt320, smooth_fwhm_trials=None)
        vtc_smoothed = compute_run_trial_vtc(img, rt320, smooth_fwhm_trials=9.0)
        self.assertEqual(vtc_unsmoothed.shape, (450,))
        self.assertTrue(np.all(np.isfinite(vtc_smoothed)))
        self.assertLess(np.std(vtc_smoothed), np.std(vtc_unsmoothed))

        s245 = np.arange(450, dtype=np.float64) * 0.8
        win = summarize_window_behavior(s245, 0.0, 40.0, img, rt320, vtc_unsmoothed)
        self.assertEqual(int(win["n_trials"]), 50)
        self.assertTrue(np.isfinite(win["vtc_mean"]))

    def test_block_ridge_matches_primal_exact(self) -> None:
        rng = np.random.default_rng(42)
        for n_tr, d1, d2 in [(40, 5, 10), (25, 30, 50)]:
            x1_tr = rng.normal(size=(n_tr, d1))
            x2_tr = rng.normal(size=(n_tr, d2))
            x1_te = rng.normal(size=(12, d1))
            x2_te = rng.normal(size=(12, d2))
            y_tr = rng.normal(size=n_tr) + 3.0
            lam1, lam2 = 2.5, 15.0

            pred_dual = block_ridge_predict([x1_tr, x2_tr], y_tr, [x1_te, x2_te], [lam1, lam2])
            z1_tr, z1_te = standardize_train_test(x1_tr, x1_te)
            z2_tr, z2_te = standardize_train_test(x2_tr, x2_te)
            x_tr = np.hstack([z1_tr, z2_tr])
            x_te = np.hstack([z1_te, z2_te])
            pen = np.diag(np.concatenate([np.full(d1, lam1), np.full(d2, lam2)]))
            w = np.linalg.solve(x_tr.T @ x_tr + pen, x_tr.T @ (y_tr - np.mean(y_tr)))
            pred_primal = np.mean(y_tr) + x_te @ w
            np.testing.assert_allclose(pred_dual, pred_primal, atol=1e-10)

    def test_rejects_inadequate_inner_cv_and_single_obs_degeneracy(self) -> None:
        with self.assertRaises(ValueError):
            _contiguous_blocked_splits(n_obs=2, n_folds=3, min_train_obs=4)
        x = np.ones((2, 5))
        y = np.array([1.0, 2.0])
        with self.assertRaises(ValueError):
            select_lambdas_inner_cv([x], y, np.zeros(2, dtype=np.int64), "contiguous", [(0.01,), (100.0,)], min_train_obs=4)

    def test_penalty_tie_breaks_conservatively_to_largest_penalty(self) -> None:
        # Constant features -> identical inner-CV MSE for every lambda; must pick largest penalty
        x = np.ones((12, 6), dtype=np.float64)
        y = np.linspace(0.0, 1.0, 12)
        chosen = select_lambdas_inner_cv(
            [x], y, np.zeros(12, dtype=np.int64), "contiguous", [(0.01,), (1.0,), (10000.0,)], min_train_obs=4
        )
        self.assertEqual(chosen, (10000.0,))

    def test_near_zero_variance_and_extrapolation_stability(self) -> None:
        x_tr = np.column_stack([np.ones(10), np.full(10, 1e-15), np.arange(10, dtype=np.float64)])
        x_te = np.column_stack([np.full(4, 1e6), np.full(4, -1e6), np.array([10.0, 100.0, 1000.0, -50.0])])
        z_tr, z_te = standardize_train_test(x_tr, x_te)
        self.assertTrue(np.all(np.isfinite(z_tr)))
        self.assertTrue(np.all(np.isfinite(z_te)))
        np.testing.assert_allclose(z_te[:, :2], 0.0)
        y_tr = np.arange(10, dtype=np.float64)
        pred = block_ridge_predict([x_tr], y_tr, [x_te], [100.0])
        self.assertTrue(np.all(np.isfinite(pred)))

    def test_complementary_synthetic_loso_and_within_with_min_support(self) -> None:
        rng = np.random.default_rng(7)
        subs = ("s1", "s2", "s3", "s4", "s_short")
        data: dict[str, dict[str, np.ndarray]] = {}
        for s in subs:
            n = 18 if s != "s_short" else 6  # s_short has 2 windows in run 0, 4 in run 1
            rid = np.repeat([0, 1], n // 2) if s != "s_short" else np.array([0, 0, 1, 1, 1, 1])
            m1 = rng.normal(size=(n, 3))
            m2 = rng.normal(size=(n, 4))
            eeg = rng.normal(size=(n, 12))
            fmri = rng.normal(size=(n, 15))
            y = 1.5 * eeg[:, 0] + 1.5 * fmri[:, 0] + 0.1 * rng.normal(size=n)
            data[s] = {"y": y, "run_id": rid, "M1_hist": m1, "M2_nuis": m2, "EEG": eeg, "fMRI": fmri}

        models = {
            "M0": [],
            "M1": ["M1_hist"],
            "M2": ["M1_hist", "M2_nuis"],
            "M3": ["M1_hist", "M2_nuis", "EEG"],
            "M4": ["M1_hist", "M2_nuis", "fMRI"],
            "M5": ["M1_hist", "M2_nuis", "EEG", "fMRI"],
        }
        loso = evaluate_loso_models(data, subs, "y", models, lambda_grid=(0.1, 1.0, 10.0, 100.0))
        self.assertLess(loso["M5"]["macro_mse"], loso["M3"]["macro_mse"])
        self.assertLess(loso["M5"]["macro_mse"], loso["M4"]["macro_mse"])

        within = evaluate_within_subject_run_disjoint(
            data, subs, "y", models, lambda_grid=(0.1, 1.0, 10.0, 100.0), min_train_obs=4, n_inner_folds=3
        )
        self.assertNotIn("s_short", within["M2"]["eligible_subs"])
        self.assertIn("s_short", within["M2"]["excluded_subs"])
        self.assertLess(within["M5"]["macro_mse"], within["M2"]["macro_mse"])

    def test_n_obs_5_fails_3fold_min_train_4(self) -> None:
        # With n_obs=5 and 3 folds, split sizes are [2, 2, 1] -> min inner train is 3 < 4 -> must raise
        with self.assertRaises(ValueError):
            _contiguous_blocked_splits(n_obs=5, n_folds=3, min_train_obs=4)
        # With n_obs=6 and 3 folds, split sizes are [2, 2, 2] -> min inner train is 4 >= 4 -> valid
        splits = _contiguous_blocked_splits(n_obs=6, n_folds=3, min_train_obs=4)
        self.assertEqual(len(splits), 3)
        for tr_idx, _ in splits:
            self.assertGreaterEqual(len(tr_idx), 4)

    def test_causal_beh_history_ignores_future_trials(self) -> None:
        from acmmm.qa.nc0r_preprocessing import build_causal_beh_history_vector

        s245 = np.arange(450, dtype=np.float64) * 0.8
        img = np.full(450, 6, dtype=np.int64)
        rt_a = np.full(450, 500.0, dtype=np.float64)
        rt_b = rt_a.copy()
        # Mutate ONLY future trials (t0 = 80.0 -> index >= 100)
        rt_b[100:] = 900.0
        h_a = build_causal_beh_history_vector(s245, img, rt_a, t0=80.0, sidx=2, run_id=0, n_trials_in_win=50)
        h_b = build_causal_beh_history_vector(s245, img, rt_b, t0=80.0, sidx=2, run_id=0, n_trials_in_win=50)
        np.testing.assert_allclose(h_a, h_b, atol=0.0)

    def test_clean_roi_timeseries_removes_baseline_cosine_and_motion(self) -> None:
        from acmmm.qa.nc0r_preprocessing import clean_roi_timeseries_psc_detrend, dct_highpass_basis

        rng = np.random.default_rng(11)
        n_tp = 190
        cos = dct_highpass_basis(n_tp, tr_sec=2.0, cutoff_hz=0.008)
        mot = rng.normal(size=(n_tp, 6))
        # ROI = baseline 350 + linear/cosine drift + motion artifact
        drift = cos @ np.array([4.0, -3.0, 2.0, 1.0, -1.0, 0.5]) + mot @ np.array([5.0, -2.0, 1.0, 0.5, -0.5, 1.0])
        roi_ts = np.vstack([350.0 + drift, 280.0 + 0.5 * drift])
        resid = clean_roi_timeseries_psc_detrend(roi_ts, mot, tr_sec=2.0, cutoff_hz=0.008)
        np.testing.assert_allclose(resid, 0.0, atol=1e-10)

    def test_nc0r_decision_gate_logic(self) -> None:
        from acmmm.qa.nc0r_runner import evaluate_nc0r_decision_gate

        subs = ("s1", "s2", "s3", "s4", "s5", "s6", "s7")
        def mk(mse_val: float):
            return {"macro_mse": mse_val, "per_sub": {s: {"mse": mse_val} for s in subs}}
        loso = {
            "B0": mk(1.00), "B2_nuis": mk(0.95),
            "N1_eeg": mk(0.90), "N2_fmri": mk(0.92), "N3_fusion": mk(0.85),
            "F1_nuis_eeg": mk(0.88), "F2_nuis_fmri": mk(0.89), "F3_nuis_fusion": mk(0.84),
        }
        g_pass = evaluate_nc0r_decision_gate(loso, subs)
        self.assertEqual(g_pass["outcome"], "PASS")
        loso_fail = dict(loso, F3_nuis_fusion=mk(0.90))
        g_fail = evaluate_nc0r_decision_gate(loso_fail, subs)
        self.assertEqual(g_fail["outcome"], "NEGATIVE")


if __name__ == "__main__":
    unittest.main()
