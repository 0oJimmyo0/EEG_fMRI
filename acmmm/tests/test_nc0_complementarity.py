"""Unit tests for NC-0 behavioral parsing, block-ridge equivalence, and CV evaluation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from acmmm.qa.nc0_complementarity import (
    block_ridge_predict,
    compute_run_trial_vtc,
    evaluate_loso_models,
    evaluate_within_subject_run_disjoint,
    parse_gradcpt_beh_tsv,
    standardize_train_test,
    summarize_window_behavior,
)


class TestNC0Complementarity(unittest.TestCase):
    def test_parse_gradcpt_beh_tsv_dedup_and_carryover(self) -> None:
        lines = ["SubjectNum\tAge\tGender\tPressedTask\tBlock Type\tBlock Repeat Num\tResponse Rate\tOnset\tBlock\tTrial\tImgType\tImgNum\tRT\tPressedC\tFrameC"]
        # Trial 1: Go, RT=790ms; Trial 2: Go, FrameC=1 bounce RT=10ms + real RT=620ms; Trial 3: NoGo, carryover RT=30ms; Trial 4..450: Go RT=500ms
        lines.append("1\t24\t9\t6\t4\t1\t75\t10\t1\t1\t6\t1\t790.0\t49\t16")
        lines.append("1\t24\t9\t6\t4\t1\t75\t10\t1\t2\t6\t2\t10.0\t49\t1")
        lines.append("1\t24\t9\t6\t4\t1\t75\t10\t1\t2\t6\t2\t620.0\t49\t13")
        lines.append("1\t24\t9\t6\t4\t1\t75\t10\t1\t3\t16\t3\t30.0\t49\t1")
        lines.append("1\t24\t9\t6\t4\t1\t75\t10\t1\t4\t6\t4\t0\t-1\t16")
        lines.append("1\t24\t9\t6\t4\t1\t75\t10\t1\t5\t6\t5\t40.0\t49\t1")
        for t in range(6, 451):
            lines.append(f"1\t24\t9\t6\t4\t1\t75\t10\t1\t{t}\t6\t1\t500.0\t49\t10")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test_beh.tsv"
            p.write_text("\n".join(lines) + "\n")
            img, rt = parse_gradcpt_beh_tsv(p)

        self.assertEqual(img.shape, (450,))
        self.assertAlmostEqual(rt[0], 790.0)
        self.assertAlmostEqual(rt[1], 620.0)  # 10ms bounce ignored (<150ms after 790ms)
        self.assertAlmostEqual(rt[2], 30.0)   # Trial 2 already has 620ms, so 30ms stays on Trial 3
        self.assertAlmostEqual(rt[3], 840.0)  # Trial 4 had no press, so Trial 5's 40ms carries over
        self.assertTrue(np.isnan(rt[4]))
        vtc = compute_run_trial_vtc(img, rt)
        self.assertEqual(vtc.shape, (450,))
        self.assertTrue(np.all(np.isfinite(vtc)))

        s245 = np.arange(450, dtype=np.float64) * 0.8
        win = summarize_window_behavior(s245, 0.0, 40.0, img, rt, vtc)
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

    def test_complementary_synthetic_loso_and_within(self) -> None:
        rng = np.random.default_rng(7)
        subs = ("s1", "s2", "s3", "s4")
        data: dict[str, dict[str, np.ndarray]] = {}
        for s in subs:
            n = 18
            m1 = rng.normal(size=(n, 3))
            m2 = rng.normal(size=(n, 4))
            eeg = rng.normal(size=(n, 12))
            fmri = rng.normal(size=(n, 15))
            y = 1.5 * eeg[:, 0] + 1.5 * fmri[:, 0] + 0.1 * rng.normal(size=n)
            data[s] = {
                "y": y,
                "run_id": np.repeat([0, 1], n // 2),
                "M1_hist": m1,
                "M2_nuis": m2,
                "EEG": eeg,
                "fMRI": fmri,
            }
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
        self.assertLess(loso["M5"]["macro_mse"], loso["M2"]["macro_mse"])

        within = evaluate_within_subject_run_disjoint(data, subs, "y", models, lambda_grid=(0.1, 1.0, 10.0, 100.0))
        self.assertLess(within["M5"]["macro_mse"], within["M2"]["macro_mse"])


if __name__ == "__main__":
    unittest.main()
