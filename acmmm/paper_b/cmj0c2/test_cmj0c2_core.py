#!/usr/bin/env python3
"""Synthetic/CPU unit tests for CMJ-0C2 core formulas, roles, corruption, mismatch, ridge, metrics."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
for _p in (str(_CMJ0B), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cmj0c2_common as C  # noqa: E402
import stream_engine as SE  # noqa: E402
from analyze_validation import auroc_auprc  # noqa: E402


class TestCMJ0C2Core(unittest.TestCase):
    def test_roles_deterministic_disjoint(self):
        ids = [f"SN{i:03d}" for i in range(1, 91)]
        r1 = C.make_roles(ids); r2 = C.make_roles(ids)
        self.assertEqual(r1, r2)
        self.assertEqual(len(r1["fit"]), 54); self.assertEqual(len(r1["select"]), 18); self.assertEqual(len(r1["calibrate"]), 18)
        self.assertEqual(sorted(r1["fit"] + r1["select"] + r1["calibrate"]), sorted(ids))
        self.assertFalse(set(r1["fit"]) & set(r1["select"]))
        self.assertFalse(set(r1["fit"]) & set(r1["calibrate"]))
        self.assertFalse(set(r1["select"]) & set(r1["calibrate"]))

    def test_corruption_exact_cmj0b_slice(self):
        torch.manual_seed(3)
        x = torch.randn(19, 8, 3000)
        for cond in C.CONDITIONS:
            target = C.CONDITION_TARGET[cond]; s, e = C.MODALITY_SLICES[target]
            a = C.corrupt_modality(x[:, s:e, :], "SN008", cond)
            b = SE.apply_corruption(x, "SN008", cond, torch.device("cpu"))[:, s:e, :]
            self.assertTrue(torch.equal(a, b), cond)

    def test_quality_indicators_finite_constant_and_zeros(self):
        const = torch.full((1, 3, 64), 7.5)
        q = C.quality_indicators_torch(const)[0]
        k = C.QUALITY_INDICATORS.index("excess_kurtosis")
        self.assertTrue(bool(torch.isfinite(q).all()))
        self.assertAlmostEqual(float(q[k]), 0.0, places=7)
        self.assertAlmostEqual(float(q[C.QUALITY_INDICATORS.index("std")]), 0.0, places=7)
        zero = torch.zeros((1, 4, 3000))
        qz = C.quality_indicators_torch(zero)[0]
        self.assertTrue(bool(torch.isfinite(qz).all()))
        self.assertAlmostEqual(float(qz[C.QUALITY_INDICATORS.index("zero_fraction")]), 1.0, places=6)
        self.assertAlmostEqual(float(qz[k]), 0.0, places=7)
        torch.manual_seed(1)
        qn = C.quality_indicators_torch(torch.randn(2, 4, 3000))
        self.assertTrue(bool(torch.isfinite(qn).all()))
        self.assertEqual(tuple(qn.shape), (2, 9))

    def test_temporal_mismatch_pm64_no_same_epoch(self):
        lengths = [100, 200, 150]
        for offset in (64, -64):
            idx = C.temporal_mismatch_indices(lengths, offset)
            self.assertEqual(len(idx), sum(lengths))
            start = 0
            for n in lengths:
                exp = start + ((np.arange(n) + offset) % n)
                self.assertTrue(np.array_equal(idx[start:start + n], exp))
                self.assertTrue(np.all(idx[start:start + n] != np.arange(start, start + n)))
                start += n

    def test_ridge_sklearn_objective_and_tie_rule(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(50, 4)).astype(np.float32); Y = rng.normal(size=(50, 2)).astype(np.float32)
        xm, xs = C.standardize_fit(X); ym, ys = C.standardize_fit(Y)
        Xs = ((X - xm) / (xs + 1e-8)).astype(np.float32); Ys = ((Y - ym) / (ys + 1e-8)).astype(np.float32)
        for lam in (0.01, 1.0, 100.0):
            W, b = C.ridge_fit_sklearn_objective(Xs, Ys, lam)
            Xd = Xs.astype(np.float64); Yd = Ys.astype(np.float64)
            mx = Xd.mean(0); my = Yd.mean(0); Xc = Xd - mx; Yc = Yd - my
            Wref = np.linalg.solve(Xc.T @ Xc + lam * np.eye(4), Xc.T @ Yc)
            bref = my - mx @ Wref
            np.testing.assert_allclose(W, Wref, atol=1e-5)
            np.testing.assert_allclose(b, bref, atol=1e-5)
        # ties favor larger lambda
        self.assertEqual(C.select_ridge_lambda({0.01: 0.5, 0.1: 0.5, 1.0: 0.6}), 0.1)
        self.assertEqual(C.select_ridge_lambda({10.0: 0.2, 100.0: 0.2}), 100.0)
        self.assertEqual(C.select_ridge_lambda({1.0: 0.1, 10.0: 0.2}), 1.0)

    def test_auroc_auprc_exact_ties_and_perfect(self):
        auc, ap = auroc_auprc([3.0, 2.0], [0.0, 1.0])
        self.assertAlmostEqual(auc, 1.0); self.assertAlmostEqual(ap, 1.0)
        # all tied -> AUROC 0.5, average precision = prevalence
        auc, ap = auroc_auprc([1.0, 1.0], [1.0, 1.0, 1.0, 1.0])
        self.assertAlmostEqual(auc, 0.5)
        # all scores tied -> single threshold precision = prevalence = 2/6
        self.assertAlmostEqual(ap, 2.0 / 6.0, places=6)
        # perfect separation with tie group: positives 2,1 negatives 0
        auc, ap = auroc_auprc([2.0, 1.0], [0.0])
        self.assertAlmostEqual(auc, 1.0); self.assertAlmostEqual(ap, 1.0)

    def test_policy_strict_ratio_and_canonical_tie(self):
        ratios = torch.tensor([[0.5, 2.0, 2.0, 1.0], [0.5, 0.5, 0.5, 0.5]], dtype=torch.float32)
        maxr, pred = ratios.max(dim=1)
        trigger = maxr > 1.0
        self.assertTrue(bool(trigger[0])); self.assertFalse(bool(trigger[1]))
        self.assertEqual(int(pred[0]), 1)  # first canonical tie among 2.0 equal ratios
        # exact 1.0 does not trigger
        r1 = torch.tensor([[1.0, 0.9, 0.8, 0.7]])
        self.assertFalse(bool((r1.max(dim=1)[0] > 1.0)[0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
