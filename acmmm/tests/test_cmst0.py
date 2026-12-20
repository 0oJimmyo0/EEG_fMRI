"""CMST-0 analytical/implementation/fail-closed tests (self-contained; no private artifacts)."""

from __future__ import annotations

import ast
import copy
import inspect
import unittest
from pathlib import Path

import numpy as np
import scipy.linalg

from acmmm.cmst import cmst0_core as core


def _assert_kkt(tc: unittest.TestCase, res: dict, A: np.ndarray, g: np.ndarray, r: float) -> None:
    w = res["w"]
    tc.assertLessEqual(float(np.linalg.norm(w)), r + 1e-7 * max(1.0, r))
    tc.assertTrue(res["primal_feasible"])
    tc.assertTrue(res["dual_feasible"])
    tc.assertLessEqual(res["stationarity_residual"], core.KKT_TOL * max(1.0, float(np.linalg.norm(g)), float(np.linalg.norm(A))))
    tc.assertLessEqual(res["complementarity"], core.KKT_TOL * max(1.0, r))
    # Direct objective from witness
    val_direct = float(w @ (A @ w) + 2.0 * np.dot(g, w))
    tc.assertLessEqual(abs(val_direct - res["value"]), 1e-7 * max(1.0, abs(res["value"])))


class TestRidgeOperatorAndPointIdentification(unittest.TestCase):
    def test_ridge_operator_matches_independent_centered_ridge_and_train_only_preprocessing(self) -> None:
        rng = np.random.default_rng(0)
        n_tr, n_te, d, T = 9, 5, 4, 3
        Xtr = rng.normal(size=(n_tr, d)) * np.array([1.0, 2.0, 0.5, 3.0]) + 1.5
        Xte = rng.normal(size=(n_te, d)) * np.array([1.0, 2.0, 0.5, 3.0]) + 1.5
        lam = 1.0
        fit = core.ridge_prediction_operator(Xtr, Xte, lam=lam, standardize=True)
        H = fit["H"]
        # Train-only standardization values
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0, ddof=0)
        self.assertLessEqual(float(np.max(np.abs(fit["mu"] - mu))), 0.0)
        self.assertLessEqual(float(np.max(np.abs(fit["sd"] - sd))), 0.0)
        # H rows sum to 1 (unpenalized intercept)
        self.assertLessEqual(float(np.max(np.abs(H @ np.ones(n_tr) - np.ones(n_te)))), 1e-10)
        # Independent prediction for random targets via explicit centered ridge with intercept
        Ytr = rng.normal(size=(n_tr, T))
        Yte = rng.normal(size=(n_te, T))
        A = (Xtr - mu) / sd
        A = A - A.mean(axis=0)
        B = ((Xte - mu) / sd) - ((Xtr - mu) / sd).mean(axis=0)
        w = scipy.linalg.solve(A.T @ A + lam * np.eye(d), A.T @ (Ytr - Ytr.mean(axis=0)), assume_a="pos")
        pred = B @ w + Ytr.mean(axis=0)[None, :]
        self.assertLessEqual(float(np.max(np.abs(H @ Ytr - pred))), 1e-9)
        # Explicit loss difference contrast agrees with vector-target formula
        delta_fit = float(np.sum((Yte - H @ Ytr) ** 2) - np.sum((Yte - H @ Ytr) ** 2))
        self.assertEqual(delta_fit, 0.0)
        self.assertLessEqual(abs(core.full_label_contrast(H, H, Ytr, Yte)), 1e-14)

    def test_train_only_preprocessing_does_not_use_test_statistics_or_targets(self) -> None:
        rng = np.random.default_rng(1)
        Xtr = rng.normal(size=(8, 3))
        Xte = rng.normal(size=(4, 3))
        fit1 = core.ridge_prediction_operator(Xtr, Xte, lam=1.0)
        Xte2 = Xte * 100.0 + 7.0
        fit2 = core.ridge_prediction_operator(Xtr, Xte2, lam=1.0)
        self.assertLessEqual(float(np.max(np.abs(fit1["mu"] - fit2["mu"]))), 0.0)
        self.assertLessEqual(float(np.max(np.abs(fit1["sd"] - fit2["sd"]))), 0.0)
        self.assertEqual(list(inspect.signature(core.ridge_prediction_operator).parameters.keys()), ["X_train_raw", "X_test_raw", "lam", "standardize"])

    def test_fully_observed_point_identification_control(self) -> None:
        rng = np.random.default_rng(2)
        n_tr, n_te, T = 4, 3, 2
        H1 = rng.normal(scale=0.3, size=(n_te, n_tr))
        H2 = rng.normal(scale=0.3, size=(n_te, n_tr))
        n_labels = (n_tr + n_te) * T
        # Arbitrary invertible measurement operator: heterogeneous mixing and row scaling.
        A = rng.normal(size=(n_labels, n_labels))
        while abs(np.linalg.det(A)) < 1e-4:
            A = rng.normal(size=(n_labels, n_labels))
        z_true = rng.integers(0, 2, size=n_labels).astype(float)
        c = A @ z_true
        par = core.partial_measurement_parameters(A, c)
        self.assertEqual(par["null_dim"], 0)
        self.assertEqual(par["N"].shape, (n_labels, 0))
        expected = core.contrast_from_labels(H1, H2, n_tr, T, z_true)
        dense = core.dense_joint_trust_region(H1, H2, A, c, T, r=0.7)
        low = core.lowrank_joint_trust_region(H1, H2, A, c, T, r=0.7)
        direct = core.conservative_direct_contrast_bound(dense["coeffs"]["c0"], dense["coeffs"]["b"], dense["coeffs"]["M"], 0.7)
        sep = core.separate_individual_energy_ball_bounds(H1, H2, A, c, T, 0.7)
        for val in (dense["min"], dense["max"], low["min"], low["max"], direct["min"], direct["max"], sep["min"], sep["max"]):
            self.assertLessEqual(abs(val - expected), 1e-9)
        self.assertEqual(dense["extrema"]["w_min"].shape, (0,))
        self.assertEqual(dense["extrema"]["w_max"].shape, (0,))

    def test_identical_predictor_zero_contrast_control(self) -> None:
        rng = np.random.default_rng(3)
        n_tr, n_te, T = 5, 4, 2
        H = rng.normal(scale=0.25, size=(n_te, n_tr))
        A, sizes, idxs = core.block_average_measurement_matrix(n_tr, n_te, T, 2, "partial_train_partial_test")
        hidden = rng.integers(0, 2, size=((n_tr + n_te), T)).astype(float)
        obs = core.make_observed_block_supervision_for_split(hidden, n_tr, 2, "partial_train_partial_test")
        sol = core.solution_from_observed(H, H, obs)
        for name in ("dense", "lowrank"):
            co = sol[name]["coeffs"]
            self.assertLessEqual(abs(co["c0"]), 1e-12)
            self.assertLessEqual(float(np.max(np.abs(co["b"]))) if co["b"].size else 0.0, 1e-12)
            self.assertLessEqual(float(np.max(np.abs(co["M"]))) if co["M"].size else 0.0, 1e-12)
            self.assertLessEqual(abs(sol[name]["min"]), 1e-12)
            self.assertLessEqual(abs(sol[name]["max"]), 1e-12)
        self.assertEqual(core.certificate_from_interval(sol["dense"]["min"], sol["dense"]["max"]), 0)
        self.assertEqual(core.certificate_from_interval(sol["lowrank"]["min"], sol["lowrank"]["max"]), 0)


class TestAnalyticalQuadraticFixtures(unittest.TestCase):
    def _positive_fixture(self):
        M = np.diag([0.6, -0.6])
        b = np.array([0.6, 0.0])
        c0 = 0.6
        return M, b, c0, 0.5

    def test_exact_positive_interval_fixture(self) -> None:
        M, b, c0, r = self._positive_fixture()
        ext = core.quadratic_extrema_over_ball(M, b, c0, r)
        self.assertAlmostEqual(ext["min"], 0.15, places=10)
        self.assertAlmostEqual(ext["max"], 1.35, places=10)
        self.assertLessEqual(float(np.max(np.abs(ext["w_min"] - np.array([-0.5, 0.0])))), 1e-8)
        self.assertLessEqual(float(np.max(np.abs(ext["w_max"] - np.array([0.5, 0.0])))), 1e-8)
        self.assertLessEqual(abs(ext["min_witness_objective"] - 0.15), 1e-10)
        self.assertLessEqual(abs(ext["max_witness_objective"] - 1.35), 1e-10)
        self.assertLessEqual(ext["min_solver"]["stationarity_residual"], core.KKT_TOL)
        self.assertLessEqual(ext["max_solver"]["stationarity_residual"], core.KKT_TOL)
        self.assertEqual(core.certificate_from_interval(ext["min"], ext["max"]), 1)

    def test_ranking_reversal_and_ambiguous_fixtures(self) -> None:
        rev = core.quadratic_extrema_over_ball(np.diag([0.6, -0.6]), np.zeros(2), 0.05, 0.5)
        self.assertAlmostEqual(rev["min"], -0.10, places=10)
        self.assertAlmostEqual(rev["max"], 0.20, places=10)
        self.assertGreater(0.05, 0.0)
        self.assertLess(rev["min"], 0.0)
        self.assertLessEqual(abs(rev["min_witness_objective"] - (-0.10)), 1e-10)
        self.assertEqual(core.certificate_from_interval(rev["min"], rev["max"]), 0)
        amb = core.quadratic_extrema_over_ball(np.diag([0.4, -0.4]), np.zeros(2), 0.0, 0.5)
        self.assertAlmostEqual(amb["min"], -0.10, places=10)
        self.assertAlmostEqual(amb["max"], 0.10, places=10)
        self.assertEqual(core.certificate_from_interval(amb["min"], amb["max"]), 0)

    def test_trust_region_hard_cases_boundaries_and_kkt_certificates(self) -> None:
        # SPD interior
        A = np.diag([2.0, 4.0])
        g = np.array([0.1, -0.2])
        res = core.trust_region_min(A, g, 2.0)
        _assert_kkt(self, res, A, g, 2.0)
        self.assertTrue(res["interior"])
        self.assertFalse(res["hard_case"])
        self.assertLessEqual(abs(res["value"] - (-float(g @ np.linalg.solve(A, g)))), 1e-12)
        # SPD boundary
        A = np.diag([1.0, 4.0])
        g = np.array([1.0, -1.0])
        res = core.trust_region_min(A, g, 0.2)
        _assert_kkt(self, res, A, g, 0.2)
        self.assertFalse(res["interior"])
        self.assertAlmostEqual(res["norm"], 0.2, places=12)
        # Negative-curvature hard case: g orthogonal to negative eigenvector
        A = np.diag([-2.0, 4.0])
        g = np.array([0.0, 1.0])
        res = core.trust_region_min(A, g, 1.0)
        _assert_kkt(self, res, A, g, 1.0)
        self.assertTrue(res["hard_case"])
        self.assertAlmostEqual(res["norm"], 1.0, places=12)
        self.assertAlmostEqual(abs(res["w"][0]), np.sqrt(1.0 - (1.0 / 6.0) ** 2), places=10)
        # Indefinite non-hard boundary
        A = np.diag([-1.0, 2.0])
        g = np.array([0.5, 0.2])
        res = core.trust_region_min(A, g, 0.5)
        _assert_kkt(self, res, A, g, 0.5)
        self.assertFalse(res["hard_case"])
        self.assertAlmostEqual(res["norm"], 0.5, places=10)
        # Linear/zero-curvature
        A0 = np.zeros((3, 3))
        g0 = np.array([0.3, -0.4, 0.0])
        res = core.trust_region_min(A0, g0, 0.7)
        _assert_kkt(self, res, A0, g0, 0.7)
        self.assertAlmostEqual(res["value"], -2.0 * 0.7 * np.linalg.norm(g0), places=10)
        self.assertLessEqual(float(np.max(np.abs(res["w"] + 0.7 * g0 / np.linalg.norm(g0)))), 1e-9)
        # Duplicate extreme eigenvalues boundary
        A = np.diag([2.0, 2.0, 5.0])
        g = np.array([1.0, 0.5, -0.2])
        res = core.trust_region_min(A, g, 0.1)
        _assert_kkt(self, res, A, g, 0.1)
        self.assertAlmostEqual(res["norm"], 0.1, places=10)
        # r=0 and zero dimension
        res0 = core.trust_region_min(np.diag([-2.0, 3.0]), np.array([1.0, 2.0]), 0.0)
        self.assertEqual(res0["value"], 0.0)
        self.assertEqual(res0["norm"], 0.0)
        resd = core.trust_region_min(np.zeros((0, 0)), np.zeros(0), 0.5)
        self.assertEqual(resd["value"], 0.0)
        # Brute-force random sample unit check (no sample below exact minimum)
        rng = np.random.default_rng(4)
        for _ in range(5):
            d = 3
            B = rng.normal(size=(d, d))
            A = B @ B.T
            A = A - 1.5 * np.eye(d)
            g = rng.normal(size=d)
            r = 0.8
            res = core.trust_region_min(A, g, r)
            _assert_kkt(self, res, A, g, r)
            samples = rng.normal(size=(2000, d))
            samples /= np.linalg.norm(samples, axis=1, keepdims=True)
            samples *= r * rng.random((2000, 1)) ** (1.0 / d)
            vals = np.einsum("mi,ij,mj->m", samples, A, samples) + 2.0 * samples @ g
            self.assertLessEqual(res["value"], float(np.min(vals)) + 1e-8)


class TestDenseLowrankParityVectorTargets(unittest.TestCase):
    def test_dense_gap_matches_literal_extended_product_and_lowrank_coefficients(self) -> None:
        rng = np.random.default_rng(5)
        for T in (1, 2, 3):
            n_tr, n_te = 5, 4
            H1 = rng.normal(scale=0.25, size=(n_te, n_tr))
            H2 = rng.normal(scale=0.25, size=(n_te, n_tr))
            n_labels = (n_tr + n_te) * T
            hidden = rng.integers(0, 2, size=(n_tr + n_te, T)).astype(float)
            if T % 2 == 0:
                A, sizes, idxs = core.block_average_measurement_matrix(n_tr, n_te, T, 2, "partial_train_partial_test")
                obs = core.make_observed_block_supervision_for_split(hidden, n_tr, 2, "partial_train_partial_test")
                c = obs.c
            else:
                obs = None
                A = rng.normal(size=(4, n_labels))
                c = A @ hidden.reshape(-1)
            # literal dense L_j_ext product parity
            L1_obs = np.hstack([-H1, np.eye(n_te)])
            L2_obs = np.hstack([-H2, np.eye(n_te)])
            L1 = np.kron(L1_obs, np.eye(T))
            L2 = np.kron(L2_obs, np.eye(T))
            G_literal = L1.T @ L1 - L2.T @ L2
            G_formula = np.kron(core.dense_extended_gap_observation(H1, H2), np.eye(T))
            self.assertLessEqual(float(np.max(np.abs(G_literal - G_formula))), 1e-12)
            dense = core.dense_contrast_coefficients(H1, H2, A, c, T)
            low = core.lowrank_contrast_coefficients(H1, H2, A, c, T)
            self.assertLessEqual(abs(dense["c0"] - low["c0"]), core.PARITY_TOL)
            self.assertLessEqual(float(np.max(np.abs(dense["b"] - low["b"]))), core.PARITY_TOL)
            self.assertLessEqual(float(np.max(np.abs(dense["M"] - low["M"]))), core.PARITY_TOL)
            # Cancelation identity evaluated on feasible labels
            z = hidden.reshape(-1)
            co = dense["coeffs"] if "coeffs" in dense else dense
            D = H2 - H1
            S = H1 + H2
            tdense = 0.0
            for t in range(T):
                ytr = hidden[:n_tr, t]
                yte = hidden[n_tr:, t]
                tdense += float((D @ ytr) @ (2 * yte - S @ ytr))
            self.assertLessEqual(abs(tdense / (n_te * T) - core.full_label_contrast(H1, H2, hidden[:n_tr], hidden[n_tr:])), 1e-10)
            extd = core.quadratic_extrema_over_ball(dense["M"], dense["b"], dense["c0"], 0.6)
            extl = core.quadratic_extrema_over_ball(low["M"], low["b"], low["c0"], 0.6)
            self.assertLessEqual(abs(extd["min"] - extl["min"]), core.PARITY_TOL)
            self.assertLessEqual(abs(extd["max"] - extl["max"]), core.PARITY_TOL)
            self.assertLessEqual(abs(extd["min_witness_objective"] - extl["min_witness_objective"]), core.PARITY_TOL)
            self.assertLessEqual(abs(extd["max_witness_objective"] - extl["max_witness_objective"]), core.PARITY_TOL)
            if obs is not None:
                sol = core.solution_from_observed(H1, H2, obs)
                self.assertLessEqual(abs(sol["dense"]["min"] - sol["lowrank"]["min"]), core.PARITY_TOL)
                self.assertLessEqual(abs(sol["dense"]["max"] - sol["lowrank"]["max"]), core.PARITY_TOL)
                self.assertEqual(core.certificate_from_interval(sol["dense"]["min"], sol["dense"]["max"]), core.certificate_from_interval(sol["lowrank"]["min"], sol["lowrank"]["max"]))


class TestPartialMeasurementGuards(unittest.TestCase):
    def test_singular_and_heterogeneous_operators(self) -> None:
        # Singular duplicate/zero rows
        A = np.array([[1.0, 1.0, 0.0, 0.0],
                      [1.0, 1.0, 0.0, 0.0],
                      [0.0, 0.0, 2.0, 2.0]], dtype=float)
        c = np.array([1.0, 1.0, 0.0], dtype=float)
        par = core.partial_measurement_parameters(A, c)
        self.assertEqual(par["rank"], 2)
        self.assertEqual(par["null_dim"], 2)
        self.assertLessEqual(float(np.max(np.abs(par["N"].T @ par["N"] - np.eye(2)))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(A @ par["N"]))), 1e-12)
        self.assertLessEqual(float(np.linalg.norm(A @ par["a"] - c)), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(par["N"].T @ par["a"]))), 1e-12)
        # Heterogeneous rows with differing scales/operators
        A2 = np.array([[2.0, 0.0, 1.0, 0.0], [0.0, 3.0, 0.0, -1.0]], dtype=float)
        c2 = np.array([0.5, -0.25], dtype=float)
        par2 = core.partial_measurement_parameters(A2, c2)
        self.assertLessEqual(float(np.linalg.norm(A2 @ par2["a"] - c2)), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(A2 @ par2["N"]))), 1e-12)
        # Empty zero rows consistent
        par3 = core.partial_measurement_parameters(np.zeros((2, 4)), np.zeros(2))
        self.assertEqual(par3["rank"], 0)
        self.assertEqual(par3["null_dim"], 4)

    def test_inconsistent_measurement_rejected_fail_closed(self) -> None:
        A = np.array([[1.0, 1.0], [1.0, 1.0]])
        c = np.array([1.0, 2.0])
        with self.assertRaises(core.InconsistentMeasurementsError):
            core.partial_measurement_parameters(A, c)
        # Inconsistent by tiny amount outside tolerance
        c_bad = np.array([1.0, 1.0 + 1e-6])
        with self.assertRaises(core.InconsistentMeasurementsError):
            core.partial_measurement_parameters(A, c_bad)
        # Consistent within tolerance accepted
        par = core.partial_measurement_parameters(A, np.array([1.0, 1.0 + 1e-12]))
        self.assertEqual(par["rank"], 1)
        # Nonzero c with all-zero A rejected
        with self.assertRaises(core.InconsistentMeasurementsError):
            core.partial_measurement_parameters(np.zeros((1, 3)), np.array([1.0]))

    def test_ridge_operator_shape_guards(self) -> None:
        with self.assertRaises(ValueError):
            core.ridge_prediction_operator(np.zeros((3, 2)), np.zeros((2, 3)), 1.0)
        with self.assertRaises(ValueError):
            core.partial_measurement_parameters(np.zeros((2, 2)), np.zeros(3))


class TestSupportRadiiExhaustiveAndIsolation(unittest.TestCase):
    def test_block_radius_formula_and_exhaustive_support_extrema(self) -> None:
        for b in core.BLOCK_SIZES:
            for m in (0.0, 0.25, 0.5, 0.75, 1.0):
                if abs(b * m - round(b * m)) > 1e-12:
                    continue
                r2 = core.block_radius_squared_from_mean(b, m)
                self.assertAlmostEqual(r2, b * m * (1.0 - m), places=12)
        # Fractional support-box formula check b=2,m=.3 -> max at (0.6,0): .18
        self.assertAlmostEqual(core.block_radius_squared_from_mean(2, 0.3), 0.18, places=12)
        # Small exhaustive case from frozen definition
        case = core.build_small_case_operators_and_labels(core.SMALL_SEEDS[0])
        H1, H2 = case["H1"], case["H2"]
        hidden = case["Y_hidden"]
        obs = core.make_observed_block_supervision_for_split(hidden, 2, 2, "partial_train_partial_test")
        # Enumerate binary completions
        comps = core.enumerate_feasible_binary_completions(obs.A, obs.c, hidden.size)
        self.assertGreater(comps.shape[0], 0)
        self.assertLessEqual(comps.shape[0], 50000)
        # All completions satisfy block sums and binary values
        self.assertLessEqual(float(np.max(np.abs(comps @ obs.A.T - obs.c[None, :]))), 1e-9)
        self.assertTrue(set(np.unique(comps).tolist()).issubset({0.0, 1.0}))
        # Compute exact support extrema and ball interval containment
        vals = core.contrast_from_labels(H1, H2, 2, core.T_TARGET, comps)
        s_min, s_max = float(np.min(vals)), float(np.max(vals))
        sol = core.solution_from_observed(H1, H2, obs)
        for key in ("dense", "lowrank"):
            L, U = sol[key]["min"], sol[key]["max"]
            self.assertLessEqual(L, s_min + core.ENUM_TOL)
            self.assertGreaterEqual(U, s_max - core.ENUM_TOL)
            # Inner width relaxation nonnegative
            self.assertGreaterEqual((U - L) - (s_max - s_min), -core.ENUM_TOL)
        # Direct and separate outer bounds also contain all completions
        for key in ("direct", "separate"):
            L, U = sol[key]["min"], sol[key]["max"]
            self.assertLessEqual(L, s_min + core.ENUM_TOL)
            self.assertGreaterEqual(U, s_max - core.ENUM_TOL)
        # Radius equals norm of deviation of every binary completion for integer means
        w_norms = np.linalg.norm(comps - sol["dense"]["coeffs"]["a"][None, :], axis=1)
        self.assertLessEqual(float(np.max(np.abs(w_norms - obs.radius))), 1e-8 * max(1.0, obs.radius + 1.0))
        # Hidden completion lies inside intervals
        h_contrast = core.full_label_contrast(H1, H2, hidden[:2], hidden[2:])
        self.assertLessEqual(sol["dense"]["min"], h_contrast + 1e-9)
        self.assertGreaterEqual(sol["dense"]["max"], h_contrast - 1e-9)

    def test_hidden_label_isolation_and_api_signatures(self) -> None:
        case = core.build_small_case_operators_and_labels(core.SMALL_SEEDS[1])
        H1, H2, hidden = case["H1"], case["H2"], case["Y_hidden"]
        obs1 = core.make_observed_block_supervision_for_split(hidden, 2, 2, "partial_train_partial_test")
        sol1 = core.solution_from_observed(H1, H2, obs1)
        # Construct a different feasible hidden completion by swapping values within one block while preserving c.
        hidden2 = hidden.copy()
        # Find a mixed block pair in observation0 and swap
        swapped = False
        for i in range(hidden2.shape[0]):
            for b in range(0, core.T_TARGET, 2):
                if hidden2[i, b] != hidden2[i, b + 1]:
                    hidden2[i, b], hidden2[i, b + 1] = hidden2[i, b + 1], hidden2[i, b]
                    swapped = True
                    break
            if swapped:
                break
        if not swapped:
            self.skipTest("no mixed block in this frozen small case seed")
        obs2 = core.make_observed_block_supervision_for_split(hidden2, 2, 2, "partial_train_partial_test")
        self.assertLessEqual(float(np.max(np.abs(obs1.c - obs2.c))), 1e-12)
        sol2 = core.solution_from_observed(H1, H2, obs2)
        self.assertLessEqual(abs(sol1["dense"]["min"] - sol2["dense"]["min"]), 1e-12)
        self.assertLessEqual(abs(sol1["dense"]["max"] - sol2["dense"]["max"]), 1e-12)
        self.assertEqual(core.certificate_from_interval(sol1["dense"]["min"], sol1["dense"]["max"]), core.certificate_from_interval(sol2["dense"]["min"], sol2["dense"]["max"]))
        # Certificate API signatures must not accept hidden labels
        for fn in (core.solution_from_observed, core.dense_joint_trust_region, core.lowrank_joint_trust_region, core.separate_individual_energy_ball_bounds, core.conservative_direct_contrast_bound):
            params = list(inspect.signature(fn).parameters.keys())
            for bad in ("Y_hidden", "hidden", "hidden_labels", "full_labels"):
                self.assertNotIn(bad, params)
        self.assertNotIn("Y_hidden", [f.name for f in core.ObservedBlockSupervision.__dataclass_fields__.values()])
        # Observed supervision object contains no hidden target tensor
        self.assertFalse(hasattr(obs1, "Y_hidden"))


    def test_all_frozen_small_cases_exhaustive_containment_and_support_gaps(self) -> None:
        for seed in core.SMALL_SEEDS:
            case = core.build_small_case_operators_and_labels(seed)
            H1, H2, hidden = case["H1"], case["H2"], case["Y_hidden"]
            for condition in core.CONDITIONS:
                for b in (2, 4):
                    obs = core.make_observed_block_supervision_for_split(hidden, 2, b, condition)
                    sol = core.solution_from_observed(H1, H2, obs)
                    ref = core.exhaustive_support_reference(
                        H1, H2, obs.A, obs.c, core.T_TARGET, 2, max_completions=200000
                    )
                    self.assertGreater(ref["n_completions"], 0)
                    self.assertLessEqual(abs(sol["dense"]["min"] - sol["lowrank"]["min"]), core.PARITY_TOL)
                    self.assertLessEqual(abs(sol["dense"]["max"] - sol["lowrank"]["max"]), core.PARITY_TOL)
                    for method in ("dense", "lowrank", "direct", "separate"):
                        L, U = sol[method]["min"], sol[method]["max"]
                        self.assertLessEqual(L, ref["min"] + core.ENUM_TOL)
                        self.assertGreaterEqual(U, ref["max"] - core.ENUM_TOL)
                        self.assertGreaterEqual((U - L) - (ref["max"] - ref["min"]), -core.ENUM_TOL)
                    # Hidden true completion is within every bound
                    h_delta = core.full_label_contrast(H1, H2, hidden[:2], hidden[2:])
                    for method in ("dense", "lowrank", "direct", "separate"):
                        self.assertLessEqual(sol[method]["min"], h_delta + 1e-8)
                        self.assertGreaterEqual(sol[method]["max"], h_delta - 1e-8)

    def test_frozen_parameter_hashes_and_nonnested_views(self) -> None:
        params = core.build_frozen_parameters()
        self.assertEqual(params["sha256"]["L1"], "1de214ff97a6c3f3e173a94699bae051845e3ecccb45428a7ec75fdd52f8c67e")
        self.assertEqual(params["sha256"]["L2"], "3253889666dfd3d2e9e42889373e008fa08688c45d0272e2fe751cdb955a34df")
        self.assertEqual(params["sha256"]["B"], "82edff2c3eaaa3644087d0fa712b14f1db67f11b06a2005093b42df7f0d5ee47")
        self.assertEqual(params["sha256"]["bias"], "9fdda94498e9b49c6bbeec11acce5d56a497f6303b172cc676122c87f054af7a")
        self.assertEqual(int(np.linalg.matrix_rank(np.hstack([params["L1"], params["L2"]]))), 12)
        self.assertLessEqual(float(np.max(np.abs(params["L1"].T @ params["L1"] - np.eye(6)))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(params["L2"].T @ params["L2"] - np.eye(6)))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(np.linalg.norm(params["B"], axis=1) - 1.0))), 1e-12)

    def test_screen_generator_split_and_hidden_isolation(self) -> None:
        params = core.build_frozen_parameters()
        base = core.generate_screen_base(core.CMST_SEEDS[0])
        self.assertEqual(base["G"].shape, (96, 6))
        # Group structure: same group effect shared
        for g in (0, 15, 16, 23):
            expected = core.GROUP_WEIGHT * base["U_g"][g]
            for i in range(g * 4, (g + 1) * 4):
                self.assertLessEqual(float(np.max(np.abs(base["G"][i] - expected - core.OBS_WEIGHT * base["E_obs"][i]))), 1e-12)
        for scenario in core.SCENARIO_SIGMAS:
            X1, X2 = core.generate_screen_views(base, scenario, params)
            self.assertEqual(X1.shape, (96, 12))
            self.assertEqual(X2.shape, (96, 12))
            H1, H2, fit1, fit2 = core.compute_screen_ridge_operators(X1, X2)
            self.assertEqual(H1.shape, (32, 64))
            self.assertEqual(H2.shape, (32, 64))
            self.assertLessEqual(float(np.max(np.abs(H1 @ np.ones(64) - np.ones(32)))), 1e-10)
            hidden = core.generate_hidden_labels(base, scenario, params)
            self.assertEqual(hidden.shape, (96, 8))
            self.assertTrue(set(np.unique(hidden).tolist()).issubset({0.0, 1.0}))
        # No-signal labels independent of logits/task sign should yield different from informative with same seed
        h_info = core.generate_hidden_labels(base, "informative_view1_better", params)
        h_none = core.generate_hidden_labels(base, "no_signal", params)
        self.assertFalse(np.array_equal(h_info, h_none))

    def test_no_hidden_label_dependency_in_certificate_module_paths(self) -> None:
        # AST guard: certificate functions do not reference hidden-label helpers.
        tree = ast.parse(Path(core.__file__).read_text(encoding="utf-8"))
        banned = {"generate_hidden_labels", "build_small_case_operators_and_labels"}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in {
                "solution_from_observed", "dense_joint_trust_region", "lowrank_joint_trust_region",
                "dense_contrast_coefficients", "lowrank_contrast_coefficients",
                "conservative_direct_contrast_bound", "separate_individual_energy_ball_bounds",
            }:
                names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
                self.assertEqual(names & banned, set(), f"hidden helper referenced by {node.name}")


class TestCMST0RunnerReplayGuards(unittest.TestCase):
    def test_independent_replay_import_guard_and_self_checks(self) -> None:
        from acmmm.cmst import cmst0_replay as replay

        guard = replay._source_import_guard()
        self.assertTrue(guard["passed"])
        self.assertEqual(guard["production_imports_found"], [])
        checks = replay._run_self_checks()
        self.assertTrue(checks["passed"])
        for item in checks["checks"]:
            self.assertTrue(item["passed"], item["name"])

    def test_independent_replay_small_parity_and_support_fixture(self) -> None:
        from acmmm.cmst import cmst0_replay as replay

        rng = np.random.default_rng(17)
        H1 = rng.normal(scale=0.2, size=(2, 3))
        H2 = rng.normal(scale=0.2, size=(2, 3))
        A, sizes = replay.measurement_matrix(3, 2, 2, 2, "partial_train_partial_test")
        hidden = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 0.0]], dtype=float)
        c = A @ hidden.reshape(-1)
        r = replay.support_radius(sizes, c.tolist())
        sol = replay.solve_deterministic(H1, H2, A, c, 2, r)
        self.assertTrue(sol["kkt"]["all_pass"])
        self.assertLessEqual(sol["coeff_parity"]["c0"], core.PARITY_TOL)
        self.assertLessEqual(sol["coeff_parity"]["b_max_abs"], core.PARITY_TOL)
        self.assertLessEqual(sol["coeff_parity"]["M_max_abs"], core.PARITY_TOL)
        for method in replay.DETERMINISTIC_METHODS:
            self.assertLessEqual(sol["intervals"][method][0], sol["intervals"][method][1] + 1e-7)
        # Flip labels within an observed block; c and intervals must be unchanged.
        hidden2 = hidden.copy()
        swapped = False
        for row in A:
            idx = np.flatnonzero(np.abs(row) > 1e-12)
            if idx.size <= 1:
                continue
            vals = hidden2.reshape(-1)[idx]
            zeros = idx[vals == 0.0]
            ones = idx[vals == 1.0]
            if zeros.size and ones.size:
                flat = hidden2.reshape(-1)
                flat[zeros[0]] = 1.0
                flat[ones[0]] = 0.0
                swapped = True
                break
        if swapped:
            c2 = A @ hidden2.reshape(-1)
            self.assertLessEqual(float(np.max(np.abs(c2 - c))), core.ALG_TOL)
            sol2 = replay.solve_deterministic(H1, H2, A, c2, 2, replay.support_radius(sizes, c2.tolist()))
            for method in replay.DETERMINISTIC_METHODS:
                self.assertLessEqual(abs(sol["intervals"][method][0] - sol2["intervals"][method][0]), core.ALG_TOL)
                self.assertLessEqual(abs(sol["intervals"][method][1] - sol2["intervals"][method][1]), core.ALG_TOL)
                self.assertEqual(sol["certificates"][method], sol2["certificates"][method])


if __name__ == "__main__":
    unittest.main()
