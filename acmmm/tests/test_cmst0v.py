"""CMST-0V self-contained analytical/fail-closed/replay-guard tests (no private data)."""

from __future__ import annotations

import unittest
from itertools import combinations, product

import numpy as np

from acmmm.cmst import cmst0v_core as core


class TestCMST0VExactSupportAndOrdering(unittest.TestCase):
    def test_measurement_matrix_matches_historical_core(self) -> None:
        from acmmm.cmst import cmst0_core as old_core

        for condition in ("full_train_partial_test", "partial_train_partial_test"):
            for b in (2, 4, 8):
                A, sizes, meta = core.measurement_matrix(3, 2, 8, b, condition)
                A_old, sizes_old, _ = old_core.block_average_measurement_matrix(3, 2, 8, b, condition)
                self.assertEqual(A.shape, A_old.shape)
                self.assertLessEqual(float(np.max(np.abs(A - A_old))), 1e-15)
                self.assertEqual(sizes, sizes_old)
                self.assertEqual(len(meta), len(sizes))

    def test_kronecker_ordering_production_and_historical_replay(self) -> None:
        from acmmm.cmst import cmst0_core as old_core
        from acmmm.cmst import cmst0_replay as old_replay

        rng = np.random.default_rng(20261223)
        for T_len in (2, 3):
            n_tr, n_te = 4, 3
            H1 = rng.normal(scale=0.25, size=(n_te, n_tr))
            H2 = rng.normal(scale=0.25, size=(n_te, n_tr))
            Ytr = rng.integers(0, 2, size=(n_tr, T_len)).astype(float)
            Yte = rng.integers(0, 2, size=(n_te, T_len)).astype(float)
            literal = core.verify_literal_kronecker_ordering(H1, H2, Ytr, Yte)
            self.assertTrue(literal["passed"])
            self.assertGreater(literal["wrong_ordering_residual_diff_max_abs"], 1e-6)
            self.assertLessEqual(literal["correct_ordering_parity_max_abs"], core.ALG_TOL)
            self.assertLessEqual(literal["gap_literal_vs_kron_diff_max_abs"], core.ALG_TOL)
            # Production CMST-0 dense/low-rank coefficients match literal L_obs⊗I_T coefficients.
            n_labels = (n_tr + n_te) * T_len
            A = rng.normal(size=(8, n_labels))
            z = rng.integers(0, 2, size=n_labels).astype(float)
            c = A @ z
            par = old_core.partial_measurement_parameters(A, c)
            a, N = par["a"], par["N"]
            L1_obs = np.hstack([-H1, np.eye(n_te)])
            L2_obs = np.hstack([-H2, np.eye(n_te)])
            L1 = np.kron(L1_obs, np.eye(T_len))
            L2 = np.kron(L2_obs, np.eye(T_len))
            Gap = L1.T @ L1 - L2.T @ L2
            denom = float(n_te * T_len)
            c0_lit = float(a @ (Gap @ a) / denom)
            b_lit = N.T @ (Gap @ a) / denom
            M_lit = N.T @ (Gap @ N) / denom
            prod = old_core.dense_contrast_coefficients(H1, H2, A, c, T_len)
            low = old_core.lowrank_contrast_coefficients(H1, H2, A, c, T_len)
            for out in (prod, low):
                self.assertLessEqual(abs(out["c0"] - c0_lit), core.PARITY_TOL)
                self.assertLessEqual(float(np.max(np.abs(out["b"] - b_lit))), core.PARITY_TOL)
                self.assertLessEqual(float(np.max(np.abs(out["M"] - M_lit))), core.PARITY_TOL)
            # Historical independent replay coeff_dense/coeff_risk use correct L_obs⊗I_T.
            rd = old_replay.coeff_dense(H1, H2, A, c, T_len)
            ra, rN = rd["a"], rd["N"]
            self.assertLessEqual(abs(rd["c0"] - float(ra @ (Gap @ ra) / denom)), core.PARITY_TOL)
            self.assertLessEqual(float(np.max(np.abs(rd["b"] - rN.T @ (Gap @ ra) / denom))), core.PARITY_TOL)
            self.assertLessEqual(float(np.max(np.abs(rd["M"] - 0.5 * ((rN.T @ (Gap @ rN) / denom) + (rN.T @ (Gap @ rN) / denom).T)))), core.PARITY_TOL)
            rr = old_replay.coeff_risk(H1, A, c, T_len)
            ra, rN = rr["a"], rr["N"]
            La = L1 @ ra
            LN = L1 @ rN
            self.assertLessEqual(abs(rr["c0"] - float(La @ La / denom)), core.PARITY_TOL)
            self.assertLessEqual(float(np.max(np.abs(rr["b"] - LN.T @ La / denom))), core.PARITY_TOL)
            self.assertLessEqual(float(np.max(np.abs(rr["M"] - 0.5 * ((LN.T @ LN / denom) + (LN.T @ LN / denom).T)))), core.PARITY_TOL)

    def test_exact_support_bounds_matches_bruteforce_and_block_parity(self) -> None:
        rng = np.random.default_rng(7)
        H1 = rng.normal(scale=0.3, size=(1, 2))
        H2 = rng.normal(scale=0.3, size=(1, 2))
        n_tr, n_te, T_len, b = 2, 1, 4, 2
        A, _sizes, meta = core.measurement_matrix(n_tr, n_te, T_len, b, "full_train_partial_test")
        # Observed labels chosen to include mixed test blocks.
        hidden = np.array([[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]])
        c = A @ hidden.reshape(-1)
        ex = core.exact_support_bounds_test_only(
            H1, H2, c, b, n_train_obs=n_tr, n_test_obs=n_te, target_len=T_len,
            condition="full_train_partial_test", verify_block_exhaustive=True,
        )
        # Independent brute force over all feasible test completions.
        Ytr = np.array([[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]])
        choices = []
        for local in range(T_len // b):
            m = float(c[n_tr * T_len + local])
            k = int(round(b * m))
            choices.append([tuple(comb) for comb in combinations(range(b), k)])
        vals = []
        for selection in product(*choices):
            Yte = np.zeros((n_te, T_len))
            for local, pat in enumerate(selection):
                for pos in pat:
                    Yte[0, local * b + pos] = 1.0
            vals.append(core.direct_contrast_from_labels(H1, H2, Ytr, Yte)["delta_direct"])
        self.assertGreater(len(vals), 1)
        self.assertLessEqual(abs(ex["min"] - min(vals)), core.ENUM_TOL)
        self.assertLessEqual(abs(ex["max"] - max(vals)), core.ENUM_TOL)
        self.assertEqual(set(np.unique(ex["z_min"]).tolist()), {0.0, 1.0})
        self.assertEqual(set(np.unique(ex["z_max"]).tolist()), {0.0, 1.0})
        self.assertLessEqual(ex["observed_parity_max_abs"], core.CONSTRAINT_TOL)
        self.assertLessEqual(ex["formula_parity_max_abs"], core.ALG_TOL)
        self.assertLessEqual(ex["linear_direct_max_abs"], core.ALG_TOL)
        self.assertGreater(ex["block_patterns_checked"], 0)

    def test_support_category_and_certificate_boundaries(self) -> None:
        self.assertEqual(core.certificate_sign_interval(1e-6, 2e-6), 1)
        self.assertEqual(core.certificate_sign_interval(-2e-6, -1e-6), -1)
        self.assertEqual(core.certificate_sign_interval(-1e-6, 1e-6), 0)
        self.assertEqual(core.certificate_sign_interval(0.0, 0.0), 0)
        self.assertEqual(core.support_category(0.1, 0.2), "positive_certificate")
        self.assertEqual(core.support_category(-0.2, -0.1), "negative_certificate")
        self.assertEqual(core.support_category(-0.1, 0.2), "genuine_opposite_sign_ambiguity")
        self.assertEqual(core.support_category(-0.1, 5e-10), "numerical_tie_or_zero_touch")
        self.assertEqual(core.support_category(0.0, 0.0), "numerical_tie_or_zero_touch")


class TestCMST0VConstructiveSearch(unittest.TestCase):
    def _small_problem_all_mixed(self, T_len: int = 8):
        n_tr, n_te, b = 2, 1, 2
        A, _sizes, _meta = core.measurement_matrix(n_tr, n_te, T_len, b, "partial_train_partial_test")
        # Every observed block has mean 0.5 (k=1), so c encodes no orientation info.
        labels = np.zeros((3, T_len))
        for obs in range(3):
            for local in range(T_len // 2):
                labels[obs, local * 2] = 1.0
        c = A @ labels.reshape(-1)
        return c

    def test_initializations_feasibility_and_deterministic_patterns(self) -> None:
        c = self._small_problem_all_mixed()
        prob = core.prepare_primary_problem(c, n_train_obs=2, n_test_obs=1, target_len=8, block_size=2)
        inits = core.initial_training_orientations(prob, seed=30000)
        self.assertEqual(len(inits), 16)
        mixed = prob["mixed_train_blocks"]
        m = len(mixed)
        self.assertGreater(m, 0)
        expected0 = np.zeros(m, dtype=np.int64)
        expected1 = np.ones(m, dtype=np.int64)
        expected2 = np.asarray([b["global_block_idx"] % 2 for b in mixed], dtype=np.int64)
        expected3 = np.asarray([b["obs_idx"] % 2 for b in mixed], dtype=np.int64)
        self.assertTrue(np.array_equal(inits[0], expected0))
        self.assertTrue(np.array_equal(inits[1], expected1))
        self.assertTrue(np.array_equal(inits[2], expected2))
        self.assertTrue(np.array_equal(inits[3], expected3))
        for r in range(4, 16):
            rng = np.random.default_rng([core.CMST0V_INIT_SEED, 30000, 4000 + r])
            expected = rng.integers(0, 2, size=m).astype(np.int64)
            self.assertTrue(np.array_equal(inits[r], expected))
        for orient in inits:
            Y = core.make_training_labels(prob, orient)
            self.assertTrue(set(np.unique(Y).tolist()).issubset({0.0, 1.0}))
            # Every observed training block must match its k count.
            Yblk = Y.reshape(2, 4, 2).sum(axis=2)
            self.assertTrue(np.array_equal(Yblk, prob["k_train"]))

    def test_conditional_test_optimization_matches_bruteforce(self) -> None:
        c = self._small_problem_all_mixed()
        prob = core.prepare_primary_problem(c, n_train_obs=2, n_test_obs=1, target_len=8, block_size=2)
        inits = core.initial_training_orientations(prob, seed=30000)
        Ytr = core.make_training_labels(prob, inits[0])
        rng = np.random.default_rng(11)
        H1 = rng.normal(scale=0.2, size=(1, 2))
        H2 = rng.normal(scale=0.2, size=(1, 2))
        cond = core.conditional_test_extrema(prob, H1, H2, Ytr, return_labels=True)
        # Brute force all 2^4 test orientations (all four test blocks are mixed k=1).
        patterns = [((1.0, 0.0), (0.0, 1.0)) for _ in range(4)]
        vals = []
        for sel in product(*[range(2) for _ in range(4)]):
            Yte = np.zeros((1, 8))
            for local, choice in enumerate(sel):
                Yte[0, local * 2 : local * 2 + 2] = patterns[local][choice]
            vals.append(core.direct_contrast_from_labels(H1, H2, Ytr, Yte)["delta_direct"])
        self.assertLessEqual(abs(cond["delta_min"] - min(vals)), core.ALG_TOL)
        self.assertLessEqual(abs(cond["delta_max"] - max(vals)), core.ALG_TOL)
        self.assertEqual(set(np.unique(cond["Y_test_min"]).tolist()), {0.0, 1.0})
        self.assertEqual(set(np.unique(cond["Y_test_max"]).tolist()), {0.0, 1.0})
        # Ties: zero predictors make every completion Delta=0; stable assignments deterministic.
        z = np.zeros((1, 2))
        cond_tie = core.conditional_test_extrema(prob, z, z, Ytr, return_labels=True)
        self.assertEqual(cond_tie["delta_min"], 0.0)
        self.assertEqual(cond_tie["delta_max"], 0.0)
        self.assertTrue(np.array_equal(cond_tie["Y_test_min"], np.tile([1.0, 0.0], (1, 4))))
        self.assertTrue(np.array_equal(cond_tie["Y_test_max"], np.tile([0.0, 1.0], (1, 4))))

    def test_search_provably_ambiguous_and_unresolved_cases(self) -> None:
        c = self._small_problem_all_mixed()
        # H1=0, H2=[1,0] gives p2 equal to training row0; with all blocks k=1 the
        # conditional min/max are opposite-signed for every orientation.
        H1 = np.zeros((1, 2))
        H2 = np.array([[1.0, 0.0]])
        res = core.search_constructive_ambiguity(
            H1, H2, c, seed=30000, n_train_obs=2, n_test_obs=1, target_len=8, block_size=2,
        )
        self.assertEqual(res["classification"], "PROVABLY AMBIGUOUS")
        self.assertTrue(res["robust_opposite_sign"])
        self.assertLess(res["best_min_delta"], -core.CERT_EPS)
        self.assertGreater(res["best_max_delta"], core.CERT_EPS)
        self.assertTrue(res["witness_min_verification"]["passed"])
        self.assertTrue(res["witness_max_verification"]["passed"])
        self.assertLessEqual(res["opposite_witness_measurement_parity"], core.CONSTRAINT_TOL)
        # Identical zero predictors => all completions Delta=0 => UNRESOLVED, not certified.
        res_un = core.search_constructive_ambiguity(
            np.zeros((1, 2)), np.zeros((1, 2)), c, seed=30000,
            n_train_obs=2, n_test_obs=1, target_len=8, block_size=2,
        )
        self.assertEqual(res_un["classification"], "UNRESOLVED")
        self.assertFalse(res_un["robust_opposite_sign"])
        self.assertTrue(res_un["numerical_tie_endpoint"])
        self.assertAlmostEqual(res_un["best_min_delta"], 0.0, places=12)
        self.assertAlmostEqual(res_un["best_max_delta"], 0.0, places=12)
        self.assertTrue(res_un["witness_min_verification"]["passed"])
        self.assertTrue(res_un["witness_max_verification"]["passed"])

    def test_search_guard_and_replay_import_erratum_guards(self) -> None:
        guard = core.hidden_label_search_guard()
        self.assertTrue(guard["passed"])
        self.assertEqual(guard["suspicious_args"], {})
        self.assertEqual(guard["suspicious_references"], {})
        self.assertEqual(len(guard["restricted_functions_found"]), 7)
        from acmmm.cmst import cmst0v_replay as replay

        rg = replay.source_import_guard()
        self.assertTrue(rg["passed"])
        self.assertEqual(rg["production_imports_found"], [])
        ec = replay.replay_erratum_check()
        self.assertTrue(ec["passed"])
        for item in ec["checks"]:
            self.assertTrue(item["passed"])
            self.assertGreater(item["wrong_ordering_residual_diff_max_abs"], 1e-6)


if __name__ == "__main__":
    unittest.main()
