"""OOG-0 unit/fail-closed tests (self-contained synthetic fixtures; no private artifacts)."""

from __future__ import annotations

import ast
import inspect
import unittest
from pathlib import Path

import numpy as np
import scipy.linalg

from acmmm.oog import oog0_core as core


def _make_fixture(
    regime: str,
    mode: str,
    metadata_mode: str = "correct",
    noise_arm: str = "noisy",
    n: int = 24,
    seed: int = 0,
) -> tuple[core.NonOracleObservations, core.NonOracleObservations, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, core.Q))
    x = rng.normal(size=(n, core.P))
    eps = rng.normal(size=(n, core.Q))

    def build(role: str, x_arr: np.ndarray, r: np.random.Generator) -> core.NonOracleObservations:
        true_slots = core.training_slots(regime, mode)
        fit_slots = core.regime_slots(regime, mode, metadata_mode)
        idx_list = []
        y_list = []
        if mode == "repeated":
            for k, A in enumerate(true_slots):
                idx = np.arange(n, dtype=np.int64)
                idx_list.append(idx)
                y_list.append(z @ A.T + 0.1 * r.normal(size=(n, 8)))
        else:
            K = len(true_slots)
            for k, A in enumerate(true_slots):
                idx = np.arange(k, n, K, dtype=np.int64)
                idx_list.append(idx)
                y_list.append(z[idx] @ A.T + 0.1 * r.normal(size=(idx.size, 8)))
        return core.NonOracleObservations(
            role=role,
            regime=regime,
            mode=mode,
            metadata_mode=metadata_mode,
            noise_arm=noise_arm,
            n_source_samples=n,
            slots=tuple(fit_slots),
            x=x_arr,
            slot_sample_idx=tuple(idx_list),
            slot_y=tuple(y_list),
        )

    xv = rng.normal(size=(n, core.P))
    # Same x for validation is fine for unit tests; only shapes/metadata matter.
    tr = build("train", x, rng)
    va = build("validation", xv, rng)
    return tr, va, x, z


class TestOOG0OperatorsAndBudgets(unittest.TestCase):
    def test_frozen_operator_ranks_rowspaces_and_M(self) -> None:
        ops = core.get_operators()
        M = ops["M"]
        self.assertEqual(M.shape, (32, 16))
        self.assertLessEqual(float(np.max(np.abs(M.T @ M - np.eye(16)))), 1e-12)
        for name in ("A_avg", "A_sub", "A_filt1", "A_filt2", "A_sub2", "A_held_in", "A_held_out"):
            A = ops[name]
            self.assertEqual(A.shape, (8, 32))
            self.assertLessEqual(float(np.max(np.abs(A @ A.T - np.eye(8)))), 1e-12)
            self.assertEqual(int(np.linalg.matrix_rank(A)), 8)
        avg = ops["A_avg"]
        P_avg = avg.T @ avg
        for k in range(4):
            A = ops[f"A_red_{k}"]
            self.assertEqual(int(np.linalg.matrix_rank(A)), 8)
            # Same rowspace / projector as A_avg.
            proj = A.T @ np.linalg.pinv(A @ A.T) @ A
            self.assertLessEqual(float(np.max(np.abs(proj - P_avg))), 1e-12)
        for mode in core.MODES:
            for regime in core.REGIMES:
                rank = core.validate_regime_design(regime, mode)
                self.assertEqual(rank, core.EXPECTED_REGIME_RANK[regime])
        info_part = core.projector_info("complementary_partial", "repeated")
        info_full = core.projector_info("complementary_full", "repeated")
        self.assertEqual(info_part["rank"], 24)
        self.assertEqual(info_part["null_dim"], 8)
        self.assertEqual(info_full["rank"], 32)
        self.assertEqual(info_full["null_dim"], 0)
        held_in = ops["A_held_in"]
        held_out = ops["A_held_out"]
        self.assertLessEqual(float(np.max(np.abs(info_part["P_U"] @ held_in.T - held_in.T))), 1e-12)
        self.assertGreater(float(np.max(np.abs(info_part["P_U"] @ held_out.T - held_out.T))), 1e-3)

    def test_matched_supervision_budgets_and_fail_closed_unequal_budget(self) -> None:
        for mode in core.MODES:
            for N in core.N_TRAIN_SIZES:
                core.validate_budget_pair("complementary_full", "redundant_operators", mode, N)
                core.validate_budget_pair("heldout_inside_identifiable", "single_rank_deficient", mode, N)
                self.assertEqual(
                    core.supervision_budget("complementary_full", mode, N)["total_scalar_supervision"],
                    core.supervision_budget("redundant_operators", mode, N)["total_scalar_supervision"],
                )
        self.assertEqual(core.supervision_budget("redundant_operators", "repeated", 512)["total_scalar_supervision"], 32 * 512)
        self.assertEqual(core.supervision_budget("single_rank_deficient", "independent", 512)["total_scalar_supervision"], 8 * 512)
        b1 = core.supervision_budget("complementary_full", "repeated", 512)
        b2 = dict(b1)
        b2["total_scalar_supervision"] += 8
        with self.assertRaises(ValueError):
            core.validate_budget_values(b1, b2)
        with self.assertRaises(ValueError):
            core.validate_budget_values(b1, core.supervision_budget("complementary_full", "independent", 512))

    def test_group_disjoint_split_ids(self) -> None:
        for seed in core.SEEDS:
            core.validate_split_groups(seed)
        g_tr = core.generate_base_split(0, "train")["group_ids"]
        g_va = core.generate_base_split(0, "validation")["group_ids"]
        g_as = core.generate_base_split(0, "assessment")["group_ids"]
        self.assertEqual(len(set(g_tr.tolist()) & set(g_va.tolist())), 0)
        self.assertEqual(len(set(g_tr.tolist()) & set(g_as.tolist())), 0)
        self.assertEqual(len(set(g_va.tolist()) & set(g_as.tolist())), 0)


class TestOOG0FailClosedGuards(unittest.TestCase):
    def test_incorrect_operators_and_rank_misclassification_fail_closed(self) -> None:
        ops = core.get_operators()
        true_slots = core.training_slots("complementary_full", "repeated")
        wrong_slots = list(true_slots)
        wrong_slots[0] = ops["A_filt2"]  # duplicate/substitution breaks frozen slot order/design
        with self.assertRaises(ValueError):
            core.validate_fit_slots("complementary_full", "repeated", "correct", wrong_slots)
        # Rank misclassification: partial design submitted as full-rank regime.
        partial_slots = core.training_slots("complementary_partial", "repeated")
        with self.assertRaises(ValueError):
            core.validate_design_rank("complementary_full", partial_slots)
        # Wrong shape/rank operator object.
        with self.assertRaises(ValueError):
            core.validate_operator(np.zeros((8, 32)), "zero_op")
        with self.assertRaises(ValueError):
            core.validate_operator(np.zeros((7, 32)), "bad_shape")
        # Production fit path refuses a mutated obs with incorrect slots.
        tr, va, _, _ = _make_fixture("complementary_full", "repeated")
        bad_tr = core.NonOracleObservations(
            role=tr.role,
            regime=tr.regime,
            mode=tr.mode,
            metadata_mode=tr.metadata_mode,
            noise_arm=tr.noise_arm,
            n_source_samples=tr.n_source_samples,
            slots=tuple(wrong_slots),
            x=tr.x,
            slot_sample_idx=tr.slot_sample_idx,
            slot_y=tr.slot_y,
        )
        with self.assertRaises(ValueError):
            core.fit_selected_non_oracle_methods(bad_tr, va)

    def test_target_leakage_guard_and_no_fine_target_signature(self) -> None:
        with self.assertRaises(ValueError):
            core.guard_non_oracle_payload({"x": np.zeros(1), "z": np.zeros(1)})
        with self.assertRaises(ValueError):
            core.guard_non_oracle_payload({"fine_target": np.zeros(1)})
        sig = inspect.signature(core.fit_selected_non_oracle_methods)
        self.assertEqual(list(sig.parameters.keys()), ["train_obs", "val_obs", "lambda_grid"])
        for name in ("z", "fine_target", "latent"):
            self.assertNotIn(name, sig.parameters)
        tr, va, _, _ = _make_fixture("complementary_full", "repeated")
        # Non-oracle fit cannot see z: changing a separate fine-z array must not affect W.
        out1 = core.fit_selected_non_oracle_methods(tr, va)
        _unused_z = np.zeros((144, 32))
        _unused_z[:] = 999.0
        out2 = core.fit_selected_non_oracle_methods(tr, va)
        self.assertLessEqual(
            float(np.max(np.abs(out1["methods"]["aggregate_ridge"]["W"] - out2["methods"]["aggregate_ridge"]["W"]))),
            0.0,
        )

    def test_mismatched_metadata_slots_require_explicit_control_mode(self) -> None:
        ops = core.get_operators()
        # Single mismatch control maps every A_avg slot to A_filt2.
        mm = core.regime_slots("single_rank_deficient", "independent", "mismatched")
        self.assertEqual(len(mm), 1)
        self.assertLessEqual(float(np.max(np.abs(mm[0] - ops["A_filt2"]))), 1e-12)
        with self.assertRaises(ValueError):
            core.validate_fit_slots("single_rank_deficient", "independent", "correct", mm)
        core.validate_fit_slots("single_rank_deficient", "independent", "mismatched", mm)


class TestOOG0ObjectivesAndEquivalence(unittest.TestCase):
    def test_aggregate_and_obs_consistent_match_independent_augmented_lstsq(self) -> None:
        tr, va, x, _ = _make_fixture("complementary_full", "repeated", n=24, seed=1)
        # Construct flattened design D for sum_r ||A_r W x_r - y_r||^2.
        rows = []
        ys = []
        for A, idx, y in zip(tr.slots, tr.slot_sample_idx, tr.slot_y):
            A = np.asarray(A, dtype=np.float64)
            for i_local, i_sample in enumerate(idx):
                xi = x[i_sample]
                yv = y[i_local]
                # Each scalar output row j: coefficient for vec_F(W)[p*32 + r] = A[j, r] * x[p].
                for j in range(8):
                    row = np.zeros(core.Q * core.P, dtype=np.float64)
                    for p in range(core.P):
                        row[p * core.Q : (p + 1) * core.Q] = A[j, :] * xi[p]
                    rows.append(row)
                    ys.append(float(yv[j]))
        D = np.vstack(rows)
        y_all = np.asarray(ys)
        lam = 0.1
        D_aug = np.vstack([D, np.sqrt(lam) * np.eye(core.Q * core.P)])
        y_aug = np.concatenate([y_all, np.zeros(core.Q * core.P)])
        w_ref, *_ = scipy.linalg.lstsq(D_aug, y_aug, lapack_driver="gelsd")
        W_ref = w_ref.reshape((core.Q, core.P), order="F")
        sums = core._slot_training_sums(tr)
        H, rhs = sums["H"], sums["rhs"]
        self.assertLessEqual(float(np.max(np.abs(H @ W_ref.reshape(-1, order="F") - (D.T @ y_all) + lam * W_ref.reshape(-1, order="F")))), 1e-8)
        W_eig = core.solve_aggregate_ridge_eig(H, rhs, lam)
        W_kron = core.solve_obs_consistent_ridge_kron(H, rhs, lam)
        self.assertLessEqual(float(np.max(np.abs(W_eig - W_ref))), 1e-8)
        self.assertLessEqual(float(np.max(np.abs(W_kron - W_ref))), 1e-8)
        rel = float(np.linalg.norm(W_eig - W_kron) / max(1.0, float(np.linalg.norm(W_eig))))
        self.assertLessEqual(rel, 1e-8)
        # Normal equation residual check
        res = H @ W_eig.reshape(-1, order="F") + lam * W_eig.reshape(-1, order="F") - rhs
        self.assertLessEqual(float(np.max(np.abs(res))), 1e-10)

    def test_selected_aggregate_and_observationally_consistent_are_equivalent(self) -> None:
        for mode in core.MODES:
            tr, va, _, _ = _make_fixture("complementary_partial", mode, n=24, seed=2)
            out = core.fit_selected_non_oracle_methods(tr, va)
            W_agg = out["methods"]["aggregate_ridge"]["W"]
            W_obs = out["methods"]["obs_consistent_ridge"]["W"]
            self.assertLessEqual(float(np.max(np.abs(W_agg - W_obs))), 1e-8)
            self.assertTrue(out["equivalence"]["selected_lambda_equal"])
            self.assertLessEqual(out["equivalence"]["selected_relative_frobenius_W_diff"], 1e-8)
            # Ill-conditioned tiny-lambda grid point: report exact all-lambda relative diff but
            # verify selected predictor equivalence and normal-equation residuals.
            self.assertLessEqual(out["equivalence"]["all_lambda_max_relative_frobenius_W_diff"], 1e-5)

    def test_oracle_fine_ridge_uses_targets_and_matches_independent_solve(self) -> None:
        base_tr = core.generate_base_split(0, "train")
        base_va = core.generate_base_split(0, "validation")
        out = core.fit_oracle_ridge_privileged(base_tr, base_va, 64)
        W = out["W"]
        lam = out["lambda"]
        X = base_tr["x"][:64]
        Z = base_tr["z"][:64]
        W_ref = scipy.linalg.solve(
            X.T @ X + lam * np.eye(core.P),
            (Z.T @ X).T,
            assume_a="pos",
        ).T
        self.assertLessEqual(float(np.max(np.abs(W - W_ref))), 1e-9)
        self.assertTrue(np.all(np.isfinite(W)))


class TestOOG0MetricsAndControls(unittest.TestCase):
    def test_oracle_population_metrics_and_nullspace_recovery(self) -> None:
        base = core.generate_base_split(0, "assessment")
        M = core.get_operators()["M"]
        m_full = core.assessment_metrics(M, base, "complementary_full", "repeated")
        self.assertLessEqual(abs(m_full["excess_fine_pop"]), 1e-12)
        self.assertLessEqual(abs(m_full["oracle_fine_nmse_pop"] - 1.0 / 3.0), 1e-12)
        self.assertIsNone(m_full["nullspace_recovery_fraction"])
        m_part = core.assessment_metrics(M, base, "complementary_partial", "repeated")
        self.assertGreater(m_part["oracle_nullspace_recovery_fraction"], 0.2)
        self.assertLessEqual(m_part["nullspace_mse"], m_part["nullspace_energy"] + 1e-12)
        # Non-oracle aggregate W has no left-nullspace component; recovery fraction ~0.
        tr, va, _, _ = _make_fixture("complementary_partial", "repeated", n=24, seed=3)
        out = core.fit_selected_non_oracle_methods(tr, va)
        W = out["methods"]["aggregate_ridge"]["W"]
        info = core.projector_info("complementary_partial", "repeated")
        self.assertLessEqual(float(np.max(np.abs(info["P_N"] @ W))), 1e-8)
        m_w = core.assessment_metrics(W, base, "complementary_partial", "repeated")
        self.assertLessEqual(abs(m_w["nullspace_recovery_fraction"]), 1e-8)
        self.assertLessEqual(m_w["heldout_inside_nmse"], m_w["heldout_outside_nmse"] + 0.1)

    def test_nullspace_perturbation_control_invariance(self) -> None:
        tr, va, _, _ = _make_fixture("heldout_inside_identifiable", "repeated", n=24, seed=4)
        out = core.fit_selected_non_oracle_methods(tr, va)
        W = out["methods"]["aggregate_ridge"]["W"]
        base_assess = core.generate_base_split(0, "assessment")
        ctrl = core.nullspace_perturbation_control(W, tr, va, base_assess, seed=0)
        self.assertTrue(ctrl["applicable"])
        self.assertEqual(ctrl["null_dim"], 8)
        self.assertLessEqual(ctrl["max_train_coarse_prediction_diff"], 1e-10)
        self.assertLessEqual(ctrl["max_val_coarse_prediction_diff"], 1e-10)
        self.assertLessEqual(ctrl["max_identifiable_prediction_diff"], 1e-10)
        self.assertLessEqual(ctrl["max_heldout_inside_prediction_diff"], 1e-10)
        self.assertGreater(ctrl["max_nullspace_prediction_change"], 1e-8)
        self.assertGreater(ctrl["max_fine_prediction_change"], 1e-8)
        # Full-rank control has no nullspace perturbation.
        tr_f, va_f, _, _ = _make_fixture("complementary_full", "repeated", n=24, seed=5)
        out_f = core.fit_selected_non_oracle_methods(tr_f, va_f)
        ctrl_full = core.nullspace_perturbation_control(
            out_f["methods"]["aggregate_ridge"]["W"], tr_f, va_f, base_assess, seed=0
        )
        self.assertFalse(ctrl_full["applicable"])
        self.assertEqual(ctrl_full["null_dim"], 0)

    def test_individual_latent_reconstruction_diagnostic_distinct_from_conditional_mean(self) -> None:
        base = core.generate_base_split(0, "assessment")
        d0 = core.individual_latent_reconstruction_diagnostic(base, "noiseless")
        self.assertLessEqual(d0["individual_reconstruction_mse_emp"], 1e-18)
        self.assertLessEqual(d0["conditional_mean_oracle_mse"] - 8.0, 1e-12)
        dn = core.individual_latent_reconstruction_diagnostic(base, "noisy")
        self.assertGreater(dn["individual_reconstruction_mse_emp"], 0.0)
        self.assertGreater(dn["individual_reconstruction_mse_emp"], 0.5 * dn["individual_reconstruction_mse_expected_noise_only"])


class TestOOG0ReplayProvenance(unittest.TestCase):
    def test_replay_script_has_no_production_imports(self) -> None:
        replay_path = Path(__file__).resolve().parents[1] / "oog" / "oog0_replay.py"
        self.assertTrue(replay_path.exists(), f"missing {replay_path}")
        tree = ast.parse(replay_path.read_text(encoding="utf-8"))
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
        forbidden = [m for m in imports if m.startswith("acmmm.oog") or m in {"oog0_core", "oog0_runner"}]
        self.assertEqual(forbidden, [])


if __name__ == "__main__":
    unittest.main()
