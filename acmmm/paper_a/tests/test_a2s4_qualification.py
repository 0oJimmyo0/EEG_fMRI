"""A2-S4 public-safe qualification, regression and resource tests."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import unittest
from pathlib import Path

import numpy as np

RECEIPTS = Path(__file__).resolve().parents[1] / "receipts"
PAPER_A = Path(__file__).resolve().parents[1]
WORKTREE = Path(__file__).resolve().parents[3]


def _load(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canon(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class TestA2S4Qualification(unittest.TestCase):
    def test_scope_receipts_links_freeze_and_historical_preservation(self) -> None:
        t1 = _load("A2S4_TASK1_FIDELITY_RECEIPT.json")
        t2 = _load("A2S4_TASK2_VERIFICATION_RECEIPT.json")
        fr = _load("A2S4_PROTOCOL_FREEZE_RECEIPT.json")
        pilot = _load("A2S4_RUNTIME_PILOT_RECEIPT.json")
        exp = _load("A2S4_EXPERIMENT_RESULTS_RECEIPT.json")
        replay = _load("A2S4_INDEPENDENT_REPLAY_RECEIPT.json")
        res = _load("A2S4_RESOURCE_ACCOUNTING_RECEIPT.json")
        cfg_path = PAPER_A / "A2S4_FROZEN_EXPERIMENT_CONFIG.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(t1["status"], "A2S4_TASK1_OFFICIAL_BENCHMARK_FIDELITY_VERIFIED")
        self.assertTrue(t1["all_checks_passed"])
        self.assertTrue(all(t1["checks"].values()))
        self.assertEqual(t2["status"], "A2S4_TASK2_MODELS_SELECTION_VERIFIED_BEFORE_FREEZE")
        self.assertTrue(t2["all_checks_passed"])
        self.assertTrue(all(t2["checks"].values()))
        self.assertEqual(fr["status"], "A2S4_TASK2_PROTOCOL_FROZEN_BEFORE_PILOT_AND_EVALUATION")
        self.assertTrue(fr["all_validation_checks_passed"])
        self.assertTrue(all(fr["validation_checks"].values()))
        self.assertEqual(fr["public_config_sha256"], _sha(cfg_path))
        cfg_canon = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(fr["config_canonical_sha256"], hashlib.sha256(cfg_canon).hexdigest())
        self.assertEqual(cfg["task1_fidelity_receipt_sha256"], _sha(RECEIPTS / "A2S4_TASK1_FIDELITY_RECEIPT.json"))
        self.assertEqual(cfg["task2_verification_receipt_sha256"], _sha(RECEIPTS / "A2S4_TASK2_VERIFICATION_RECEIPT.json"))
        self.assertEqual(cfg["starting_head"], "002b8b2abbe4af812aa92da7eb23fe8504050d96")
        self.assertEqual(cfg["official_references_and_environment"]["CoMM_commit"], "f1fc87f889892ac6d61ee31659e0f1c46c249d58")
        self.assertEqual(cfg["official_references_and_environment"]["resnet18_weights_sha256"],
                         "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec")
        self.assertEqual(cfg["task3_prospective_experiment"]["statistical_procedure"]["practical_superiority_threshold_nats"], 0.005)
        self.assertEqual(cfg["task3_prospective_experiment"]["primary_contrasts"]["list"],
                         ["C_vs_B_separate_regularization_benefit", "C_vs_A_incremental_interaction_utility",
                          "C_vs_D_exact_additive_fallback_contribution", "C_vs_E1_rank1_capacity_competitiveness",
                          "C_vs_E4_rank4_capacity_competitiveness", "C_vs_F_conventional_selection_competitiveness"])
        self.assertEqual(cfg["task3_prospective_experiment"]["full_design"]["budgets"], [256, 1024, 4096])
        self.assertEqual(cfg["task3_prospective_experiment"]["reduced_design"]["tasks"], ["synergy", "share"])
        self.assertEqual(cfg["task3_prospective_experiment"]["reduced_design"]["budgets"], [256, 1024])
        self.assertEqual(cfg["task2_models_and_selection"]["penalty_grids"]["C_candidate_count"], 72)
        self.assertEqual(cfg["task2_models_and_selection"]["penalty_grids"]["D_candidate_count"], 64)
        self.assertEqual(cfg["task2_models_and_selection"]["penalty_grids"]["matched_search_budget_sensitivity"]["grid_36_count"], 36)
        self.assertEqual(cfg["task1_fidelity_checks"]["generation_seeds"], [42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042])
        # Pilot deterministic selection and experiment consistency.
        self.assertEqual(pilot["status"], "A2S4_TASK3_RUNTIME_PILOT_COMPLETED")
        self.assertTrue(pilot["synthetic_smoke_only"])
        self.assertTrue(pilot["no_scoring_outcomes_used"])
        expected_design = "FULL" if float(pilot["projected_total_cpu_hours_full"]) <= 20.0 else "REDUCED"
        self.assertEqual(pilot["selected_design"], expected_design)
        self.assertEqual(exp["executed_design"], expected_design)
        self.assertIn(exp["executed_design"], ("FULL", "REDUCED"))
        self.assertEqual(exp["frozen_config_sha256"], _sha(cfg_path))
        self.assertEqual(exp["runtime_pilot_receipt_sha256"], _sha(RECEIPTS / "A2S4_RUNTIME_PILOT_RECEIPT.json"))
        self.assertEqual(exp["protocol_freeze_receipt_sha256"], _sha(RECEIPTS / "A2S4_PROTOCOL_FREEZE_RECEIPT.json"))
        self.assertEqual(exp["status"], "A2S4_TASK3_EXPERIMENT_COMPLETED_PENDING_INDEPENDENT_REPLAY")
        self.assertEqual(len(exp["structured_conclusions"]), 5)
        self.assertEqual(len(cfg["task3_prospective_experiment"]["primary_contrasts"]["list"]), 6)
        self.assertTrue(exp["historical_status_preserved"]["a2s3r_classification"] == "REGULARIZATION_DEPENDENT")
        self.assertEqual(exp["historical_status_preserved"]["a2l_final_classification"], "NOT_QUALIFIED")
        self.assertEqual(exp["historical_status_preserved"]["a2s2_decision"], "SCREENING_DOES_NOT_PROGRESS")
        # Replay verification.
        self.assertEqual(replay["status"], "VERIFIED")
        self.assertTrue(replay["all_checks_passed"])
        self.assertGreaterEqual(replay["fail_closed_checks"], 30)
        self.assertGreater(replay["total_checks"], 500)
        self.assertEqual(replay["replay_selected_design"], expected_design)
        self.assertEqual(replay["historical_status_preserved"]["a2s3r_classification_preserved"], "REGULARIZATION_DEPENDENT")
        self.assertTrue(replay["historical_status_preserved"]["a2s3_preserved"])
        self.assertTrue(replay["historical_status_preserved"]["a2s2_negative_decision_preserved"])
        self.assertLessEqual(replay["replay_feature_reextract_max_abs_diff"], 1e-5)
        self.assertGreaterEqual(replay["replay_condition_count"], 80)
        # Resource accounting.
        self.assertIn(res["status"], ("WITHIN_A2S4_CEILINGS", "A2S4_CPU_CEILING_ESTIMATE_OVERRUN_DISCLOSED_OTHER_CAPS_WITHIN"))
        self.assertTrue(res.get("all_non_cpu_caps_passed", res["all_caps_passed"]))
        for k, v in res["checks"].items():
            if k == "cpu_within_24h_cap" and res["status"] != "WITHIN_A2S4_CEILINGS":
                self.assertFalse(v)
            else:
                self.assertTrue(v, k)
        if res["status"] != "WITHIN_A2S4_CEILINGS":
            self.assertTrue(res["all_non_cpu_caps_passed"])
            self.assertFalse(res["all_caps_passed"])
            self.assertTrue(res["cpu_overrun_disclosed"])
            self.assertTrue(res["totals"]["cpu_overrun_disclosed"])
            self.assertGreater(res["totals"]["cpu_overrun_hours_estimated"], 0.0)
            self.assertLessEqual(res["totals"]["cpu_core_hours"], 24.1)
            self.assertIn("disclosed", res["totals"]["cpu_ceiling_note"].lower())
        else:
            self.assertTrue(res["all_caps_passed"])
            self.assertTrue(all(res["checks"].values()))
            self.assertLessEqual(res["totals"]["cpu_core_hours"], 24.0)
        self.assertEqual(res["totals"]["gpu_a6000_hours"], 0.0)
        self.assertLessEqual(res["totals"]["official_source_weight_transfer_bytes"], 500_000_000)
        self.assertLessEqual(res["totals"]["stage_root_apparent_bytes_at_accounting"], 5 * 1024 ** 3)
        self.assertGreaterEqual(res["totals"]["attempts_non_completed_included"], 1)
        self.assertGreaterEqual(res["totals"]["failed_attempts_with_preserved_logs_count"], 1)
        self.assertFalse(res["totals"]["backbone_training_or_comm_pretraining_executed"])
        self.assertEqual(res["totals"]["external_real_datasets_accessed_or_acquired"], 0)
        self.assertEqual(res["totals"]["new_package_installs"], 0)
        self.assertFalse(res["totals"]["lsmi_optimization_or_refit_executed"])
        self.assertFalse(res["totals"]["a2s2_selector_revival"])
        self.assertFalse(res["totals"]["confirmation_access"])
        self.assertFalse(res["totals"]["a2s5_initiated"])
        # Historical receipts retained.
        for name, sha in (
            ("A2S2_FINAL_VERIFICATION_RECEIPT.json", "d8246f8cd7735c8118400d6afa87d42378a0bd2c3887a3da9bf2ca84e7ee5ebb"),
            ("A2S3_FINAL_VERIFICATION_RECEIPT.json", "4f33c49847c70a28b306785f0d72e977e8b2adb0728cbf88feac3071c973d589"),
            ("A2S3R_FINAL_VERIFICATION_RECEIPT.json", "91332b8e14e5009d232674114f93245bf75f10efa7193fbb9b8cafeb77e92157"),
        ):
            self.assertEqual(_sha(RECEIPTS / name), sha)

    def test_task1_task2_details_and_public_safe_scrub(self) -> None:
        t1 = _load("A2S4_TASK1_FIDELITY_RECEIPT.json")
        vs = t1["verification_summary"]
        self.assertEqual(vs["n_generated_datasets"], 10)
        self.assertEqual(vs["train_images_per_seed"], 2400)
        self.assertEqual(vs["test_images_per_seed"], 200)
        self.assertTrue(vs["all_seed_train_test_combo_disjoint"])
        self.assertTrue(vs["all_seed_inner_folds_combo_disjoint"])
        self.assertTrue(vs["seed42_duplicate_generation_all_files_identical"])
        self.assertTrue(vs["rng_bug_detected_and_fixed"])
        self.assertEqual(len(vs["seed42_fresh_generated_official_mapping"]), 10)
        self.assertNotEqual(vs["seed42_fresh_generated_official_mapping"], vs["seed42_official_cached_mapping"])
        self.assertEqual(vs["seed42_official_cached_mapping"], vs["seed42_explicit_cache_independent_mapping"])
        for feat in vs["feature_files"]:
            self.assertEqual(feat["train_shape"], [2400, 512])
            self.assertEqual(feat["test_shape"], [200, 512])
            self.assertTrue(feat["finite"])
            self.assertLessEqual(feat["subset_reextract_max_abs_diff"], 1e-6)
        for attr in ("shape", "color", "texture"):
            self.assertGreaterEqual(vs["attribute_probe_summary"][attr]["mean_balanced_accuracy"], 0.90)
            self.assertLessEqual(vs["attribute_probe_summary"][attr]["mean_nll"], 0.5)
        t2 = _load("A2S4_TASK2_VERIFICATION_RECEIPT.json")
        self.assertTrue(t2["synthetic_verification_only"])
        self.assertTrue(all(t2["checks"].values()))
        ts = t2["verification_summary"]
        self.assertLessEqual(ts["multiclass_fd_max_abs_grad_error"], 1e-5)
        self.assertLessEqual(ts["rank_fd_binary_max_abs_grad_error"], 1e-5)
        self.assertLessEqual(ts["rank_fd_multiclass_max_abs_grad_error"], 1e-5)
        self.assertIn("approximate", ts["approx_rank_note"].lower())
        self.assertLessEqual(ts["representative_max_grad_inf"], 1e-4)
        # Public-safe scrub of A2-S4 public configs/receipts.
        public_files = [PAPER_A / "A2S4_FROZEN_EXPERIMENT_CONFIG.json"] + sorted(RECEIPTS.glob("A2S4_*.json"))
        self.assertGreaterEqual(len(public_files), 8)
        for p in public_files:
            txt = p.read_text(encoding="utf-8")
            # Existing repository receipts include cluster source-root paths; ensure no raw payload or private feature/checkpoint path.
            self.assertNotIn(".png", txt)
            self.assertNotIn(".npz", txt)
            self.assertNotIn("weights/torch/hub", txt)
        exp = _load("A2S4_EXPERIMENT_RESULTS_RECEIPT.json")
        for private_key in ("condition_rows", "condition_selection_records", "seed_split_label_hashes"):
            self.assertNotIn(private_key, exp)
        # No raw images/features/weights committed under public paper_a tree.
        for p in PAPER_A.rglob("*"):
            if p.is_file():
                self.assertNotIn(p.suffix.lower(), {".png", ".jpg", ".jpeg", ".pth", ".pt", ".npz", ".npy"})

    def test_model_math_reductions_rank_and_replay_selectors(self) -> None:
        from acmmm.paper_a import a2s4_common as c
        from acmmm.paper_a import a2s4_models as m
        from acmmm.paper_a import a2s4_pipeline as p
        from acmmm.paper_a import a2s4_independent_replay as r
        self.assertEqual(len(c.MATCHED_SEARCH_LAM_GRID), 36)
        self.assertEqual(len(c.C_CANDIDATE_PAIRS), 72)
        self.assertEqual(len(c.D_CANDIDATE_PAIRS), 64)
        self.assertEqual(c.LAM_GRID_EXPANDED, (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0))
        self.assertEqual(c.CV_FOLDS, 3)
        self.assertEqual(c.N_VAL_PAIRS, 1024)
        rng = np.random.default_rng(20261225)
        z1 = rng.normal(size=(64, 4)); z2 = rng.normal(size=(64, 4))
        des = p.build_design(4, z1, z2)
        for K in (2, 10):
            y = rng.integers(0, K, 64)
            fA = m.fit_shared_model(des["XA"], y, 1.0, K)
            fB = m.fit_shared_model(des["XB"], y, 1.0, K)
            fCeq = m.fit_separate_model(des["XA"], des["Xint"], y, 1.0, 1.0, K)
            fCinf = m.fit_separate_model(des["XA"], des["Xint"], y, 1.0, math.inf, K)
            etaB = m.predict_eta(fB, X=des["XB"])
            etaCeq = m.predict_eta(fCeq, XB=des["XB"])
            self.assertLessEqual(float(np.max(np.abs(etaB - etaCeq))), 1e-5)
            etaA = m.predict_eta(fA, X=des["XA"])
            etaCinf = m.predict_eta(fCinf, XB=des["XB"])
            self.assertLessEqual(float(np.max(np.abs(etaA - etaCinf))), 1e-8)
            self.assertEqual(float(np.max(np.abs(fCinf["coef_int"]))), 0.0)
            self.assertLessEqual(fB["grad_inf"], 1e-4)
            self.assertLessEqual(fCeq["grad_inf"], 1e-4)
        fB_fit = m.fit_shared_model(des["XB"], rng.integers(0, 2, 64), 10.0, 2)
        fr = m.fit_rank_model(z1, z2, rng.integers(0, 2, 64), 10.0, 2, 1, fB_fit, seed=99)
        self.assertLessEqual(fr["grad_inf"], 1e-4)
        self.assertIn("approximate", fr["approx_exact_note"])
        self.assertEqual(fr["init_used"] in ("svd_B", "random"), True)
        # Replay selection computation equals production selection rules on actual stored condition if available.
        cv = {
            "A": np.arange(8, dtype=float) + 1.0, "B": np.arange(8, dtype=float) + 0.5,
            "U1": np.arange(8, dtype=float) + 2.0, "U2": np.arange(8, dtype=float) + 2.0,
            "E1": np.arange(8, dtype=float) + 1.5, "E4": np.arange(8, dtype=float) + 1.7,
            "C_matrix": np.ones((8, 9), dtype=float) * 5.0,
            "A_matched": np.arange(36, dtype=float) + 1.0, "B_matched": np.arange(36, dtype=float) + 2.0,
        }
        cv["C_matrix"][:, :8] = np.arange(8, dtype=float)[None, :] + np.arange(8, dtype=float)[:, None]
        cv["C_matrix"][np.diag_indices(8)] = cv["B"]
        cv["C_matrix"][:, 8] = cv["A"]
        cv["C_matrix"][3, 2] = 0.01  # unique C minimum off-diagonal
        cv["C_matrix"][np.diag_indices(8)] = cv["B"]
        cv["C_matrix"][:, 8] = cv["A"]
        # enforce positive diagonal not beating offdiag: B diag = A? set diagonal to 100
        cv["B"] = np.arange(8, dtype=float) + 100.0
        cv["C_matrix"][np.diag_indices(8)] = cv["B"]
        sel = r.compute_selection_from_cv(cv)
        self.assertEqual(sel["C"]["lambda_add"], 10.0)
        self.assertEqual(sel["C"]["lambda_int"], 1.0)
        self.assertFalse(sel["C"]["is_infinity_fallback"])
        self.assertEqual(sel["D"]["lambda_add"], 10.0)
        self.assertEqual(sel["D"]["lambda_int"], 1.0)
        self.assertEqual(sel["F"]["family"], "A")
        self.assertEqual(sel["A_matched"]["lambda"], float(r.MATCHED_GRID[0]))
        self.assertEqual(sel["F_matched"]["family"], "A")
        self.assertEqual(sel["F_matched"]["candidate_count"], 72)
        # PCA isolation and deterministic hash.
        tr_feat = rng.normal(size=(30, 12)); te_feat = rng.normal(size=(10, 12))
        pairs = np.array([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]], dtype=np.int64)
        h1 = p.fit_pca_pair_features(tr_feat, te_feat, pairs, 4, need_test=True)
        tr_pert = tr_feat.copy(); tr_pert[29] = -1e6
        te_pert = te_feat.copy(); te_pert[:] = 1e6
        h2 = p.fit_pca_pair_features(tr_pert, te_pert, pairs, 4, need_test=True)
        self.assertLessEqual(float(np.max(np.abs(h1["pca1_components"] - h2["pca1_components"]))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(h1["pca1_mean"] - h2["pca1_mean"]))), 1e-12)
        # Metrics and paired intervals.
        eta = np.array([0.4, 0.1, -1.0])
        y = np.array([0, 1, 0])
        met = r.metrics_ind(eta, y, 2)
        self.assertAlmostEqual(met["accuracy"], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(met["balanced_accuracy"], 0.75, places=12)
        s = r.paired_summary_ind(np.array([0.01] * 10), 2.0)
        self.assertEqual(s["status"], "C_PRACTICAL_ADVANTAGE")
        s2 = r.paired_summary_ind(np.array([0.001] * 10), 2.0)
        self.assertEqual(s2["status"], "INCONCLUSIVE")
        # Zero-production-import static test for replay.
        src = (PAPER_A / "a2s4_independent_replay.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "acmmm" in node.module:
                self.fail(f"Replay imports production module {node.module}")
            if isinstance(node, ast.Import):
                for al in node.names:
                    self.assertNotIn("a2s4_", al.name)

    def test_replay_representative_coverage_and_controls(self) -> None:
        replay = _load("A2S4_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertTrue(replay["replay_positive_negative_controls"]["permutation_eval_label_control_nll_increased"])
        self.assertTrue(replay["replay_positive_negative_controls"]["probability_range_and_simplex_controlled"])
        self.assertTrue(replay["replay_positive_negative_controls"]["independent_metric_formula_synthetic_control"])
        self.assertTrue(replay["replay_positive_negative_controls"]["independent_C_diagonal_B_reduction_control"])
        self.assertTrue(replay["replay_positive_negative_controls"]["independent_C_inf_A_reduction_control"])
        self.assertGreaterEqual(replay["replay_pca_leakage_rejections"], 100)
        self.assertGreaterEqual(replay["replay_pca_refits_verified"], 100)
        self.assertGreaterEqual(replay["replay_feature_files_verified"], 10)
        self.assertGreaterEqual(replay["replay_raw_image_file_hashes_recomputed"], 26000)
        self.assertGreaterEqual(replay["replay_aggregate_model_summaries_verified"], 48)
        self.assertGreaterEqual(replay["replay_contrasts_independently_recomputed"], 72)
        self.assertGreaterEqual(replay["replay_representative_condition_count"], 5)
        conds = replay["replay_representative_conditions"]
        tasks_seen = {c["task"] for c in conds}
        dims_seen = {c["dim"] for c in conds}
        budgets_seen = {c["budget"] for c in conds}
        self.assertIn("synergy", tasks_seen)
        self.assertIn("share", tasks_seen)
        self.assertEqual(dims_seen, {8, 32})
        if replay["replay_selected_design"] == "REDUCED":
            self.assertEqual(budgets_seen, {256, 1024})
        else:
            self.assertEqual(budgets_seen, {256, 4096})
        for c in conds:
            self.assertIn("C", c["models_compared"])
            self.assertIn("A", c["models_compared"])
            self.assertIn("B", c["models_compared"])
            self.assertIn("D", c["models_compared"])
            self.assertIn("F", c["models_compared"])
            if c["rank_models_included"]:
                self.assertIn("E1", c["models_compared"])
                self.assertIn("E4", c["models_compared"])
        self.assertGreaterEqual(replay["replay_representative_rank_comparisons_approximate"], 4)
        self.assertLessEqual(replay["max_replay_vs_stored_metric_abs_diffs"]["nll_mean"], 2e-2)


if __name__ == "__main__":
    unittest.main()
