"""A1-E1B public-safe receipt, replay, Gate I, scrub, and fail-closed tests."""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

import numpy as np

RECEIPTS = Path(__file__).resolve().parents[1] / "receipts"
PAPER_A = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


class TestA1E1BQualification(unittest.TestCase):
    def test_pre_score_freeze_contract_and_safeguards(self) -> None:
        d = _load("A1E1B_PRE_SCORE_FREEZE_RECEIPT.json")
        self.assertEqual(d["status"], "PRE_SCORE_PROTOCOL_FROZEN_VERIFIED")
        self.assertTrue(d["all_pre_score_checks_passed"])
        self.assertTrue(d["no_assessment_scoring_or_fitting_executed"])
        c = d["frozen_contract"]
        self.assertEqual(c["seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(c["protocol"]["roles"], ["source_train", "source_select", "source_assess", "development_assess"])
        self.assertTrue(c["protocol"]["confirmation_role_excluded_and_unacquired"])
        self.assertEqual(c["hyperparameters"]["capacity_tol"], 0.05)
        self.assertEqual(c["hyperparameters"]["hidden_dim"], 64)
        self.assertEqual(c["hyperparameters"]["epochs"], 80)
        self.assertEqual(c["approved_families"], [
            "unimodal_a", "unimodal_b", "add_indep", "add_joint", "add_cap", "int_erm",
            "lowrank_bilinear", "frozen_selected_add_plus_res",
        ])
        self.assertEqual(c["comparator_pools"]["UNI_POOL"], ["unimodal_a", "unimodal_b"])
        self.assertEqual(c["comparator_pools"]["ADD_POOL"], ["add_indep", "add_joint", "add_cap"])
        self.assertEqual(c["gate_i_frozen_screening"]["primary_role"], "source_assess")
        self.assertIn("0.02", c["gate_i_frozen_screening"]["C1"])
        self.assertIn("4/5", c["gate_i_frozen_screening"]["C2"])
        self.assertIn("both micro and group_macro", c["gate_i_frozen_screening"]["C3"])
        self.assertIn("0.02", c["gate_i_frozen_screening"]["C5"])
        s = d["input_provenance_summary"]
        self.assertEqual(s["role_rows"], {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878})
        self.assertEqual(s["confirmation_roles_present"], 0)
        self.assertEqual(s["confirmation_rows_accessed"], 0)
        self.assertTrue(s["all_roles_full_class_coverage"])
        self.assertTrue(s["all_donor_role_closed"])
        self.assertTrue(s["contradiction_map_verified"])
        for role, v in s["role_component_counts"].items():
            self.assertEqual(v["n_components"], 1, role)
            self.assertTrue(v["single_donor_connected_component"], role)
        self.assertTrue(all(d["fail_closed_negative_checks"].values()))

    def test_predictive_diagnostics_gate_i_and_required_reports(self) -> None:
        d = _load("A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json")
        self.assertEqual(d["status"], "PREDICTIVE_DIAGNOSTICS_EXECUTED_PENDING_INDEPENDENT_REPLAY")
        self.assertEqual(d["seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(len(d["approved_families"]), 8)
        required_metrics = {
            "nll_unclipped_micro", "nll_unclipped_group_macro", "nll_unclipped_class_balanced",
            "nll_clipped_micro", "nll_clipped_group_macro", "nll_clipped_class_balanced",
            "brier_micro", "brier_group_macro", "bacc", "macro_f1", "accuracy",
            "per_class", "irony_class",
        }
        for seed in range(5):
            ps = d["per_seed_results"][str(seed)]
            self.assertIn(ps["selected_uni"], ("unimodal_a", "unimodal_b"))
            self.assertIn(ps["selected_add"], ("add_indep", "add_joint", "add_cap"))
            for obj in ("raw", "micro", "group_macro"):
                for role in ("source_assess", "development_assess"):
                    self.assertLessEqual(abs(ps["decomposition"][obj][role]["M"] - ps["decomposition"][obj][role]["U"] - ps["decomposition"][obj][role]["I"]), 1e-12)
            for role in ("source_assess", "development_assess"):
                self.assertTrue(required_metrics.issubset(set(ps["metrics"]["raw"][role]["int_erm"].keys())))
                self.assertEqual(set(ps["metrics"]["raw"][role]["int_erm"]["per_class"].keys()), {str(i) for i in range(7)})
                self.assertEqual(ps["metrics"]["raw"][role]["int_erm"]["irony_class"]["class_index"], 6)
            # SynIB frozen-feature reference separate from selection.
            self.assertTrue(ps["synib_reference"]["explicitly_not_official_end_to_end_training"])
            self.assertTrue(ps["synib_reference"]["reported_separately_not_selected"])
            self.assertNotIn(ps["synib_reference"]["name"], d["approved_families"])
        g = d["gate_i"]
        self.assertIn(g["outcome"], ("GATE_I_DESCRIPTIVE_SCREENING_PASSED", "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET"))
        self.assertEqual(set(g["criteria"].keys()), {
            "C1_mean_source_assess_raw_I_ge_0p02",
            "C2_positive_raw_I_ge_4_of_5_seeds",
            "C3_mean_calibrated_I_positive_both_objectives",
            "C4_all_comparator_provenance_leakage_capacity_checks_pass",
            "C5_no_unresolved_material_shortcut_confounding",
        })
        self.assertEqual(g["passed"], all(v["passed"] for v in g["criteria"].values()))
        self.assertTrue(d["structural_checks"]["all_seed_structural_checks_pass"])
        self.assertFalse(d["dependence_uncertainty"]["independent_speaker_bootstrap_valid"])
        self.assertFalse(d["dependence_uncertainty"]["inferential_bootstrap_claims"])
        for role in ("source_assess", "development_assess"):
            self.assertTrue(d["emap_matched_support"]["roles"][role]["subset_size"] <= 300)
            for rec in d["emap_matched_support"]["roles"][role]["per_seed"]:
                self.assertTrue(rec["same_subset_rows_original_and_projected"])
                self.assertEqual(len(rec["subset_sha256"]), 64)
        for role in ("source_assess", "development_assess"):
            for sname, sub in d["fixed_unimodal_error_subsets"]["roles"][role].items():
                self.assertEqual(bool(sub["comparative_claims_suppressed_lt20_rows_or_lt5_groups"]), bool(sub["support"] < 20 or sub["n_groups"] < 5))

    def test_nuisance_interventions_and_oracles(self) -> None:
        d = _load("A1E1B_NUISANCE_INTERVENTION_RECEIPT.json")
        self.assertEqual(d["status"], "NUISANCE_INTERVENTION_DIAGNOSTICS_EXECUTED_PENDING_INDEPENDENT_REPLAY")
        for cname in ("metadata_only_nuisance_9", "audio_construction_shortcut_7", "video_construction_shortcut_2", "speaker_donor_frequency_2"):
            self.assertIn(cname, d["nuisance_control_readouts"])
            for seed in map(str, range(5)):
                self.assertIn(seed, d["nuisance_control_readouts"][cname]["per_seed"])
        self.assertEqual(set(d["privileged_oracle_controls"]["temperature_objectives"].keys()), {
            "oracle_original_emotion", "oracle_donor_original_emotion", "oracle_is_ironic",
            "oracle_metadata_joint", "oracle_true_label_identity",
        })
        for key in ("source_assess__cc", "source_assess__gc", "development_assess__cc", "development_assess__gc"):
            rec = d["donor_interventions"]["roles_modes"][key]
            self.assertTrue(rec["all_seeds_donor_verified"])
            self.assertTrue(rec["all_seeds_effective"])
            self.assertTrue(rec["all_seeds_actual_changed_features_positive"])
            for seed_rec in rec["per_seed"].values():
                self.assertEqual(seed_rec["status"], "effective")
                self.assertGreater(seed_rec["n_changed_pairs"], 0)
                self.assertGreater(seed_rec["changed_pair_fraction"], 0.0)
                self.assertGreater(seed_rec["n_changed_features"], 0)
                self.assertGreater(seed_rec["changed_feature_fraction"], 0.0)
                self.assertLessEqual(seed_rec["unimodal_a_max_abs_logit_diff"], 1e-12)
        rs = d["residualized_sensitivity"]
        self.assertEqual(len(rs["source_assess_raw_I_by_seed"]), 5)
        self.assertEqual(rs["n_positive_seeds"], sum(1 for v in rs["source_assess_raw_I_by_seed"] if v > 0))
        self.assertIn("source_assess", d["duration_frame_stratified_primary_I"]["roles"])
        self.assertIn("source_assess", d["leave_one_speaker_donor"]["roles"])

    def test_independent_replay_and_no_production_imports(self) -> None:
        r = _load("A1E1B_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(r["status"], "VERIFIED")
        self.assertTrue(r["zero_production_acmmm_imports"])
        self.assertTrue(r["no_real_data_pid_lsmi_executed"])
        self.assertTrue(r["no_confirmation_access"])
        self.assertGreater(r["checks"]["core_numeric"], 1000)
        self.assertGreater(r["checks"]["provenance_numeric"], 100)
        self.assertGreater(r["checks"]["gate_checks"], 10)
        self.assertLessEqual(r["max_abs_diffs"]["core"], r["tolerances"]["core"])
        self.assertLessEqual(r["max_abs_diffs"]["forward_logits"], r["tolerances"]["forward"])
        self.assertLessEqual(r["max_abs_diffs"]["emap_projected"], r["tolerances"]["emap"])
        self.assertLessEqual(r["max_abs_diffs"]["provenance"], r["tolerances"]["provenance"])
        self.assertLessEqual(r["max_abs_diffs"]["residualized_forward"], r["tolerances"]["forward"])
        self.assertLessEqual(r["max_abs_diffs"]["control_forward"], r["tolerances"]["forward"])
        self.assertLessEqual(r["max_abs_diffs"]["synib_forward"], r["tolerances"]["forward"])
        for stage, v in r["stages"].items():
            if isinstance(v, dict) and "passed" in v:
                self.assertTrue(v["passed"], stage)
        self.assertTrue(all(r["stages"]["fail_closed_negative_checks"].values()))
        p = _load("A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json")
        self.assertEqual(r["gate_i_replay_outcome"], p["gate_i"]["outcome"])
        self.assertEqual(r["gate_i_passed"], p["gate_i"]["passed"])
        replay_path = PAPER_A / "a1e1b_independent_replay.py"
        tree = ast.parse(replay_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("acmmm"))
            elif isinstance(node, ast.ImportFrom):
                self.assertFalse((node.module or "").startswith("acmmm"))

    def test_resource_accounting_and_final_receipt(self) -> None:
        a = _load("A1E1B_RESOURCE_ACCOUNTING_RECEIPT.json")
        self.assertEqual(a["status"], "WITHIN_A1E1B_CEILINGS")
        self.assertTrue(a["all_caps_passed"])
        self.assertTrue(all(a["checks"].values()))
        self.assertLessEqual(a["totals"]["cpu_core_hours"], 16.0)
        self.assertLessEqual(a["totals"]["gpu_a6000_hours"], 2.0)
        self.assertEqual(a["totals"]["gpu_a6000_hours"], 0.0)
        self.assertLessEqual(a["totals"]["stage_root_apparent_bytes_at_accounting"], 5 * 1024 ** 3)
        self.assertEqual(a["totals"]["new_dataset_download_bytes"], 0)
        self.assertEqual(a["totals"]["new_checkpoint_download_bytes"], 0)
        self.assertEqual(a["totals"]["real_data_pid_lsmi_executions"], 0)
        self.assertEqual(a["totals"]["confirmation_access_bytes"], 0)
        self.assertEqual(a["totals"]["attempts_count"], len(a["attempts"]))
        self.assertGreaterEqual(a["totals"]["attempts_count"], 5)
        f = _load("A1E1B_FINAL_VERIFICATION_RECEIPT.json")
        self.assertEqual(f["status"], "A1_E1B_COMPLETE_VERIFIED_STOP_AFTER_E1B")
        self.assertTrue(f["all_checks_passed"])
        self.assertEqual(f["scope"]["stopped_after"], "A1-E1B")
        for name, meta in f["receipt_hashes"].items():
            self.assertEqual(meta["sha256"], __import__("hashlib").sha256((RECEIPTS / name).read_bytes()).hexdigest(), name)
        own = _load("A1E1B_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(own["status"], "VERIFIED")

    def test_public_safe_scrub_and_fail_closed_helpers(self) -> None:
        clip_pat = re.compile(r"\b1\d{3}_[A-Z]{3}_[A-Z]{3}_[A-Z]{2}\b")
        for path in RECEIPTS.glob("A1E1B_*_RECEIPT.json"):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(clip_pat.search(text), f"clip-like ID leaked in {path.name}")
            for forbidden in ("speakers_private", "speaker_roles_private", "row_mapping_private", "subset_indices", "donor__"):
                self.assertNotIn(forbidden, text, f"private field {forbidden} leaked in {path.name}")
        # Independent replay negative helper checks.
        from acmmm.paper_a import a1e1b_independent_replay as replay
        with self.assertRaises(ValueError):
            replay.independent_metrics(np.full((2, 7), np.nan), np.asarray([0, 1]), np.asarray(["g", "g"]))
        with self.assertRaises(ValueError):
            replay.independent_metrics(np.zeros((2, 7)), np.asarray([0, 7]), np.asarray(["g", "g"]))
        np.testing.assert_array_equal(
            replay.independent_select_group_stratified_subset(np.asarray(["a"] * 400 + ["b"] * 400), max_n=300, seed=0),
            replay.independent_select_group_stratified_subset(np.asarray(["a"] * 400 + ["b"] * 400), max_n=300, seed=0),
        )
        with self.assertRaises(ValueError):
            replay.compare_metric_dicts({"x": 1.0}, {"x": 1.001}, 1e-8, "negative")
        # Production helper rejects nonfinite logits.
        from acmmm.paper_a import a1e1b_core as core
        with self.assertRaises(ValueError):
            core.compute_extended_metrics(np.full((2, 7), np.inf), np.asarray([0, 1]), np.asarray(["g", "g"]))


if __name__ == "__main__":
    unittest.main()
