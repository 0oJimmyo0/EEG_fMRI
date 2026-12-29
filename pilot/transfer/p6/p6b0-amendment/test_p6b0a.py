#!/usr/bin/env python3
"""Synthetic/contract tests for P6-B0-A approved versioned amendment (public-safe)."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np

import p6b0a_reference as ref

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
P6B0 = REPO / "pilot/transfer/p6/p6b0"
CFG_PATH = HERE / "P6B0A_FROZEN_CONFIG.json"
CFG = json.loads(CFG_PATH.read_text())
LEDGER = json.loads((HERE / "P6B0A_RESOURCE_LEDGER.json").read_text())
BASE_CFG = json.loads((P6B0 / "P6B0_FROZEN_CONFIG.json").read_text())


class TestDecisionRuleBoundaries(unittest.TestCase):
    def test_supported_base_case_and_exact_labels(self):
        parts = [-0.05] * 9 + [0.01, 0.02, 0.03]
        folds = [-0.08, -0.02, -0.03, -0.04]
        r = ref.classify_representation(-0.02, -0.001, parts, folds)
        self.assertEqual(r["label"], ref.SUPPORTED_LABEL)
        self.assertTrue(r["supported"])
        self.assertTrue(all(r["criteria"].values()))
        self.assertEqual(r["negative_participant_count_B1440"], 9)

    def test_c1_threshold_inclusive_and_strict_above(self):
        parts = [-0.05] * 9 + [0.01, 0.02, 0.03]
        folds = [-0.1, -0.1, -0.1, -0.1]
        self.assertTrue(ref.classify_representation(-0.01, -0.001, parts, folds)["supported"])
        above = float(np.nextafter(-0.01, 0.0))
        self.assertFalse(ref.classify_representation(above, -0.001, parts, folds)["supported"])
        self.assertFalse(ref.classify_representation(-0.009999, -0.001, parts, folds)["supported"])

    def test_c2_strict_zero_fails(self):
        parts = [-0.05] * 9 + [0.01, 0.02, 0.03]
        folds = [-0.1, -0.1, -0.1, -0.1]
        tiny = float(np.nextafter(0.0, -1.0))
        self.assertTrue(ref.classify_representation(-0.02, tiny, parts, folds)["supported"])
        self.assertFalse(ref.classify_representation(-0.02, 0.0, parts, folds)["supported"])
        self.assertFalse(ref.classify_representation(-0.02, 1e-12, parts, folds)["supported"])

    def test_c3_nine_passes_eight_fails_zero_not_negative(self):
        folds = [-0.1, -0.1, -0.1, -0.1]
        nine = [-0.05] * 9 + [0.0, 0.0, 0.0]
        eight = [-0.05] * 8 + [0.0, 0.0, 0.0, 0.01]
        self.assertTrue(ref.classify_representation(-0.02, -0.01, nine, folds)["supported"])
        self.assertFalse(ref.classify_representation(-0.02, -0.01, eight, folds)["supported"])

    def test_c4_all_four_fold_means_strict_negative(self):
        parts = [-0.05] * 9 + [0.01, 0.02, 0.03]
        self.assertTrue(ref.classify_representation(-0.02, -0.01, parts, [-0.1, -0.01, -0.2, -0.3])["supported"])
        self.assertFalse(ref.classify_representation(-0.02, -0.01, parts, [-0.1, 0.0, -0.2, -0.3])["supported"])
        self.assertFalse(ref.classify_representation(-0.02, -0.01, parts, [-0.1, 0.01, -0.2, -0.3])["supported"])

    def test_c5_technical_invalidation_overrides_all(self):
        r = ref.classify_representation(-1.0, -1.0, [-1.0] * 12, [-1.0] * 4, technical_invalidation=True)
        self.assertEqual(r["label"], ref.TECHNICAL_INVALID_LABEL)
        self.assertFalse(r["supported"])
        self.assertTrue(r["technical_invalidation"])

    def test_fold_means_helper_and_invalid_inputs(self):
        vals = [-0.05] * 9 + [0.01, 0.02, 0.03]
        assign = [0, 1, 2, 3] * 3
        fm = ref.fold_means_from_participant_matrix(vals, assign)
        self.assertEqual(len(fm), 4)
        self.assertTrue(all(abs(x - sum(vals[i] for i in range(12) if assign[i] == u) / 3.0) < 1e-15 for u, x in enumerate(fm)))
        with self.assertRaises(ValueError):
            ref.classify_representation(-0.02, -0.01, [-0.1] * 11, [-0.1] * 4)
        with self.assertRaises(ValueError):
            ref.classify_representation(-0.02, -0.01, [-0.1] * 12, [-0.1] * 3)
        with self.assertRaises(ValueError):
            ref.classify_representation(float("nan"), -0.01, [-0.1] * 12, [-0.1] * 4)
        with self.assertRaises(ValueError):
            ref.fold_means_from_participant_matrix([-0.1] * 12, [0, 1, 2] * 4)

    def test_exhaustive_boundary_combinations_match_oracle(self):
        i1440_choices = [-1.0, -0.01, float(np.nextafter(-0.01, 0.0)), -0.009999, 0.0]
        i720_choices = [-1.0, float(np.nextafter(0.0, -1.0)), 0.0, 1e-12]
        part_choices = [
            [-0.05] * 9 + [0.01, 0.02, 0.03],
            [-0.05] * 8 + [0.0, 0.01, 0.02, 0.03],
            [-0.05] * 9 + [0.0, 0.0, 0.0],
        ]
        fold_choices = [
            [-0.1, -0.1, -0.1, -0.1],
            [-0.1, 0.0, -0.1, -0.1],
            [-0.1, 0.01, -0.1, -0.1],
        ]
        for a in i1440_choices:
            for b in i720_choices:
                for p in part_choices:
                    for f in fold_choices:
                        expected = a <= -0.01 and b < 0.0 and sum(x < 0 for x in p) >= 9 and all(x < 0 for x in f)
                        r = ref.classify_representation(a, b, p, f)
                        self.assertEqual(r["supported"], bool(expected), (a, b, p, f))
                        self.assertEqual(r["label"], ref.SUPPORTED_LABEL if expected else ref.NOT_SUPPORTED_LABEL)
        # technical invalidation always dominates any passing combination
        self.assertEqual(ref.classify_representation(-1, -1, [-1] * 12, [-1] * 4, True)["label"], ref.TECHNICAL_INVALID_LABEL)

    def test_decision_rule_has_no_p_or_fwer_gate(self):
        cfg = CFG["statistical_analysis_amendment_A1"]
        self.assertTrue(cfg["formal_significance_or_fwer_gates_removed"])
        self.assertFalse(cfg["confirmatory_inference_claimed"])
        self.assertFalse(cfg["guaranteed_fwer_control_claimed"])
        self.assertTrue(cfg["post_hoc_rescue_prohibited"])
        self.assertTrue(cfg["classification"]["no_significance_or_fwer_gate"])
        self.assertTrue(cfg["classification"]["sign_flip_holm_not_used_for_classification_or_progression"])
        self.assertEqual(len(cfg["primary_contrast_family"]["contrasts"]), 10)
        self.assertEqual(sorted({c["representation"] for c in cfg["primary_contrast_family"]["contrasts"]}), ["C2", "F1", "F2", "M1", "M2"])
        self.assertEqual(sorted({c["budget"] for c in cfg["primary_contrast_family"]["contrasts"]}), [720, 1440])
        # Diagnostics retained but not gates
        diag = cfg["assumption_conditional_sign_flip_holm_diagnostics"]
        self.assertTrue(diag["retained_as_diagnostics"])
        self.assertTrue(diag["not_a_significance_or_fwer_gate"])
        self.assertTrue(diag["not_used_for_supported_classification"])
        self.assertTrue(diag["not_used_for_progression"])
        self.assertTrue(diag["not_confirmatory"])
        # Old frozen primary gate key absent in amended config
        self.assertNotIn("hypotheses_multiplicity_and_progression", CFG)
        # Old frozen wording is not active in amended SAP/config
        sap = (HERE / "P6B0A_STATISTICAL_ANALYSIS_PLAN.md").read_text()
        self.assertIn("Formal significance tests and multiplicity/FWER gates are **removed**", sap)
        self.assertIn("three random seeds?", (P6B0 / "P6B0_STATISTICAL_ANALYSIS_PLAN.md").read_text())  # original preserved
        self.assertIn("five prespecified random-control seeds `[11,23,47,89,137]`", sap)
        self.assertNotIn("three random seeds?", sap)


class TestDiagnosticsNotGates(unittest.TestCase):
    def test_signflip_holm_enumeration_and_labels(self):
        interactions = {f"I_{r}({b})": [-0.02] * 12 for r in ("C2", "F1", "F2", "M1", "M2") for b in (1440, 720)}
        out = ref.exact_signflip_holm_diagnostic(interactions)
        self.assertEqual(out["n_sign_assignments"], 4096)
        self.assertTrue(out["not_a_significance_or_fwer_gate"])
        self.assertFalse(out["used_for_supported_classification"])
        self.assertFalse(out["used_for_progression"])
        self.assertFalse(out["confirmatory_or_fwer_claim_permitted"])
        first = out["rows"][0]
        self.assertAlmostEqual(first["one_sided_signflip_p_arithmetic"], 1.0 / 4096.0, places=12)
        self.assertAlmostEqual(first["two_sided_signflip_p_arithmetic"], 2.0 / 4096.0, places=12)
        self.assertIn("assumption-conditional exploratory diagnostics only", out["role"])

    def test_holm_golden_vector(self):
        # Use known interactions to sanity check Holm ordering arithmetic is monotone and bounded.
        interactions = {}
        for i, (r, b) in enumerate([(r, b) for r in ("C2", "F1", "F2", "M1", "M2") for b in (1440, 720)]):
            interactions[f"I_{r}({b})"] = [-(0.04 + 0.001 * i)] * 12
        out = ref.exact_signflip_holm_diagnostic(interactions)
        vals = [row["holm_stepdown_value_arithmetic"] for row in out["rows"]]
        self.assertTrue(all(0.0 <= v <= 1.0 for v in vals))
        self.assertTrue(all(v >= row["one_sided_signflip_p_arithmetic"] for v, row in zip(vals, out["rows"])))

    def test_diagnostic_failure_validation(self):
        with self.assertRaises(ValueError):
            ref.exact_signflip_holm_diagnostic({"bad": [0.0] * 12})
        with self.assertRaises(ValueError):
            ref.exact_signflip_holm_diagnostic({f"h{i}": [0.0] * 11 for i in range(10)})


class TestConfigPreservationAndLineage(unittest.TestCase):
    def test_base_hashes_and_sections_unchanged(self):
        self.assertEqual(ref.sha256_file(P6B0 / "P6B0_FROZEN_CONFIG.json"), "3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92")
        self.assertEqual(ref.sha256_file(P6B0 / "P6B0_ALLOCATION_MANIFEST.json"), "692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b")
        self.assertEqual(ref.sha256_file(P6B0 / "P6B0_VERIFICATION_RECEIPT.json"), "0431d133569fa71966cd28fdade71678349513aaa0f541d5412d830e8c4ade1f")
        self.assertEqual(CFG["schema"], "p6b0a-frozen-config-v1")
        self.assertEqual(CFG["stage"], "P6-B0-A")
        self.assertEqual(CFG["starting_commit"], "a0300e5e0d12ad8361e6fadbc20fecd522948782")
        self.assertEqual(CFG["amendment_lineage"]["base_config_sha256"], "3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92")
        self.assertEqual(CFG["amendment_lineage"]["base_manifest_sha256"], "692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b")
        self.assertTrue(CFG["amendment_lineage"]["reused_allocation_manifest"]["byte_identical_reuse"])
        self.assertFalse(CFG["amendment_lineage"]["reused_allocation_manifest"]["new_manifest_created"])
        for k in CFG["amendment_lineage"]["preserved_unchanged_sections"]:
            self.assertEqual(CFG[k], BASE_CFG[k], f"section {k} changed unexpectedly")
        # No copied/revised allocation manifest artifact exists in amendment directory.
        manifest_candidates = [p for p in HERE.iterdir() if "MANIFEST" in p.name.upper()]
        self.assertEqual(manifest_candidates, [])

    def test_amendment_record_config_hash_matches(self):
        record = (HERE / "P6B0A_AMENDMENT_RECORD.md").read_text()
        cfg_sha = ref.sha256_file(CFG_PATH)
        self.assertIn(cfg_sha, record)
        self.assertIn("NOT AUTHORIZED", record)

    def test_required_deliverables_exist(self):
        for name in [
            "P6B0A_FROZEN_CONFIG.json",
            "P6B0A_STATISTICAL_ANALYSIS_PLAN.md",
            "P6B0A_RESEARCH_PLAN.md",
            "P6B0A_MECHANISTIC_ANALYSIS_PLAN.md",
            "P6B0A_RESOURCE_LEDGER.json",
            "P6B0A_RESOURCE_LEDGER.md",
            "P6B0A_P6B1_EXECUTION_PROPOSAL.md",
            "P6B0A_AMENDMENT_RECORD.md",
        ]:
            p = HERE / name
            self.assertTrue(p.is_file() and p.stat().st_size > 0, name)


class TestCalibrationRemoval(unittest.TestCase):
    def test_no_calibration_intervention_tokens_in_active_docs_config(self):
        active = [
            "P6B0A_FROZEN_CONFIG.json",
            "P6B0A_STATISTICAL_ANALYSIS_PLAN.md",
            "P6B0A_RESEARCH_PLAN.md",
            "P6B0A_MECHANISTIC_ANALYSIS_PLAN.md",
            "P6B0A_RESOURCE_LEDGER.json",
            "P6B0A_RESOURCE_LEDGER.md",
            "P6B0A_P6B1_EXECUTION_PROPOSAL.md",
            "P6B0A_AMENDMENT_RECORD.md",
        ]
        banned = ["calib64_" + "disjoint", "calib52" + "_edge", "calib52"]
        for name in active:
            txt = (HERE / name).read_text()
            for token in banned:
                self.assertNotIn(token, txt, f"removed calibration token found in {name}")
        self.assertIn("substitute_52_frame_alternative_created", json.dumps(CFG))
        self.assertFalse(CFG["mechanistic_plan"]["calibration_intervention_removal"]["substitute_52_frame_alternative_created"])
        self.assertTrue(CFG["mechanistic_plan"]["calibration_intervention_removal"]["removed_entirely"])
        mech = (HERE / "P6B0A_MECHANISTIC_ANALYSIS_PLAN.md").read_text()
        self.assertIn("transductive_full501", mech)
        self.assertIn("UBM_fullrecord_vs_training_scaler", mech)
        self.assertIn("no 52-frame substitute", mech)
        self.assertIn("NOT AUTHORIZED", mech)

    def test_p6d_resource_recalculation(self):
        st = ref.recompute_resource_ledger()["storage"]
        self.assertEqual(st["p6d_removed_calibration_bytes"], 1105446912)
        self.assertTrue(st["p6d_removed_matches_original_minus_retained"])
        self.assertEqual(st["p6d_raw_refined"], 1371128832)
        self.assertEqual(st["p6d_raw_p6b0style_retained"], 1386574848)
        self.assertEqual(st["p6d_transductive_fit"] + st["p6d_ubm_fit"], 678546432)
        p6d = CFG["planned_stage_resource_projections"]["P6_D"]
        self.assertEqual(p6d["normalization_intervention_outer_fits_transductive"], 1152)
        self.assertEqual(p6d["ubm_alternative_outer_fits"], 192)
        self.assertEqual(p6d["outer_fit_configurations_total"], 1344)
        self.assertEqual(p6d["estimated_raw_total_bytes_refined"], 1371128832)
        self.assertEqual(p6d["proposed_caps"]["authorization_status"], "PROPOSED_NOT_AUTHORIZED")
        self.assertEqual(LEDGER["P6_D"]["storage_line_items"]["estimated_raw_total_bytes_refined"], 1371128832)
        self.assertEqual(LEDGER["P6_D"]["recalculation_from_p6b0"]["total_removed_bytes"], 1105446912)


class TestResourceLedgerAndSmokeGate(unittest.TestCase):
    def test_bridge_counts_and_storage_reconciliation(self):
        ar = ref.recompute_resource_ledger()
        m = ar["matrix"]
        self.assertEqual((m["base_outer"], m["base_inner"], m["base_solves"]), (17280, 29808, 404784))
        self.assertEqual((m["bridge_outer"], m["bridge_inner"], m["bridge_solves"]), (3456, 5184, 70848))
        self.assertEqual((m["bridge_inclusive_outer"], m["bridge_inclusive_inner"], m["bridge_inclusive_solves"]), (20736, 34992, 475632))
        st = ar["storage"]
        self.assertEqual(st["cache_total"], 315750240)
        self.assertEqual(st["base_pred"], 8310988800)
        self.assertEqual(st["bridge_pred"], 1662197760)
        self.assertEqual(st["base_fit"], 7915221504)
        self.assertEqual(st["bridge_fit"], 1905776640)
        self.assertEqual(st["bridge_inclusive_raw"], 20109934944)
        self.assertEqual(st["bridge_fit_correction_magnitude"], 308219904)
        self.assertEqual(st["base_fit_refinement_vs_stated"], -252654336)
        self.assertEqual(st["net_discrepancy_vs_p6b0_stated"], 55565568)
        self.assertEqual(st["headroom_under_40gb"], 19890065056)
        self.assertEqual(st["p6c_table_label_discrepancy"], 37847040)
        self.assertEqual(st["p6c_fit_refined"], 1693409280)
        self.assertEqual(st["p6c_raw_refined"], 3840895680)
        self.assertEqual(st["p6c_raw_plan"], 3884702400)
        # Ledger JSON and config bind same numbers
        b1 = LEDGER["P6_B1"]
        self.assertEqual(b1["matrix_counts_bridge_inclusive"]["outer_fits"], 20736)
        self.assertEqual(b1["matrix_counts_bridge_inclusive"]["inner_partitions"], 34992)
        self.assertEqual(b1["matrix_counts_bridge_inclusive"]["ridge_solves_or_equivalent"], 475632)
        self.assertEqual(b1["storage_line_items"]["estimated_raw_total_bytes_refined"], 20109934944)
        self.assertEqual(b1["reconciliation"]["net_difference_refined_minus_p6b0_stated_bytes"], 55565568)
        self.assertEqual(b1["reconciliation"]["bridge_fit_correction_magnitude_bytes"], 308219904)
        self.assertEqual(LEDGER["P6_C"]["fit_artifact_reconciliation"]["p6b0_table_label_discrepancy_bytes"], 37847040)
        c1 = CFG["planned_stage_resource_projections"]["P6_B1"]
        self.assertEqual(c1["matrix_counts_bridge_inclusive"]["outer_fit_configurations"], 20736)
        self.assertEqual(c1["estimated_raw_total_bytes_refined"], 20109934944)
        self.assertEqual(c1["proposed_storage_headroom_bytes"], 19890065056)
        self.assertEqual(c1["proposed_caps"]["authorization_status"], "PROPOSED_NOT_AUTHORIZED")

    def test_smoke_gate_frozen_requirements_and_tolerances(self):
        sg = CFG["smoke_gate"]
        self.assertTrue(sg["mandatory"])
        self.assertFalse(sg["executed_in_p6b0a"])
        ex = sg["extraction_smoke"]
        self.assertTrue(ex["minimum_predeclared_scope"]["all_six_19ch_ordered_and_supporting_families_plus_26ch_bridge_C1_C2_F1_F2_on_at_least_one_predeclared_training_role_scan"])
        self.assertEqual(ex["minimum_predeclared_scope"]["second_distinct_predeclared_training_role_scan_required_for"], ["F1", "F2", "M1", "M2"])
        self.assertTrue(ex["no_full_cohort_extraction_before_smoke_pass"])
        tols = ex["repeat_determinism_tolerances_from_p6a1"]
        self.assertTrue(tols["C1"]["repeat_exact"])
        self.assertTrue(tols["C2"]["repeat_exact"])
        self.assertEqual((tols["F1"]["repeat_atol"], tols["F1"]["repeat_rtol"]), (0.0001, 0.001))
        self.assertEqual((tols["F2"]["batch_atol"], tols["F2"]["batch_rtol"]), (0.02, 0.02))
        self.assertEqual((tols["M1"]["repeat_atol"], tols["M1"]["repeat_rtol"]), (1e-06, 1e-05))
        self.assertEqual((tols["M2"]["repeat_atol"], tols["M2"]["repeat_rtol"]), (1e-06, 1e-05))
        ro = sg["readout_smoke"]
        self.assertEqual(ro["alpha_candidates"], 13)
        self.assertTrue(ro["svd_reuse_required"])
        nt = ro["numeric_tolerances"]
        expected = {
            "scaler_mean_max_abs": 1e-10,
            "scaler_scale_max_abs": 1e-10,
            "coefficient_max_abs": 1e-6,
            "intercept_max_abs": 1e-8,
            "prediction_max_abs": 1e-5,
            "prediction_max_rel": 1e-5,
            "selection_curve_max_abs": 1e-6,
            "selected_alpha": "exact equality",
            "achieved_df_max_abs": 1e-8,
            "arm_c_target_df_max_rel": 1e-6,
            "alpha_normalized_max_rel": 1e-7,
            "pca_explained_variance_ratio_max_abs": 1e-10,
            "pca_prediction_max_abs": 1e-5,
            "common_reference_counterfactual_fit_change_max_abs": 1e-12,
        }
        self.assertEqual(nt, expected)
        self.assertEqual(ro["pca_requirements"]["ranks"], [64, 128])
        self.assertIn("fail closed", ro["pca_requirements"]["rank_cap_rule"])
        self.assertIn("never passed to fitting", ro["common_reference_requirements"]["computed_once_per_fold"])
        self.assertTrue(sg["verification_and_gating"]["independent_verification_of_smoke_required"])
        self.assertTrue(sg["verification_and_gating"]["fresh_readiness_receipt_and_explicit_authorization_required_before_full_run"])
        self.assertTrue(sg["verification_and_gating"]["stop_if_smoke_fails_or_exceeds_caps"])
        self.assertIn("1e-5", (HERE / "P6B0A_P6B1_EXECUTION_PROPOSAL.md").read_text())
        self.assertIn("1e-8", (HERE / "P6B0A_P6B1_EXECUTION_PROPOSAL.md").read_text())

    def test_role_guards_and_authorization_limits(self):
        auth = CFG["authorization"]
        self.assertEqual(auth["cpu_core_hours_cap"], 4.0)
        self.assertEqual(auth["new_private_storage_bytes_cap"], 500_000_000)
        self.assertEqual(auth["gpu_hours_cap"], 0.0)
        self.assertEqual(auth["new_neural_payload_bytes"], 0)
        self.assertEqual(auth["new_checkpoint_downloads"], 0)
        self.assertFalse(auth["real_feature_extraction"])
        self.assertFalse(auth["bold_target_decoding"])
        self.assertFalse(auth["scientific_fitting_or_scoring"])
        self.assertFalse(auth["shared_environment_modifications"])
        self.assertFalse(auth["p6_b1_p6_c_p6_d_p7_authorized"])
        self.assertFalse(auth["acmmm_modification"])
        g = CFG["role_and_exposure_guards"]
        self.assertIn("training role only", g["allowed_role"])
        self.assertIn("CLOSED", g["development_partition"])
        self.assertIn("EXPOSED", g["former_locked_test_partition"])
        self.assertIn("ACM MM", g["acmmm_isolation"])
        self.assertIn("TECHNICAL_NO_GO", g["p7_a1a_decision"])
        self.assertIn("deferred", g["p7_a1a_r_and_p7_a1b"])
        self.assertIn("F3_EEGPT", g["blocked_families"])
        self.assertIn("F4_REVE", g["blocked_families"])
        self.assertEqual(CFG["preserved_governance_and_scope"]["p7_a1a_decision_accepted"], "TECHNICAL_NO_GO")
        self.assertEqual(CFG["dataset_and_roles"]["discovery_cohort"]["participants"], 12)
        self.assertEqual(CFG["dataset_and_roles"]["discovery_cohort"]["training_scans"], 15)

    def test_claim_boundaries_A4(self):
        a4 = CFG["claim_boundaries_A4"]
        self.assertIn("bundled representation-family pipelines", a4["primary_contrast_interpretation"])
        self.assertEqual(a4["architecture_matched_pretraining_controls"]["allowed_families_for_future_claims"], ["F1", "F2"])
        self.assertEqual(a4["architecture_matched_pretraining_controls"]["seeds"], [11, 23, 47, 89, 137])
        self.assertFalse(a4["architecture_matched_pretraining_controls"]["M1_M2_pretraining_specific_claim_permitted"])
        self.assertFalse(a4["architecture_matched_pretraining_controls"]["four_architecture_random_control_claim_permitted"])
        self.assertIn("UNKNOWN_INSUFFICIENT_DISCLOSURE", " ".join(a4["limited_and_blocked_families"]["M1_limitations"]))
        self.assertIn("dataset-count discrepancy", " ".join(a4["limited_and_blocked_families"]["M2_limitations"]))
        self.assertIn("F3_EEGPT", a4["limited_and_blocked_families"])
        self.assertIn("F4_REVE", a4["limited_and_blocked_families"])
        self.assertTrue(any("same-cohort" in x for x in a4["independent_generalization_and_inference_limits"]))
        self.assertTrue(any("No confirmatory" in x for x in a4["independent_generalization_and_inference_limits"]))

    def test_cross_document_key_numbers(self):
        docs = {
            "plan": (HERE / "P6B0A_STATISTICAL_ANALYSIS_PLAN.md").read_text(),
            "research": (HERE / "P6B0A_RESEARCH_PLAN.md").read_text(),
            "mech": (HERE / "P6B0A_MECHANISTIC_ANALYSIS_PLAN.md").read_text(),
            "ledger": (HERE / "P6B0A_RESOURCE_LEDGER.md").read_text(),
            "proposal": (HERE / "P6B0A_P6B1_EXECUTION_PROPOSAL.md").read_text(),
            "record": (HERE / "P6B0A_AMENDMENT_RECORD.md").read_text(),
        }
        for key in ("plan", "research", "proposal", "record"):
            self.assertIn("DISCOVERY_COHORT_SUPPORTED_EXPLORATORY", docs[key])
            self.assertIn("−0.01", docs[key])
            self.assertIn("9/12", docs[key])
        for key in ("ledger", "proposal", "record"):
            self.assertIn("20,736", docs[key])
            self.assertIn("34,992", docs[key])
            self.assertIn("475,632", docs[key])
            self.assertIn("20,109,934,944", docs[key])
            self.assertIn("55,565,568", docs[key])
            self.assertIn("308,219,904", docs[key])
        for key in ("research", "mech", "proposal", "record"):
            self.assertIn("NOT AUTHORIZED", docs[key])
        self.assertIn("P7-A1a", docs["research"])
        self.assertIn("TECHNICAL_NO_GO", docs["research"])
        self.assertIn("unchanged", docs["proposal"].lower())
        self.assertIn("692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b", docs["research"])
        self.assertIn("692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b", docs["proposal"])
        self.assertIn("P6B0A_FROZEN_CONFIG.json", docs["record"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
