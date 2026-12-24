"""Regression tests for A2-S7C-R2 CoMM correction, synergy diagnostics and architecture checks."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "acmmm/paper_a"
RECEIPTS = PAPER / "receipts"


def _read(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class TestA2S7CR2(unittest.TestCase):
    def test_freeze_config_skills_and_preinspection_pins(self) -> None:
        cfg = json.loads((PAPER / "A2S7CR2_FROZEN_EXPERIMENT_CONFIG.json").read_text())
        self.assertEqual(cfg["schema_version"], "paper_a_a2s7cr2_frozen_experiment_config_v1")
        self.assertEqual(cfg["starting_head"], "36c85dcee5d827bf2f20429374c756605971b89d")
        self.assertEqual(cfg["resources"]["cpu_core_hours"], 24.0)
        self.assertEqual(cfg["resources"]["gpu_hours"], 8.0)
        for rel, exp in cfg["pre_inspection_pins"].items():
            p = ROOT / rel
            self.assertTrue(p.is_file(), rel)
            self.assertEqual(_sha(p), exp, rel)
        fr = _read("A2S7CR2_PROTOCOL_FREEZE_RECEIPT.json")
        self.assertEqual(fr["status"], "A2S7CR2_PROTOCOL_FROZEN_BEFORE_OUTCOMES")
        self.assertTrue(fr["all_checks_passed"])
        self.assertFalse(fr["new_diagnostic_or_training_outcomes_computed_before_freeze"])
        skill = (PAPER / "A2S7CR2_SKILL_ACTIVATION.md").read_text()
        for name in ("source-driven-development", "verification-before-completion",
                     "systematic-debugging", "execution-efficiency"):
            self.assertIn(name, skill)

    def test_task1_preprocessing_qualification_source_scan_and_selection_gate(self) -> None:
        q = _read("A2S7CR2_TASK1_PREPROCESSING_QUALIFICATION_RECEIPT.json")
        self.assertEqual(q["status"], "A2S7CR2_TASK1_PREPROCESSING_QUALIFIED")
        self.assertTrue(q["all_checks_passed"])
        self.assertEqual(q["task1_details"]["max_feature_parity_abs"], 0.0)
        self.assertEqual(q["task1_details"]["max_pca_parity_abs"], 0.0)
        self.assertGreater(q["task1_details"]["min_historical_bug_diff"], 1e-3)
        ss = _read("A2S7CR2_TASK1_SOURCE_SCAN_RECEIPT.json")
        self.assertEqual(ss["status"], "A2S7CR2_SOURCE_SCAN_COMPLETED")
        self.assertTrue(ss["confirmed_defect"])
        self.assertTrue(ss["v2_fix_present"])
        self.assertEqual(len(ss["other_analogous_defects_in_scanned_code"]), 0)
        g = _read("A2S7CR2_TASK2_SELECTION_GATE_RECEIPT.json")
        self.assertEqual(g["status"], "A2S7CR2_SELECTION_GATE_PASSED")
        self.assertTrue(g["all_checks_passed"])
        self.assertEqual(g["exposed_selection_records"], 140)
        self.assertEqual(g["corrected_records_complete"], 140)
        self.assertEqual(g["u1_negative_control"]["u1_records"], 20)
        self.assertEqual(g["u1_negative_control"]["u1_changed"], 0)
        self.assertTrue(g["u1_negative_control"]["u1_exact_invariance_passed"])
        self.assertEqual(g["outcome_changed_records_total"], 120)
        self.assertEqual(g["changed_by_arch"].get("U1", 0), 0)
        self.assertEqual(g["historical_stored_selection_comparison"]["same_hp_and_epochs"], 27)

    def test_corrected_statistics_comparison_and_deliverables(self) -> None:
        st = _read("A2S7CR2_CORRECTED_A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
        self.assertEqual(st["status"], "A2S7CR2_CORRECTED_A2S7C_STATISTICAL_RESULTS_COMPUTED")
        self.assertTrue(st["all_checks_passed"])
        gl = st["global"]
        self.assertEqual(gl["strict_simultaneous_disagreement_cells"], 16)
        self.assertEqual(gl["practical_both_cells"], 16)
        self.assertEqual(gl["opposite_direction_cells"], 0)
        self.assertEqual(gl["practical_positive_gap_cells"], 47)
        self.assertEqual(gl["practical_negative_gap_cells"], 0)
        self.assertEqual(gl["D4_practical_gap_reduction_cells"], 7)
        self.assertEqual(gl["D4_practical_gap_increase_cells"], 5)
        cmp = _read("A2S7CR2_HISTORICAL_VS_CORRECTED_RECEIPT.json")
        self.assertEqual(cmp["status"], "A2S7CR2_HISTORICAL_VS_CORRECTED_COMPUTED")
        self.assertTrue(cmp["non_CoMM_invariance_checks"]["all_non_CoMM_unchanged"])
        self.assertEqual(cmp["non_CoMM_invariance_checks"]["non_CoMM_cell_max_abs_change"], 0.0)
        self.assertEqual(len(cmp["cell_comparison"]["R1_to_R2_CoMM_changed_classifications"]), 10)
        self.assertEqual(cmp["D4_contrast_comparison"]["CoMM_contrast_classification_changes"], 4)
        self.assertEqual(cmp["global_counts_three_stages"]["historical_A2S7C"]["strict_simultaneous_disagreement_cells"], 12)
        for f in ("A2S7CR2_COMM_CORRECTION_ERRATUM.md", "A2S7CR2_CORRECTED_SCIENTIFIC_REPORT.md",
                  "A2S7CR2_SYNERGY_QUALIFICATION_REPORT.md", "A2S7CR2_AGGREGATE_TABLES.md",
                  "A2S7CR2_HISTORICAL_VS_CORRECTED_AGGREGATE_TABLES.md"):
            self.assertTrue((PAPER / f).is_file(), f)

    def test_task3_synergy_qualification(self) -> None:
        d = _read("A2S7CR2_TASK3_SYNERGY_QUALIFICATION_RECEIPT.json")
        self.assertEqual(d["status"], "A2S7CR2_TASK3_SYNERGY_DIAGNOSTICS_COMPUTED")
        s = d["summary"]
        self.assertTrue(s["oracle"]["all_seeds_label_exact"])
        self.assertGreater(s["oracle"]["eval_prevalence"]["mean"], 0.09)
        self.assertLess(s["oracle"]["eval_prevalence"]["mean"], 0.11)
        raw_tex = s["attribute_probe"]["raw__texture"]["balanced_accuracy"]
        raw_col = s["attribute_probe"]["raw__color"]["balanced_accuracy"]
        d32_tex = s["attribute_probe"]["d32__texture"]["balanced_accuracy"]
        self.assertGreater(raw_tex["mean"], 0.9)
        self.assertGreater(raw_col["mean"], 0.95)
        self.assertGreater(d32_tex["mean"], 0.85)
        pd = s["paired_raw_minus_d32_attribute"]
        self.assertGreater(pd["texture__raw_minus_d32__balanced_accuracy"]["ci95"][0], 0)
        self.assertGreater(pd["color__raw_minus_d32__balanced_accuracy"]["ci95"][0], 0)
        rel_raw = s["relational_probe"]["raw"]["soft"]
        self.assertGreater(rel_raw["balanced_accuracy"]["mean"], 0.9)
        self.assertGreater(rel_raw["auroc"]["ci95"][0], 0.95)
        self.assertGreater(s["relational_probe"]["d32"]["soft"]["balanced_accuracy"]["mean"], 0.85)
        crit = s["qualitative_criteria"]
        self.assertTrue(crit["representation_evidence_raw_attr_ci_lower_gt_0.10"])
        self.assertTrue(crit["pca_loss_evidence_paired_raw_minus_d32_ci_lower_gt_0"])
        self.assertTrue(crit["relational_probe_evidence"])
        self.assertEqual(crit["corrected_s7c_supported_primary_cells"], [])
        self.assertEqual(crit["corrected_s7c_synergy_utility_verdict"], "NOT_ESTABLISHED_OR_INCONCLUSIVE")

    def test_task4_architecture_and_prose_correction(self) -> None:
        d = _read("A2S7CR2_TASK4_ARCHITECTURE_AUDIT_RECEIPT.json")
        self.assertEqual(d["status"], "A2S7CR2_TASK4_ARCHITECTURE_AUDIT_COMPLETED")
        self.assertTrue(d["all_param_counts_match_config"])
        self.assertTrue(d["all_optimizer_coverage"])
        self.assertTrue(d["all_gradients_finite"])
        self.assertTrue(d["all_gradient_checks_passed"])
        for g in d["gradient_finite_difference_checks"]:
            self.assertLessEqual(g["max_abs_grad_err"], 1e-5)
        mif20 = d["prose_corrections_and_bottleneck_distinction"]["mif_K20"]
        self.assertEqual(mif20["fusion_output_dim"], 3)
        self.assertEqual(mif20["rank_upper_bound"], 4)
        sc = d["prose_corrections_and_bottleneck_distinction"]["scalar_heads"]
        self.assertFalse(sc["binary_K2"]["LRTF_K2"]["multiclass_bottleneck"])
        self.assertFalse(sc["binary_K2"]["MIF_K2"]["multiclass_bottleneck"])
        self.assertEqual(sc["binary_K2"]["MIF_K2"]["bound"], 1)
        self.assertEqual(sc["multiclass_scalar"]["MIF_K6"]["bound"], 2)
        self.assertEqual(sc["multiclass_scalar"]["MIF_K10"]["bound"], 2)

    def test_historical_preservation_and_reports(self) -> None:
        pres = _read("A2S7CR2_PRESERVATION_RECEIPT.json")
        self.assertEqual(pres["status"], "HISTORICAL_PRESERVED")
        self.assertTrue(pres["all_checks_passed"])
        for rel in pres["private"]:
            self.assertEqual(pres["private"][rel]["changed_or_missing"], 0, rel)
            self.assertEqual(pres["private"][rel]["added"], 0, rel)


if __name__ == "__main__":
    unittest.main()
