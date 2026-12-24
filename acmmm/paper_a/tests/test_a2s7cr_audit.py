"""Regression and audit-gate tests for A2-S7C-R methodological audit and correction."""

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


class TestA2S7CRAudit(unittest.TestCase):
    def test_frozen_audit_config_skill_activation_and_preinspection_pins(self) -> None:
        cfg = json.loads((PAPER / "A2S7CR_FROZEN_AUDIT_CONFIG.json").read_text())
        self.assertEqual(cfg["schema_version"], "paper_a_a2s7cr_frozen_audit_config_v1")
        self.assertEqual(cfg["starting_head"], "8ffbab8f3a33915e1b3c80608d1529d0f79ec818")
        self.assertEqual(cfg["resources"]["cpu_core_hours"], 20.0)
        self.assertEqual(cfg["resources"]["gpu_hours"], 6.0)
        for rel, exp in cfg["pre_inspection_pins"].items():
            p = ROOT / rel
            self.assertTrue(p.is_file(), rel)
            self.assertEqual(_sha(p), exp, rel)
        freeze = (PAPER / "A2S7CR_RETROSPECTIVE_AUDIT_FREEZE.md").read_text()
        self.assertIn("frozen before any new diagnostic outcome", freeze)
        self.assertIn("coordinate-system parity gate", freeze.lower())
        skills = (PAPER / "A2S7CR_SKILL_ACTIVATION.md").read_text()
        for name in ("source-driven-development", "verification-before-completion",
                     "systematic-debugging"):
            self.assertIn(name, skills)

    def test_task1_coordinate_defect_attribution_and_parity_gate(self) -> None:
        coord = _read("A2S7CR_TASK1_COORDINATE_AUDIT_RECEIPT.json")
        self.assertEqual(coord["status"], "COORDINATE_AUDIT_COMPUTED")
        self.assertEqual(coord["a2s6b"]["n_cases"], 480)
        self.assertEqual(coord["a2s6b"]["n_cases_gt_1e-3"], 480)
        self.assertEqual(coord["a2s7c"]["n_cases"], 840)
        self.assertEqual(coord["a2s7c"]["n_cases_gt_1e-3"], 840)
        self.assertEqual(coord["a2s7c"]["n_comm_cases"], 420)
        self.assertGreater(coord["a2s7c"]["comm_max_h2_wrong_z2val_target"], 1e-3)
        replay = _read("A2S7CR_TASK1_HISTORICAL_REPLAY_RECEIPT.json")
        self.assertEqual(replay["status"], "HISTORICAL_REPLAY_MATCHED")
        self.assertTrue(replay["coordinate_defect_confirmed"])
        self.assertTrue(replay["all_checks_passed"])
        for r in replay["results"]:
            self.assertTrue(r["replay_all_passed"])
        gate = _read("A2S7CR_INDEPENDENT_GATE_RECEIPT.json")
        self.assertEqual(gate["status"], "A2S7CR_INDEPENDENT_GATE_VERIFIED")
        self.assertTrue(gate["all_checks_passed"])
        self.assertEqual(gate["passed"], gate["total"])
        for gr in gate["gate_results"]:
            self.assertEqual(gr["max_parity"], 0.0)
            self.assertTrue(gr["tamper"]["clean_passes"])
            for k, v in gr["tamper"].items():
                if k.endswith("_detected"):
                    self.assertTrue(v, (gr["key"], k))
            self.assertTrue(gr["label_permutation_invariant"])

    def test_corrected_d4_artifacts_and_downstream_comparison(self) -> None:
        cmp_receipt = _read("A2S7CR_HISTORICAL_VS_CORRECTED_RECEIPT.json")
        self.assertEqual(cmp_receipt["status"], "TASK2_COMPARISON_COMPUTED")
        for part in ("a2s6b", "a2s7c"):
            s = cmp_receipt["selection_and_logit_changes"][part]
            self.assertEqual(s["n_cases_compared"], 480 if part == "a2s6b" else 840)
            self.assertEqual(s["n_missing"], 0)
            self.assertEqual(s["unchanged_other_conditions"]["unchanged_other_conditions"],
                             s["unchanged_other_conditions"]["cases"])
        self.assertLessEqual(cmp_receipt["a2s7c_stats_comparison"]["non_D4_cell_mean_max_abs_change"], 1e-12)
        self.assertLessEqual(cmp_receipt["a2s7c_stats_comparison"]["non_D4_metric_max_abs_change"], 1e-12)
        self.assertLessEqual(cmp_receipt["a2s7c_stats_comparison"]["non_D4_kl_max_abs_change"], 1e-12)
        self.assertTrue(cmp_receipt["a2s7c_stats_comparison"]["teacher_quality_summary_unchanged"])
        self.assertTrue((PAPER / "A2S7CR_HISTORICAL_VS_CORRECTED_TABLES.md").is_file())

    def test_task3_scientific_validity_receipts(self) -> None:
        a = _read("A2S7CR_TASK3A_COMM_SYNERGY_RECEIPT.json")
        self.assertEqual(a["status"], "TASK3A_COMPUTED")
        self.assertTrue(a["summary"]["official_label_rule_verified"])
        self.assertTrue(a["summary"]["split_integrity_verified"])
        self.assertFalse(a["summary"]["label_defect_found"])
        self.assertIn("NOT_ESTABLISHED", a["summary"]["learnable_positive_interaction_utility_verdict"])
        b = _read("A2S7CR_TASK3B_CAPACITY_RECEIPT.json")
        self.assertEqual(b["status"], "TASK3B_COMPUTED")
        self.assertGreater(len(b["capacity_observations"]["a2s7c_scalar_fusion_cells"]), 0)
        self.assertTrue(all(x["all_passed"] for x in b["res_initialization_fallback"]))
        self.assertGreater(len(b["empirical_logit_spectrum_rows"]), 0)
        c = _read("A2S7CR_TASK3C_STRATA_RECEIPT.json")
        self.assertEqual(c["status"], "TASK3C_COMPUTED")
        self.assertTrue(c["historical_summary_verified"])
        self.assertEqual(c["flag_mechanics"]["total_selection_records"], 280)
        self.assertGreater(c["strata_cell_classification_historical"]["competitive"]["cells_empty"], 0)
        d = _read("A2S7CR_TASK3D_PROJECTION_RECEIPT.json")
        self.assertEqual(d["status"], "TASK3D_COMPUTED")
        self.assertTrue(d["gauge_and_kl_identity"]["kl_identity_within_1e-10"])
        self.assertTrue(d["gauge_and_kl_identity"]["all_logits_centered_within_float32_tolerance_1e-5"])
        self.assertLessEqual(d["additive_preservation_summary"]["ADD_D1_D2_max_abs_max"], 1e-4)
        self.assertLessEqual(d["additive_preservation_summary"]["U1_D1_D2_max_abs_max"], 1e-4)
        self.assertLessEqual(d["additive_preservation_summary"]["U2_D1_D2_max_abs_max"], 1e-4)

    def test_a2s7a_corrected_d4_reference_comparison(self) -> None:
        a7 = _read("A2S7CR_CORRECTED_A2S7A_MECHANISM_RESULTS_RECEIPT.json")
        self.assertEqual(a7.get("allowed_checks_passed", a7.get("all_checks_passed")), True)
        cmp7 = _read("A2S7CR_A2S7A_D4_REFERENCE_COMPARISON_RECEIPT.json")
        self.assertEqual(cmp7["status"], "A2S7A_CORRECTED_COMPARISON_COMPUTED")
        self.assertTrue(cmp7["all_checks_passed"])
        self.assertLessEqual(cmp7["max_numeric_diff_non_d4_rows"], 1e-12)

    def test_audit_resources_and_preservation_receipts(self) -> None:
        res = _read("A2S7CR_RESOURCE_ACCOUNTING_RECEIPT.json")
        self.assertEqual(res["status"], "A2S7CR_RESOURCES_WITHIN_CAPS")
        self.assertLessEqual(res["cpu_core_hours"], 20.0)
        self.assertLessEqual(res["gpu_hours"], 6.0)
        self.assertLessEqual(res["max_concurrent_gpus"], 2)
        self.assertLessEqual(res["new_storage_bytes"], 3 * (1024 ** 3))
        pres = _read("A2S7CR_PRESERVATION_RECEIPT.json")
        self.assertEqual(pres["status"], "HISTORICAL_PRESERVED")
        self.assertTrue(pres["all_checks_passed"])


if __name__ == "__main__":
    unittest.main()
