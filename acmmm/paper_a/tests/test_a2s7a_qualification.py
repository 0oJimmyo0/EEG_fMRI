"""Regression tests for A2-S7A mathematical mechanism and retrospective projection audit."""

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


class TestA2S7A(unittest.TestCase):
    def test_protocol_freeze_math_and_preflight(self) -> None:
        cfg = json.loads((PAPER / "A2S7A_FROZEN_ANALYSIS_CONFIG.json").read_text())
        pre = _read("A2S7A_PREFLIGHT_RECEIPT.json")
        mathr = _read("A2S7A_MATH_VERIFICATION_RECEIPT.json")
        fr = _read("A2S7A_PROTOCOL_FREEZE_RECEIPT.json")
        red = _read("A2S7A_PUBLIC_SAFE_REDACTION_RECEIPT.json")
        self.assertEqual(cfg["schema_version"], "paper_a_a2s7a_frozen_mechanism_analysis_config_v1")
        self.assertEqual(pre["status"], "A2S7A_PREFLIGHT_VERIFIED")
        self.assertTrue(pre["all_checks_passed"])
        self.assertEqual(mathr["status"], "A2S7A_MATH_VERIFIED")
        self.assertTrue(mathr["all_checks_passed"])
        self.assertEqual(mathr["checks_passed"], mathr["checks_total"])
        self.assertGreaterEqual(len(mathr["failed_conjectures"]), 4)
        self.assertEqual(fr["status"], "A2S7A_PROTOCOL_FROZEN_BEFORE_NEW_MECHANISM_OUTCOMES")
        self.assertTrue(fr["all_checks_passed"])
        self.assertFalse(fr["new_mechanism_outcomes_computed_before_freeze"])
        self.assertEqual(fr["frozen_config_sha256"], _sha(PAPER / "A2S7A_FROZEN_ANALYSIS_CONFIG.json"))
        self.assertEqual(red["status"], "A2S7A_PUBLIC_SAFE_REDACTED")
        fam = cfg["multiplicity_families"]
        self.assertEqual(fam["a2s6b_LU_main_by_dim"]["M_per_dim"], 128)
        self.assertEqual(fam["a2s6b_G_main_by_dim"]["M_per_dim"], 64)
        self.assertEqual(fam["a2s6b_bilinear_sequential_contrasts_by_dim"]["M_per_dim"], 48)
        self.assertEqual(fam["a2s6a_B_LU_main_by_dim"]["M_per_dim"], 40)
        self.assertEqual(cfg["resource_caps"]["cpu_core_hours"], 12.0)
        self.assertEqual(cfg["resource_caps"]["gpu_hours"], 0.0)

    def test_effective_bilinear_and_mechanism_checks(self) -> None:
        m = _read("A2S7A_MECHANISM_RESULTS_RECEIPT.json")
        self.assertEqual(m["status"], "A2S7A_MECHANISM_RESULTS_COMPUTED")
        self.assertTrue(m["all_checks_passed"])
        self.assertEqual(m["checks_passed"], m["checks_total"])
        self.assertEqual(m["effective_models"]["n_cases"], 240)
        self.assertLessEqual(m["effective_models"]["max_abs_full_logit_parity"], 5e-4)
        self.assertLessEqual(m["effective_models"]["max_abs_D2_parity"], 5e-4)
        self.assertLessEqual(m["effective_models"]["max_abs_D3_parity"], 5e-4)
        self.assertLessEqual(m["effective_models"]["max_abs_moment_identity_error"], 1e-8)
        self.assertLessEqual(m["effective_models"]["A2S6A_param_full_logit_parity"], 5e-4)
        self.assertEqual(m["historical_replay"]["condition_metric_max_abs_diff"], 0.0)
        self.assertLessEqual(m["historical_replay"]["group_vector_max_abs_diff"], 1e-8)
        self.assertLessEqual(m["historical_replay"]["A2S6A_group_loss_max_abs_diff"], 1e-8)
        self.assertLessEqual(m["identity_checks"]["G_equals_L_minus_U_max_abs_error"], 1e-12)
        self.assertLessEqual(m["identity_checks"]["symmetric_attribution_sum_minus_D3_minus_D2_max_abs_error"], 1e-12)
        rev = m["supported_sign_reversals"]["a2s6b_D2_to_D3_d32"]
        self.assertEqual(len(rev), 1)
        self.assertEqual((rev[0]["task"], rev[0]["arch"], rev[0]["projection_first"], rev[0]["projection_second"]),
                         ("enrico_sw", "LRTF", "D2", "D3"))
        d32 = m["classifications"]["d32"]["all_interaction"]
        self.assertEqual(d32["architecture_survival_classification"], "SURVIVES_IN_ONE_NEURAL_ARCHITECTURE")
        self.assertEqual(d32["dataset_transfer_classification"], "SUPPORTED_IN_ONE_DATASET_TASK")
        self.assertEqual(len(d32["supported_cells"]), 3)

    def test_family_sizes_and_condition_preservation(self) -> None:
        m = _read("A2S7A_MECHANISM_RESULTS_RECEIPT.json")
        self.assertEqual(len(m["primary_LU_rows_d32"]), 128)
        self.assertEqual(len(m["primary_LU_rows_d8_sensitivity"]), 128)
        self.assertEqual(len(m["G_rows_d32"]), 64)
        self.assertEqual(len(m["G_rows_d8_sensitivity"]), 64)
        self.assertEqual(len(m["direct_D3_minus_D2_rows_d32"]), 16)
        self.assertEqual(len(m["direct_D3_minus_D2_rows_d8_sensitivity"]), 16)
        self.assertEqual(len(m["bilinear_sequential_contrast_rows_d32"]), 48)
        self.assertEqual(len(m["bilinear_sequential_contrast_rows_d8_sensitivity"]), 48)
        self.assertEqual(len(m["symmetric_attribution_component_rows_d32"]), 16)
        self.assertEqual(len(m["symmetric_attribution_component_rows_d8_sensitivity"]), 16)
        self.assertEqual(len(m["A2S6A_B_LU_rows_d32"]), 40)
        self.assertEqual(len(m["A2S6A_B_LU_rows_d8_sensitivity"]), 40)
        self.assertEqual(len(m["A2S6A_B_G_rows_d32"]), 20)
        self.assertEqual(len(m["A2S6A_B_G_rows_d8_sensitivity"]), 20)
        self.assertEqual(len(m["A2S6A_B_D3_minus_D0_rows"]["d32"]), 4)
        self.assertEqual(len(m["A2S6A_B_sequential_contrast_rows"]["d32"]), 24)
        self.assertEqual(len(m["A2S6A_B_symmetric_attribution_rows"]["d32"]), 8)
        self.assertEqual(len(m["condition_metrics_a2s6b_all"]), 208)
        self.assertEqual(len(m["condition_metrics_new_a2s6b_D2I_D2S"]), 32)
        self.assertEqual(len(m["condition_metrics_a2s6a_all"]), 64)
        for row in m["primary_LU_rows_d32"]:
            self.assertEqual(row["M"], 128)
        for row in m["G_rows_d32"]:
            self.assertEqual(row["M"], 64)
        for row in m["bilinear_sequential_contrast_rows_d32"]:
            self.assertEqual(row["M"], 48)

    def test_independent_verification_and_controls(self) -> None:
        iv = _read("A2S7A_INDEPENDENT_VERIFICATION_RECEIPT.json")
        self.assertEqual(iv["status"], "A2S7A_INDEPENDENT_VERIFICATION_VERIFIED")
        self.assertTrue(iv["all_checks_passed"])
        self.assertEqual(iv["checks_passed"], iv["checks_total"])
        checks = {c["check"]: c for c in iv["checks"]}
        self.assertTrue(checks["zero_production_imports"]["passed"])
        self.assertEqual(checks["zero_production_imports"]["detail"]["production_modules_imported"], [])
        self.assertTrue(checks["independent_statistical_rows_replayed"]["passed"])
        self.assertLessEqual(checks["independent_statistical_rows_replayed"]["detail"]["max_abs_diff"], 1e-8)
        self.assertTrue(checks["effective_original_logit_parity_all_models"]["passed"])
        self.assertTrue(checks["new_projection_identity_and_moment_reconstruction"]["passed"])
        for name in ("fail_closed_coefficient_tamper_detected", "fail_closed_sign_tamper_detected",
                     "centering_transform_control", "evaluation_label_leakage_control",
                     "independent_synthetic_math_controls"):
            self.assertTrue(checks[name]["passed"], name)

    def test_public_safe_and_historical_preservation(self) -> None:
        forbidden = (".npz", ".png", ".pth", "weights/torch/hub", "/panfs", "acmmm-data")
        paths = [PAPER / "A2S7A_FROZEN_ANALYSIS_CONFIG.json",
                 PAPER / "A2S7A_MATHEMATICAL_APPENDIX.md",
                 PAPER / "A2S7A_SCIENTIFIC_REPORT.md",
                 PAPER / "A2S7A_AGGREGATE_TABLES.md"]
        paths += sorted(RECEIPTS.glob("A2S7A_*.json"))
        for p in paths:
            if not p.is_file():
                continue
            text = p.read_text(encoding="utf-8")
            for bad in forbidden:
                self.assertNotIn(bad, text, f"forbidden token {bad} in {p.name}")
        # Historical public artifact hashes remain pinned.
        self.assertEqual(_sha(PAPER / "A2S5_FROZEN_EXPERIMENT_CONFIG.json"),
                         "ffaccd57571fcbf1419626ffb23b5d685ba96da9c12d9d6f9c6177beba654100")
        self.assertEqual(_sha(PAPER / "A2S6B_FROZEN_EXPERIMENT_CONFIG.json"),
                         "697b5e2711a6f78ae6d88c4e4e330bc7e11174ab3d9e78fed2381130b84eb9cb")
        self.assertEqual(_sha(RECEIPTS / "A2S6B_STATISTICAL_RESULTS_RECEIPT.json"),
                         "dd83884f1108b43b76f7f3bf6d5acf751929b9fce5b5b15847f37cedda655c9c")
        self.assertEqual(_sha(RECEIPTS / "A2S6A_FINAL_VERIFICATION_RECEIPT.json"),
                         "f8ee709666750879503258942ce74ccd5c0445d28fd97af7b1ef26b30b6b22b8")


if __name__ == "__main__":
    unittest.main()
