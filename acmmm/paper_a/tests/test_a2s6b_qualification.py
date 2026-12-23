"""Regression tests for A2-S6B neural architecture and projection generalization."""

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


class TestA2S6B(unittest.TestCase):
    def test_frozen_protocol_official_refs_and_controls(self) -> None:
        cfg = json.loads((PAPER / "A2S6B_FROZEN_EXPERIMENT_CONFIG.json").read_text())
        pre = _read("A2S6B_PREFLIGHT_RECEIPT.json")
        fr = _read("A2S6B_PROTOCOL_FREEZE_RECEIPT.json")
        ctl = _read("A2S6B_SYNTHETIC_CONTROLS_RECEIPT.json")
        self.assertEqual(cfg["schema_version"], "paper_a_a2s6b_frozen_experiment_config_v1")
        self.assertEqual(pre["status"], "A2S6B_PREFLIGHT_PASS")
        self.assertTrue(pre["all_checks_passed"])
        self.assertEqual(fr["status"], "A2S6B_PROTOCOL_FROZEN_BEFORE_TRAINING_OR_PROJECTION_OUTCOMES")
        self.assertTrue(fr["all_checks_passed"])
        self.assertEqual(fr["frozen_config_sha256"], _sha(PAPER / "A2S6B_FROZEN_EXPERIMENT_CONFIG.json"))
        self.assertEqual(ctl["status"], "A2S6B_SYNTHETIC_CONTROLS_PASSED")
        self.assertTrue(ctl["all_checks_passed"])
        self.assertEqual(_sha(PAPER / "a2s6b_official_common_fusions.py"),
                         cfg["input_pins"]["multibench_common_fusions_sha256"])
        self.assertEqual(cfg["estimands_and_inference"]["families"]["primary_simultaneous_neural_d32"]["M"], 96)
        self.assertEqual(cfg["estimands_and_inference"]["families"]["G_positive_neural_d32"]["M"], 48)
        self.assertEqual(cfg["estimands_and_inference"]["families"]["projection_D4_gap_contrast_d32"]["M"], 24)

    def test_training_and_projection_receipts(self) -> None:
        tr = _read("A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json")
        pr = _read("A2S6B_PROJECTION_COMPUTATION_RECEIPT.json")
        self.assertEqual(tr["status"], "A2S6B_ARCHITECTURES_TRAINED")
        self.assertTrue(tr["all_checks_passed"])
        self.assertEqual(tr["selection_cases"], 240)
        self.assertEqual(tr["outer_model_cases"], 720)
        self.assertEqual(pr["status"], "A2S6B_PROJECTIONS_COMPUTED")
        self.assertTrue(pr["all_checks_passed"])
        self.assertEqual(pr["cases"], 480)
        self.assertEqual(pr["d4_models"], 480)
        self.assertFalse(pr["d4_training_uses_labels"])
        self.assertLessEqual(pr["max_abs_ADD_D1_minus_teacher"], 1e-5)
        self.assertLessEqual(pr["max_abs_ADD_D2_minus_teacher"], 1e-5)
        self.assertIn("no sampling or approximation", pr["emap_method"].lower())

    def test_statistical_results_structure_and_identity(self) -> None:
        st = _read("A2S6B_STATISTICAL_RESULTS_RECEIPT.json")
        self.assertEqual(st["status"], "A2S6B_STATISTICAL_RESULTS_COMPUTED")
        self.assertTrue(st["all_checks_passed"])
        self.assertLessEqual(st["G_identity_max_abs_error"], 1e-12)
        self.assertEqual(len(st["primary_family_rows_d32"]), 96)
        self.assertEqual(len(st["G_family_rows_d32"]), 48)
        self.assertEqual(len(st["D4_gap_contrast_rows_d32"]), 24)
        self.assertGreater(len(st["condition_metrics"]), 100)
        cls = st["primary_classification_d32"]
        self.assertIn("architecture_survival_classification", cls)
        self.assertIn("dataset_transfer_classification", cls)
        self.assertIn("projection_survival_classification", cls)
        self.assertIn("G_decision_counts", cls)
        self.assertIn("D4_contrast_counts", cls)
        for row in st["primary_family_rows_d32"]:
            self.assertEqual(row["M"], 96)
            self.assertIn("ci95_adjusted", row)
            self.assertIn("ci95_unadjusted", row)
        for row in st["G_family_rows_d32"]:
            self.assertEqual(row["M"], 48)
        for row in st["D4_gap_contrast_rows_d32"]:
            self.assertEqual(row["M"], 24)
            self.assertIn(row["decision"], {"D4_PRACTICAL_GAP_REDUCTION", "D4_PRACTICAL_GAP_INCREASE", "INCONCLUSIVE"})
        self.assertIn("classification", st["sensitivity_d8"])

    def test_independent_verification(self) -> None:
        iv = _read("A2S6B_INDEPENDENT_VERIFICATION_RECEIPT.json")
        self.assertEqual(iv["status"], "A2S6B_INDEPENDENT_VERIFICATION_VERIFIED")
        self.assertTrue(iv["all_checks_passed"])
        self.assertEqual(iv["independent_production_imports"], 0)
        self.assertEqual(iv["production_modules_at_exit"], [])
        self.assertEqual(iv["checks_passed"], iv["checks_total"])
        self.assertTrue(all(r.get("passed") for r in iv["representative_checks"]))
        self.assertTrue(all(r.get("passed") for r in iv["representative_refits"]))
        self.assertTrue(all(c.get("passed") for c in iv["controls_and_negative_controls"]))
        self.assertGreaterEqual(len(iv["fail_closed_checks"]), 2)
        self.assertTrue(all(c.get("detected") for c in iv["fail_closed_checks"]))

    def test_public_safe_artifacts_and_historical_preservation(self) -> None:
        forbidden = (".npz", ".png", ".pth", "weights/torch/hub")
        paths = [PAPER / "A2S6B_FROZEN_EXPERIMENT_CONFIG.json"] + sorted(RECEIPTS.glob("A2S6B_*.json"))
        report = PAPER / "A2S6B_SCIENTIFIC_REPORT.md"
        if report.is_file():
            paths.append(report)
        for p in paths:
            text = p.read_text(encoding="utf-8")
            for bad in forbidden:
                self.assertNotIn(bad, text, f"forbidden token {bad} in {p.name}")
        cfg = json.loads((PAPER / "A2S6B_FROZEN_EXPERIMENT_CONFIG.json").read_text())
        pins = cfg["input_pins"]
        self.assertEqual(_sha(PAPER / "A2S5_FROZEN_EXPERIMENT_CONFIG.json"), pins["a2s5_frozen_config_sha256"])
        self.assertEqual(_sha(PAPER / "A2S5_SCIENTIFIC_REPORT.md"),
                         "f95fbcb9f52b164876b03c100f6c990495aa2ce92c037b9f7522ad3d760f60d5")
        self.assertEqual(_sha(RECEIPTS / "A2S6A_FINAL_VERIFICATION_RECEIPT.json"), pins["a2s6a_final_verification_receipt_sha256"])
        self.assertEqual(_sha(PAPER / "A2S6A_A2S5_REPORTING_ERRATUM.md"), pins["a2s6a_errata_sha256"])


if __name__ == "__main__":
    unittest.main()
