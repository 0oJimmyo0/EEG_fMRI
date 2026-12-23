"""Regression tests for A2-S5 real multi-dataset validation."""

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


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestA2S5(unittest.TestCase):
    def test_task1_dataset_qualification(self) -> None:
        audit = _read("A2S5_TASK1_DATA_AUDIT_RECEIPT.json")
        qual = _read("A2S5_TASK1_QUALIFICATION_RECEIPT.json")
        self.assertEqual(audit["status"], "A2S5_TASK1_DATA_AUDIT_COMPLETED_PENDING_ENRICO_FEATURES")
        self.assertEqual(qual["status"], "A2S5_TASK1_QUALIFICATION_COMPLETE")
        self.assertTrue(qual["all_checks_passed"])
        self.assertEqual(qual["checks_passed"], qual["checks_total"])
        self.assertEqual(audit["mosi"]["development_rows"], 1497)
        self.assertEqual(audit["mosi"]["development_videos"], 61)
        self.assertEqual(audit["mosi"]["dev_test_video_overlap"], 0)
        self.assertEqual(audit["har"]["official_splits"]["train_windows"], 7352)
        self.assertEqual(audit["har"]["official_splits"]["test_windows"], 2947)
        self.assertEqual(audit["har"]["train_test_subject_overlap"], 0)
        self.assertEqual(audit["enrico"]["annotation_issue_audit"]["excluded_screens"], 49)
        self.assertEqual(audit["enrico"]["image_validation"]["valid_images_after_exclusion"], 1411)
        self.assertGreaterEqual(audit["enrico"]["splits"]["reserve_groups"], 1)
        self.assertEqual(audit["enrico"]["splits"]["development_screens"], 1174)
        self.assertTrue(qual["enrico_reserve_features_not_extracted"])
        self.assertEqual(qual["feature_dims"]["mosi_language_text"], 300)
        self.assertEqual(qual["feature_dims"]["mosi_vision_facet42"], 35)
        self.assertEqual(qual["feature_dims"]["mosi_audio_covarep"], 74)
        self.assertEqual(qual["feature_dims"]["enrico_screenshot_resnet18"], 512)
        self.assertEqual(qual["feature_dims"]["har_accelerometer"], 144)
        self.assertEqual(qual["feature_dims"]["har_gyroscope"], 72)

    def test_protocol_freeze_and_split_isolation(self) -> None:
        cfg = json.loads((PAPER / "A2S5_FROZEN_EXPERIMENT_CONFIG.json").read_text())
        freeze = _read("A2S5_PROTOCOL_FREEZE_RECEIPT.json")
        split = _read("A2S5_SPLIT_MANIFEST_RECEIPT.json")
        self.assertEqual(cfg["schema_version"], "paper_a_a2s5_frozen_experiment_config_v7")
        self.assertEqual(cfg["design"]["selected_design"], "REDUCED")
        self.assertEqual(cfg["design"]["dims"], [8, 32])
        self.assertEqual(cfg["design"]["budget_pcts"], [50, 100])
        self.assertEqual(cfg["design"]["seeds"], [42, 1042, 2042, 3042, 4042])
        self.assertEqual(len(cfg["amendment_history"]), 6)
        self.assertEqual(freeze["status"], "A2S5_PROTOCOL_FROZEN_BEFORE_REAL_OUTCOME_SCORING")
        self.assertTrue(freeze["all_checks_passed"])
        self.assertEqual(freeze["frozen_config_sha256"], _sha(PAPER / "A2S5_FROZEN_EXPERIMENT_CONFIG.json"))
        self.assertEqual(cfg["input_pins"]["split_manifest_private_sha256"], split["private_split_manifest_sha256"])
        self.assertEqual(split["status"], "A2S5_SPLIT_MANIFEST_COMPLETE")
        self.assertEqual(split["checks_passed"], split["checks_total"])
        self.assertTrue(split["all_checks_passed"])
        self.assertGreaterEqual(split["checks_total"], 300)

    def test_experiment_results_structure(self) -> None:
        r = _read("A2S5_EXPERIMENT_RESULTS_RECEIPT.json")
        self.assertEqual(r["status"], "A2S5_EXPERIMENT_RESULTS_COMPUTED")
        self.assertEqual(r["job_validation"]["cells"], 24)
        self.assertEqual(r["job_validation"]["jobs"], 120)
        self.assertEqual(r["job_validation"]["bad"], [])
        self.assertEqual(len(r["condition_model_metrics"]), 272)
        self.assertEqual(len(r["primary_inference_B_L"]), 24)
        self.assertEqual(len(r["primary_inference_B_U"]), 24)
        self.assertEqual(len(r["secondary_C_D_L"]), 32)
        self.assertEqual(len(r["secondary_C_D_U"]), 32)
        self.assertEqual(len(r["secondary_C_model_contrasts"]), 64)
        self.assertEqual(len(r["sensitivity_block_zscore_primary"]), 16)
        self.assertEqual(len(r["sensitivity_matched"]), 40)
        self.assertIn(r["across_dataset_classification"],
                      {"SUPPORTED_IN_ALL_FOUR_DATASET_TASKS", "SUPPORTED_IN_MULTIPLE_DATASET_TASKS",
                       "SUPPORTED_IN_ONE_DATASET_TASK", "NOT_SUPPORTED"})
        for row in r["primary_inference_B_L"] + r["primary_inference_B_U"]:
            self.assertEqual(row["M"], 32)
            self.assertIn("ci95_adjusted", row)
            self.assertIn("ci95_unadjusted", row)
        for row in r["primary_inference_B_L"]:
            self.assertEqual(row["row_role"], "L_B")
            self.assertIn("simultaneous_statistical_support", row)
            self.assertEqual(row["practical_positive"], bool(row["mean"] >= 0.005))
        for row in r["secondary_C_model_contrasts"]:
            self.assertIn(row["decision"], {"C_PRACTICAL_ADVANTAGE", "C_PRACTICAL_DISADVANTAGE", "INCONCLUSIVE"})
            self.assertEqual(row["M"], 64)
        for row in r["sensitivity_block_zscore_primary"]:
            self.assertEqual(row["M"], 16)
        for row in r["sensitivity_matched"]:
            self.assertEqual(row["M"], 40)

    def test_independent_verification(self) -> None:
        iv = _read("A2S5_INDEPENDENT_VERIFICATION_RECEIPT.json")
        self.assertEqual(iv["status"], "A2S5_INDEPENDENT_VERIFICATION_VERIFIED")
        self.assertTrue(iv["all_checks_passed"])
        self.assertEqual(iv["checks_passed"], iv["checks_total"])
        self.assertEqual(iv["independent_production_imports"], 0)
        self.assertEqual(iv["production_modules_at_exit"], [])
        self.assertEqual(iv["replay_counts"]["cells"], 24)
        self.assertEqual(iv["replay_counts"]["jobs"], 120)
        self.assertEqual(iv["replay_counts"]["condition_model_rows"], 272)
        self.assertTrue(all(x.get("match") for x in iv["selected_penalty_parity"]))
        self.assertTrue(all(x.get("all_success") and x.get("max_abs_prob_diff", 1) <= 2e-4 and
                            x.get("max_abs_noint_eta_diff", 1) <= 2e-4
                            for x in iv["representative_outer_refit_parity"]))
        self.assertTrue(len(iv["fail_closed_checks"]) >= 2)
        self.assertTrue(all(c["detected"] for c in iv["fail_closed_checks"]))
        controls = {c["check"]: c["passed"] for c in iv["controls_and_negative_controls"]}
        self.assertIn("control_directional_disagreement_positive", controls)
        self.assertIn("control_directional_disagreement_negative", controls)
        self.assertIn("control_normalization_sensitivity_actually_differs", controls)
        self.assertTrue(all(controls.values()))

    def test_public_safe_artifacts_and_historical_preservation(self) -> None:
        forbidden = (".npz", ".png", ".pth", "weights/torch/hub")
        paths = [PAPER / "A2S5_FROZEN_EXPERIMENT_CONFIG.json"] + sorted(RECEIPTS.glob("A2S5_*.json"))
        report = PAPER / "A2S5_SCIENTIFIC_REPORT.md"
        if report.is_file():
            paths.append(report)
        for p in paths:
            text = p.read_text(encoding="utf-8")
            for bad in forbidden:
                self.assertNotIn(bad, text, f"forbidden token {bad} in {p.name}")
        self.assertEqual(_sha(RECEIPTS / "A2S4D_FINAL_VERIFICATION_RECEIPT.json"),
                         "3fee1337d5c4c2e94d65858c452351f4a50d13fc8c9a43d8b2c72f8d4c953eab")
        self.assertEqual(_sha(RECEIPTS / "A2S4_FINAL_VERIFICATION_RECEIPT.json"),
                         "e9660da355b03eeec31e2072b4c7661a953b834fa855b4b326ad145d9ca2e995")


if __name__ == "__main__":
    unittest.main()
