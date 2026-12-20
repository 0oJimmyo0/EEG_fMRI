"""A1-E1A public-safe receipt, replay, and scope-boundary tests."""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

RECEIPTS = Path(__file__).resolve().parents[1] / "receipts"
PAPER_A = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


class TestA1E1AFreezeTrainingFeatures(unittest.TestCase):
    def test_pre_training_freeze_and_preflight(self) -> None:
        d = _load("A1E1A_PRE_TRAINING_FREEZE_RECEIPT.json")
        self.assertEqual(d["status"], "PRE_TRAINING_FIDELITY_GATE_PASS_FROZEN")
        self.assertTrue(d["all_gates_passed"])
        self.assertTrue(all(d["gates"].values()))
        self.assertEqual(d["synib_head"], "3f3d3b86b7487a51175fe362e3b911ddd4c06e16")
        self.assertEqual(d["parameter_count_reconciliation"]["audio"]["params_six"], 11173318)
        self.assertEqual(d["parameter_count_reconciliation"]["audio"]["params_seven"], 11173831)
        self.assertEqual(d["parameter_count_reconciliation"]["video"]["params_six"], 11179590)
        self.assertEqual(d["parameter_count_reconciliation"]["video"]["params_seven"], 11180103)
        self.assertEqual(d["parameter_count_reconciliation"]["audio"]["param_delta_seven_minus_six"], 513)
        self.assertEqual(d["parameter_count_reconciliation"]["audio"]["head_shape_six"], [6, 512])
        self.assertEqual(d["parameter_count_reconciliation"]["audio"]["head_shape_seven"], [7, 512])
        self.assertTrue(d["preflight_summary"]["audio_repro_exact"])
        self.assertTrue(d["preflight_summary"]["video_repro_exact"])
        self.assertTrue(d["preflight_summary"]["early_stop_audio_verified"])
        self.assertEqual(d["preflight_summary"]["early_stop_audio_behavior"]["stopping_reason"], "early_stopping_patience_1_validation_epochs")
        self.assertEqual(d["resource_budget"]["gpu_a6000_hours_total"], 24.0)
        self.assertEqual(d["resource_budget"]["allocated_cpu_core_hours_total"], 200.0)
        self.assertEqual(d["resource_budget"]["max_concurrent_a6000_gpus"], 2)
        self.assertEqual(d["resource_budget"]["additional_storage_bytes"], 10737418240)

    def test_full_training_verification_and_diagnostics(self) -> None:
        d = _load("A1E1A_BACKBONE_TRAINING_VERIFICATION_RECEIPT.json")
        self.assertEqual(d["status"], "FULL_BACKBONE_TRAINING_TECHNICALLY_VERIFIED")
        self.assertTrue(d["all_checks_passed"])
        for modality in ("audio", "video"):
            r = d["results"][modality]
            self.assertEqual(r["status"], "PASS")
            self.assertTrue(r["strict_load_exact_tensor_equal"])
            self.assertTrue(r["cross_head_7class_strict_load_failed"])
            self.assertTrue(r["selected_state_distinct_from_probe_quarantine"])
            self.assertTrue(r["seed0_init_reproduced_independently"])
            self.assertTrue(r["source_only_role_isolation_verified"])
            self.assertFalse(r["probe_checkpoint_reused"])
            self.assertFalse(r["assessment_metrics_computed"])
            self.assertEqual(r["n_state_keys"], 122)
            self.assertEqual(r["head_shape"], [6, 512])
            self.assertEqual(r["scheduler_lr_history_max_abs_diff"], 0.0)
            self.assertTrue(r["best_val_accuracy_is_first_strict_max_across_epochs"])
            diag = r["source_select_diagnostics"]
            self.assertTrue(diag["repeat_bitwise_deterministic"])
            self.assertTrue(diag["sklearn_crosscheck_exact_match"])
            self.assertTrue(diag["no_assessment_metrics_computed"])
            self.assertEqual(diag["n_rows"], 628)
            self.assertEqual(set(diag["per_class_support"]), {"0", "1", "2", "3", "4", "5"})
            self.assertGreater(diag["accuracy"], 0.0)
            self.assertGreater(diag["macro_f1"], 0.0)
            self.assertGreater(diag["balanced_accuracy"], 0.0)
            self.assertLessEqual(diag["accuracy"], 1.0)
            self.assertIn("early_stop_flag", r)
            self.assertIn("stopping_reason", r)

    def test_full_role_media_pairings_and_feature_qualification(self) -> None:
        m = _load("A1E1A_FULL_ROLE_MEDIA_RECEIPT.json")
        self.assertEqual(m["status"], "FULL_PROTOCOL_R_MEDIA_MATERIALIZED_AND_PAIRINGS_VERIFIED")
        self.assertEqual(m["role_rows"], {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878})
        self.assertEqual(m["total_clip_identities"], 4920)
        self.assertEqual(m["original_audio_files_sha_verified"], 4920)
        self.assertFalse(m["confirmation_or_test_accessed"])
        self.assertTrue(m["assessment_media_extracted_after_training_verification"])
        for role in ("source_train", "source_select", "source_assess", "development_assess"):
            rv = m["role_verification"][role]
            self.assertTrue(rv["official_dataset_order_matches_manifest"])
            self.assertTrue(rv["official_labels_match_frozen_7_class_manifest"])
            self.assertTrue(rv["official_audio_src_index_matches_frozen_manifest"])
            self.assertTrue(rv["official_audio_video_paths_match_frozen_pairing"])
            self.assertEqual(rv["n_ironic_reconstructed_pairs"], rv["n_reconstructed_audio_swap_pairs"])
        f = _load("A1E1A_FEATURE_QUALIFICATION_RECEIPT.json")
        self.assertEqual(f["status"], "FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED")
        self.assertTrue(f["all_roles_extracted_twice_bitwise_deterministic"])
        self.assertTrue(f["pairings_verified_against_frozen_protocol_r"])
        self.assertTrue(f["classifier_input_equals_features_exact"])
        self.assertTrue(f["no_readout_fit_scoring_calibration_pid_lsmi_or_assessment_metrics"])
        self.assertFalse(f["confirmation_or_test_accessed"])
        self.assertEqual(f["roles"], ["source_train", "source_select", "source_assess", "development_assess"])
        for modality in ("audio", "video"):
            self.assertTrue(f["results"][modality]["no_classifier_predictions_stored_or_scored"])
            for role in f["roles"]:
                r = f["results"][modality]["roles"][role]
                self.assertEqual(len(r["feature_shape"]), 2)
                self.assertEqual(r["feature_shape"][1], 512)
                self.assertTrue(r["all_finite"])
                self.assertTrue(r["repeat_bitwise_equal"])
                self.assertEqual(r["repeat_max_abs_diff"], 0.0)
                self.assertTrue(r["classifier_input_equals_features_exact"])
                self.assertTrue(r["pairing_manifest_verified"])
                self.assertFalse(r["confirmation_accessed"])
                self.assertEqual(len(r["feature_array_sha256"]), 64)

    def test_independent_feature_replay_resources_and_independent_replay(self) -> None:
        fr = _load("A1E1A_FEATURE_REPLAY_RECEIPT.json")
        self.assertEqual(fr["status"], "VERIFIED")
        self.assertTrue(fr["all_roles_replayed_within_tolerance"])
        self.assertLessEqual(fr["max_abs_diff_across_all_roles"], 10 ** -6)
        self.assertEqual(fr["tolerance"], 1e-6)
        self.assertTrue(fr["zero_production_acmmm_imports"])
        self.assertTrue(fr["no_scoring_or_assessment_metrics"])
        self.assertFalse(fr["confirmation_or_test_accessed"])
        for modality in ("audio", "video"):
            for role in ("source_train", "source_select", "source_assess", "development_assess"):
                r = fr["results"][modality]["roles"][role]
                self.assertLessEqual(r["max_abs_diff_vs_saved"], 1e-6)
                self.assertTrue(r["pairing_and_order_verified"])
        a = _load("A1E1A_RESOURCE_ACCOUNTING_RECEIPT.json")
        self.assertEqual(a["status"], "WITHIN_A1E1A_CEILINGS")
        self.assertTrue(a["all_caps_passed"])
        self.assertTrue(all(a["checks"].values()))
        self.assertLessEqual(a["totals"]["total_gpu_a6000_hours"], 24.0)
        self.assertLessEqual(a["totals"]["total_cpu_core_hours_including_local_scripts"], 200.0)
        self.assertLessEqual(a["totals"]["max_concurrent_a6000_gpus_observed"], 2)
        self.assertLessEqual(a["totals"]["stage_root_apparent_bytes_at_accounting"], 10737418240)
        self.assertEqual(a["totals"]["new_dataset_download_bytes"], 0)
        self.assertEqual(a["totals"]["new_checkpoint_download_bytes"], 0)
        self.assertEqual(a["totals"]["confirmation_access_bytes"], 0)
        self.assertGreaterEqual(a["totals"]["slurm_jobs_non_completed_included"], 2)
        self.assertEqual(len(a["slurm_jobs"]), a["totals"]["slurm_jobs_count"])
        r = _load("A1E1A_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(r["status"], "VERIFIED")
        self.assertTrue(r["all_stages_passed"])
        for stage, v in r["stages"].items():
            self.assertTrue(v["passed"], stage)
        replay = PAPER_A / "a1e1a_independent_replay.py"
        tree = ast.parse(replay.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("acmmm"))
            elif isinstance(node, ast.ImportFrom):
                self.assertFalse((node.module or "").startswith("acmmm"))
        self.assertTrue(r["stages"]["feature_extraction_and_replay"]["feature_replay_bitwise_equal_all_roles"] or r["stages"]["feature_extraction_and_replay"]["feature_replay_max_abs_diff"] <= 1e-6)


    def test_learning_curve_alternative_patience_descriptive_audit(self) -> None:
        d = _load("A1E1A_LEARNING_CURVE_AUDIT_RECEIPT.json")
        self.assertEqual(d["status"], "DESCRIPTIVE_LEARNING_CURVE_AUDIT_COMPLETED")
        self.assertTrue(d["descriptive_only_no_checkpoint_change_no_retrain"])
        self.assertTrue(d["historical_frozen_checkpoints_preserved"])
        self.assertIn(100, d["patience_grid"])
        self.assertIn("steps_no_improve >= n_steps_stop - 1", d["official_early_stopping_rule"])
        self.assertIn("is_best", d["official_early_stopping_rule"])
        for modality in ("audio", "video"):
            r = d["results"][modality]
            self.assertTrue(r["selected_checkpoint_unchanged"])
            self.assertTrue(r["descriptive_only_no_checkpoint_change_no_retrain"])
            actual = r["actual_run"]
            self.assertEqual(actual["official_patience_config"], 100)
            self.assertAlmostEqual(actual["actual_selected_best_accuracy"], actual["actual_logged_best_accuracy"], places=12)
            self.assertEqual(actual["actual_selected_best_step"], actual["actual_logged_best_step"])
            if actual["early_stop_flag"]:
                p100 = r["retrospective_patience"]["100"]
                self.assertTrue(p100["triggered"])
                self.assertEqual(p100["trigger_validation_epoch"], actual["observed_validation_epochs"])

    def test_public_safe_boundaries(self) -> None:
        clip_pat = re.compile(r"\b1\d{3}_[A-Z]{3}_[A-Z]{3}_[A-Z]{2}\b")
        for path in RECEIPTS.glob("A1E1A_*_RECEIPT.json"):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(clip_pat.search(text), f"clip-like ID leaked in {path.name}")
            self.assertNotIn("speakers_private", text)
            self.assertNotIn("speaker_roles_private", text)
            self.assertNotIn("row_mapping_private", text)


if __name__ == "__main__":
    unittest.main()
