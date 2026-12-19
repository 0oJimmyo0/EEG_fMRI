"""A1-E0R public-safe receipt and independent-replay tests."""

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


class TestA1E0RQualificationReceipts(unittest.TestCase):
    def test_r0_pid_estimand_resolution_and_log_bases(self) -> None:
        d = _load("A1E0R_PID_RESOLUTION_RECEIPT.json")
        self.assertTrue(d["all_gates_passed"])
        self.assertTrue(all(d["gates"].values()))
        self.assertTrue(d["gates"]["a1q_conditional_independent_solution_preserved_and_nonoptimal_under_official_objective"])
        self.assertIn("min_Q", d["objective_derivation"]["official_definition"])
        self.assertIn("Q_a1q", d["objective_derivation"]["a1q_definition"])
        self.assertEqual(d["log_base_verification"]["official_pid_probe"]["log_base"], "natural_log_nats")
        self.assertEqual(d["log_base_verification"]["official_lsmi_probe"]["log_base"], "natural_log_nats")
        self.assertTrue(d["positive_pid_synergy_zero_oracle_advantage_supported"])
        orf = d["fixture_summary"]["OR"]
        self.assertAlmostEqual(orf["official_components_bits"]["S_bits"], 0.5, places=5)
        self.assertAlmostEqual(orf["official_components"]["S_nats"], 0.34657359, places=5)
        self.assertGreater(abs(orf["max_abs_diff_official_minus_a1q_bits"]), 0.2)
        xor = d["fixture_summary"]["XOR"]
        self.assertLess(xor["max_abs_diff_official_minus_a1q_bits"], 1e-5)
        add = d["fixture_summary"]["ADDITIVE_LOGIT_SYNERGY_BETA4"]
        self.assertGreater(add["official_components_bits"]["S_bits"], 0.25)
        self.assertLessEqual(abs(add["a1q_product_conditional_oracle"]["receipt_bits"]["S_bits"] - 0.12475356), 1e-5)

    def test_r1_media_recovery_blocked_manifest_and_quality_rule(self) -> None:
        d = _load("A1E0R_MEDIA_RECOVERY_RECEIPT.json")
        self.assertEqual(d["totals"]["rows"], 4921)
        self.assertEqual(d["totals"]["missing_original_audio_clip_ids"], 716)
        self.assertEqual(d["totals"]["recoverable_original_audio_clip_ids"], 4205)
        self.assertEqual(d["totals"]["missing_original_audio_by_split"], {"train": 590, "validation": 126})
        self.assertEqual(d["role_local_reconstruction_status"], "BLOCKED_MISSING_ORIGINAL_AUDIO")
        self.assertFalse(d["role_local_reconstruction_executed"])
        self.assertFalse(d["gates"]["original_audio_coverage_complete"])
        self.assertTrue(d["gates"]["no_substituted_donor_audio_used_for_missing_original_audio"])
        self.assertTrue(d["provider_metadata"]["all_missing_paths_verified_in_provider_tree"])
        self.assertEqual(d["provider_metadata"]["missing_clip_provider_paths_found"], 716)
        self.assertEqual(d["missing_manifest"]["total_rows"], 716)
        self.assertIsNone(d["missing_manifest"]["expected_bytes"])
        self.assertEqual(d["media_quality_rule_frozen"]["lint_checks"]["zero_frame_rows_total"], 1)
        self.assertEqual(d["media_quality_rule_frozen"]["lint_checks"]["frame_124_outlier_rows_total"], 1)
        self.assertEqual(d["media_quality_rule_frozen"]["protocol_r_support_change_if_applied"]["train_rows_after_excluding_zero_frame"], 4042)
        self.assertEqual(d["media_quality_rule_frozen"]["protocol_r_support_change_if_applied"]["donor_closure_verification_protocol_r"], "BLOCKED_NOT_EXECUTED_MISSING_ORIGINAL_AUDIO")

    def test_r2_native_preprocessing_parity_and_environment(self) -> None:
        d = _load("A1E0R_PREPROCESSING_FIDELITY_RECEIPT.json")
        self.assertTrue(d["all_gates_passed"])
        self.assertTrue(all(d["gates"].values()))
        self.assertEqual(d["environment"]["torch"], "2.9.1")
        self.assertEqual(d["environment"]["torchvision"], "0.24.1")
        self.assertEqual(d["environment"]["torchaudio"], "2.9.1")
        self.assertEqual(d["environment"]["numpy"], "1.26.4")
        self.assertEqual(d["environment"]["librosa"], "0.11.0")
        self.assertIn("/paper_a-a1e0r/envs/native_preproc/", d["environment"]["torchaudio_file"])
        self.assertEqual(d["max_spec_max_abs_diff"], 0.0)
        self.assertEqual(d["max_video_max_abs_diff"], 0.0)
        self.assertEqual(d["max_official_audio_raw_diff"], 0.0)
        self.assertLessEqual(d["max_resample_length_abs_diff"], 1)
        self.assertTrue(d["transform_checks"]["normalize_present"])
        self.assertTrue(d["zero_frame_probe_row"]["official_video_all_zero"])
        self.assertEqual(d["zero_frame_probe_row"]["official_video_shape"], [3, 3, 224, 224])
        self.assertEqual(d["selected_rows_count"], 7)
        self.assertEqual(d["parity_rows_count"], 6)

    def test_r3_real_data_adapter_and_safeguards(self) -> None:
        d = _load("A1E0R_REAL_DATA_ADAPTER_RECEIPT.json")
        self.assertTrue(d["all_gates_passed"])
        self.assertTrue(all(d["gates"].values()))
        self.assertEqual(d["adapter_validation_summary"]["n_rows"], 4921)
        self.assertTrue(d["adapter_validation_summary"]["all_donor_role_closed"])
        self.assertTrue(d["adapter_validation_summary"]["contradiction_map_verified"])
        self.assertTrue(all(v == 0 for v in d["role_overlap_counts"].values()))
        self.assertEqual(d["duplicate_clip_ids"], 0)
        self.assertEqual(d["missing_media_categories"], {"zero_frame_rows": 1, "invalid_wav_rows": 0})
        self.assertTrue(d["expected_fail_closed_missing_source_roles"])
        self.assertEqual(d["feature_provenance"]["forbidden_intersection_with_observable"], [])
        self.assertTrue(all(v <= 1e-6 for v in d["feature_provenance"]["max_abs_diff_csv_vs_parquet_recompute"].values()))
        self.assertFalse(d["group_dependence_uncertainty"]["independent_video_speaker_bootstrap_valid"])
        self.assertGreaterEqual(len(d["feature_provenance"]["observable_nuisance_predictors"]), 9)
        for k in ("wav_duration_seconds", "frame_count", "wav_rms", "wav_zero_crossing_rate"):
            self.assertIn(k, d["feature_provenance"]["observable_nuisance_predictors"])

    def test_r4_backbone_readiness_and_throughput_blocked(self) -> None:
        d = _load("A1E0R_BACKBONE_READINESS_RECEIPT.json")
        self.assertTrue(d["all_gates_passed"])
        self.assertTrue(d["readiness_audit_passed"])
        self.assertEqual(d["throughput_probes"]["status"], "BLOCKED_PREREQUISITE_R1_ROLE_MEDIA")
        self.assertFalse(d["throughput_probes"]["executed"])
        self.assertEqual(d["throughput_probes"]["audio_optimizer_steps"], 0)
        self.assertEqual(d["throughput_probes"]["video_optimizer_steps"], 0)
        self.assertEqual(d["throughput_probes"]["gpu_hours"], 0.0)
        self.assertIsNone(d["throughput_probes"]["measured_resource_estimates"])
        self.assertEqual(d["existing_unimodal_checkpoints_found"], [])
        self.assertEqual(d["strict_checkpoint_reconciliation"]["Audio_ResNet"]["n_state_keys"], 122)
        self.assertEqual(d["strict_checkpoint_reconciliation"]["Video_ResNet"]["n_state_keys"], 122)
        self.assertEqual(d["recipe"]["optimizer"]["audio_learning_rate_cli_derived"], 0.001)
        self.assertEqual(d["recipe"]["optimizer"]["video_learning_rate_cli_derived"], 0.0001)
        self.assertEqual(d["recipe"]["batch_size"]["cli_derived_for_template"], 64)
        self.assertEqual(d["recipe"]["scheduler"]["warmup_steps"], 780)
        self.assertEqual(d["recipe"]["checkpoint_selection_and_early_stopping"]["n_steps_stop_patience_epochs"], 100)
        self.assertTrue(d["commands"]["source_derived_full_commands_matching_checkpoint_templates"]["matches_synib_u_templates"])
        self.assertFalse(d["commands"]["proposed_original_emotion_first_interface_command_not_verbatim_repo"]["executed"])

    def test_independent_replay_and_no_production_imports_and_public_safe(self) -> None:
        d = _load("A1E0R_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(d["status"], "VERIFIED")
        self.assertTrue(d["all_stages_passed"])
        for stage, v in d["stages"].items():
            self.assertTrue(v["passed"], stage)
        replay = PAPER_A / "a1e0r_independent_replay.py"
        tree = ast.parse(replay.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("acmmm"))
            elif isinstance(node, ast.ImportFrom):
                self.assertFalse((node.module or "").startswith("acmmm"))
        # Public receipts must not leak clip IDs or speaker-ID field names.
        clip_pat = re.compile(r"\b1\d{3}_[A-Z]{3}_[A-Z]{3}_[A-Z]{2}\b")
        for path in RECEIPTS.glob("A1E0R_*_RECEIPT.json"):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(clip_pat.search(text), f"clip-like ID leaked in {path.name}")
            self.assertNotIn("speakers_private", text)


if __name__ == "__main__":
    unittest.main()
