"""A1-E0 public-safe qualification receipt and independent-replay tests."""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

RECEIPTS = Path(__file__).resolve().parents[1] / "receipts"


def _load(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


class TestA1E0QualificationReceipts(unittest.TestCase):
    def test_acquisition_bounded_allowlist_and_exclusions(self) -> None:
        d = _load("A1E0_ACQUISITION_RECEIPT.json")
        self.assertEqual(d["status"], "ACQUIRED_AND_IDENTITY_VERIFIED")
        self.assertEqual(d["provider_pinned_revision"], "1d4499518665cca57f93483d33f288614e040fdd")
        self.assertEqual(d["total_acquired_payload_bytes"], 883_918_196)
        self.assertEqual(d["max_payload_bytes"], 883_918_196)
        self.assertEqual(len(d["allowlisted_files"]), 3)
        self.assertFalse(d["test_parquet_acquired"])
        self.assertFalse(d["other_alpha_configs_acquired"])
        self.assertEqual(d["hateful_memes_acquired_bytes"], 0)
        self.assertFalse(d["confirmation_payload_acquired"])
        for f in d["allowlisted_files"]:
            self.assertNotIn("test-", f["path"])
            self.assertTrue(f["path"].startswith("alpha_1.0/"))
        self.assertEqual(
            sum(int(f["bytes"]) for f in d["allowlisted_files"]), 883_918_196
        )

    def test_pid_official_solver_and_preserved_discrepancy(self) -> None:
        d = _load("A1E0_PID_QUALIFICATION_RECEIPT.json")
        self.assertTrue(d["core_qualification_passed"])
        gates = d["gates"]
        self.assertTrue(gates["source_hashes_verified"])
        self.assertTrue(gates["official_solver_executed_all_fixtures"])
        self.assertTrue(gates["constraints_ok_all"])
        self.assertTrue(gates["component_identities_ok_all"])
        self.assertTrue(gates["explicit_solver_status_and_objective_match"])
        self.assertTrue(gates["independent_scipy_objective_matches_official_Q_within_1e-4"])
        self.assertTrue(gates["discrepancy_reported_not_repaired"])
        self.assertFalse(gates["a1q_oracle_agreement_within_1e-5"])
        self.assertTrue(d["definition_discrepancy_detected"])
        self.assertGreater(d["max_abs_diff_official_vs_a1q_oracle_bits"], 1e-5)
        self.assertEqual(
            set(d["fixture_summary"]),
            {"OR", "AND", "XOR", "NOISY_XOR_0P1", "ADDITIVE_LOGIT_SYNERGY_BETA4"},
        )
        for fx in d["fixture_summary"].values():
            self.assertTrue(fx["explicit_solver_cross_check"]["ECOS"]["optimal"])
            self.assertTrue(fx["explicit_solver_cross_check"]["CLARABEL"]["optimal"])
            self.assertTrue(fx["independent_scipy_objective"]["objective_ok"])

    def test_lsmi_real_hydra_gates_and_negative_components(self) -> None:
        d = _load("A1E0_LSMI_QUALIFICATION_RECEIPT.json")
        self.assertTrue(d["all_gates_passed"])
        self.assertTrue(all(d["gates"].values()))
        self.assertEqual(d["n_runs"], 30)
        self.assertTrue(d["environment"]["no_import_stub"])
        self.assertTrue(d["environment"]["hydra"])
        self.assertEqual(d["max_identity_diff"], 0.0)
        self.assertEqual(d["max_sum_identity_error"], 0.0)
        self.assertLessEqual(d["determinism"]["max_abs_diff"], 1e-6)
        self.assertGreater(d["negative_component_count"], 0)
        for s in d["run_summaries"].values():
            self.assertLessEqual(s["final_joint_ce"], s["initial_joint_ce"] - 0.01)
            self.assertLessEqual(s["final_unimodal_mean_ce"], s["initial_unimodal_mean_ce"] + 0.05)
            self.assertLessEqual(s["entropy_losses"][-1], s["entropy_losses"][0] + 1e-6)

    def test_donor_graph_obstruction_and_missingness_findings(self) -> None:
        d = _load("A1E0_DONOR_GRAPH_AUDIT_RECEIPT.json")
        self.assertEqual(d["status"], "COMPLETED")
        t = d["totals"]
        self.assertEqual(t["rows"], 4921)
        self.assertEqual(t["train_rows"], 4043)
        self.assertEqual(t["validation_rows"], 878)
        self.assertEqual(t["train_speakers"], 63)
        self.assertEqual(t["validation_speakers"], 14)
        self.assertEqual(t["speaker_overlap_train_validation"], 0)
        self.assertEqual(t["cross_split_donor_rows"], 0)
        self.assertEqual(t["label_errors"], 0)
        self.assertEqual(t["audio_relation_errors"], 0)
        self.assertEqual(t["donor_contradiction_errors"], 0)
        self.assertEqual(d["media_metadata"]["sample_rate_set"], [16000])
        self.assertEqual(d["media_metadata"]["metadata_declared_sampling_rate"], 22050)
        self.assertEqual(d["media_metadata"]["missing_media"]["empty_frames"], 1)
        self.assertFalse(d["partition_feasibility"]["partition_feasible_three_roles_7class_coverage"])
        self.assertTrue(d["partition_feasibility"]["obstruction_confirmed_single_component"])
        self.assertTrue(d["partition_feasibility"]["single_component_covers_all_train_speakers"])
        self.assertFalse(d["role_local_reconstruction_proposed_not_executed"]["executed"])
        raw = (RECEIPTS / "A1E0_DONOR_GRAPH_AUDIT_RECEIPT.json").read_text(encoding="utf-8")
        self.assertNotIn("speakers_private", raw)

    def test_backbone_checkpoint_block_and_untrained_smoke_label(self) -> None:
        d = _load("A1E0_BACKBONE_FIDELITY_RECEIPT.json")
        self.assertTrue(d["all_smoke_gates_passed"])
        self.assertTrue(all(d["gates"].values()))
        self.assertTrue(d["pretrained_checkpoint_status"]["do_not_call_untrained_pretrained"])
        self.assertFalse(d["pretrained_checkpoint_status"]["existing_compatible_weights_found"])
        self.assertFalse(d["pretrained_checkpoint_status"]["source_only_training_protocol_proposal_not_executed"]["executed"])
        self.assertFalse(d["weight_stats"]["Audio_ResNet"]["pretrained_weights_loaded"])
        self.assertFalse(d["weight_stats"]["Video_ResNet"]["pretrained_weights_loaded"])
        self.assertEqual(d["expected_shapes"]["audio_features"], [4, 512])
        self.assertEqual(d["expected_shapes"]["video_features"], [4, 512])
        self.assertEqual(d["expected_shapes"]["video_nonaggr_features"], [4, 147, 512])
        self.assertEqual(d["determinism"]["audio_repeat_max_abs_diff"], 0.0)
        self.assertEqual(d["row_identity"]["video_perm_max_abs_diff"], 0.0)
        self.assertTrue(d["preprocessing"]["official_stft_executed"])
        self.assertIn("SUBSTITUTE", d["preprocessing"]["audio_resample_status"])
        self.assertEqual(d["smoke_config"]["audio_sampling_rate_actual"], [16000])
        self.assertEqual(d["smoke_config"]["target_sampling_rate_config"], 22050)

    def test_independent_replay_receipt_and_no_production_imports(self) -> None:
        d = _load("A1E0_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(d["status"], "VERIFIED")
        self.assertTrue(d["all_stages_passed"])
        self.assertGreater(d["n_value_checks"], 100)
        self.assertLessEqual(d["max_abs_diff"], 1e-4)
        for stage, v in d["stages"].items():
            self.assertTrue(v["passed"], stage)
        replay_path = Path(__file__).resolve().parents[1] / "a1e0_independent_replay.py"
        tree = ast.parse(replay_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("acmmm"))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertFalse(mod.startswith("acmmm"))


if __name__ == "__main__":
    unittest.main()
