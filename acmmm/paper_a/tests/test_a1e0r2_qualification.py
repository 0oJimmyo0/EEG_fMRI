"""A1-E0R2 public-safe receipt and independent-replay tests."""

from __future__ import annotations

import ast
import json
import math
import re
import unittest
from pathlib import Path

RECEIPTS = Path(__file__).resolve().parents[1] / "receipts"
PAPER_A = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


class TestA1E0R2QualificationReceipts(unittest.TestCase):
    def test_r1_missing_audio_acquisition_identity_and_caps(self) -> None:
        ptr = _load("A1E0R2_MISSING_AUDIO_POINTER_RECEIPT.json")
        d = _load("A1E0R2_MISSING_AUDIO_ACQUISITION_RECEIPT.json")
        self.assertEqual(d["status"], "ACQUIRED_AND_IDENTITY_VERIFIED")
        self.assertEqual(d["exact_allowlist_files"], 716)
        self.assertEqual(d["acquired_files"], 716)
        self.assertEqual(d["total_bytes"], 57263126)
        self.assertLessEqual(d["total_bytes"], 500000000)
        self.assertTrue(d["within_cap"])
        self.assertEqual(d["by_split"], {"train": {"files": 590, "bytes": 47011406}, "validation": {"files": 126, "bytes": 10251720}})
        self.assertTrue(d["all_size_match_pointer"])
        self.assertTrue(d["all_sha256_match_lfs_oid"])
        self.assertTrue(d["all_wav_valid_16k_mono_pcm16"])
        self.assertFalse(d["other_alpha_configs_acquired"])
        self.assertFalse(d["confirmation_payload_acquired"])
        self.assertEqual(d["provider_repo"], "CheyneyComputerScience/CREMA-D")
        self.assertEqual(d["provider_commit"], "1658cd342dff90010aa843eaeebd53610a08b1dc")
        self.assertEqual(ptr["resolved_lfs_object_count"], 716)
        self.assertEqual(ptr["total_lfs_size_bytes"], 57263126)
        self.assertTrue(ptr["all_pointer_git_blob_sha1_verified"])
        self.assertTrue(ptr["pointer_stage_completed_before_payload_transfer"])
        self.assertAlmostEqual(d["duration_seconds"]["min"], 1.468125, places=6)
        self.assertAlmostEqual(d["duration_seconds"]["max"], 4.2041875, places=6)

    def test_r2_protocol_r_roles_donors_and_o_comparison(self) -> None:
        d = _load("A1E0R2_PROTOCOL_R_RECEIPT.json")
        self.assertEqual(d["status"], "COMPLETED_PROTOCOL_R_FROZEN_AND_VERIFIED")
        self.assertTrue(d["all_gates_passed"])
        self.assertTrue(all(d["gates"].values()))
        self.assertEqual(d["original_audio"]["total_clip_identities"], 4921)
        self.assertEqual(d["original_audio"]["parquet_recovered_original_audio"], 4205)
        self.assertEqual(d["original_audio"]["provider_selective_missing_audio"], 716)
        self.assertEqual(d["original_audio"]["missing_after_acquisition"], 0)
        self.assertEqual(d["speaker_role_counts"], {"source_train": 43, "source_select": 10, "source_assess": 10, "development_assess": 14})
        rr = d["role_results"]
        self.assertEqual({k: v["n_rows"] for k, v in rr.items()}, {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878})
        for role in rr:
            self.assertEqual(set(rr[role]["label_counts"]), {"NEU", "HAP", "SAD", "FEA", "DIS", "ANG", "SAR"})
            self.assertEqual(set(rr[role]["original_emotion_counts"]), {"NEU", "HAP", "SAD", "FEA", "DIS", "ANG"})
            self.assertEqual(rr[role]["donor_speaker_components"]["n_components"], 1)
            self.assertEqual(rr[role]["donor_speaker_components"]["sizes_sorted"], [rr[role]["n_speakers"]])
            self.assertTrue(rr[role]["original_media_complete"])
        for fam in ("video_speakers", "audio_speakers", "video_clips", "audio_source_clips"):
            self.assertEqual(d["overlap_checks"][fam]["max_overlap"], 0)
        vs = d["protocol_r_vs_protocol_o"]
        self.assertEqual(vs["protocol_o_train_rows"], 4043)
        self.assertEqual(vs["protocol_r_source_roles_rows_total"], 4042)
        self.assertEqual(vs["row_difference_source_total_minus_o_train"], -1)
        self.assertEqual(vs["protocol_r_development_rows"], 878)
        self.assertEqual(vs["protocol_o_validation_label_counts"], rr["development_assess"]["label_counts"])
        self.assertEqual(vs["protocol_r_source_combined_ironic_rows"], 674)
        self.assertEqual(vs["protocol_r_source_combined_original_emotion_counts"]["NEU"], 704)

    def test_r3_data_materialization_and_backbone_qualification(self) -> None:
        dm = _load("A1E0R2_PROBE_DATA_RECEIPT.json")
        self.assertEqual(dm["status"], "MATERIALIZED_SOURCE_TRAIN_SOURCE_SELECT_ONLY")
        self.assertEqual(dm["roles_materialized"], ["source_train", "source_select"])
        self.assertEqual(dm["roles_not_materialized"], ["source_assess", "development_assess"])
        self.assertEqual(dm["source_train_rows"], 2753)
        self.assertEqual(dm["source_select_rows"], 628)
        self.assertEqual(dm["file_count"], 24011)
        self.assertEqual(dm["total_bytes"], 608294235)
        self.assertEqual(dm["source_train_only_wav_norm_rows"], 2753)
        self.assertTrue(dm["face_placeholders_only_never_read"])
        q = _load("A1E0R2_BACKBONE_QUALIFICATION_RECEIPT.json")
        self.assertEqual(q["status"], "QUALIFIED_SOURCE_ONLY_SIX_CLASS_UNIMODAL_HEAD_INIT_LOAD_AND_512D_EXTRACTION")
        self.assertTrue(q["all_gates_passed"])
        self.assertTrue(all(q["gates"].values()))
        self.assertEqual(q["split_wiring"]["source_train_len"], 2753)
        self.assertEqual(q["split_wiring"]["source_select_len"], 628)
        self.assertEqual(q["split_wiring"]["test_len"], 0)
        self.assertEqual(q["split_wiring"]["source_train_labels"], [0, 1, 2, 3, 4, 5])
        self.assertTrue(q["split_wiring"]["source_train_only_wav_norm"]["not_reused_official_full_fold_norm"])
        self.assertEqual(q["split_wiring"]["source_train_only_wav_norm"]["rows_used"], 2753)
        sc_a = q["strict_checkpoint_checks"]["audio"]
        sc_v = q["strict_checkpoint_checks"]["video"]
        self.assertEqual(sc_a["head_shape_six"], [6, 512])
        self.assertEqual(sc_a["head_shape_seven"], [7, 512])
        self.assertEqual(sc_a["params_six"], 11173318)
        self.assertEqual(sc_v["params_six"], 11179590)
        self.assertEqual(sc_a["param_delta_7_minus_6"], 513)
        for sc in (sc_a, sc_v):
            self.assertEqual(sc["six_class_state_keys"], 122)
            self.assertEqual(sc["seven_class_state_keys"], 122)
            self.assertTrue(sc["restored_tensor_values_exact_equal"])
            self.assertTrue(all(sc["cross_head_strict_load_failures"].values()))
            self.assertTrue(sc["seven_class_interface_preserved_separately"])
        for modality in ("audio", "video"):
            ih = q["initialization_hashes"][modality]
            self.assertTrue(ih["seed0_repeat_equal"])
            self.assertTrue(ih["seed109_differs_from_seed0"])
            self.assertNotEqual(ih["seed0_state_sha256"], ih["seed109_state_sha256"])
            for role in ("train", "val"):
                fe = q["feature_extraction"][modality][role]
                self.assertEqual(fe["feature_shape"], [4, 512])
                self.assertEqual(fe["pred_shape"], [4, 6])
                self.assertTrue(fe["feature_finite"])
                self.assertEqual(fe["repeat_max_abs_diff"], 0.0)
                self.assertEqual(fe["classifier_input_equals_features_max_abs_diff"], 0.0)
                self.assertEqual(len(fe["feature_sha256_first_batch"]), 64)
                self.assertTrue(fe["no_scoring_performed"])
        self.assertTrue(all(v["temp_checkpoint_deleted_after_verification"] for v in q["temp_checkpoint_verification"].values()))

    def test_r3_probe_and_resource_accounting(self) -> None:
        d = _load("A1E0R2_BACKBONE_PROBE_RECEIPT.json")
        self.assertEqual(d["status"], "COMPLETED_SOURCE_TRAIN_ONLY_BOUNDED_GPU_PROBES")
        self.assertEqual(d["max_steps_per_backbone"], 100)
        self.assertEqual(d["seed"], 0)
        self.assertEqual(d["batch_size"], 64)
        self.assertEqual(set(d["results"]), {"audio", "video"})
        for modality, lr in (("audio", 0.001), ("video", 0.0001)):
            r = d["results"][modality]
            self.assertEqual(r["optimizer_steps"], 100)
            self.assertEqual(r["dataset_rows"], 2753)
            self.assertEqual(r["dataset_role"], "source_train_only")
            self.assertEqual(r["num_classes"], 6)
            self.assertEqual(r["optimizer"]["learning_rate"], lr)
            self.assertEqual(r["optimizer"]["weight_decay"], 0.0001)
            self.assertEqual(r["optimizer"]["eps"], 1e-07)
            self.assertEqual(r["scheduler"]["n_steps_after_probe"], 100)
            self.assertEqual(r["scheduler"]["lr_values_during_probe_unique"], [lr])
            self.assertEqual(r["optimizer_state_steps_unique"], [100])
            self.assertTrue(r["loss_finite_all_steps"])
            self.assertGreater(r["parameter_tensors_changed"], 0)
            self.assertGreater(r["parameter_delta_l1"], 0.0)
            self.assertNotEqual(r["initial_state_sha256"], r["final_state_sha256"])
            self.assertIn("A6000", r["gpu"]["name"])
            self.assertGreater(r["gpu"]["peak_allocated_bytes"], 0)
            self.assertLessEqual(r["gpu"]["peak_allocated_bytes"], r["gpu"]["total_memory_bytes"])
            q = r["quarantined_probe_checkpoint"]
            self.assertTrue(q["quarantined"])
            self.assertTrue(q["not_qualified_pretrained_checkpoint"])
            self.assertTrue(q["do_not_use_for_feature_extraction"])
            self.assertTrue(q["strict_reload_tensor_values_exact_equal"])
            self.assertEqual(q["strict_reload_missing"], 0)
            self.assertEqual(q["strict_reload_unexpected"], 0)
            p = r["projected_full_training_resources_from_probe"]
            self.assertEqual(p["status"], "PROJECTION_FROM_100_STEP_PROBE_NOT_FULL_TRAINING")
            self.assertEqual(p["batches_per_epoch"], 44)
            self.assertEqual(p["max_steps_projection"], 66000)
            self.assertEqual(p["last_batch_size_per_epoch"], 1)
            self.assertAlmostEqual(
                p["projected_max_epoch_wall_hours_per_run"],
                r["step_timing"]["wall_seconds"]["mean"] * 66000 / 3600.0,
                places=9,
            )
            self.assertGreater(p["projected_max_epoch_wall_hours_per_run"], 0.0)
        self.assertTrue(d["quarantine_manifest"]["quarantined"])
        self.assertEqual(d["quarantine_manifest"]["n_checkpoints"], 2)
        # Resource accounting
        a = _load("A1E0R2_RESOURCE_ACCOUNTING_RECEIPT.json")
        self.assertEqual(a["status"], "WITHIN_A1E0R2_CEILINGS")
        self.assertTrue(a["all_caps_passed"])
        self.assertTrue(all(a["checks"].values()))
        self.assertLessEqual(a["totals"]["total_gpu_a6000_hours"], 2.0)
        self.assertLessEqual(a["totals"]["total_cpu_core_hours_including_local_scripts"], 12.0)
        self.assertLessEqual(a["totals"]["stage_root_apparent_bytes"], 21474836480)
        self.assertLessEqual(a["totals"]["missing_audio_payload_bytes"], 500000000)
        self.assertEqual(a["totals"]["confirmation_payload_bytes"], 0)
        self.assertEqual(a["totals"]["checkpoint_download_bytes"], 0)
        self.assertGreaterEqual(a["totals"]["slurm_jobs_failed_included"], 1)
        self.assertEqual(len(a["slurm_jobs"]), a["totals"]["slurm_jobs_count"])
        for j in a["slurm_jobs"]:
            self.assertAlmostEqual(j["gpu_hours"], j["elapsed_seconds"] * j["gpus"] / 3600.0, places=9)
            self.assertAlmostEqual(j["allocated_cpu_core_hours"], j["elapsed_seconds"] * j["alloc_cpus"] / 3600.0, places=9)

    def test_independent_replay_and_public_safe_boundaries(self) -> None:
        d = _load("A1E0R2_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(d["status"], "VERIFIED")
        self.assertTrue(d["all_stages_passed"])
        self.assertEqual(
            set(d["stages"]),
            {
                "r1_missing_audio_acquisition",
                "r2_protocol_r_roles_and_donors",
                "r3_probe_data_materialization",
                "r3_backbone_qualification",
                "r3_backbone_probe",
                "r4_resource_accounting",
            },
        )
        for stage, v in d["stages"].items():
            self.assertTrue(v["passed"], stage)
        replay = PAPER_A / "a1e0r2_independent_replay.py"
        tree = ast.parse(replay.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("acmmm"))
            elif isinstance(node, ast.ImportFrom):
                self.assertFalse((node.module or "").startswith("acmmm"))
        clip_pat = re.compile(r"\b1\d{3}_[A-Z]{3}_[A-Z]{3}_[A-Z]{2}\b")
        for path in RECEIPTS.glob("A1E0R2_*_RECEIPT.json"):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(clip_pat.search(text), f"clip-like ID leaked in {path.name}")
            self.assertNotIn("speakers_private", text)
            self.assertNotIn("speaker_roles_private", text)


if __name__ == "__main__":
    unittest.main()
