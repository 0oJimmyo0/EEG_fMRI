import unittest
import json
from pathlib import Path

import torch
from torch import nn

from audit_erp_core_manifest import summarize_manifest
from make_s2b_receipt import expected_erp_source_hash
from verify_cbramod_downstream import (
    ResidualTokenAdapter,
    per_window_bold_prediction,
)


class DownstreamHeadTests(unittest.TestCase):
    def test_prediction_keeps_examples_independent(self):
        torch.manual_seed(12)
        adapter = ResidualTokenAdapter(width=200, bottleneck=64)
        head = nn.Linear(200, 64)
        tokens = torch.randn(2, 5, 3, 200)

        batched = per_window_bold_prediction(tokens, adapter, head)
        alone = per_window_bold_prediction(tokens[:1], adapter, head)

        self.assertEqual(tuple(batched.shape), (2, 64))
        torch.testing.assert_close(batched[:1], alone, rtol=1e-5, atol=1e-6)
        self.assertFalse(torch.equal(batched[0], batched[1]))


class ErpCoreManifestTests(unittest.TestCase):
    def synthetic_manifest(self):
        entries = []
        for number in range(1, 41):
            subject = f"sub-{number:03d}"
            for suffix, size in (("_eeg.set", 1000 + number), ("_eeg.fdt", 10_000 + number),
                                 ("_events.tsv", 500), ("_channels.tsv", 200), ("_eeg.json", 100)):
                entries.append({
                    "path": f"{subject}/eeg/{subject}_task-P3{suffix}",
                    "size": size,
                    "checksum_algorithm": "git",
                    "checksum": f"git-{number}-{suffix}",
                })
        return entries

    def test_fixed_split_and_train_validation_payload_exclude_locked_test(self):
        result = summarize_manifest(self.synthetic_manifest(), seed=20261214)
        self.assertEqual(result["eligible_participant_count"], 40)
        self.assertEqual(result["split_counts"], {"train": 24, "validation": 8, "locked_test": 8})
        self.assertEqual(len(result["participant_roles"]), 40)
        self.assertEqual(len(result["train_validation_files"]), 32 * 5)
        self.assertTrue(all(
            result["participant_roles"][entry["path"].split("/")[0]] != "locked_test"
            for entry in result["train_validation_files"]
        ))
        selected_numbers = [
            int(subject[-3:]) for subject, role in result["participant_roles"].items()
            if role in ("train", "validation")
        ]
        self.assertEqual(
            result["train_validation_raw_eeg_bytes"],
            sum((1000 + n) + (10_000 + n) for n in selected_numbers),
        )

    def test_missing_raw_file_disqualifies_incomplete_p3_manifest(self):
        manifest = self.synthetic_manifest()
        manifest = [entry for entry in manifest if not entry["path"].endswith("sub-040_task-P3_eeg.fdt")]
        with self.assertRaisesRegex(ValueError, "exactly 40 eligible"):
            summarize_manifest(manifest, seed=20261214)

    def test_s3_candidate_uses_common_nonwrapping_support(self):
        path = Path(__file__).with_name("S3_MATCHED_PROTOCOL_CANDIDATE.json")
        config = json.loads(path.read_text())
        support = config["paired_training_common_support"]
        self.assertEqual(support["scan_frame_indices"], "[60,507), inclusive frames 60 through 506")
        self.assertEqual(support["frames_per_scan"], 447)
        self.assertEqual(support["scans"], 15)
        self.assertEqual(support["paired_windows_total"], 6705)
        self.assertEqual(support["shift_control_offsets_tr"], [-60, 60])
        self.assertIn("no wrapping", support["shift_policy"])
        self.assertEqual(set(support["applies_identically_to"]), {"A1", "A2", "A3", "A4", "A5"})
        self.assertIn("not an S3 authorization", support["status"])

    def test_dataset_manifest_records_rights_conflict_and_no_download(self):
        path = Path(__file__).with_name("S2_DATASET_MANIFEST.json")
        data = json.loads(path.read_text())
        erp = data["datasets"]["erp_core_p3"]
        self.assertIn("UNRESOLVED", erp["license_resolution"])
        self.assertFalse(erp["metadata_only_eligibility"]["signal_files_downloaded"])
        self.assertFalse(erp["metadata_only_eligibility"]["locked_test_files_in_train_validation_manifest"])
        self.assertEqual(erp["metadata_only_eligibility"]["split_counts"],
                         {"train": 24, "validation": 8, "locked_test": 8})

    def test_receipt_resolves_event_codes_from_task_definition(self):
        path = Path(__file__).with_name("S2_DATASET_MANIFEST.json")
        erp = json.loads(path.read_text())["datasets"]["erp_core_p3"]
        event_hash = expected_erp_source_hash(erp, "P3/EEG_ERP_Processing/BDF_P3.txt")
        prep_hash = expected_erp_source_hash(
            erp, "P3/EEG_ERP_Processing/1_Import_Raw_EEG_Shift_DS_Reref_Hpfilt.m"
        )
        self.assertEqual(event_hash, erp["p3_task_code_evidence"]["source_sha256"])
        self.assertEqual(prep_hash, erp["author_preprocessing_evidence"]["raw_script_sha256"])
        self.assertNotEqual(event_hash, prep_hash)


if __name__ == "__main__":
    unittest.main()
