import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
S2 = ROOT / "pilot/icml_privileged/s2"


def load(name):
    return json.loads((S2 / name).read_text())


class DatasetRegistryTests(unittest.TestCase):
    def test_isruc_counts_and_historical_split_are_consistent(self):
        entry = load("S2_DATASET_MANIFEST.json")["datasets"]["isruc_sleep_group1"]
        inventory = entry["derived_inventory"]
        split = entry["historical_split_metadata"]
        self.assertEqual(inventory["participant_groups"], 100)
        self.assertEqual(inventory["sequence_files"], inventory["label_files"])
        self.assertTrue(inventory["matching_filenames_per_group"])
        self.assertEqual(sum(split["participant_counts"].get(k, 0) for k in ("train", "validation", "test")), 100)
        self.assertEqual(split["participant_overlap_between_roles"], 0)
        self.assertFalse(split["used_for_S2_model_selection_or_evaluation"])
        self.assertEqual(entry["status"].split(":", 1)[0], "PARTIAL")

    def test_no_dataset_data_or_locked_test_was_accessed(self):
        config = load("S2_CONFIG.json")
        self.assertEqual(config["mode"], "metadata/source qualification plus CPU synthetic implementation verification only")
        self.assertIn("locked test access", config["not_authorized_or_not_executed"])
        self.assertEqual(config["execution_device"], "CPU")
        manifest = load("S2_DATASET_MANIFEST.json")
        self.assertFalse(manifest["locked_evaluation_data_accessed"])
        self.assertTrue(manifest["datasets"]["lee2019_erp"]["payload"]["no_data_downloaded"])


class ProtocolRegistryTests(unittest.TestCase):
    def test_all_s3_arms_are_declared_without_execution_authority(self):
        protocol = load("S3_MATCHED_PROTOCOL_CANDIDATE.json")
        self.assertTrue(protocol["status"].startswith("DRAFT"))
        self.assertEqual(set(protocol["arms"]), {"A0", "A1", "A2", "A3", "A4", "A5"})
        self.assertIn("band power alone", protocol["arms"]["A2"])
        self.assertIn("not authorized", protocol["status"].lower())


if __name__ == "__main__":
    unittest.main()
