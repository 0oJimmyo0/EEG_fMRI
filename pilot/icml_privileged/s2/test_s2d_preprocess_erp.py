import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pilot.icml_privileged.s2.s2d_preprocess_erp import _verify_file_rows
from pilot.icml_privileged.s2.s2c_acquisition import S2CError


class ERPAllowlistSmokeTests(unittest.TestCase):
    def test_smoke_verifies_only_selected_training_participant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selected = "sub-007"
            selected_rows = []
            for suffix in ("eeg.set", "eeg.fdt", "eeg.json", "channels.tsv", "events.tsv"):
                rel = f"{selected}/eeg/{selected}_task-P3_{suffix}"
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
                selected_rows.append({"path": rel, "size": 1, "checksum": "digest",
                                      "checksum_algorithm": "sha256"})
            # The remaining frozen train/validation entries are not downloaded
            # during smoke and therefore must not be stat'ed or opened.
            unselected = [{"path": "sub-008/eeg/missing_file", "size": 1,
                           "checksum": "digest", "checksum_algorithm": "sha256"}]
            with mock.patch("pilot.icml_privileged.s2.s2d_preprocess_erp._file_checksum",
                            return_value="digest"):
                groups = _verify_file_rows(selected_rows + unselected, root,
                                           {"sub-007": "train", "sub-008": "train"},
                                           {selected})
            self.assertEqual(set(groups), {selected})
            self.assertEqual(len(groups[selected]), 5)

    def test_non_train_validation_role_fails_before_file_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(S2CError, "non-train/validation"):
                _verify_file_rows([{"path": "sub-999/eeg/nope", "size": 1,
                                    "checksum": "x", "checksum_algorithm": "sha256"}],
                                  Path(tmp), {"sub-999": "locked_test"}, {"sub-999"})


if __name__ == "__main__":
    unittest.main()
