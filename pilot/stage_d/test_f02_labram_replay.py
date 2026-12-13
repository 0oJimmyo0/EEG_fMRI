Lmod has detected the following error: Unable to load module because of error
when evaluating modulefile:
     /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua:
[string "add_property( "lmod", "sticky")..."]:35: attempt to call a nil value
(global 'check_vm')
     Please check the modulefile and especially if there is a line number
specified in the above message 
While processing the following module(s):
    Module fullname   Module Filename
    ---------------   ---------------
    StdEnvACCRE/2023  /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua
"""Synthetic F0.2 feature-replay checks; no EEG, BOLD, checkpoint or GPU access."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from f02_labram_replay import (
    error_summary,
    read_eeg_only,
    require_dataset_directory,
    verify_eeg_checksums,
    verify_frame_alignment,
)
from tokens import bins, pooling


class F02ReplayTests(unittest.TestCase):
    def test_launcher_exports_configured_dataset_root_and_pinned_checkpoint(self):
        launcher = (Path(__file__).with_name("f02_labram_replay.sbatch")).read_text()
        self.assertIn('export NEUROBOLT_DATA', launcher)
        self.assertIn('export LABRAM_CHECKPOINT="$LABRAM_ROOT/checkpoints/labram-base.pth"', launcher)
        self.assertIn('SOURCE_ROOT="${EEGFMRI_SOURCE_ROOT:-', launcher)

    def test_existing_external_release_mount_is_allowed_and_missing_path_fails(self):
        with TemporaryDirectory() as temp:
            external = Path(temp) / "release"
            external.mkdir()
            self.assertEqual(require_dataset_directory(external), external.resolve())
            with self.assertRaisesRegex(ValueError, "dataset directory is unavailable"):
                require_dataset_directory(external / "missing")

    def test_checksum_verifier_touches_only_authorized_eeg_files(self):
        calls = []

        def fake_digest(path):
            calls.append(path.name)
            return "expected"

        files = {
            "EEG_set/sub01-scan01_eeg.set": {"lfs": {"sha256": "expected"}},
            "EEG_set/sub01-scan01_eeg.fdt": {"lfs": {"sha256": "expected"}},
            "fMRI_difumo64/sub01-scan01_difumo64_roi.pkl": {"lfs": {"sha256": "must-not-be-read"}},
        }
        with TemporaryDirectory() as tmp:
            paths = verify_eeg_checksums("sub01-scan01", Path(tmp), files, fake_digest)
        self.assertEqual(calls, ["sub01-scan01_eeg.set", "sub01-scan01_eeg.fdt"])
        self.assertTrue(all("EEG" in path.parts for path in paths))

    def test_wrong_role_fails_before_any_eeg_io(self):
        split = {"train": ["sub01-scan01"], "dev": ["sub02-scan01"], "test": ["sub03-scan01"]}
        with patch("f02_labram_replay.allowed_scans", return_value=("sub01-scan01", "sub02-scan01")), \
             patch("f02_labram_replay.verify_eeg_checksums", side_effect=AssertionError("EEG read reached")):
            with self.assertRaisesRegex(ValueError, "training/development"):
                read_eeg_only("sub03-scan01", Path("/unused"), {}, split,
                              np.array([3200]), np.array([0]))

    def test_frame_alignment_rejects_swapped_rows(self):
        ends = 3200 + np.arange(567) * 420
        frames = np.arange(567)
        verify_frame_alignment(ends, frames, ends.copy(), frames.copy())
        with self.assertRaisesRegex(ValueError, "trigger/frame alignment"):
            verify_frame_alignment(ends, frames, ends[::-1], frames)

    def test_stage_d_temporal_pooling_matches_independent_ordered_reference(self):
        values = np.arange(26 * 16 * 3, dtype=np.float32).reshape(1, 26, 16, 3)
        actual = pooling(bins(values))["temporal"]
        reference = values.reshape(1, 26, 4, 4, 3).mean(axis=3, dtype=np.float32)
        reference = reference.mean(axis=1).reshape(1, 4 * 3)
        np.testing.assert_allclose(actual, reference, atol=0, rtol=0)

    def test_predeclared_tolerance_is_reported_without_relaxation(self):
        reference = np.zeros((2, 3), dtype=np.float32)
        within = reference.copy()
        within[0, 0] = 0.0005
        outside = reference.copy()
        outside[0, 0] = 0.002
        self.assertTrue(error_summary(within, reference)["within_tolerance"])
        self.assertFalse(error_summary(outside, reference)["within_tolerance"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
