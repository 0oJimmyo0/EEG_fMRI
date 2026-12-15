"""Synthetic parity checks for the already-audited P0 upstream transform."""

import unittest
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import mne

from extract_frozen import epochs, preprocess
from tokens import waveforms


class UpstreamPreprocessingParityTests(unittest.TestCase):
    def test_production_pipeline_resolves_stage_c_audit_module(self):
        worktree = Path(__file__).resolve().parents[2]
        code = """
import os
from pathlib import Path
from extract_covariance import configure_upstream_import_path
root = Path(os.environ['S1_WORKTREE'])
configure_upstream_import_path(root)
import audit
import extract_frozen
assert Path(audit.__file__).resolve() == (root / 'pilot/stage_c/audit.py').resolve(), audit.__file__
assert Path(extract_frozen.__file__).resolve() == (root / 'pilot/icme/extract_frozen.py').resolve()
"""
        env = dict(os.environ, S1_WORKTREE=str(worktree))
        result = subprocess.run([sys.executable, "-c", code], env=env, text=True,
                                capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cbramod_helper_matches_stage_d_upstream_waveforms(self):
        rng = np.random.default_rng(711)
        time = np.arange(7600, dtype=np.float64) / 200.0
        eeg = rng.normal(size=(26, len(time))).astype(np.float32)
        eeg += (2.0 * np.sin(2 * np.pi * 0.2 * time))[None, :].astype(np.float32)
        ends = np.array([3600, 5300], dtype=np.int64)
        actual_signal = preprocess(eeg, "upstream")
        stage_d_signal = mne.filter.filter_data(
            eeg.astype(np.float64), 200, 0.5, None, verbose="ERROR"
        ).astype(np.float32)
        np.testing.assert_array_equal(actual_signal, stage_d_signal)
        actual = epochs(actual_signal, ends, "upstream")
        expected = waveforms(stage_d_signal, ends, "upstream")
        self.assertEqual(actual.shape, (2, 26, 3200))
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(np.isfinite(actual).all())

    def test_upstream_centering_uses_inclusive_trigger_sample(self):
        eeg = np.zeros((26, 3201), dtype=np.float32)
        eeg[:, -1] = 3201.0
        result = waveforms(eeg, np.array([3200]), "upstream")
        np.testing.assert_array_equal(result, np.full((1, 26, 3200), -1.0, np.float32))


if __name__ == "__main__":
    unittest.main(verbosity=2)
