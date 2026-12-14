import tempfile
import unittest
from pathlib import Path
import subprocess
import sys

import numpy as np

from acmmm.qa.cbramod_input import (
    CBRAMOD_TUEG_REF_CHANNELS,
    EXPECTED_CHECKPOINT_SHA256,
    canonicalize_electrode_names,
    prepare_contiguous_segment,
    select_encoder,
    verify_checkpoint_identity,
)


def synthetic_data(seconds=40):
    rng = np.random.default_rng(7)
    return rng.normal(0, 20e-6, (19, seconds * 250)).astype(np.float64)


def prepare(**overrides):
    args = dict(
        data=synthetic_data(),
        channel_names=CBRAMOD_TUEG_REF_CHANNELS,
        expected_channel_names=CBRAMOD_TUEG_REF_CHANNELS,
        source_sampling_rate_hz=250.0,
        source_unit="V",
        contiguous_segment_bounds=(0, 40 * 250),
        patch_offset_seconds=2.0,
        n_temporal_patches=30,
        samples_per_patch=200,
        edge_margin_seconds=1.0,
    )
    args.update(overrides)
    return prepare_contiguous_segment(**args)


class CBraModInputContractTests(unittest.TestCase):
    def test_valid_input_has_complete_multichannel_axis_and_single_unit_conversion(self):
        result = prepare()
        self.assertEqual(result.patches_uv.shape, (19, 30, 200))
        self.assertEqual(result.patches_uv.dtype, np.float32)
        self.assertAlmostEqual(float(np.std(result.patches_uv)), 20.0, delta=3.0)

    def test_declared_microvolts_are_not_scaled_twice(self):
        data_uv = synthetic_data() * 1_000_000
        result = prepare(data=data_uv, source_unit="uV")
        self.assertAlmostEqual(float(np.std(result.patches_uv)), 20.0, delta=3.0)

    def test_incorrect_sampling_rate_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "exactly 250 Hz"):
            prepare(source_sampling_rate_hz=200.0)

    def test_unknown_or_incorrect_units_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "unknown EEG unit"):
            prepare(source_unit="counts")

    def test_incorrect_channel_identity_or_order_fails_closed(self):
        wrong = list(CBRAMOD_TUEG_REF_CHANNELS)
        wrong[0], wrong[1] = wrong[1], wrong[0]
        with self.assertRaisesRegex(ValueError, "channel identity/order"):
            prepare(channel_names=wrong, expected_channel_names=wrong)

    def test_documented_10_10_names_map_to_same_legacy_model_sites(self):
        source = tuple(name.replace("T3", "T7").replace("T4", "T8")
                       .replace("T5", "P7").replace("T6", "P8")
                       for name in CBRAMOD_TUEG_REF_CHANNELS)
        canonical, selected = canonicalize_electrode_names(source)
        self.assertEqual(canonical, CBRAMOD_TUEG_REF_CHANNELS)
        self.assertEqual(selected, source)

    def test_duplicate_alias_site_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "duplicate electrode"):
            canonicalize_electrode_names(CBRAMOD_TUEG_REF_CHANNELS + ("T7",))

    def test_insufficient_context_and_boundary_segment_fail_closed(self):
        short = synthetic_data(seconds=31)
        with self.assertRaisesRegex(ValueError, "too short"):
            prepare(data=short, contiguous_segment_bounds=(0, short.shape[1]))
        # The chosen segment is only 31 seconds even though the concatenated
        # array contains 40 seconds; no patch may borrow samples past it.
        with self.assertRaisesRegex(ValueError, "too short"):
            prepare(contiguous_segment_bounds=(0, 31 * 250))

    def test_cross_boundary_patch_offset_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "too short"):
            prepare(patch_offset_seconds=10.0, contiguous_segment_bounds=(0, 40 * 250),
                    n_temporal_patches=30, edge_margin_seconds=1.0)

    def test_invalid_checkpoint_identity_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pth"
            checkpoint.write_bytes(b"synthetic-not-a-checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_checkpoint_identity(str(checkpoint))

    def test_wrong_encoder_dispatch_fails_closed(self):
        available = {"CBraMod": object(), "LaBraM": object()}
        self.assertIs(select_encoder("CBraMod", available), available["CBraMod"])
        with self.assertRaisesRegex(ValueError, "not the approved CBraMod"):
            select_encoder("LaBraM", available)

    def test_verified_checkpoint_identity_is_returned(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pth"
            checkpoint.write_bytes(b"known fixture")
            import hashlib
            expected = hashlib.sha256(b"known fixture").hexdigest()
            self.assertEqual(verify_checkpoint_identity(str(checkpoint), expected), expected)

    def test_smoke_runner_imports_when_started_outside_repository(self):
        runner = Path(__file__).resolve().parents[1] / "qa" / "run_cbramod_smoke.py"
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(runner), "--help"],
                cwd=directory,
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--receipt", result.stdout)


if __name__ == "__main__":
    unittest.main()
