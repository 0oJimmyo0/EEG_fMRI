import unittest

import numpy as np
from scipy.signal import resample_poly

from acmmm.qa.cbramod_input import CBRAMOD_TUEG_REF_CHANNELS
from acmmm.qa.mm3a_features import (
    cbramod_patches,
    conventional_eeg_features,
    extract_boundary_safe_intervals,
)


class MM3AFeaturePreparationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261215)
        self.signal_v = rng.normal(0, 20e-6, size=(19, 30_000)).astype(np.float64)

    def test_volt_conversion_resampling_and_patch_axes(self):
        start = 2_000
        actual = extract_boundary_safe_intervals(
            self.signal_v,
            channel_names=CBRAMOD_TUEG_REF_CHANNELS,
            anchors_by_key={("C0", 0): start},
            boundary_samples=(0, 29_000),
            source_unit="V",
            duration_seconds=30,
        )[("C0", 0)]
        expected = resample_poly(self.signal_v[:, :29_000], 4, 5, axis=-1)[:, start * 4 // 5:(start + 7_500) * 4 // 5] * 1_000_000
        # Nearest 200-Hz start is defined from the segment-relative 4/5 sample map.
        np.testing.assert_allclose(actual, expected.astype(np.float32), rtol=1e-6, atol=1e-6)
        patches = cbramod_patches(actual)
        self.assertEqual(patches.shape, (19, 30, 200))
        self.assertEqual(patches.dtype, np.float32)
        self.assertTrue(np.isfinite(patches).all())
        self.assertGreater(float(np.median(np.std(patches, axis=(1, 2)))), 1.0)

    def test_resamples_each_boundary_free_segment_and_accepts_microvolt_input_once(self):
        signal_uv = self.signal_v[:, :20_000] * 1_000_000
        outputs = extract_boundary_safe_intervals(
            signal_uv,
            channel_names=CBRAMOD_TUEG_REF_CHANNELS,
            anchors_by_key={("C0", 0): 1_000, ("C5", 0): 11_000},
            boundary_samples=(0, 10_000, 20_000),
            source_unit="uV",
            duration_seconds=30,
        )
        self.assertEqual(set(outputs), {("C0", 0), ("C5", 0)})
        self.assertEqual(outputs[("C0", 0)].shape, (19, 6_000))
        self.assertEqual(outputs[("C5", 0)].shape, (19, 6_000))
        self.assertGreater(float(np.median(np.std(outputs[("C0", 0)], axis=1))), 1.0)

    def test_rejects_cross_boundary_and_insufficient_edge_margin(self):
        with self.assertRaisesRegex(ValueError, "crosses"):
            extract_boundary_safe_intervals(
                self.signal_v,
                channel_names=CBRAMOD_TUEG_REF_CHANNELS,
                anchors_by_key={("C0", 0): 5_000},
                boundary_samples=(0, 8_000, 30_000),
                source_unit="V",
                duration_seconds=30,
            )
        with self.assertRaisesRegex(ValueError, "crosses"):
            extract_boundary_safe_intervals(
                self.signal_v,
                channel_names=CBRAMOD_TUEG_REF_CHANNELS,
                anchors_by_key={("C0", 0): 100},
                boundary_samples=(0, 30_000),
                source_unit="V",
                duration_seconds=30,
            )

    def test_rejects_wrong_channel_identity_unit_rate_and_nan(self):
        bad_names = list(CBRAMOD_TUEG_REF_CHANNELS)
        bad_names[0] = "NOT_FP1"
        with self.assertRaisesRegex(ValueError, "channel identities"):
            extract_boundary_safe_intervals(self.signal_v, channel_names=bad_names,
                anchors_by_key={("C0", 0): 1_000}, boundary_samples=(0, 30_000),
                source_unit="V", duration_seconds=30)
        with self.assertRaisesRegex(ValueError, "unit"):
            extract_boundary_safe_intervals(self.signal_v, channel_names=CBRAMOD_TUEG_REF_CHANNELS,
                anchors_by_key={("C0", 0): 1_000}, boundary_samples=(0, 30_000),
                source_unit="unknown", duration_seconds=30)
        with self.assertRaisesRegex(ValueError, "250 Hz"):
            extract_boundary_safe_intervals(self.signal_v, channel_names=CBRAMOD_TUEG_REF_CHANNELS,
                anchors_by_key={("C0", 0): 1_000}, boundary_samples=(0, 30_000),
                source_unit="V", duration_seconds=30, source_rate_hz=200)
        bad = self.signal_v.copy()
        bad[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            extract_boundary_safe_intervals(bad, channel_names=CBRAMOD_TUEG_REF_CHANNELS,
                anchors_by_key={("C0", 0): 1_000}, boundary_samples=(0, 30_000),
                source_unit="V", duration_seconds=30)

    def test_conventional_feature_dimensions_and_invalid_covariance(self):
        t = np.arange(42 * 200, dtype=np.float32) / 200
        signal_uv = np.stack([
            (15 + channel) * np.sin(2 * np.pi * (4 + channel % 8) * t)
            + 2 * np.sin(2 * np.pi * 20 * t)
            for channel in range(19)
        ]).astype(np.float32)
        features = conventional_eeg_features(signal_uv)
        self.assertEqual(features["log_band_power"].shape, (95,))
        self.assertEqual(features["log_covariance"].shape, (190,))
        self.assertEqual(features["log_band_power_plus_covariance"].shape, (285,))
        self.assertTrue(all(np.isfinite(value).all() for value in features.values()))
        with self.assertRaisesRegex(ValueError, "nonpositive or nonfinite eigenvalue"):
            conventional_eeg_features(np.zeros((19, 42 * 200), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
