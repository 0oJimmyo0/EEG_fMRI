import tempfile
import unittest
from pathlib import Path

import numpy as np

from pilot.icml_privileged.s2.s2d_erp_preprocessing import (
    EpochResult,
    PreprocessError,
    SCALP_CHANNELS,
    _artifact_reasons,
    channel_indices,
    check_smoke_retention,
    epoch_recording,
    highpass_0p1,
    parse_event_rows,
    reference_and_derive_eog,
    resample_1024_to_200,
)


class ERPPreprocessingTests(unittest.TestCase):
    def test_smoke_gate_reports_counts_without_weakening_thresholds(self):
        result = EpochResult(
            eeg=np.empty((5, 28, 200)), eog=np.empty((5, 2, 200)),
            labels=np.zeros(5, dtype=int), source_onsets_s=np.zeros(5),
            rejection_counts={"scalp_ptp_above_150uv": 50},
            eligible_class_counts={"non_target": 50, "target": 50},
            retained_class_counts={"non_target": 5, "target": 0}, total_stimuli=100,
        )
        with self.assertRaisesRegex(PreprocessError, r"eligible=.*retained=.*retention=0.050000"):
            check_smoke_retention(result)

    def test_channel_order_and_p9_p10_reference_are_exact(self):
        names = [*SCALP_CHANNELS[:8], "P9", *SCALP_CHANNELS[8:14], "P10", *SCALP_CHANNELS[14:],
                 "HEOG_left", "HEOG_right", "VEOG_lower"]
        channel_indices(names)
        canonical = list(SCALP_CHANNELS) + ["P9", "P10", "HEOG_left", "HEOG_right", "VEOG_lower"]
        idx = channel_indices(canonical)
        data = np.zeros((33, 400), dtype=np.float64)
        data[idx["P9"]] = 2.0
        data[idx["P10"]] = 4.0
        for i, name in enumerate(SCALP_CHANNELS):
            data[idx[name]] = 20.0 + i
        eeg, eog = reference_and_derive_eog(data, canonical)
        np.testing.assert_allclose(eeg[:, 0], np.arange(20.0, 48.0) - 3.0)
        self.assertEqual(eeg.shape, (28, 400))
        self.assertEqual(eog.shape, (2, 400))

    def test_eog_is_derived_from_author_named_bipolar_pairs(self):
        names = list(SCALP_CHANNELS) + ["P9", "P10", "HEOG_left", "HEOG_right", "VEOG_lower"]
        idx = channel_indices(names)
        x = np.zeros((33, 10))
        x[idx["P9"]] = 2
        x[idx["P10"]] = 4
        x[idx["HEOG_LEFT"]] = 50
        x[idx["HEOG_RIGHT"]] = 7
        x[idx["VEOG_LOWER"]] = 90
        x[idx["FP2"]] = 10
        _, eog = reference_and_derive_eog(x, names)
        np.testing.assert_allclose(eog[0], 43)
        np.testing.assert_allclose(eog[1], 80)

    def test_polyphase_resampling_has_exact_duration_and_antialiasing(self):
        fs = 1024
        t = np.arange(fs * 2) / fs
        x = np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 300 * t)
        y = resample_1024_to_200(x[None, :])
        self.assertEqual(y.shape, (1, 400))
        freq = np.fft.rfftfreq(400, d=1 / 200)
        amp = np.abs(np.fft.rfft(y[0]))
        self.assertGreater(float(amp[np.argmin(abs(freq - 10))]), 100)
        self.assertLess(float(amp[np.argmin(abs(freq - 100))]), 2.0)

    def test_zero_phase_highpass_removes_dc_and_preserves_10hz(self):
        fs = 200
        t = np.arange(fs * 10) / fs
        x = (10.0 + np.sin(2 * np.pi * 10 * t))[None, :]
        y = highpass_0p1(x)
        self.assertLess(abs(float(y.mean())), 2e-2)
        self.assertAlmostEqual(float(np.std(y)), 1 / np.sqrt(2), delta=0.03)

    def test_event_parser_includes_only_correct_response_trials(self):
        rows = [
            {"onset": "1.0", "sample": "1024", "trial_type": "stimulus", "value": "11"},
            {"onset": "1.5", "sample": "1536", "trial_type": "response", "value": "201"},
            {"onset": "3.0", "sample": "3072", "trial_type": "stimulus", "value": "12"},
            {"onset": "3.5", "sample": "3584", "trial_type": "response", "value": "202"},
        ]
        trials, all_times = parse_event_rows(rows)
        self.assertEqual(len(trials), 1)
        self.assertEqual(trials[0].code, 11)
        self.assertEqual(trials[0].label, 1)
        self.assertEqual(len(all_times), 2)

    def test_epoch_window_is_half_open_baseline_corrected_and_nonwrapping(self):
        eeg = np.zeros((28, 1200), dtype=np.float64)
        eog = np.zeros((2, 1200), dtype=np.float64)
        eeg[:, :] = np.arange(1200)[None, :] * 0.005
        trial = type("Trial", (), {"onset_s": 2.0, "code": 11, "label": 1})()
        # Event is supplied after the 26 ms earlier-rounded correction.
        result = epoch_recording(eeg, eog, [trial], [2.025])
        self.assertEqual(result.eeg.shape, (1, 28, 200))
        np.testing.assert_allclose(result.eeg[0, :, :40].mean(axis=-1), 0.0, atol=1e-7)
        self.assertEqual(result.labels.tolist(), [1])
        boundary_trial = type("Trial", (), {"onset_s": 0.1, "code": 11, "label": 1})()
        boundary = epoch_recording(eeg, eog, [boundary_trial], [0.125])
        self.assertEqual(boundary.rejection_counts["recording_boundary"], 1)

    def test_artifact_thresholds_use_any_channel_and_strict_cutoffs(self):
        eeg = np.zeros((28, 200), dtype=np.float32)
        eog = np.zeros((2, 200), dtype=np.float32)
        eeg[3, 100] = 151.0
        self.assertIn("scalp_ptp_above_150uv", _artifact_reasons(eeg, eog))
        eeg[:] = 0.0
        eeg[5, 100] = 0.25
        self.assertIn("scalp_ptp_below_0p5uv", _artifact_reasons(eeg, eog))
        eeg[:] = 0.0
        eeg[:, 100] = 1.0
        eog[1, 100] = 101.0
        self.assertIn("bipolar_eog_ptp_above_100uv", _artifact_reasons(eeg, eog))

    def test_event_sample_mismatch_fails_closed(self):
        rows = [{"onset": "1.0", "sample": "1040", "trial_type": "stimulus", "value": "11"}]
        with self.assertRaises(PreprocessError):
            parse_event_rows(rows)


if __name__ == "__main__":
    unittest.main()
