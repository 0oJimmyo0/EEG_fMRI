import unittest

from acmmm.qa.mm3a_eeglab import analyze_eeglab_events, retained_r128_sample_map


def _event(kind, latency, *, urevent=None, duration=None, code=None):
    row = {"type": kind, "latency": latency}
    if urevent is not None:
        row["urevent"] = urevent
    if duration is not None:
        row["duration"] = duration
    if code is not None:
        row["code"] = code
    return row


class EEGLEventAuditTests(unittest.TestCase):
    def test_removed_interval_and_retained_markers_reconstruct_cleanly(self):
        urevents = [_event("R128", 1), _event("R128", 526), _event("R128", 1051)]
        events = [
            _event("boundary", 501, duration=25),
            _event("R128", 1, urevent=1),
            _event("R128", 1026, urevent=3),
        ]
        result = analyze_eeglab_events(
            events, urevents, sampling_rate_hz=250, sample_count=2000,
        )
        self.assertTrue(result["retained_event_mapping_consistent"])
        self.assertEqual(result["missing_original_marker_count"], 1)
        self.assertEqual(result["missing_original_markers_in_known_gaps"], 1)
        self.assertEqual(result["known_gap_seconds"], 0.1)
        self.assertEqual(
            retained_r128_sample_map(events, urevents, sampling_rate_hz=250, sample_count=2000),
            (0, None, 1025),
        )

    def test_unknown_internal_boundary_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "internal boundary duration is unknown"):
            analyze_eeglab_events(
                [_event("boundary", 501), _event("R128", 1, urevent=1)],
                [_event("R128", 1)], sampling_rate_hz=250, sample_count=1000,
            )

    def test_event_urevent_offset_is_not_repaired(self):
        urevents = [_event("R128", 1), _event("R128", 526), _event("R128", 1051)]
        events = [
            _event("boundary", 501, duration=25),
            _event("R128", 1, urevent=1),
            _event("R128", 1001, urevent=3),
        ]
        result = analyze_eeglab_events(
            events, urevents, sampling_rate_hz=250, sample_count=2000,
        )
        self.assertFalse(result["retained_event_mapping_consistent"])
        self.assertEqual(result["retained_event_mapping_residual_samples_unique"], (0.0, 25.0))
        with self.assertRaisesRegex(ValueError, "mapping is not exact"):
            retained_r128_sample_map(events, urevents, sampling_rate_hz=250, sample_count=2000)

    def test_scanner_trigger_gap_fails_closed(self):
        urevents = [_event("R128", 1), _event("R128", 526), _event("R128", 1051)]
        events = [
            _event("boundary", 501, duration=25),
            _event("R128", 1, urevent=1),
            _event("R128", 1026, urevent=3),
        ]
        with self.assertRaisesRegex(ValueError, "irregular or missing"):
            analyze_eeglab_events(
                events, urevents, sampling_rate_hz=250, sample_count=2000,
                tr_seconds=2.0,
            )


if __name__ == "__main__":
    unittest.main()
