import unittest

from acmmm.qa.recording_contract import (
    boundary_gap_intervals_seconds,
    cumulative_boundary_offset_seconds,
    eligible_temporal_window_starts,
    eeg_unit_scale_to_microvolts,
    max_disjoint_window_starts,
    map_retained_volume_triggers,
    reconstruct_event_time_seconds,
    validate_standard_sform,
    window_is_within_segment,
)


class RecordingContractTests(unittest.TestCase):
    def test_dummy_volumes_are_explicitly_removed_from_raw_trigger_list(self):
        # Five observed dummy triggers precede the first retained volume.
        times = [i * 2.1 for i in range(13)]
        mapped = map_retained_volume_triggers(
            times,
            n_retained_volumes=8,
            tr_seconds=2.1,
            discarded_initial_volumes=5,
            triggers_are_for_retained_volumes_only=False,
        )
        self.assertEqual(mapped[0].trigger_index, 5)
        self.assertEqual(mapped[0].volume_index, 0)
        self.assertAlmostEqual(mapped[0].onset_seconds, 10.5)

    def test_no_missing_trigger_synthesis(self):
        with self.assertRaisesRegex(ValueError, "trigger count"):
            map_retained_volume_triggers(
                [0, 2.1, 6.3], n_retained_volumes=4, tr_seconds=2.1,
                discarded_initial_volumes=5,
                triggers_are_for_retained_volumes_only=True,
            )

    def test_irregular_trigger_spacing_fails(self):
        with self.assertRaisesRegex(ValueError, "irregular"):
            map_retained_volume_triggers(
                [0, 2.1, 4.7], n_retained_volumes=3, tr_seconds=2.1,
                discarded_initial_volumes=0,
                triggers_are_for_retained_volumes_only=True,
            )

    def test_removed_boundary_time_is_restored_after_boundary(self):
        boundaries = [(100.5, 20.0)]
        self.assertAlmostEqual(
            reconstruct_event_time_seconds(100.0, boundaries, sampling_rate_hz=10),
            9.9,
        )
        self.assertAlmostEqual(
            reconstruct_event_time_seconds(101.0, boundaries, sampling_rate_hz=10),
            12.0,
        )
        self.assertAlmostEqual(
            cumulative_boundary_offset_seconds(101.0, boundaries, sampling_rate_hz=10),
            2.0,
        )

    def test_boundary_gap_contains_trigger_that_was_removed(self):
        gaps = boundary_gap_intervals_seconds([(100.5, 20.0)], sampling_rate_hz=10)
        self.assertEqual(len(gaps), 1)
        self.assertAlmostEqual(gaps[0][0], 9.95)
        self.assertAlmostEqual(gaps[0][1], 11.95)

    def test_cross_boundary_window_is_rejected(self):
        segments = [(0, 100), (120, 300)]
        self.assertTrue(window_is_within_segment(20, 100, segments))
        self.assertFalse(window_is_within_segment(90, 130, segments))
        self.assertFalse(window_is_within_segment(100, 130, segments))

    def test_spatial_identity_requires_standard_code_and_matching_affine(self):
        affine = ((-3, 0, 0, 90), (0, 3, 0, -126), (0, 0, 3, -72), (0, 0, 0, 1))
        validate_standard_sform(
            sform_code=4, sform=affine, expected_code=4, expected_affine=affine
        )
        with self.assertRaisesRegex(ValueError, "does not declare"):
            validate_standard_sform(
                sform_code=1, sform=affine, expected_code=4, expected_affine=affine
            )
        wrong = ((-3, 0, 0, 90), (0, 3, 0, -126), (0, 0, 3, -69), (0, 0, 0, 1))
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_standard_sform(
                sform_code=4, sform=wrong, expected_code=4, expected_affine=affine
            )

    def test_units_are_explicit_and_do_not_double_scale_microvolts(self):
        self.assertEqual(eeg_unit_scale_to_microvolts("V"), 1_000_000.0)
        self.assertEqual(eeg_unit_scale_to_microvolts("uV"), 1.0)
        with self.assertRaisesRegex(ValueError, "unknown"):
            eeg_unit_scale_to_microvolts("counts")

    def test_temporal_window_requires_complete_last_frame_support(self):
        times = [i * 2.1 for i in range(10)]
        starts = eligible_temporal_window_starts(
            times, frame_count=4, tr_seconds=2.1,
            continuous_intervals=[(0.0, 10.5)],
        )
        self.assertEqual(starts, (0, 1))

    def test_temporal_window_cannot_cross_removed_interval_or_missing_volume(self):
        times = [i * 2.1 for i in range(8)]
        starts = eligible_temporal_window_starts(
            times, frame_count=3, tr_seconds=2.1,
            continuous_intervals=[(0.0, 4.2), (6.3, 16.8)],
            excluded_volume_indices=[3],
        )
        self.assertEqual(starts, (4, 5))
        with self.assertRaisesRegex(ValueError, "invalid temporal correspondence"):
            eligible_temporal_window_starts(
                [0.0, 2.1, 6.3], frame_count=2, tr_seconds=2.1,
                continuous_intervals=[(0.0, 20.0)],
            )

    def test_maximum_disjoint_windows_is_earliest_and_maximal(self):
        self.assertEqual(max_disjoint_window_starts([0, 1, 3, 4, 8], frame_count=3), (0, 3, 8))


if __name__ == "__main__":
    unittest.main()
