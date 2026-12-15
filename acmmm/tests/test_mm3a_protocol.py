import unittest

from acmmm.qa.mm3a_protocol import (
    common_eligible_bold_starts,
    common_mapping_start_domain,
    support_is_eligible,
    validate_trigger_timeline,
    validate_mm3a_eeg_feature_scope,
)
from acmmm.qa.recording_contract import max_disjoint_window_starts


class MM3AProtocolTests(unittest.TestCase):
    def test_eeg_feature_scope_uses_frozen_receipt_schema_and_denies_expansion(self):
        receipt = {
            "status": "FRESH_MM3A_EEG_FEATURE_PREPARATION_AUTHORIZED",
            "stage": "MM-3A",
            "manifest_sha256": "b9a84567b8f4f621d7018b18ce938f3a79b7c223c65aa2837df5339dc3258a68",
            "roles_authorized": ["DEV-0", "DEV-1"],
            "reserved_participants_access": "DENIED",
            "transfer_bytes": 0,
            "checkpoint_bytes": 0,
            "gpu_hours": 0,
            "cpu_max_cores": 2,
            "cpu_max_allocated_core_hours": 2,
            "cpu_max_elapsed_job_hours": 1,
            "working_storage_bytes_cap": 5_000_000_000,
        }
        validate_mm3a_eeg_feature_scope(receipt, role="DEV-0")
        for key, value, match in (
            ("transfer_bytes", 1, "cannot transfer"),
            ("gpu_hours", 0.01, "cannot transfer"),
            ("reserved_participants_access", "ALLOWED", "remain denied"),
            ("manifest_sha256", "wrong", "exact approved"),
        ):
            invalid = dict(receipt)
            invalid[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, match):
                validate_mm3a_eeg_feature_scope(invalid, role="DEV-0")
        with self.assertRaisesRegex(ValueError, "role is outside"):
            validate_mm3a_eeg_feature_scope(receipt, role="RESERVED-0")

    def test_common_mapping_domain_does_not_extend_missing_triggers(self):
        self.assertEqual(
            common_mapping_start_domain(
                n_bold_volumes=293, n_observed_triggers=293, frame_count=20,
                mapping_offsets=(0, 5),
            )[-1],
            268,
        )
        self.assertEqual(
            common_mapping_start_domain(
                n_bold_volumes=24, n_observed_triggers=24, frame_count=20,
                mapping_offsets=(0, 5),
            ),
            (),
        )

    def test_irregular_or_missing_trigger_timeline_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "irregular or has a missing"):
            validate_trigger_timeline([0.0, 2.1, 6.3], tr_seconds=2.1)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            validate_trigger_timeline([0.0, float("nan")], tr_seconds=2.1)

    def test_full_support_and_edge_margin_must_fit_one_segment(self):
        segments = [(0.0, 100.0), (110.0, 200.0)]
        self.assertTrue(support_is_eligible(
            2.0, support_seconds=42.0, continuous_intervals=segments,
            edge_margin_seconds=1.0,
        ))
        self.assertFalse(support_is_eligible(
            90.0, support_seconds=42.0, continuous_intervals=segments,
            edge_margin_seconds=1.0,
        ))
        self.assertFalse(support_is_eligible(
            0.0, support_seconds=42.0, continuous_intervals=segments,
            edge_margin_seconds=1.0,
        ))

    def test_c0_c5_use_same_target_set_and_each_mapping_must_be_supported(self):
        times = [float(i * 2.1) for i in range(40)]
        starts = common_eligible_bold_starts(
            n_bold_volumes=40,
            observed_trigger_times_seconds=times,
            tr_seconds=2.1,
            continuous_intervals_by_mapping=[[(0.0, 110.0)], [(0.0, 110.0)]],
            frame_count=20,
            edge_margin_seconds=1.0,
        )
        self.assertEqual(starts, tuple(range(1, 16)))

    def test_c0_c5_rejects_context_crossing_gap_and_retains_common_set(self):
        times = [float(i * 2.1) for i in range(50)]
        starts = common_eligible_bold_starts(
            n_bold_volumes=50,
            observed_trigger_times_seconds=times,
            tr_seconds=2.1,
            continuous_intervals_by_mapping=[
                [(0.0, 70.0), (90.0, 200.0)],
                [(0.0, 70.0), (90.0, 200.0)],
            ],
            frame_count=20,
            edge_margin_seconds=1.0,
        )
        self.assertEqual(starts, (1, 2, 3, 4, 5, 6, 7))

    def test_disjoint_selection_uses_full_swin_context(self):
        self.assertEqual(
            max_disjoint_window_starts([0, 1, 19, 20, 24, 40, 44], frame_count=20),
            (0, 20, 40),
        )


if __name__ == "__main__":
    unittest.main()
