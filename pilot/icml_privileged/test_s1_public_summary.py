"""Tests for privacy-preserving publication of S1 aggregate results."""

import unittest

from make_s1_public_summary import _execution_is_zero_gpu, _paired_delta, _reject_identifiers


class S1PublicSummaryTests(unittest.TestCase):
    def test_paired_summary_reports_aggregate_effect_without_labels(self):
        left = {f"private-{i}": float(i) for i in range(12)}
        right = {f"private-{i}": float(i + 1) for i in range(12)}
        result = _paired_delta(left, right)
        self.assertEqual(result["participant_count"], 12)
        self.assertEqual(result["participants_favoring_left"], 12)
        self.assertEqual(result["mean_difference"], -1.0)
        self.assertNotIn("private-0", str(result))

    def test_scan_identifiers_are_rejected_from_public_output(self):
        for value in ({"scan": "sub01-scan02"}, ["safe", "sub22-scan08"]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "scan identifiers"):
                _reject_identifiers(value)

    def test_safe_aggregate_values_are_accepted(self):
        _reject_identifiers({"participant_count": 12, "difference": -0.01,
                             "methods": ["band_power_ridge"]})

    def test_gpu_scope_is_read_from_nested_execution_metadata(self):
        self.assertTrue(_execution_is_zero_gpu({"resources": {"gpu_hours": 0}}))
        self.assertFalse(_execution_is_zero_gpu({"gpu_hours": 0}))
        self.assertFalse(_execution_is_zero_gpu({"resources": {"gpu_hours": 1}}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
