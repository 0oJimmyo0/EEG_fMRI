import unittest

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

from pilot.icml_privileged.s2.s2d_isruc_fit import (
    _evaluate, _participant_metrics, select_C_by_validation,
    validate_cached_group_role,
)


class ISRUCMetricTests(unittest.TestCase):
    def test_c_selection_uses_participant_macro_ba_and_lower_c_tie_break(self):
        candidates = {
            "0.01": {"participant_macro_balanced_accuracy": 0.5},
            "0.1": {"participant_macro_balanced_accuracy": 0.7},
            "1.0": {"participant_macro_balanced_accuracy": 0.7},
            "10.0": {"participant_macro_balanced_accuracy": 0.6},
        }
        self.assertEqual(select_C_by_validation(candidates, [0.01, 0.1, 1.0, 10.0]), 0.1)

    def test_participant_metrics_match_independent_sklearn_reference(self):
        y = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
        pred = np.array([0, 1, 0, 1, 2, 2, 2, 0, 2])
        result = _participant_metrics(y, pred)
        self.assertAlmostEqual(result["balanced_accuracy"], balanced_accuracy_score(y, pred), places=14)
        self.assertAlmostEqual(result["macro_f1_present_true_classes"],
                               f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0), places=14)
        self.assertAlmostEqual(result["cohen_kappa"], cohen_kappa_score(y, pred), places=14)
        self.assertEqual(result["true_class_ids"], [0, 1, 2])

    def test_missing_true_class_is_not_inserted_into_balanced_accuracy(self):
        y = np.array([1, 1, 2, 2])
        pred = np.array([1, 0, 2, 0])
        result = _participant_metrics(y, pred)
        self.assertEqual(result["true_class_ids"], [1, 2])
        self.assertAlmostEqual(result["balanced_accuracy"], 0.5)

    def test_frozen_split_val_role_is_aggregated_as_validation(self):
        groups = np.arange(15, dtype=np.int64)
        group_to_participant = {group: f"participant-{group}" for group in groups}
        # The split manifest's role key is `val`; the metric contract calls it
        # `validation`. The production path must normalize that boundary.
        split_role = {participant: "val" for participant in group_to_participant.values()}
        y = np.tile(np.array([0, 1, 2, 3, 4]), 15)
        pred = y.copy()
        row_groups = np.repeat(groups, 5)
        result = _evaluate(y, pred, row_groups, group_to_participant, split_role)
        self.assertEqual(result["participant_count"], 15)
        self.assertEqual(result["participant_macro_balanced_accuracy"], 1.0)

    def test_cache_role_normalization_is_consistent_with_split_role_map(self):
        validate_cached_group_role("train", {"train"})
        validate_cached_group_role("val", {"validation"})
        with self.assertRaisesRegex(RuntimeError, "participant-role leakage"):
            validate_cached_group_role("val", {"val"})


if __name__ == "__main__":
    unittest.main()
