import unittest

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

from pilot.icml_privileged.s2.s2d_verify_isruc_results import (
    participant_scores, validate_feature_contract,
)


class IndependentISRUCMetricTests(unittest.TestCase):
    def test_scorer_matches_sklearn_with_missing_true_classes(self):
        y = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=np.int64)
        pred = np.array([0, 1, 0, 1, 2, 2, 2, 1, 2], dtype=np.int64)
        got = participant_scores(y, pred)
        present = np.unique(y)
        self.assertAlmostEqual(got["balanced_accuracy"], balanced_accuracy_score(y, pred), places=14)
        self.assertAlmostEqual(got["macro_f1_present_true_classes"],
                               f1_score(y, pred, labels=present, average="macro", zero_division=0), places=14)
        self.assertAlmostEqual(got["cohen_kappa"], cohen_kappa_score(y, pred), places=14)
        self.assertEqual(got["confusion"].sum(), len(y))

    def test_invalid_class_ids_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "0..4"):
            participant_scores(np.array([0, 5]), np.array([0, 0]))

    def test_v1_feature_contract_is_rejected(self):
        import json
        from pathlib import Path
        root = Path(__file__).parent
        config = json.loads((root / "S2D_ISRUC_CLASSIFICATION_CONFIG_V1.json").read_text())
        with self.assertRaisesRegex(RuntimeError, "sealed V2"):
            validate_feature_contract(config)

    def test_v2_feature_contract_is_accepted(self):
        import json
        from pathlib import Path
        root = Path(__file__).parent
        config = json.loads((root / "S2D_ISRUC_CLASSIFICATION_CONFIG_V2.json").read_text())
        validate_feature_contract(config)


if __name__ == "__main__":
    unittest.main()
